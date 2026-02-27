# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import math
import random

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as TF
from torchvision.transforms import v2

from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, GaussianBlur, make_normalize_transform

logger = logging.getLogger("dinov3")


_BICUBIC = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC


class RGBAAwareColorTransform(nn.Module):
    """Apply photometric transforms on RGB channels only when input is RGBA."""

    def __init__(self, transform: nn.Module):
        super().__init__()
        self.transform = transform

    def forward(self, image):
        if not isinstance(image, Image.Image) or image.mode != "RGBA":
            return self.transform(image)
        alpha = image.getchannel("A")
        rgb = self.transform(image.convert("RGB"))
        if not isinstance(rgb, Image.Image):
            return rgb
        return Image.merge("RGBA", (*rgb.split(), alpha))


class RandomRGBAComposite(nn.Module):
    """Create layered RGBA composites for alpha-rich synthetic samples."""

    def __init__(
        self,
        p: float,
        min_layers: int,
        max_layers: int,
        scale_range: tuple[float, float] = (0.45, 1.0),
        max_rotation_deg: float = 30.0,
        opacity_range: tuple[float, float] = (0.3, 1.0),
    ):
        super().__init__()
        if min_layers < 1:
            raise ValueError("min_layers must be >= 1")
        if max_layers < min_layers:
            raise ValueError("max_layers must be >= min_layers")
        self.p = p
        self.min_layers = min_layers
        self.max_layers = max_layers
        self.scale_range = scale_range
        self.max_rotation_deg = max_rotation_deg
        self.opacity_range = opacity_range

    def _random_layer(self, image: Image.Image) -> Image.Image:
        width, height = image.size

        # Random crop to diversify layer contents.
        crop_scale = random.uniform(0.4, 1.0)
        crop_w = max(1, int(width * crop_scale))
        crop_h = max(1, int(height * crop_scale))
        x0 = random.randint(0, max(0, width - crop_w))
        y0 = random.randint(0, max(0, height - crop_h))
        layer = image.crop((x0, y0, x0 + crop_w, y0 + crop_h))

        # Random scaling and rotation.
        scale = random.uniform(*self.scale_range)
        new_w = max(1, int(layer.width * scale))
        new_h = max(1, int(layer.height * scale))
        layer = layer.resize((new_w, new_h), resample=_BICUBIC)
        angle = random.uniform(-self.max_rotation_deg, self.max_rotation_deg)
        layer = layer.rotate(angle, resample=_BICUBIC, expand=True)

        # Random opacity to mimic translucent layering.
        opacity = random.uniform(*self.opacity_range)
        if opacity < 0.999:
            alpha = layer.getchannel("A")
            alpha = alpha.point(lambda p: int(p * opacity))
            layer.putalpha(alpha)
        return layer

    def forward(self, image):
        if not isinstance(image, Image.Image) or image.mode != "RGBA" or random.random() >= self.p:
            return image

        width, height = image.size
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        canvas.alpha_composite(image)
        n_layers = random.randint(self.min_layers, self.max_layers)
        for _ in range(max(0, n_layers - 1)):
            layer = self._random_layer(image)
            if layer.width > width or layer.height > height:
                fit_scale = min(width / layer.width, height / layer.height)
                layer = layer.resize(
                    (max(1, int(layer.width * fit_scale)), max(1, int(layer.height * fit_scale))),
                    resample=_BICUBIC,
                )
            px = random.randint(0, max(0, width - layer.width))
            py = random.randint(0, max(0, height - layer.height))
            canvas.alpha_composite(layer, dest=(px, py))
        return canvas


class AlphaImportanceRandomResizedCrop(nn.Module):
    """RandomResizedCrop variant that favors non-transparent regions for RGBA images."""

    def __init__(
        self,
        size,
        scale=(0.08, 1.0),
        ratio=(3.0 / 4.0, 4.0 / 3.0),
        interpolation=v2.InterpolationMode.BICUBIC,
        antialias=True,
        num_attempts=10,
        num_candidates=8,
        min_alpha=0.0,
        semitransparent_alpha=0.95,
    ):
        super().__init__()
        self.size = size if isinstance(size, tuple) else (size, size)
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
        self.antialias = antialias
        self.num_attempts = num_attempts
        self.num_candidates = num_candidates
        self.min_alpha = min_alpha
        self.semitransparent_alpha = semitransparent_alpha
        self.fallback = v2.RandomResizedCrop(size, scale=scale, ratio=ratio, interpolation=interpolation)

    def _sample_crop_params(self, width: int, height: int) -> tuple[int, int, int, int]:
        area = float(width * height)
        log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
        for _ in range(self.num_attempts):
            target_area = area * random.uniform(self.scale[0], self.scale[1])
            aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < w <= width and 0 < h <= height:
                i = random.randint(0, height - h)
                j = random.randint(0, width - w)
                return i, j, h, w

        # Fallback to central crop if random attempts fail.
        in_ratio = width / height
        if in_ratio < self.ratio[0]:
            w = width
            h = int(round(w / self.ratio[0]))
        elif in_ratio > self.ratio[1]:
            h = height
            w = int(round(h * self.ratio[1]))
        else:
            w = width
            h = height
        i = (height - h) // 2
        j = (width - w) // 2
        return i, j, h, w

    def forward(self, image):
        if not isinstance(image, Image.Image) or image.mode != "RGBA":
            return self.fallback(image)
        alpha = np.asarray(image.getchannel("A"), dtype=np.float32) / 255.0
        width, height = image.size
        best_score = -1.0
        best_params = None
        for _ in range(max(1, self.num_candidates)):
            i, j, h, w = self._sample_crop_params(width, height)
            alpha_crop = alpha[i : i + h, j : j + w]
            non_transparent = float((alpha_crop > self.min_alpha).mean())
            semi_transparent = float(
                ((alpha_crop > self.min_alpha) & (alpha_crop < self.semitransparent_alpha)).mean()
            )
            score = non_transparent + 0.5 * semi_transparent
            if score > best_score:
                best_score = score
                best_params = (i, j, h, w)
        if best_params is None:
            return self.fallback(image)
        i, j, h, w = best_params
        return TF.resized_crop(
            image,
            i,
            j,
            h,
            w,
            size=self.size,
            interpolation=self.interpolation,
            antialias=self.antialias,
        )


class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        teacher_no_color_jitter=False,
        local_crops_subset_of_global_crops=False,
        patch_size=16,
        share_color_jitter=False,
        horizontal_flips=True,
        image_mode="RGB",
        model_in_chans=3,
        rgba_premultiply_alpha=False,
        rgba_importance_sampling=False,
        rgba_importance_min_alpha=0.02,
        rgba_importance_num_candidates=8,
        rgba_importance_num_attempts=10,
        rgba_layer_composition_prob=0.0,
        rgba_layer_composition_min_layers=2,
        rgba_layer_composition_max_layers=4,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions
        self.teacher_no_color_jitter = teacher_no_color_jitter
        self.local_crops_subset_of_global_crops = local_crops_subset_of_global_crops
        self.patch_size = patch_size
        self.share_color_jitter = share_color_jitter
        self.image_mode = image_mode.upper()
        self.model_in_chans = model_in_chans
        self.use_rgba = self.image_mode == "RGBA"
        self.rgba_premultiply_alpha = rgba_premultiply_alpha
        self.rgba_importance_sampling = rgba_importance_sampling
        self.rgba_layer_composition = (
            RandomRGBAComposite(
                p=rgba_layer_composition_prob,
                min_layers=rgba_layer_composition_min_layers,
                max_layers=rgba_layer_composition_max_layers,
            )
            if self.use_rgba and rgba_layer_composition_prob > 0
            else None
        )

        if len(mean) != len(std):
            raise ValueError(f"Expected mean/std lengths to match, got {len(mean)} and {len(std)}.")
        if self.model_in_chans == 4:
            if len(mean) == 3:
                self.mean = (*mean, 0.0)
                self.std = (*std, 1.0)
            elif len(mean) == 4:
                self.mean = tuple(mean)
                self.std = tuple(std)
            else:
                raise ValueError("For RGBA inputs, provide 3 values (RGB, auto alpha stats) or 4 values (RGBA).")
        elif self.model_in_chans == 3:
            self.mean = tuple(mean[:3])
            self.std = tuple(std[:3])
        else:
            raise ValueError(f"Unsupported model_in_chans={self.model_in_chans}. Expected 3 or 4.")

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"gram_crops_size: {gram_teacher_crops_size}")
        logger.info(f"gram_teacher_no_distortions: {gram_teacher_no_distortions}")
        logger.info(f"teacher_no_color_jitter: {teacher_no_color_jitter}")
        logger.info(f"local_crops_subset_of_global_crops: {local_crops_subset_of_global_crops}")
        logger.info(f"patch_size if local_crops_subset_of_global_crops: {patch_size}")
        logger.info(f"share_color_jitter: {share_color_jitter}")
        logger.info(f"horizontal flips: {horizontal_flips}")
        logger.info(f"image_mode: {self.image_mode}")
        logger.info(f"model_in_chans: {self.model_in_chans}")
        logger.info(f"rgba_premultiply_alpha: {rgba_premultiply_alpha}")
        logger.info(f"rgba_importance_sampling: {rgba_importance_sampling}")
        logger.info(
            f"rgba_layer_composition: p={rgba_layer_composition_prob}, layers={rgba_layer_composition_min_layers}-{rgba_layer_composition_max_layers}"
        )
        logger.info("###################################")

        # Global crops and gram teacher crops can have different sizes. We first take a crop of the maximum size
        # and then resize it to the desired size for global and gram teacher crops.
        global_crop_max_size = max(global_crops_size, gram_teacher_crops_size if gram_teacher_crops_size else 0)

        global_random_resized_crop = (
            AlphaImportanceRandomResizedCrop(
                size=global_crop_max_size,
                scale=global_crops_scale,
                interpolation=v2.InterpolationMode.BICUBIC,
                num_candidates=rgba_importance_num_candidates,
                num_attempts=rgba_importance_num_attempts,
                min_alpha=rgba_importance_min_alpha,
            )
            if self.use_rgba and rgba_importance_sampling
            else v2.RandomResizedCrop(
                global_crop_max_size,
                scale=global_crops_scale,
                interpolation=v2.InterpolationMode.BICUBIC,
            )
        )
        local_random_resized_crop = (
            AlphaImportanceRandomResizedCrop(
                size=local_crops_size,
                scale=local_crops_scale,
                interpolation=v2.InterpolationMode.BICUBIC,
                num_candidates=rgba_importance_num_candidates,
                num_attempts=rgba_importance_num_attempts,
                min_alpha=rgba_importance_min_alpha,
            )
            if self.use_rgba and rgba_importance_sampling
            else v2.RandomResizedCrop(
                local_crops_size,
                scale=local_crops_scale,
                interpolation=v2.InterpolationMode.BICUBIC,
            )
        )

        # random resized crop and flip
        self.geometric_augmentation_global = v2.Compose(
            [
                global_random_resized_crop,
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        resize_global = nn.Identity()  # Resize transform applied to global crops after random crop
        self.resize_global_post_transf = (
            nn.Identity()
        )  # Resize transform applied to global crops after all other transforms
        self.resize_gram_teacher = None  # Resize transform applied to crops for gram teacher
        if gram_teacher_crops_size is not None:
            # All resize transforms will do nothing if the crop size is already the desired size.
            if gram_teacher_no_distortions:
                # When there a no distortions for the gram teacher crop, we can resize before the distortions.
                # This is the preferred order, because it keeps the image size for the augmentations consistent,
                # which matters e.g. for GaussianBlur.
                resize_global = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )
            else:
                # When there a no distortions for the gram teacher crop, we need to resize after the distortions,
                # because the distortions are shared between global and gram teacher crops.
                self.resize_global_post_transf = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )

            self.resize_gram_teacher = v2.Resize(
                gram_teacher_crops_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            )

        self.geometric_augmentation_local = v2.Compose(
            [
                local_random_resized_crop,
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        # color distortions / blurring
        color_jittering = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                v2.RandomGrayscale(p=0.2),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=1.0)

        global_transfo2_extra = v2.Compose(
            [
                GaussianBlur(p=0.1),
                v2.RandomSolarize(threshold=128, p=0.2),
            ]
        )

        local_transfo_extra = GaussianBlur(p=0.5)

        if self.use_rgba:
            color_jittering = RGBAAwareColorTransform(color_jittering)
            global_transfo1_extra = RGBAAwareColorTransform(global_transfo1_extra)
            global_transfo2_extra = RGBAAwareColorTransform(global_transfo2_extra)
            local_transfo_extra = RGBAAwareColorTransform(local_transfo_extra)

        # normalization
        self.to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
        self.normalize = make_normalize_transform(mean=self.mean, std=self.std)

        if self.share_color_jitter:
            self.color_jittering = color_jittering
            self.global_transfo1 = v2.Compose([resize_global, global_transfo1_extra])
            self.global_transfo2 = v2.Compose([resize_global, global_transfo2_extra])
            self.local_transfo = v2.Compose([local_transfo_extra])
        else:
            self.global_transfo1 = v2.Compose(
                [resize_global, color_jittering, global_transfo1_extra]
            )
            self.global_transfo2 = v2.Compose(
                [resize_global, color_jittering, global_transfo2_extra]
            )
            self.local_transfo = v2.Compose([color_jittering, local_transfo_extra])

    def _normalize_image(self, image):
        tensor = self.to_tensor(image)
        if tensor.shape[0] == 4 and self.rgba_premultiply_alpha:
            tensor[:3] = tensor[:3] * tensor[3:4]
        if tensor.shape[0] == 4 and self.model_in_chans == 3:
            tensor = tensor[:3]
        elif tensor.shape[0] == 3 and self.model_in_chans == 4:
            alpha = torch.ones_like(tensor[:1])
            tensor = torch.cat([tensor, alpha], dim=0)
        if tensor.shape[0] != len(self.mean):
            raise ValueError(
                f"Expected {len(self.mean)} channels after preprocessing but got {tensor.shape[0]}."
            )
        return self.normalize(tensor)

    def __call__(self, image):
        output = {}
        output["weak_flag"] = True  # some residual from mugs

        if self.rgba_layer_composition is not None:
            image = self.rgba_layer_composition(image)

        if self.share_color_jitter:
            image = self.color_jittering(image)

        # global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1_transf = self.global_transfo1(im1_base)
        global_crop_1 = self._normalize_image(self.resize_global_post_transf(global_crop_1_transf))

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2_transf = self.global_transfo2(im2_base)
        global_crop_2 = self._normalize_image(self.resize_global_post_transf(global_crop_2_transf))

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        if self.teacher_no_color_jitter:
            output["global_crops_teacher"] = [
                self._normalize_image(im1_base),
                self._normalize_image(im2_base),
            ]
        else:
            output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        if self.gram_teacher_crops_size is not None:
            # crops for gram teacher:
            if self.gram_teacher_no_distortions:
                gram_crop_1 = self._normalize_image(self.resize_gram_teacher(im1_base))
                gram_crop_2 = self._normalize_image(self.resize_gram_teacher(im2_base))
            else:
                gram_crop_1 = self._normalize_image(self.resize_gram_teacher(global_crop_1_transf))
                gram_crop_2 = self._normalize_image(self.resize_gram_teacher(global_crop_2_transf))
            output["gram_teacher_crops"] = [gram_crop_1, gram_crop_2]

        # local crops:
        if self.local_crops_subset_of_global_crops:
            _local_crops = [
                self._normalize_image(self.local_transfo(im1_base)) for _ in range(self.local_crops_number // 2)
            ] + [self._normalize_image(self.local_transfo(im2_base)) for _ in range(self.local_crops_number // 2)]

            local_crops = []
            offsets = []
            gs = self.global_crops_size
            ls = self.local_crops_size
            for img in _local_crops:
                rx, ry = np.random.randint(0, (gs - ls) // self.patch_size, 2) * self.patch_size
                local_crops.append(img[:, rx : rx + ls, ry : ry + ls])
                offsets.append((rx, ry))

            output["local_crops"] = local_crops
            output["offsets"] = offsets
        else:
            local_crops = [
                self._normalize_image(self.local_transfo(self.geometric_augmentation_local(image)))
                for _ in range(self.local_crops_number)
            ]
            output["local_crops"] = local_crops
            output["offsets"] = ()

        return output
