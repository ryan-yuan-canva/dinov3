# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import math
import random
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.transforms import v2
from torchvision.transforms import functional as TF

from dinov3.data.transforms import GaussianBlur

logger = logging.getLogger("dinov3")

RGBA_DEFAULT_MEAN = (0.485, 0.456, 0.406, 0.5)
RGBA_DEFAULT_STD = (0.229, 0.224, 0.225, 0.5)


class AlphaAwareRandomResizedCrop:
    """Importance-guided random resized crop for RGBA images.

    Instead of uniform random crop placement, this uses the alpha channel to
    build an importance map and samples crop centers weighted by alpha density.
    This ensures crops preferentially cover semi-transparent and opaque regions,
    avoiding wasted crops on fully transparent areas.

    Falls back to standard random crop if importance sampling fails (e.g.,
    fully transparent images).
    """

    def __init__(
        self,
        size: int,
        scale: Tuple[float, float] = (0.08, 1.0),
        ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        min_alpha_coverage: float = 0.1,
        importance_resolution: int = 32,
        max_attempts: int = 20,
        interpolation=Image.BICUBIC,
    ):
        """
        Args:
            size: Output crop size.
            scale: Range of crop area as fraction of source image area.
            ratio: Range of aspect ratio of the crop.
            min_alpha_coverage: Minimum fraction of non-zero alpha pixels in the crop.
                Crops below this threshold are rejected and re-sampled.
            importance_resolution: Resolution of the downscaled alpha map used for
                importance-weighted center sampling.
            max_attempts: Maximum number of importance-guided attempts before falling
                back to a standard random crop.
            interpolation: Interpolation mode for resizing.
        """
        self.size = size
        self.scale = scale
        self.ratio = ratio
        self.min_alpha_coverage = min_alpha_coverage
        self.importance_resolution = importance_resolution
        self.max_attempts = max_attempts
        self.interpolation = interpolation

    def _get_alpha_importance_map(self, alpha_channel: np.ndarray) -> np.ndarray:
        """Compute a downscaled importance map from the alpha channel.

        Importance = alpha value, giving higher weight to opaque and
        semi-transparent regions. A small epsilon is added so fully transparent
        regions still have a tiny probability of being selected.
        """
        h, w = alpha_channel.shape
        ir = self.importance_resolution
        block_h, block_w = max(1, h // ir), max(1, w // ir)
        ir_h = (h + block_h - 1) // block_h
        ir_w = (w + block_w - 1) // block_w

        importance = np.zeros((ir_h, ir_w), dtype=np.float64)
        for i in range(ir_h):
            for j in range(ir_w):
                block = alpha_channel[
                    i * block_h : min((i + 1) * block_h, h),
                    j * block_w : min((j + 1) * block_w, w),
                ]
                importance[i, j] = block.mean()

        importance = importance + 1e-6
        importance /= importance.sum()
        return importance

    def _sample_crop_params(
        self, img_w: int, img_h: int, alpha_channel: np.ndarray
    ) -> Optional[Tuple[int, int, int, int]]:
        """Sample a crop (top, left, h, w) using importance-weighted center selection."""
        area = img_h * img_w
        importance = self._get_alpha_importance_map(alpha_channel)
        ir_h, ir_w = importance.shape

        for _ in range(self.max_attempts):
            target_area = random.uniform(self.scale[0], self.scale[1]) * area
            log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
            aspect_ratio = math.exp(random.uniform(*log_ratio))

            crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
            crop_h = int(round(math.sqrt(target_area / aspect_ratio)))

            if crop_w > img_w or crop_h > img_h or crop_w <= 0 or crop_h <= 0:
                continue

            flat_idx = np.random.choice(ir_h * ir_w, p=importance.ravel())
            center_y_ratio = (flat_idx // ir_w + 0.5) / ir_h
            center_x_ratio = (flat_idx % ir_w + 0.5) / ir_w

            top = int(center_y_ratio * img_h - crop_h / 2)
            left = int(center_x_ratio * img_w - crop_w / 2)
            top = max(0, min(top, img_h - crop_h))
            left = max(0, min(left, img_w - crop_w))

            crop_alpha = alpha_channel[top : top + crop_h, left : left + crop_w]
            coverage = (crop_alpha > 0).mean()
            if coverage >= self.min_alpha_coverage:
                return top, left, crop_h, crop_w

        return None

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply importance-guided crop to an RGBA image."""
        assert img.mode == "RGBA", f"Expected RGBA image, got {img.mode}"
        img_w, img_h = img.size
        alpha = np.array(img.split()[-1])

        params = self._sample_crop_params(img_w, img_h, alpha)
        if params is None:
            # Fall back to center crop
            crop_size = min(img_w, img_h)
            top = (img_h - crop_size) // 2
            left = (img_w - crop_size) // 2
            params = (top, left, crop_size, crop_size)

        top, left, crop_h, crop_w = params
        img = img.crop((left, top, left + crop_w, top + crop_h))
        img = img.resize((self.size, self.size), self.interpolation)
        return img


class RGBAColorJitter:
    """Color jitter that only affects RGB channels, leaving alpha intact."""

    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8):
        self.jitter = v2.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        rgb = self.jitter(rgb)
        r, g, b = rgb.split()
        return Image.merge("RGBA", (r, g, b, a))


class RGBAGrayscale:
    """Random grayscale that preserves alpha."""

    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        gray = rgb.convert("L").convert("RGB")
        r, g, b = gray.split()
        return Image.merge("RGBA", (r, g, b, a))


class RGBAGaussianBlur:
    """Gaussian blur applied to RGB channels only, alpha unchanged."""

    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.0):
        self.p = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        from PIL import ImageFilter

        radius = random.uniform(self.radius_min, self.radius_max)
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
        r, g, b = rgb.split()
        return Image.merge("RGBA", (r, g, b, a))


class RGBASolarize:
    """Solarize RGB channels, preserve alpha."""

    def __init__(self, threshold=128, p=0.2):
        self.threshold = threshold
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        from PIL import ImageOps

        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        rgb = ImageOps.solarize(rgb, self.threshold)
        r, g, b = rgb.split()
        return Image.merge("RGBA", (r, g, b, a))


class RGBAToTensor:
    """Convert RGBA PIL Image to a 4-channel float tensor and normalize.

    RGB channels are normalized with the given mean/std.
    Alpha channel is scaled to [0, 1] (and optionally normalized).
    """

    def __init__(
        self,
        rgb_mean: Sequence[float] = (0.485, 0.456, 0.406),
        rgb_std: Sequence[float] = (0.229, 0.224, 0.225),
        alpha_mean: float = 0.5,
        alpha_std: float = 0.5,
    ):
        self.rgb_mean = rgb_mean
        self.rgb_std = rgb_std
        self.alpha_mean = alpha_mean
        self.alpha_std = alpha_std

    def __call__(self, img: Image.Image) -> Tensor:
        assert img.mode == "RGBA", f"Expected RGBA image, got {img.mode}"
        t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0  # [4, H, W]
        # Normalize RGB
        for i in range(3):
            t[i] = (t[i] - self.rgb_mean[i]) / self.rgb_std[i]
        # Normalize alpha
        t[3] = (t[3] - self.alpha_mean) / self.alpha_std
        return t


def compute_patch_alpha_weights(rgba_tensor: Tensor, patch_size: int) -> Tensor:
    """Compute per-patch mean alpha from a 4-channel RGBA tensor.

    Args:
        rgba_tensor: [4, H, W] tensor (normalized). Alpha is channel 3.
        patch_size: Spatial size of each patch.

    Returns:
        [N] tensor of per-patch alpha weights in [0, 1], where N = (H/P) * (W/P).
    """
    alpha = rgba_tensor[3]  # [H, W], normalized
    # De-normalize alpha back to [0, 1] for weight computation
    # Since we normalize as (alpha - 0.5) / 0.5, inverse is alpha * 0.5 + 0.5
    alpha = alpha * 0.5 + 0.5
    alpha = alpha.clamp(0.0, 1.0)

    H, W = alpha.shape
    pH, pW = H // patch_size, W // patch_size
    # Reshape into patches and average
    alpha = alpha[: pH * patch_size, : pW * patch_size]
    alpha = alpha.reshape(pH, patch_size, pW, patch_size)
    patch_weights = alpha.mean(dim=(1, 3))  # [pH, pW]
    return patch_weights.flatten()  # [N]


class DataAugmentationDINORGBA:
    """Data augmentation pipeline for RGBA images in DINOv3 training.

    Key differences from the RGB pipeline (DataAugmentationDINO):
    1. Uses AlphaAwareRandomResizedCrop instead of standard RandomResizedCrop.
    2. All color augmentations (jitter, grayscale, blur, solarize) operate only
       on RGB channels, preserving the alpha channel.
    3. Outputs include per-crop alpha weight maps for loss weighting.
    4. Images are converted to 4-channel RGBA tensors.
    """

    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        horizontal_flips=True,
        patch_size=16,
        min_alpha_coverage=0.1,
        rgb_mean=(0.485, 0.456, 0.406),
        rgb_std=(0.229, 0.224, 0.225),
        alpha_mean=0.5,
        alpha_std=0.5,
    ):
        self.local_crops_number = local_crops_number
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions
        self.patch_size = patch_size

        logger.info("###################################")
        logger.info("Using RGBA data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"min_alpha_coverage: {min_alpha_coverage}")
        logger.info("###################################")

        # Alpha-aware crop for global crops
        global_crop_max_size = max(global_crops_size, gram_teacher_crops_size if gram_teacher_crops_size else 0)
        self.crop_global = AlphaAwareRandomResizedCrop(
            size=global_crop_max_size,
            scale=global_crops_scale,
            min_alpha_coverage=min_alpha_coverage,
        )

        # Alpha-aware crop for local crops
        self.crop_local = AlphaAwareRandomResizedCrop(
            size=local_crops_size,
            scale=local_crops_scale,
            min_alpha_coverage=min_alpha_coverage * 0.5,  # Slightly more lenient for small crops
        )

        # Resize transforms for global and gram teacher if sizes differ
        self.global_crops_size = global_crops_size
        self.resize_global = None
        self.resize_gram_teacher = None
        if gram_teacher_crops_size is not None and global_crop_max_size != global_crops_size:
            self.resize_global = v2.Resize(global_crops_size, interpolation=v2.InterpolationMode.BICUBIC)
        if gram_teacher_crops_size is not None:
            self.resize_gram_teacher = v2.Resize(gram_teacher_crops_size, interpolation=v2.InterpolationMode.BICUBIC)

        # Horizontal flip
        self.hflip_p = 0.5 if horizontal_flips else 0.0

        # Color augmentations (RGB-only, alpha-preserving)
        self.color_jitter = RGBAColorJitter()
        self.grayscale = RGBAGrayscale()
        self.global_blur_1 = RGBAGaussianBlur(p=1.0)
        self.global_blur_2 = RGBAGaussianBlur(p=0.1)
        self.solarize = RGBASolarize(p=0.2)
        self.local_blur = RGBAGaussianBlur(p=0.5)

        # RGBA to tensor
        self.to_tensor = RGBAToTensor(rgb_mean=rgb_mean, rgb_std=rgb_std, alpha_mean=alpha_mean, alpha_std=alpha_std)

    def _apply_hflip(self, img: Image.Image) -> Image.Image:
        if random.random() < self.hflip_p:
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        return img

    def _global_transfo1(self, img: Image.Image) -> Image.Image:
        """First global crop transform: color jitter + grayscale + gaussian blur."""
        img = self.color_jitter(img)
        img = self.grayscale(img)
        img = self.global_blur_1(img)
        return img

    def _global_transfo2(self, img: Image.Image) -> Image.Image:
        """Second global crop transform: color jitter + grayscale + blur + solarize."""
        img = self.color_jitter(img)
        img = self.grayscale(img)
        img = self.global_blur_2(img)
        img = self.solarize(img)
        return img

    def _local_transfo(self, img: Image.Image) -> Image.Image:
        """Local crop transform: color jitter + grayscale + blur."""
        img = self.color_jitter(img)
        img = self.grayscale(img)
        img = self.local_blur(img)
        return img

    def _resize_for_global(self, img: Image.Image) -> Image.Image:
        if self.resize_global is not None:
            return img.resize((self.global_crops_size, self.global_crops_size), Image.BICUBIC)
        return img

    def __call__(self, image: Image.Image):
        if image.mode != "RGBA":
            image = image.convert("RGBA")

        output = {}
        output["weak_flag"] = True

        # Global crop 1
        im1_base = self._apply_hflip(self.crop_global(image))
        im1_augmented = self._global_transfo1(im1_base)
        global_crop_1 = self.to_tensor(self._resize_for_global(im1_augmented))

        # Global crop 2
        im2_base = self._apply_hflip(self.crop_global(image))
        im2_augmented = self._global_transfo2(im2_base)
        global_crop_2 = self.to_tensor(self._resize_for_global(im2_augmented))

        output["global_crops"] = [global_crop_1, global_crop_2]
        output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        # Per-crop alpha weights for global crops
        output["global_alpha_weights"] = [
            compute_patch_alpha_weights(global_crop_1, self.patch_size),
            compute_patch_alpha_weights(global_crop_2, self.patch_size),
        ]

        # Gram teacher crops
        if self.gram_teacher_crops_size is not None:
            if self.gram_teacher_no_distortions:
                gram_1 = self.to_tensor(
                    im1_base.resize((self.gram_teacher_crops_size, self.gram_teacher_crops_size), Image.BICUBIC)
                )
                gram_2 = self.to_tensor(
                    im2_base.resize((self.gram_teacher_crops_size, self.gram_teacher_crops_size), Image.BICUBIC)
                )
            else:
                gram_1 = self.to_tensor(
                    im1_augmented.resize((self.gram_teacher_crops_size, self.gram_teacher_crops_size), Image.BICUBIC)
                )
                gram_2 = self.to_tensor(
                    im2_augmented.resize((self.gram_teacher_crops_size, self.gram_teacher_crops_size), Image.BICUBIC)
                )
            output["gram_teacher_crops"] = [gram_1, gram_2]

        # Local crops
        local_crops = []
        local_alpha_weights = []
        for _ in range(self.local_crops_number):
            lc = self._apply_hflip(self.crop_local(image))
            lc = self._local_transfo(lc)
            lc_tensor = self.to_tensor(lc)
            local_crops.append(lc_tensor)
            local_alpha_weights.append(compute_patch_alpha_weights(lc_tensor, self.patch_size))

        output["local_crops"] = local_crops
        output["local_alpha_weights"] = local_alpha_weights
        output["offsets"] = ()

        return output
