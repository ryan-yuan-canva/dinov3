# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import os
import random
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
from torchvision.datasets import VisionDataset

logger = logging.getLogger("dinov3")


class RGBADataset(VisionDataset):
    """Dataset for loading single RGBA images from a directory tree.

    Expects images with alpha channels (PNG, WebP, TIFF, etc.).
    Images without alpha are converted to RGBA with alpha=255.
    """

    SUPPORTED_EXTENSIONS = {".png", ".webp", ".tiff", ".tif"}

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        **kwargs,
    ):
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.samples = self._find_images(root)
        logger.info(f"RGBADataset: found {len(self.samples)} images in {root}")

    def _find_images(self, root: str) -> List[str]:
        paths = []
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    paths.append(os.path.join(dirpath, fname))
        return paths

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        path = self.samples[index]
        image = Image.open(path).convert("RGBA")
        target = ()

        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, target


class RGBAMultiLayerDataset(VisionDataset):
    """Dataset that composites multiple RGBA layers onto a canvas.

    Each sample is constructed by:
    1. Creating a canvas of a fixed size with a random or configurable background.
    2. Randomly selecting `n_layers` RGBA images from the asset pool.
    3. Placing each layer at a random position with random scale, producing a
       complex multi-layer RGBA composition.

    The output is an RGBA PIL Image where:
    - RGB = composited color
    - A = composited alpha (reflects occlusion and transparency of all layers)
    """

    SUPPORTED_EXTENSIONS = {".png", ".webp", ".tiff", ".tif"}

    def __init__(
        self,
        root: str,
        canvas_size: int = 512,
        n_layers_range: Tuple[int, int] = (2, 6),
        layer_scale_range: Tuple[float, float] = (0.2, 1.0),
        background_mode: str = "random_color",
        dataset_length: int = 100_000,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        **kwargs,
    ):
        """
        Args:
            root: Directory containing RGBA asset images.
            canvas_size: Output canvas size (square).
            n_layers_range: (min, max) number of layers to composite per sample.
            layer_scale_range: (min, max) scale factor for each layer relative to canvas.
            background_mode: One of "random_color", "white", "black", "transparent".
            dataset_length: Virtual dataset length (since samples are generated on-the-fly).
        """
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.canvas_size = canvas_size
        self.n_layers_range = n_layers_range
        self.layer_scale_range = layer_scale_range
        self.background_mode = background_mode
        self.dataset_length = dataset_length

        self.asset_paths = self._find_images(root)
        if len(self.asset_paths) == 0:
            raise ValueError(f"No RGBA assets found in {root}")
        logger.info(
            f"RGBAMultiLayerDataset: {len(self.asset_paths)} assets, "
            f"canvas={canvas_size}, layers={n_layers_range}, bg={background_mode}"
        )

    def _find_images(self, root: str) -> List[str]:
        paths = []
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    paths.append(os.path.join(dirpath, fname))
        return paths

    def __len__(self) -> int:
        return self.dataset_length

    def _make_background(self) -> Image.Image:
        """Create the base canvas."""
        size = (self.canvas_size, self.canvas_size)
        if self.background_mode == "transparent":
            return Image.new("RGBA", size, (0, 0, 0, 0))
        elif self.background_mode == "white":
            return Image.new("RGBA", size, (255, 255, 255, 255))
        elif self.background_mode == "black":
            return Image.new("RGBA", size, (0, 0, 0, 255))
        elif self.background_mode == "random_color":
            r, g, b = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
            return Image.new("RGBA", size, (r, g, b, 255))
        else:
            raise ValueError(f"Unknown background_mode: {self.background_mode}")

    def _place_layer(self, canvas: Image.Image, layer_path: str) -> Image.Image:
        """Load, scale, and composite a single layer onto the canvas."""
        layer = Image.open(layer_path).convert("RGBA")

        scale = random.uniform(*self.layer_scale_range)
        new_w = max(1, int(layer.width * scale * self.canvas_size / max(layer.width, layer.height)))
        new_h = max(1, int(layer.height * scale * self.canvas_size / max(layer.width, layer.height)))
        layer = layer.resize((new_w, new_h), Image.BICUBIC)

        # Random position: allow partial overflow
        max_offset = self.canvas_size // 4
        x = random.randint(-max_offset, self.canvas_size - new_w + max_offset)
        y = random.randint(-max_offset, self.canvas_size - new_h + max_offset)

        # Composite using alpha_composite after pasting onto a transparent canvas-sized layer
        layer_canvas = Image.new("RGBA", (self.canvas_size, self.canvas_size), (0, 0, 0, 0))
        layer_canvas.paste(layer, (x, y))
        return Image.alpha_composite(canvas, layer_canvas)

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        canvas = self._make_background()

        n_layers = random.randint(*self.n_layers_range)
        selected = random.choices(self.asset_paths, k=n_layers)

        for path in selected:
            try:
                canvas = self._place_layer(canvas, path)
            except Exception:
                continue

        target = ()
        if self.transform is not None:
            canvas = self.transform(canvas)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return canvas, target
