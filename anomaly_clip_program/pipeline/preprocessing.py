"""Stage 2 - turn an image file into a model tensor (upstream CLIP recipe)."""
from __future__ import annotations

import numpy as np
import torchvision.transforms as T
from PIL import Image

from AnomalyCLIP_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from AnomalyCLIP_lib.transform import image_transform
from .types import ImageRecord, Sample


class ClipPreprocessor:
    """Square bicubic resize + CLIP normalisation, identical to upstream ``utils.get_transform``."""

    def __init__(self, image_size: int) -> None:
        self.image_size = image_size
        self.transform = image_transform(image_size, is_train=False,
                                         mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)
        size = (image_size, image_size)
        self.transform.transforms[0] = T.Resize(size=size, interpolation=T.InterpolationMode.BICUBIC,
                                                max_size=None, antialias=None)
        self.transform.transforms[1] = T.CenterCrop(size=size)

    def __call__(self, record: ImageRecord) -> Sample:
        with Image.open(record.path) as source:
            rgb = source.convert("RGB")
            width, height = rgb.size
            tensor = self.transform(rgb).unsqueeze(0)
            display = np.asarray(rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC))
        return Sample(record, tensor, display, width, height)
