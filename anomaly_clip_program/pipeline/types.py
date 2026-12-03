"""Plain data containers passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ImageRecord:
    """One input image. ``key`` is a filesystem-safe unique name used for all outputs."""
    index: int
    path: Path
    key: str


@dataclass
class Sample:
    """A preprocessed image: model tensor plus the display copy and original size."""
    record: ImageRecord
    tensor: Any                  # torch.Tensor (1, 3, S, S) on the CPU
    display: np.ndarray          # uint8 (S, S, 3) resized copy for plots
    width: int                   # original width in pixels
    height: int                  # original height in pixels


@dataclass
class Prediction:
    """Detector output for one image (``anomaly_map`` is S x S, not min-max normalised)."""
    sample: Sample
    score: float                 # image-level anomaly score, not a calibrated probability
    anomaly_map: np.ndarray

    @property
    def record(self) -> ImageRecord:
        return self.sample.record
