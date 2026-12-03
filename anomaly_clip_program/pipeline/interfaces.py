"""Stage contracts. Implement any of these and plug it into ``Pipeline`` to swap a step."""
from __future__ import annotations

from typing import Sequence, Protocol, runtime_checkable

import numpy as np

from .types import ImageRecord, Prediction, Sample


@runtime_checkable
class Preprocessor(Protocol):
    def __call__(self, record: ImageRecord) -> Sample:
        """Load ``record.path`` and return a model-ready ``Sample``."""


@runtime_checkable
class Detector(Protocol):
    def load(self) -> None:
        """Allocate weights; called once before the first ``predict``."""

    def predict(self, sample: Sample) -> Prediction:
        """Return the image score and raw anomaly map for one sample."""


@runtime_checkable
class MapPostprocessor(Protocol):
    def __call__(self, anomaly_map: np.ndarray) -> np.ndarray:
        """Transform an anomaly map (e.g. smoothing); must keep its shape."""


@runtime_checkable
class Exporter(Protocol):
    def add(self, prediction: Prediction) -> None:
        """Consume one prediction (called once per image, in input order)."""

    def finish(self, records: Sequence[ImageRecord]) -> None:
        """Write summary outputs after the last image."""
