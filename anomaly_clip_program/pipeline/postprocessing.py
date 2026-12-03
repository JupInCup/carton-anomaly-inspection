"""Stage 4 - anomaly-map post-processing and defect-region extraction (no model code)."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter


class GaussianSmoother:
    """Smooth the raw anomaly map (upstream uses sigma=4)."""

    def __init__(self, sigma: float) -> None:
        self.sigma = sigma

    def __call__(self, anomaly_map: np.ndarray) -> np.ndarray:
        return gaussian_filter(anomaly_map, sigma=self.sigma)


def segment_heatmap(anomaly_map: np.ndarray, threshold: float, min_area: int) -> Tuple[np.ndarray, dict]:
    """Threshold the map, label 8-connected regions and drop those below ``min_area``.

    Returns ``(labels, info)``: ``labels`` has ids 1..N for surviving regions, 0 elsewhere.
    """
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.ndim != 2 or not amap.size or not np.isfinite(amap).all():
        raise ValueError("Expected a finite, non-empty, two-dimensional anomaly map.")
    labels, n_found = ndimage.label(amap >= threshold, structure=np.ones((3, 3), dtype=np.uint8))
    areas = np.bincount(labels.ravel(), minlength=n_found + 1)
    keep = np.flatnonzero(areas[1:] >= min_area) + 1
    lookup = np.zeros(n_found + 1, dtype=np.int32)
    lookup[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    info = dict(components_before_area_filter=int(n_found), components_after_area_filter=int(len(keep)),
                small_components_removed=int(n_found - len(keep)))
    return lookup[labels], info
