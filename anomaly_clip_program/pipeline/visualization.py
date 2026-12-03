"""Plotting helpers (Original | Heatmap | Overlay)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .types import Prediction


def draw_comparison(predictions: Sequence[Prediction], destination: Path, title: str = "AnomalyCLIP") -> None:
    """Save one row per prediction: original, heatmap (fixed 0-1 scale) and overlay."""
    fig, axes = plt.subplots(len(predictions), 3, figsize=(14, 4.2 * len(predictions)), squeeze=False)
    heat = None
    for row, pred in zip(axes, predictions):
        name = pred.record.path.name
        name = name if len(name) <= 65 else name[:30] + "..." + name[-30:]
        row[0].imshow(pred.sample.display)
        row[0].set_title(f"Original\n{name}", fontsize=10)
        heat = row[1].imshow(pred.anomaly_map, cmap="jet", vmin=0, vmax=1)
        row[1].set_title("Anomaly heatmap | fixed scale 0-1", fontsize=10)
        row[2].imshow(pred.sample.display)
        row[2].imshow(pred.anomaly_map, cmap="jet", vmin=0, vmax=1, alpha=0.5)
        row[2].set_title(f"Overlay | image anomaly score {pred.score:.6f}", fontsize=10)
        for axis in row:
            axis.axis("off")
    fig.suptitle(f"{title}\nImages are unlabeled. Scores are not calibrated probabilities.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.94, 0.92))
    fig.colorbar(heat, cax=fig.add_axes([0.95, 0.2, 0.012, 0.55]))
    fig.savefig(destination, dpi=140, bbox_inches="tight")
    plt.close(fig)
