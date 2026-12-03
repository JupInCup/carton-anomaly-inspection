"""Stage 5 - output writers. Each exporter is independent; choose them via ``output.exporters``.

Add your own by implementing ``interfaces.Exporter`` and decorating a factory with
``@EXPORTERS.register("name")``; the factory receives ``(config, out_dir)``.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

from configuration import Config
from .postprocessing import segment_heatmap
from .registry import Registry
from .types import ImageRecord, Prediction
from .visualization import draw_comparison

EXPORTERS = Registry("exporter")
RECTANGLE_DIR = "segmented_defects_retangle"  # historical spelling kept for compatibility
SHAPE_DIR = "segmented_defects_byShape"
MASK_DIR = "segmentation_masks"


def _check_finite(pred: Prediction) -> None:
    if not np.isfinite(pred.anomaly_map).all() or not np.isfinite(pred.score):
        raise ValueError(f"Non-finite prediction for {pred.record.path}")


@EXPORTERS.register("scores_csv")
class ScoresCsvExporter:
    """``image_scores.csv`` - one row per image, written as it goes so partial runs are kept."""
    FIELDS = ["image", "key", "image_anomaly_score", "max_pixel_score", "original_width", "original_height"]

    def __init__(self, cfg: Config, out: Path) -> None:
        self.path = out / "image_scores.csv"
        self.started = False

    def add(self, pred: Prediction) -> None:
        _check_finite(pred)
        row = dict(image=str(pred.record.path), key=pred.record.key, image_anomaly_score=pred.score,
                   max_pixel_score=float(pred.anomaly_map.max()),
                   original_width=pred.sample.width, original_height=pred.sample.height)
        with self.path.open("a" if self.started else "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.FIELDS)
            if not self.started:
                writer.writeheader()
            writer.writerow(row)
        self.started = True

    def finish(self, records: Sequence[ImageRecord]) -> None:
        pass


@EXPORTERS.register("per_image")
class PerImageExporter:
    """``per_image/<key>.npz`` (raw map + score) and ``all_comparisons/<key>.png`` for every image."""

    def __init__(self, cfg: Config, out: Path) -> None:
        self.npz_dir, self.png_dir = out / "per_image", out / "all_comparisons"
        self.npz_dir.mkdir(exist_ok=True)
        self.png_dir.mkdir(exist_ok=True)
        self.rows: List[dict] = []

    def add(self, pred: Prediction) -> None:
        _check_finite(pred)
        key = pred.record.key
        np.savez_compressed(self.npz_dir / f"{key}.npz", anomaly_map=pred.anomaly_map,
                            image_score=np.asarray(pred.score), image_path=np.asarray(str(pred.record.path)))
        draw_comparison([pred], self.png_dir / f"{key}.png", "AnomalyCLIP")
        self.rows.append(dict(file=f"{key}.png", source_image=str(pred.record.path),
                              image_anomaly_score=pred.score))

    def finish(self, records: Sequence[ImageRecord]) -> None:
        if len(self.rows) != len(records):
            raise ValueError(f"Output count mismatch: {len(self.rows)} of {len(records)} images.")
        with (self.png_dir / "index.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)


@EXPORTERS.register("comparison")
class SummaryComparisonExporter:
    """``demo_comparison.png`` and ``selected_predictions.npz`` for the first few images."""

    def __init__(self, cfg: Config, out: Path) -> None:
        self.out, self.limit = out, cfg.output.max_preview_images
        self.kept: List[Prediction] = []

    def add(self, pred: Prediction) -> None:
        if len(self.kept) < self.limit:
            self.kept.append(pred)

    def finish(self, records: Sequence[ImageRecord]) -> None:
        if not self.kept:
            return
        draw_comparison(self.kept, self.out / "demo_comparison.png", "AnomalyCLIP")
        np.savez_compressed(self.out / "selected_predictions.npz",
                            anomaly_maps=np.stack([p.anomaly_map for p in self.kept]),
                            image_scores=np.asarray([p.score for p in self.kept]),
                            image_paths=np.asarray([str(p.record.path) for p in self.kept]))


@EXPORTERS.register("defect_crops")
class DefectCropExporter:
    """Threshold the map into regions and save masks plus rectangle / shape crops of the original."""
    REGION_FIELDS = ["image", "key", "defect_id", "heatmap_area_px", "mean_heatmap_score", "max_heatmap_score",
                     "x_min", "y_min", "x_max_exclusive", "y_max_exclusive",
                     "rectangle_file", "shape_file"]

    def __init__(self, cfg: Config, out: Path) -> None:
        self.out, self.settings = out, cfg.postprocess
        for name in (RECTANGLE_DIR, SHAPE_DIR, MASK_DIR):
            (out / name).mkdir(exist_ok=True)
        self.regions: List[dict] = []
        self.summaries: List[dict] = []

    def add(self, pred: Prediction) -> None:
        s, key, out = self.settings, pred.record.key, self.out
        labels, stats = segment_heatmap(pred.anomaly_map, s.heatmap_threshold, s.min_defect_area)
        with Image.open(pred.record.path) as image:
            original = image.convert("RGB")
            original.load()
        width, height = original.size
        # Region ids are mapped back to the original size with nearest-neighbour (keeps ids intact).
        full = np.asarray(Image.fromarray(labels).resize((width, height), Image.Resampling.NEAREST))
        Image.fromarray((full > 0).astype(np.uint8) * 255).save(out / MASK_DIR / f"{key}_original.png")
        Image.fromarray((labels > 0).astype(np.uint8) * 255).save(out / MASK_DIR / f"{key}_heatmap.png")
        n = stats["components_after_area_filter"]
        orig_slices = ndimage.find_objects(full, max_label=n) if n else []
        map_slices = ndimage.find_objects(labels, max_label=n) if n else []
        rect_dir, shape_dir = out / RECTANGLE_DIR / key, out / SHAPE_DIR / key
        found = 0
        for label_id, bounds in enumerate(orig_slices, start=1):
            if bounds is None:  # region vanished when shrinking to a small original
                continue
            ys, xs = bounds
            x0, y0 = max(0, xs.start - s.crop_padding), max(0, ys.start - s.crop_padding)
            x1, y1 = min(width, xs.stop + s.crop_padding), min(height, ys.stop + s.crop_padding)
            region = full[y0:y1, x0:x1] == label_id
            rectangle = original.crop((x0, y0, x1, y1))
            rgba = np.zeros((*region.shape, 4), dtype=np.uint8)
            rgba[..., :3][region] = np.asarray(rectangle)[region]
            rgba[..., 3] = region.astype(np.uint8) * 255
            found += 1
            if found == 1:
                rect_dir.mkdir(parents=True, exist_ok=True)
                shape_dir.mkdir(parents=True, exist_ok=True)
            name = f"defect_{found:03d}.png"
            rectangle.save(rect_dir / name)
            Image.fromarray(rgba).save(shape_dir / name)
            my, mx = map_slices[label_id - 1]
            in_map = labels == label_id
            self.regions.append(dict(
                image=str(pred.record.path), key=key, defect_id=found, heatmap_area_px=int(in_map.sum()),
                mean_heatmap_score=float(pred.anomaly_map[in_map].mean()),
                max_heatmap_score=float(pred.anomaly_map[in_map].max()),
                x_min=int(x0), y_min=int(y0), x_max_exclusive=int(x1), y_max_exclusive=int(y1),
                rectangle_file=(rect_dir / name).relative_to(out).as_posix(),
                shape_file=(shape_dir / name).relative_to(out).as_posix()))
        self.summaries.append(dict(image=str(pred.record.path), key=key, exported_regions=found, **stats))
        print(f"  {pred.record.path.name}: {found} candidate region(s)", flush=True)

    def finish(self, records: Sequence[ImageRecord]) -> None:
        for name, rows, fields in (("defect_crops.csv", self.regions, self.REGION_FIELDS),
                                   ("defect_crop_summary.csv", self.summaries,
                                    ["image", "key", "exported_regions", "components_before_area_filter",
                                     "components_after_area_filter", "small_components_removed"])):
            with (self.out / name).open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        (self.out / "segmentation_status.json").write_text(json.dumps(dict(
            settings=asdict(self.settings),
            processed_images=len(self.summaries), total_candidate_regions=len(self.regions),
            threshold_is_calibrated=False,
            note="Predicted candidate regions; no region does not establish that an image is normal."),
            indent=2), encoding="utf-8")


@EXPORTERS.register("metrics")
class UnlabeledMetricsExporter:
    """``metrics.json``: score statistics. AUROC/AP are N/A because inputs carry no labels."""

    def __init__(self, cfg: Config, out: Path) -> None:
        self.out, self.scores = out, []  # type: Path, List[float]

    def add(self, pred: Prediction) -> None:
        self.scores.append(pred.score)

    def finish(self, records: Sequence[ImageRecord]) -> None:
        scores = np.asarray(self.scores, dtype=float)
        metrics: Dict[str, object] = dict(
            n_images=len(scores), image_auroc=None, image_ap=None, pixel_auroc=None, pixel_aupro=None,
            status="not_available_no_ground_truth_labels",
            score_min=float(scores.min()), score_max=float(scores.max()), score_mean=float(scores.mean()),
            scores_are_calibrated_probabilities=False)
        (self.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
