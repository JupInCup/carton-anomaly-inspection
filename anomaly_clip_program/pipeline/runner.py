"""Wires the stages together. ``Pipeline`` only depends on the contracts in ``interfaces``."""
from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from configuration import Config
from .detector import AnomalyCLIPDetector
from .exporters import EXPORTERS
from .input_loading import discover_images
from .interfaces import Detector, Exporter, MapPostprocessor, Preprocessor
from .postprocessing import GaussianSmoother
from .preprocessing import ClipPreprocessor
from .types import ImageRecord


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu or select a GPU.")
    return requested


def seed_everything(seed: int, num_threads: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(num_threads, torch.get_num_threads()))


class Pipeline:
    """preprocess -> detect -> postprocess maps -> every exporter, one image at a time."""

    def __init__(self, preprocessor: Preprocessor, detector: Detector,
                 postprocessors: Sequence[MapPostprocessor], exporters: Sequence[Exporter]) -> None:
        self.preprocessor, self.detector = preprocessor, detector
        self.postprocessors, self.exporters = list(postprocessors), list(exporters)

    def run(self, records: Sequence[ImageRecord]) -> None:
        self.detector.load()
        for record in tqdm(records, desc="inference"):
            prediction = self.detector.predict(self.preprocessor(record))
            for step in self.postprocessors:
                prediction.anomaly_map = step(prediction.anomaly_map)
            for exporter in self.exporters:
                exporter.add(prediction)
            print(f"{record.path} | score={prediction.score:.6f}", flush=True)
        for exporter in self.exporters:
            exporter.finish(records)


def build_pipeline(cfg: Config, out_dir: Path, device: str, *,
                   preprocessor: Optional[Preprocessor] = None, detector: Optional[Detector] = None,
                   postprocessors: Optional[Sequence[MapPostprocessor]] = None,
                   exporters: Optional[Sequence[Exporter]] = None) -> Pipeline:
    """Default wiring from ``cfg``. Pass any component to replace that stage."""
    return Pipeline(
        preprocessor or ClipPreprocessor(cfg.model.image_size),
        detector or AnomalyCLIPDetector(cfg.model, device),
        postprocessors if postprocessors is not None else [GaussianSmoother(cfg.postprocess.sigma)],
        exporters if exporters is not None else [EXPORTERS.create(n, cfg, out_dir) for n in cfg.output.exporters])


def make_output_dir(cfg: Config, input_path: Path, explicit: Optional[str] = None) -> Path:
    if explicit:
        out = Path(explicit)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = Path(cfg.output.output_dir) / f"{stamp}_{input_path.stem or input_path.name}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_inference(cfg: Config, input_path: str | Path, output_dir: Optional[str] = None) -> Path:
    """Run the default pipeline on an image or folder; returns the output directory."""
    input_path = Path(input_path)
    records: List[ImageRecord] = discover_images(input_path, cfg.input)
    device = resolve_device(cfg.runtime.device)
    out = make_output_dir(cfg, input_path, output_dir)
    seed_everything(cfg.runtime.seed, cfg.runtime.num_threads)
    (out / "run_config.json").write_text(json.dumps(
        dict(config=cfg.to_dict(), input=str(input_path), n_images=len(records), device=device,
             created_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding="utf-8")
    print(f"{len(records)} image(s) | device={device} | output={out}", flush=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    build_pipeline(cfg, out, device).run(records)
    runtime = dict(elapsed_seconds=time.perf_counter() - start, device=device,
                   gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                   peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None)
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    print(f"Done in {runtime['elapsed_seconds']:.1f}s. Results: {out}", flush=True)
    return out
