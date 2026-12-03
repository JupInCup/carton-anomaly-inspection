"""Single source of truth for every AnomalyCLIP setting.

Both ``run.py`` and ``AnomalyCLIP.ipynb`` import this module::

    from configuration import load_config
    cfg = load_config()                                   # defaults below
    cfg = load_config(overrides={"postprocess.heatmap_threshold": 0.6})
    cfg = load_config(json_path="my_settings.json")      # partial JSON allowed

Precedence (lowest -> highest): defaults here < JSON file < explicit overrides.
Overrides use dotted keys ``"<section>.<field>"``.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping, Optional

PROGRAM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PROGRAM_DIR.parent


@dataclass(frozen=True)
class InputConfig:
    """Which files count as input images."""
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    recursive: bool = True  # include sub-folders when the input is a folder


@dataclass(frozen=True)
class ModelConfig:
    """Backbone, learned prompts and inference recipe (paper settings by default)."""
    backbone: str = "ViT-L/14@336px"
    checkpoint_path: str = str(PROGRAM_DIR / "checkpoints" / "9_12_4_multiscale" / "epoch_15.pth")
    cache_dir: str = str(PROJECT_DIR / "anomalyclip_runall" / "model_cache")  # CLIP backbone download cache
    image_size: int = 518          # multiple of 14; 336 only if GPU memory runs out
    features_list: tuple[int, ...] = (24,)
    depth: int = 9                 # learnable text embedding depth
    n_ctx: int = 12                # prompt length
    t_n_ctx: int = 4               # learnable text embedding length
    dpam_layer: int = 20
    temperature: float = 0.07      # softmax temperature for the image-level score


@dataclass(frozen=True)
class PostprocessConfig:
    """Heatmap smoothing and defect-region extraction (demo values, not paper values)."""
    sigma: float = 4.0             # Gaussian smoothing of the anomaly map
    heatmap_threshold: float = 0.50
    min_defect_area: int = 64      # heatmap pixels
    crop_padding: int = 8          # original-image pixels


@dataclass(frozen=True)
class RuntimeConfig:
    """Device and reproducibility."""
    device: str = "auto"           # auto | cuda | cpu
    seed: int = 111
    num_threads: int = 4


@dataclass(frozen=True)
class OutputConfig:
    """Where results go and which exporters run (names from pipeline.registry)."""
    output_dir: str = str(PROJECT_DIR / "anomalyclip_runall" / "program_runs")
    exporters: tuple[str, ...] = ("scores_csv", "per_image", "comparison", "defect_crops", "metrics")
    max_preview_images: int = 6    # images shown in the summary demo_comparison.png


@dataclass(frozen=True)
class Config:
    input: InputConfig = field(default_factory=InputConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(current: Any, value: Any) -> Any:
    """Cast ``value`` (often a CLI string or JSON list) to the type of ``current``."""
    if isinstance(current, bool):
        return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
    if isinstance(current, tuple):
        items = value.split(",") if isinstance(value, str) else list(value)
        kind = type(current[0]) if current else str
        return tuple(kind(i.strip() if isinstance(i, str) else i) for i in items if i != "")
    if isinstance(current, (int, float)) and not isinstance(value, bool):
        return type(current)(value)
    return value


def validate(cfg: Config) -> Config:
    """Raise ``ValueError`` for settings that cannot work; return ``cfg`` unchanged."""
    m, p, r = cfg.model, cfg.postprocess, cfg.runtime
    if m.image_size < 14 or m.image_size % 14:
        raise ValueError("model.image_size must be a positive multiple of 14 (paper: 518).")
    if not math.isfinite(p.heatmap_threshold) or not 0 <= p.heatmap_threshold <= 1:
        raise ValueError("postprocess.heatmap_threshold must be between 0 and 1.")
    if p.min_defect_area < 1:
        raise ValueError("postprocess.min_defect_area must be a positive integer.")
    if p.crop_padding < 0:
        raise ValueError("postprocess.crop_padding must be non-negative.")
    if p.sigma < 0:
        raise ValueError("postprocess.sigma must be non-negative.")
    if r.device not in ("auto", "cuda", "cpu"):
        raise ValueError("runtime.device must be auto, cuda or cpu.")
    return cfg


def apply_overrides(cfg: Config, overrides: Mapping[str, Any]) -> Config:
    """Return a new ``Config`` with dotted-key overrides (``"model.image_size": 336``) applied."""
    for dotted, value in overrides.items():
        section_name, _, key = dotted.partition(".")
        if not key or section_name not in {f.name for f in fields(Config)}:
            raise KeyError(f"Unknown config key '{dotted}'. Use '<section>.<field>'.")
        section = getattr(cfg, section_name)
        if key not in {f.name for f in fields(section)}:
            raise KeyError(f"Unknown field '{key}' in section '{section_name}'.")
        cfg = replace(cfg, **{section_name: replace(section, **{key: _coerce(getattr(section, key), value)})})
    return cfg


def load_config(json_path: Optional[str | Path] = None,
                overrides: Optional[Mapping[str, Any]] = None) -> Config:
    """Build the validated configuration: defaults, then optional JSON, then overrides."""
    cfg = Config()
    if json_path:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        flat = {f"{sec}.{k}": v for sec, body in data.items() for k, v in body.items()}
        cfg = apply_overrides(cfg, flat)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return validate(cfg)
