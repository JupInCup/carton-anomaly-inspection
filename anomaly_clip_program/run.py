"""CLI entrypoint: score an image or a folder of images with AnomalyCLIP.

Examples:
    python run.py --input photo.png
    python run.py --input ../dataset/test --output results/test
    python run.py --input folder --image-size 336 --threshold 0.6
    python run.py --input folder --config my_settings.json --set postprocess.sigma=2

All defaults live in ``configuration.py`` (shared with AnomalyCLIP.ipynb).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configuration import load_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="Image file or folder of images.")
    p.add_argument("-o", "--output", help="Output directory (default: <output.output_dir>/<UTC stamp>_<input>).", default="results/test")
    p.add_argument("--config", help="Optional JSON file with partial config, e.g. {\"model\": {\"image_size\": 336}}.")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="SECTION.FIELD=VALUE",
                   help="Override any config field (repeatable).")
    p.add_argument("--image-size", type=int, help="model.image_size (multiple of 14; paper 518).")
    p.add_argument("--checkpoint", help="model.checkpoint_path.")
    p.add_argument("--threshold", type=float, help="postprocess.heatmap_threshold (0-1).")
    p.add_argument("--min-area", type=int, help="postprocess.min_defect_area (heatmap pixels).")
    p.add_argument("--padding", type=int, help="postprocess.crop_padding (original pixels).")
    p.add_argument("--relative-to-script", action="store_true",
                   help="Resolve relative --input/--output/--config/--checkpoint paths from run.py's folder, not the current directory.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], help="runtime.device.")
    p.add_argument("--exporters", help="Comma-separated exporters, e.g. scores_csv,comparison.")
    return p


def collect_overrides(args: argparse.Namespace) -> dict:
    flags = {"model.image_size": args.image_size, "model.checkpoint_path": args.checkpoint,
             "postprocess.heatmap_threshold": args.threshold, "postprocess.min_defect_area": args.min_area,
             "postprocess.crop_padding": args.padding, "runtime.device": args.device,
             "output.exporters": args.exporters}
    overrides = {k: v for k, v in flags.items() if v is not None}
    for item in args.sets:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects SECTION.FIELD=VALUE, got '{item}'")
        overrides[key.strip()] = value
    return overrides


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.relative_to_script:
        base = Path(__file__).resolve().parent
        for name in ("input", "output", "config", "checkpoint"):
            value = getattr(args, name)
            if value and not Path(value).is_absolute():
                setattr(args, name, str((base / value).resolve()))
    cfg = load_config(args.config, collect_overrides(args))
    from pipeline.runner import run_inference  # heavy imports (torch) only after argument parsing
    run_inference(cfg, args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
