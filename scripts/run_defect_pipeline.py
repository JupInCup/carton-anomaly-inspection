"""
Chain anomaly segmentation (anomaly_clip_program/run.py) with defect
classification (scripts/inference.py).

Usage:
  python scripts/run_defect_pipeline.py \
      --target-image path/to/test.png \
      --good-image path/to/good.png

Steps:
  1. run.py --input <target> --output <results-dir>
  2. collect <results-dir>/segmented_defects_retangle/<image_stem>/*.{png,jpg,...}
  3. run inference.py once with all candidates (model loads a single time)
  4. draw red rectangles for candidates answered 'Yes' -> <results-dir>/defect_overlays/<stem>.png
  5. print per-candidate results and write a JSON summary
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import template_crop  # noqa: E402  (shares its defaults and file-collection helpers)

CROP_SCRIPT = SCRIPT_DIR / "template_crop.py"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "test"
DEFAULT_CROP_DIR = DEFAULT_RESULTS_DIR / "pre_image"
SEGMENT_SCRIPT = PROJECT_ROOT / "anomaly_clip_program" / "run.py"
INFERENCE_SCRIPT = SCRIPT_DIR / "inference.py"
WINCLIP_SCRIPT = PROJECT_ROOT / "winclip_program" / "winclip_crop_screener.py"
# (option name, type, help) for winclip_crop_screener.py options forwarded as --winclip-<name>
WINCLIP_PASSTHROUGH = [
    ("calib-dir", Path, "Folder of NORMAL crops; threshold = mean + calib-sigma * std (overrides --winclip-threshold)."),
    ("calib-sigma", float, "Sigma multiplier for the calibrated threshold (default 3.0)."),
    ("device", str, "auto | cpu | cuda | cuda:N."),
    ("model", str, "open_clip model (default ViT-B-16-plus-240)."),
    ("pretrained", str, "open_clip pretrained tag/file (default laion400m_e32)."),
    ("batch-size", int, "Encoder batch size (default 64)."),
    ("w-text", float, "Text score weight (default 0.4)."),
    ("w-vis", float, "Visual score weight (default 0.6)."),
    ("topk", int, "Nearest bank windows averaged (default 1)."),
    ("vis-offset", float, "Visual score offset in std units (default 2.0)."),
    ("ref-windows", str, 'Reference window sizes, e.g. "128x96,192x128".'),
    ("n-scales", int, "Number of auto window scales (default 3)."),
    ("ref-overlap", float, "Reference window overlap fraction (default 0.5)."),
]
DEFAULT_GOOD_DIR = PROJECT_ROOT / "dataset" / "25ex" / "good"
CANDIDATE_DIRNAME = "segmented_defects_retangle"  # historical spelling used by exporters.py
OVERLAY_DIRNAME = "defect_overlays"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_MODEL = "jiang-cc/AD-Copilot"
DEFAULT_PROMPT = "Is this a defect of carton"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anomaly segmentation -> defect classification pipeline")
    p.add_argument("--target-input", required=True, type=Path, nargs="+",
                   help="Test image file(s) and/or directories, absolute or relative (to the current directory, else to the project root). Each is cropped by template_crop.py first.")
    p.add_argument("--good-image", type=Path, default=DEFAULT_GOOD_DIR,
                   help="Reference good image, or a directory of good images (default: dataset/25ex/good). "
                        "Used by every stage: the first image (sorted) is the template for template_crop.py "
                        "and the reference for inference.py; winclip uses all images in the directory "
                        "(or just the one file).")
    p.add_argument("--classifier", choices=("winclip", "inference"), default="winclip",
                   help="Candidate classifier: winclip (winclip_program/winclip_crop_screener.py, default) "
                        "or inference (scripts/inference.py, AD-Copilot).")
    p.add_argument("--winclip-threshold", type=float, default=0.5,
                   help="Anomaly score threshold for winclip (score >= threshold -> defect).")
    p.add_argument("--object-name", default="cardboard carton", help="Object name for winclip text prompts.")
    # Remaining winclip_crop_screener.py options, forwarded only when given (its own defaults apply otherwise).
    w = p.add_argument_group("winclip pass-through (only with --classifier winclip)")
    for name, typ, hlp in WINCLIP_PASSTHROUGH:
        w.add_argument(f"--winclip-{name}", type=typ, default=None, metavar=name.upper().replace("-", "_"),
                       help=f"-> winclip --{name}. {hlp}")
    w.add_argument("--winclip-no-cache", action="store_true", help="-> winclip --no-cache.")
    w.add_argument("--winclip-save-vis", action="store_true",
                   help="-> winclip --save-vis <results-dir>/winclip_vis/<crop stem> (normal/ and defect/ folders).")
    # --- passed to template_crop.py (same defaults) ---
    p.add_argument("--pre-process-method", default=template_crop.DEFAULT_METHOD,
                   choices=template_crop.TEMPLATE_METHODS,
                   help=f"Template matching method (default: {template_crop.DEFAULT_METHOD}).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_CROP_DIR,
                   help="Where template_crop.py saves cropped images (default: <project>/results/test/pre_image).")
    p.add_argument("--padding", type=int, nargs=4, metavar=("L", "T", "R", "B"),
                   default=list(template_crop.DEFAULT_PADDING), help="Crop padding in pixels.")
    # --- pipeline ---
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                   help="Output dir for run.py (default: <project>/results/test).")
    p.add_argument("--summary", type=Path, default=None,
                   help="JSON summary path (default: <results-dir>/pipeline_summary_<crop_stem>.json). "
                        "Only valid with a single target.")
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--python", default=sys.executable, help="Python interpreter for the sub-scripts.")
    p.add_argument("--skip-preprocess", action="store_true",
                   help="Do not run template_crop.py; copy the original target images into --output-dir "
                        "(as <stem>_crop<ext>) for the segmentation stage.")
    p.add_argument("--skip-segmentation", action="store_true",
                   help="Reuse existing candidates in results-dir; do not run run.py.")
    p.add_argument("--skip-classify-candidates", action="store_true",
                   help="do not run scripts/inference.py.")
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    p.add_argument("--verbose", action="store_true", help="Stream sub-process output live.")
    
    return p.parse_args()


def resolve_input(path: Path) -> Path:
    """Absolute path -> as is. Relative path (file or dir) -> relative to the current directory if it
    exists there, otherwise relative to the project root. Unresolvable paths are returned unchanged
    (against the cwd) so the downstream "not found" error names what the user typed."""
    path = path.expanduser()
    if path.is_absolute():
        return path
    for base in (Path.cwd(), PROJECT_ROOT):
        if (base / path).exists():
            return (base / path).resolve()
    return path.resolve()


def fmt(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def is_defect(answer: str | None) -> bool:
    """True when the model answer starts with an affirmative ("Yes, ..." / "Yes")."""
    return bool(answer) and re.match(r"\W*yes\b", answer, re.IGNORECASE) is not None


def load_boxes(results_dir: Path) -> dict[Path, dict]:
    """Map each crop file (resolved) to its bbox in the original image, from defect_crops.csv."""
    csv_path = results_dir / "defect_crops.csv"
    if not csv_path.is_file():
        return {}
    boxes = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            boxes[(results_dir / row["rectangle_file"]).resolve()] = {
                "defect_id": int(row["defect_id"]),
                "box": (int(row["x_min"]), int(row["y_min"]),
                        int(row["x_max_exclusive"]), int(row["y_max_exclusive"])),
            }
    return boxes


def draw_defects(target: Path, defects: list[dict], out_path: Path) -> None:
    """Save the original image with a red rectangle around every confirmed defect."""
    with Image.open(target) as im:
        img = im.convert("RGB")
    draw = ImageDraw.Draw(img)
    width = max(3, round(max(img.size) / 400))
    font = ImageFont.load_default(size=max(14, round(max(img.size) / 60)))
    for d in defects:
        x0, y0, x1, y1 = d["box"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 0, 0), width=width)
        draw.text((x0, max(0, y0 - 2 * width - font.size)), f"#{d['defect_id']}", fill=(255, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def preprocess(args, targets: list[Path], good: Path, crop_dir: Path) -> int:
    """Step 0: run template_crop.py on all targets. Crops are saved as <stem>_crop<ext> in crop_dir."""
    cmd = [args.python, str(CROP_SCRIPT),
           "--pre-process-template", str(good),
           "--target-input", *map(str, targets),
           "--pre-process-method", args.pre_process_method,
           "--output-dir", str(crop_dir),
           "--padding", *map(str, args.padding)]
    print(f"[0] Template crop: {fmt(cmd)}")
    if args.dry_run:
        return 0
    return subprocess.run(cmd, cwd=PROJECT_ROOT).returncode


def classify_winclip(args, cand_dir: Path, candidates: list[Path], good_dir: Path, results_dir: Path,
                     out_csv: Path) -> dict:
    """Run winclip_crop_screener.py over cand_dir; return {candidate_path: result entry}."""
    cmd = [args.python, str(WINCLIP_SCRIPT),
           "--ref-dir", str(good_dir),
           "--crop-dir", str(cand_dir),
           "--output-csv", str(out_csv),
           "--object-name", args.object_name,
           "--threshold", str(args.winclip_threshold),
           "--cache-dir", str(PROJECT_ROOT / ".winclip_cache")]
    for name, _, _ in WINCLIP_PASSTHROUGH:
        val = getattr(args, "winclip_" + name.replace("-", "_"))
        if val is not None:
            cmd += [f"--{name}", str(val)]
    if args.winclip_no_cache:
        cmd.append("--no-cache")
    if args.winclip_save_vis:
        cmd += ["--save-vis", str(results_dir / "winclip_vis" / cand_dir.name)]
    print(f"cmd: {fmt(cmd)}")
    if args.dry_run:
        return {str(c): {"status": "dry-run", "output": None} for c in candidates}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.unlink(missing_ok=True)
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if args.verbose:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
    by_path = {}
    if out_csv.is_file():
        with out_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                label = "Yes" if row["prediction"] == "defect" else "No"
                by_path[str(cand_dir / row["filename"])] = {
                    "status": "ok",
                    "output": f"{label} (winclip {row['prediction']}, anomaly_score={row['anomaly_score']}, "
                              f"text={row['text_score']}, visual={row['visual_ref_score']})",
                    "error": None,
                    "anomaly_score": float(row["anomaly_score"])}
    elif proc.returncode != 0:
        print(f"ERROR: winclip failed (exit {proc.returncode}):\n{proc.stderr.strip()[-2000:]}", file=sys.stderr)
    return by_path


def report_candidates(summary: dict, candidates: list[Path], by_path: dict) -> int:
    """Append one entry per candidate to summary['results'], print them; return the failure count."""
    failures = 0
    for i, cand in enumerate(candidates, 1):
        entry = {"candidate": str(cand),
                 **by_path.get(str(cand), {"status": "error", "output": None,
                                            "error": "no result produced by classifier"})}
        if entry["status"] == "error":
            failures += 1
        print(f"\n--- Candidate {i}/{len(candidates)}: {cand.name} ---\n"
              f"status: {entry['status']}\n"
              f"result: {entry.get('output') or entry.get('error')}")
        summary["results"].append(entry)
    return failures


def process_image(args, original: Path, target: Path, good: Path, good_dir: Path, results_dir: Path) -> int:
    """Steps 1-4 for one (cropped) image. `original` is the uncropped test image."""
    # ---- Step 1: segmentation ----
    if not args.skip_segmentation:
        seg_cmd = [args.python, str(SEGMENT_SCRIPT), "--input", str(target), "--output", str(results_dir)]
        print(f"[1/2] Segmentation: {fmt(seg_cmd)}")
        if not args.dry_run:
            # run.py loads config/checkpoint relative to its own folder or cwd; use its folder as cwd
            proc = subprocess.run(seg_cmd, cwd=SEGMENT_SCRIPT.parent)
            if proc.returncode != 0:
                print(f"ERROR: segmentation failed with exit code {proc.returncode}", file=sys.stderr)
                return proc.returncode

    # ---- Step 2: locate candidates ----
    cand_dir = results_dir / CANDIDATE_DIRNAME / target.stem
    candidates = []
    if cand_dir.is_dir():
        candidates = sorted(f for f in cand_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    print(f"[2/2] Found {len(candidates)} defect candidate(s) in {cand_dir}")

    summary_path = (args.summary or results_dir / f"pipeline_summary_{target.stem}.json").resolve()
    summary = {
        "original_image": str(original),
        "target_image": str(target),  # the template-cropped image that was actually analysed
        "good_image": str(good),
        "good_dir": str(good_dir),
        "classifier": args.classifier,
        "candidate_dir": str(cand_dir),
        "model_path": args.model_path,
        "prompt": args.prompt,
        "preprocess": {"method": args.pre_process_method, "padding": list(args.padding),
                       "template": str(good)},
        "results": [],
    }

    if not candidates and not args.dry_run:
        print("No defect candidates found; nothing to classify.")

    # ---- Step 3: classification (one inference.py call; model loads once for all candidates) ----
    failures = 0
    if args.skip_classify_candidates:
        print("Skipping classification (--skip-classify-candidates).")
        summary["classification"] = "skipped"
    elif candidates and args.classifier == "winclip":
        by_path = classify_winclip(args, cand_dir, candidates, good_dir, results_dir,
                                   summary_path.with_suffix(".winclip.csv"))
        failures += report_candidates(summary, candidates, by_path)
    elif candidates:
        raw_json = summary_path.with_suffix(".inference.json")
        cmd = [args.python, str(INFERENCE_SCRIPT),
               "--model_path", args.model_path,
               "--prompt", args.prompt,
               "--good_image", str(good),
               "--output_json", str(raw_json),
               "--bad_image", *map(str, candidates)]
        print(f"cmd: {fmt(cmd)}")
        by_path = {}
        if args.dry_run:
            by_path = {str(c): {"status": "dry-run", "output": None} for c in candidates}
        else:
            raw_json.parent.mkdir(parents=True, exist_ok=True)
            raw_json.unlink(missing_ok=True)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            summary["inference_seconds"] = round(time.time() - t0, 2)
            if args.verbose:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
            if raw_json.is_file():
                for r in json.loads(raw_json.read_text(encoding="utf-8")):
                    by_path[r["bad_image"]] = {
                        "status": "error" if r["error"] else "ok",
                        "output": r["output"], "error": r["error"]}
            elif proc.returncode != 0:
                print(f"ERROR: inference failed (exit {proc.returncode}) before producing results:\n"
                      f"{proc.stderr.strip()[-2000:]}", file=sys.stderr)
        failures += report_candidates(summary, candidates, by_path)

    # ---- Step 3b: red-rectangle overlay (drawn on the cropped image; boxes are in crop coordinates) ----
    if summary["results"] and not args.dry_run:
        boxes = load_boxes(results_dir)
        confirmed = []
        for entry in summary["results"]:
            entry["is_defect"] = entry["status"] == "ok" and is_defect(entry.get("output"))
            info = boxes.get(Path(entry["candidate"]).resolve())
            if info:
                entry["defect_id"], entry["box_xyxy"] = info["defect_id"], list(info["box"])
            if entry["is_defect"] and info:
                confirmed.append(info)
            elif entry["is_defect"]:
                print(f"WARNING: no bbox in defect_crops.csv for {entry['candidate']}", file=sys.stderr)
        if confirmed:
            overlay = results_dir / OVERLAY_DIRNAME / f"{target.stem}.png"
            draw_defects(target, confirmed, overlay)
            summary["overlay_image"] = str(overlay)
            print(f"\nDefect overlay ({len(confirmed)} defect(s)) saved to {overlay}")
        else:
            print("\nNo candidate confirmed as a defect; no overlay image written.")

    # ---- Step 4: summary ----
    if not args.dry_run:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSummary saved to {summary_path}")
        ok = sum(r["status"] == "ok" for r in summary["results"])
        print(f"Done: {ok}/{len(candidates)} candidates classified, {failures} failed.")
    return 1 if failures else 0


def main() -> int:
    args = parse_args()

    good_arg = args.good_image.resolve()
    if good_arg.is_dir():
        good_dir = good_arg
        goods = sorted(f for f in good_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not goods:
            print(f"ERROR: no images in good directory: {good_dir}", file=sys.stderr)
            return 2
        good = goods[0]
    else:
        good = good_arg
        good_dir = good.parent
        if args.classifier == "winclip" and good.is_file():
            # winclip takes a reference directory; stage the single file in its own folder
            good_dir = PROJECT_ROOT / ".winclip_cache" / "single_ref"
            if not args.dry_run:
                shutil.rmtree(good_dir, ignore_errors=True)
                good_dir.mkdir(parents=True)
                shutil.copy2(good, good_dir / good.name)
    results_dir = args.results_dir.resolve()
    crop_dir = args.output_dir.resolve()
    if not good.is_file():
        print(f"ERROR: good image not found: {good}", file=sys.stderr)
        return 2
    classifier_script = WINCLIP_SCRIPT if args.classifier == "winclip" else INFERENCE_SCRIPT
    for script in (SEGMENT_SCRIPT, classifier_script, CROP_SCRIPT):
        if not script.is_file():
            print(f"ERROR: script not found: {script}", file=sys.stderr)
            return 2
    try:
        targets = [t.resolve() for t in template_crop.collect_targets([resolve_input(t) for t in args.target_input])]
    except template_crop.TemplateCropError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if args.summary and len(targets) > 1:
        print("ERROR: --summary can only be used with a single target image.", file=sys.stderr)
        return 2
    stems = [t.stem for t in targets]
    if len(set(stems)) != len(stems):
        print("ERROR: target images must have unique file names (crops are saved by name).", file=sys.stderr)
        return 2

    # ---- Step 0: template crop ----
    if not args.skip_preprocess:
        rc = preprocess(args, targets, good, crop_dir)
        if rc != 0:
            print(f"ERROR: template_crop.py failed with exit code {rc}", file=sys.stderr)
            return rc
    else:
        # No cropping: stage the original images in crop_dir under the same <stem>_crop<ext> names
        # so the segmentation stage reads them from the same place as cropped images.
        if not args.dry_run:
            crop_dir.mkdir(parents=True, exist_ok=True)
        for t in targets:
            dst = crop_dir / f"{t.stem}_crop{t.suffix}"
            print(f"[0] Skip preprocess: copy {t} -> {dst}")
            if not args.dry_run:
                shutil.copy2(t, dst)

    worst = 0
    for i, original in enumerate(targets, 1):
        cropped = crop_dir / f"{original.stem}_crop{original.suffix}"
        print(f"\n===== Image {i}/{len(targets)}: {original.name} =====")
        if not cropped.is_file() and not args.dry_run:
            print(f"ERROR: cropped image not found: {cropped}", file=sys.stderr)
            worst = max(worst, 1)
            continue
        worst = max(worst, process_image(args, original, cropped, good, good_dir, results_dir))
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
