"""Template-detection based cropping (extracted from ``pre_image.ipynb``).

Pipeline: load -> match template (grayscale) -> pad bounding box -> crop RGB
target -> save.  New matching methods or crop strategies are added by
registering a function, without touching existing code.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_DIR = PROJECT_ROOT / "dataset" / "25ex" / "good"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "pre_processing" / "output"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_METHOD = "TM_CCOEFF_NORMED"
# Same list as `methods` in pre_image.ipynb.
TEMPLATE_METHODS: Tuple[str, ...] = (
    "TM_CCOEFF", "TM_CCOEFF_NORMED", "TM_CCORR",
    "TM_CCORR_NORMED", "TM_SQDIFF", "TM_SQDIFF_NORMED",
)
# (left, top, right, bottom) padding used by the notebook.
DEFAULT_PADDING: Tuple[int, int, int, int] = (10, 10, 0, 0)
# Methods whose best match is the minimum of the response map.
MIN_IS_BEST = {"TM_SQDIFF", "TM_SQDIFF_NORMED"}

Box = Tuple[int, int, int, int]  # left, top, right, bottom (right/bottom exclusive)


class TemplateCropError(Exception):
    """Raised for any user-facing failure (bad path, unreadable image, no match)."""


# ---------------------------------------------------------------- matching --
@dataclass(frozen=True)
class MatchResult:
    top_left: Tuple[int, int]
    size: Tuple[int, int]  # (w, h)
    score: float


def match_template(gray: np.ndarray, template: np.ndarray, method_name: str) -> MatchResult:
    """Locate ``template`` in ``gray`` using the named OpenCV method."""
    if method_name not in TEMPLATE_METHODS:
        raise TemplateCropError(f"Unsupported method: {method_name}")
    th, tw = template.shape[:2]
    if th > gray.shape[0] or tw > gray.shape[1]:
        raise TemplateCropError(
            f"Template ({tw}x{th}) is larger than target ({gray.shape[1]}x{gray.shape[0]})."
        )
    res = cv.matchTemplate(gray, template, getattr(cv, method_name))
    if not np.isfinite(res).any():
        raise TemplateCropError("Template matching produced no finite scores.")
    min_val, max_val, min_loc, max_loc = cv.minMaxLoc(res)
    if method_name in MIN_IS_BEST:
        return MatchResult(min_loc, (tw, th), float(min_val))
    return MatchResult(max_loc, (tw, th), float(max_val))


# ---------------------------------------------------------------- cropping --
def padded_box(match: MatchResult, padding: Sequence[int], img_shape: Sequence[int]) -> Box:
    """Expand the match box by (left, top, right, bottom) padding, clamped to the image."""
    h, w = img_shape[:2]
    x, y = match.top_left
    left = max(x - padding[0], 0)
    top = max(y - padding[1], 0)
    right = min(x + match.size[0] + padding[2], w)
    bottom = min(y + match.size[1] + padding[3], h)
    return left, top, right, bottom


def crop_padded(image: np.ndarray, match: MatchResult, padding: Sequence[int]) -> np.ndarray:
    """Default crop strategy: padded bounding box around the match."""
    left, top, right, bottom = padded_box(match, padding, image.shape)
    return image[top:bottom, left:right]


# Registry of crop strategies; add new ones here.
CROP_STRATEGIES: Dict[str, Callable[[np.ndarray, MatchResult, Sequence[int]], np.ndarray]] = {
    "padded": crop_padded,
}


# --------------------------------------------------------------------- I/O --
def find_default_template(directory: Path = DEFAULT_TEMPLATE_DIR) -> Path:
    """Return the first image file in ``directory``."""
    if not directory.is_dir():
        raise TemplateCropError(f"Default template directory not found: {directory}")
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            return p
    raise TemplateCropError(f"No image files in default template directory: {directory}")


def read_image(path: Path, flags: int) -> np.ndarray:
    if not path.is_file():
        raise TemplateCropError(f"File not found: {path}")
    # imdecode handles non-ASCII paths on Windows, unlike cv.imread.
    img = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if img is None:
        raise TemplateCropError(f"Could not decode image: {path}")
    return img


def write_image(path: Path, image: np.ndarray) -> None:
    """Save an RGB array to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv.imencode(path.suffix or ".png", cv.cvtColor(image, cv.COLOR_RGB2BGR))
    if not ok:
        raise TemplateCropError(f"Could not encode image: {path}")
    buf.tofile(str(path))


def collect_targets(inputs: Sequence[Path]) -> List[Path]:
    """Expand files/directories into a flat list of image files."""
    files: List[Path] = []
    for p in inputs:
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
            if not found:
                raise TemplateCropError(f"No image files in directory: {p}")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            raise TemplateCropError(f"Invalid path: {p}")
    return files


# ---------------------------------------------------------- orchestration --
def crop_target(
    target_path: Path,
    template_gray: np.ndarray,
    method: str = DEFAULT_METHOD,
    padding: Sequence[int] = DEFAULT_PADDING,
    strategy: str = "padded",
) -> np.ndarray:
    """Detect the template in one target image and return the cropped RGB region."""
    rgb = cv.cvtColor(read_image(target_path, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    match = match_template(gray, template_gray, method)
    crop = CROP_STRATEGIES[strategy](rgb, match, padding)
    if crop.size == 0:
        raise TemplateCropError(f"Empty crop for {target_path}")
    return crop


# --------------------------------------------------------------------- CLI --
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Crop target images around a detected template.")
    p.add_argument("--pre-process-template", type=Path, default=None,
                   help="Template image (default: first image in dataset/25ex/good).")
    p.add_argument("--target-input", type=Path, nargs="+", required=True,
                   help="Target image file(s) and/or directories.")
    p.add_argument("--pre-process-method", default=DEFAULT_METHOD, choices=TEMPLATE_METHODS,
                   help=f"Template matching method (default: {DEFAULT_METHOD}).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                   help="Where cropped images are saved.")
    p.add_argument("--padding", type=int, nargs=4, metavar=("L", "T", "R", "B"),
                   default=list(DEFAULT_PADDING), help="Crop padding in pixels.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        template_path = args.pre_process_template or find_default_template()
        template = read_image(template_path, cv.IMREAD_GRAYSCALE)
        targets = collect_targets(args.target_input)
        for t in targets:
            crop = crop_target(t, template, args.pre_process_method, args.padding)
            out = args.output_dir / f"{t.stem}_crop{t.suffix}"
            write_image(out, crop)
            print(f"{t} -> {out} {crop.shape}")
    except TemplateCropError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
