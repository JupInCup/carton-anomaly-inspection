"""Stage 1 - find the images to process (single file or folder)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

from configuration import InputConfig
from .types import ImageRecord

_RESERVED = {"CON", "PRN", "AUX", "NUL", *{f"COM{i}" for i in range(1, 10)}, *{f"LPT{i}" for i in range(1, 10)}}


def safe_stem(path: Path) -> str:
    """Filesystem-safe file stem (Windows-reserved names and odd characters removed)."""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", path.stem).strip(" .")
    stem = stem.encode("utf-8")[:100].decode("utf-8", errors="ignore").rstrip(" .") or "image"
    return "_" + stem if stem.split(".")[0].upper() in _RESERVED else stem


def discover_images(input_path: str | Path, cfg: InputConfig) -> List[ImageRecord]:
    """Return one ``ImageRecord`` per image in ``input_path`` (a file or a folder), sorted by path."""
    root = Path(input_path)
    extensions = {e.lower() for e in cfg.extensions}
    if root.is_file():
        if root.suffix.lower() not in extensions:
            raise ValueError(f"Unsupported image type '{root.suffix}': {root}")
        paths = [root]
    elif root.is_dir():
        candidates = root.rglob("*") if cfg.recursive else root.glob("*")
        paths = sorted(p for p in candidates
                       if p.is_file() and p.suffix.lower() in extensions
                       and not any(part.startswith(".") for part in p.relative_to(root).parts))
    else:
        raise FileNotFoundError(f"Input path not found: {root}")
    if not paths:
        raise FileNotFoundError(f"No images {sorted(extensions)} found in {root}")
    _ensure_unique_keys(paths)
    return [ImageRecord(i, p, safe_stem(p)) for i, p in enumerate(paths)]


def _ensure_unique_keys(paths: List[Path]) -> None:
    """Outputs are named by ``safe_stem``; refuse inputs whose names would overwrite each other.

    Compared case-insensitively because Windows (and macOS by default) treat names that differ only
    by case as the same file.
    """
    seen: dict[str, List[Path]] = {}
    for p in paths:
        seen.setdefault(safe_stem(p).casefold(), []).append(p)
    clashes = {k: v for k, v in seen.items() if len(v) > 1}
    if clashes:
        lines = [f"  '{k}':\n" + "\n".join(f"      {p}" for p in v) for k, v in sorted(clashes.items())]
        raise ValueError(
            "Input images must have unique file names (extension ignored, case-insensitive), because "
            "outputs are named after the file name and would overwrite each other. "
            f"Rename or remove the duplicates:\n" + "\n".join(lines))
