# pre_processing / template_crop.py

Crops target images around a region found by template matching. Extracted from the "Template Detection" cells (9–10) of `pre_image.ipynb`.

## What it does

1. Load the template (grayscale) and each target (RGB, plus a grayscale copy).
2. Run `cv.matchTemplate` with the chosen method and find the best location.
   - `TM_SQDIFF` and `TM_SQDIFF_NORMED`: best = **minimum** of the response map.
   - All other methods: best = **maximum**.
3. Build a box = match box + padding `(left, top, right, bottom)`, clamped to the image.
4. Crop the RGB target and save it as `<name>_crop.<ext>`.

## Usage

```bash
# from the project root
python pre_processing/template_crop.py --target-input dataset/25ex/good

python pre_processing/template_crop.py \
    --pre-process-template path/to/template.jpg \
    --target-input img1.jpg img2.jpg some_dir/ \
    --pre-process-method TM_CCOEFF_NORMED \
    --output-dir out/ --padding 10 10 0 0
```

| Flag | Default | Notes |
|---|---|---|
| `--pre-process-template` | first image in `dataset/25ex/good` | template to look for |
| `--target-input` | required | one or more files and/or directories |
| `--pre-process-method` | `TM_CCOEFF` | one of `TM_CCOEFF`, `TM_CCOEFF_NORMED`, `TM_CCORR`, `TM_CCORR_NORMED`, `TM_SQDIFF`, `TM_SQDIFF_NORMED` |
| `--output-dir` | `pre_processing/output` | created if missing |
| `--padding L T R B` | `10 10 0 0` | notebook default |

Exit code `0` on success, `1` on any error (message on stderr): missing file, invalid path, empty directory, undecodable image, template larger than target, no finite match.

## Code map

| Part | Functions |
|---|---|
| Constants | `TEMPLATE_METHODS`, `DEFAULT_*`, `MIN_IS_BEST` |
| Matching | `match_template()` -> `MatchResult` |
| Cropping | `padded_box()`, `crop_padded()`, `CROP_STRATEGIES` |
| I/O | `find_default_template()`, `read_image()`, `write_image()`, `collect_targets()` |
| Orchestration | `crop_target()`, `main()` |
| CLI | `build_parser()` |

## Extending

- **New crop strategy**: write `fn(image, match, padding) -> ndarray` and add it to `CROP_STRATEGIES`. (There is no CLI flag for strategy yet; `crop_target(strategy=...)` accepts it.)
- **New matching method**: add its OpenCV name (`cv.<NAME>`) to `TEMPLATE_METHODS`; add it to `MIN_IS_BEST` if lower is better.

## Differences from the notebook

- Right/bottom clamping now uses the correct axes (the notebook swapped `shape[0]`/`shape[1]`).
- The template is loaded from `--pre-process-template` (the notebook loaded the target as its own template).
- Images are read via `imdecode`, so non-ASCII Windows paths work.

## Known limitations

- Only one match per target (the single best location); no scale/rotation invariance.
- Output keeps the target's file extension; JPEG targets are re-encoded (lossy).
