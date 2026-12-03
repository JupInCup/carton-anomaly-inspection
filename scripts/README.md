# `run_defect_pipeline.py`

A small orchestrator that chains **two existing tools** into one command:

0. **Pre-processing** – `scripts/template_crop.py` finds the good image (used as a template) inside each test image and crops around it.
1. **Segmentation** – `anomaly_clip_program/run.py` (AnomalyCLIP) finds *candidate* defect regions in a test image.
2. **Classification** – `scripts/inference.py` (AD-Copilot, a vision-language model) looks at each candidate crop next to a known-good image and answers *"Is this a defect?"*.

Candidates the VLM answers "Yes" to are drawn as red boxes on the template-cropped image, and everything is saved to a JSON summary.

```
test image ──► template_crop.py ──► run.py (AnomalyCLIP) ──► heatmap ─► threshold ─► candidate crops
                                                                     │
good image ─────────────────────────────────────────────────────┐    ▼
                                                         inference.py (AD-Copilot)
                                                                     │  "Yes, ..." / "No, ..."
                                                                     ▼
                              red-box overlay  +  pipeline_summary_<image>.json
```

The script itself loads **no model**. It only launches the two scripts as subprocesses, reads their outputs and combines them.

## Requirements

- Everything needed by `anomaly_clip_program/run.py` and `scripts/inference.py` (see `../requirements.txt`): torch, transformers, `qwen_vl_utils`, Pillow, etc.
- The AnomalyCLIP checkpoint configured in `anomaly_clip_program/configuration.py`.
- Access to the `jiang-cc/AD-Copilot` weights (downloaded from Hugging Face on first run) and, by default, a CUDA GPU.
- The script itself only imports the standard library and Pillow.

## Usage

Run from the project root (`AnomalyCLIP_with_ADco/`):

```bash
python scripts/run_defect_pipeline.py \
    --target-input dataset/25ex/test/C2_2031.bmp \
    --good-image   dataset/25ex/good/C2__132.jpg
```

| Argument | Default | Meaning |
|---|---|---|
| `--target-input` | *required* | Test image file(s) and/or folders. Each is template-cropped first. |
| `--good-image` | *required* | Defect-free reference. Used as the **template** for `template_crop.py` (`--pre-process-template`) and shown to AD-Copilot as the "first image". |
| `--pre-process-method` | `TM_CCOEFF_NORMED` | OpenCV matching method, passed to `template_crop.py`. |
| `--output-dir` | `results/test/pre_image` | Where the crops `<stem>_crop<ext>` are saved (passed to `template_crop.py`). |
| `--padding L T R B` | `10 10 0 0` | Crop padding in pixels, passed to `template_crop.py`. |
| `--results-dir` | `<project>/results/test` | Where `run.py` writes its output and where this script writes its own. |
| `--summary` | `<results-dir>/pipeline_summary_<crop stem>.json` | JSON summary path (single target only). |
| `--model-path` | `jiang-cc/AD-Copilot` | VLM passed to `inference.py`. |
| `--prompt` | `Is this a defect of cannon` | Question asked for each candidate. **Change the object name for your product.** |
| `--python` | current interpreter | Interpreter used for both sub-scripts. |
| `--skip-preprocess` | off | Don't run `template_crop.py`; reuse crops already in `--output-dir`. |
| `--skip-segmentation` | off | Reuse candidates already in `results-dir`; don't run `run.py`. |
| `--skip-classify-candidates` | off | Only segment; don't run `inference.py`. |
| `--dry-run` | off | Print the commands; run nothing, write nothing. |
| `--verbose` | off | Print `inference.py` stdout/stderr after it finishes. |

Exit codes: `0` success, `1` at least one candidate failed to classify (or segmentation failed with its own code), `2` an input image or sub-script was not found.

## What it does, step by step

0. **Template crop.** Runs `template_crop.py` once for all targets. The crop for `X.bmp` is `<output-dir>/X_crop.bmp`. Steps 1-5 then run **per cropped image**, so every later file is named `X_crop\*` and bounding boxes are in *crop* coordinates.
1. **Segmentation.** Runs `python anomaly_clip_program/run.py --input <target> --output <results-dir>` with `anomaly_clip_program/` as working directory. This produces the heatmap, masks and cropped candidates (`segmented_defects_retangle/<stem>/defect_NNN.png`) plus `defect_crops.csv` with each crop's bounding box.
2. **Find candidates.** Lists the image files in `<results-dir>/segmented_defects_retangle/<target stem>/`. If there are none, it prints a message and writes a summary with an empty `results` list.
3. **Classification.** Calls `inference.py` **once** with all crops (`--bad_image c1 c2 ...`), so the VLM loads a single time. Raw answers are read from `<summary>.inference.json`. A candidate with no answer is marked `error`.
4. **Overlay.** A candidate counts as a defect when its answer starts with "yes" (case-insensitive, `is_defect()`). Boxes come from `defect_crops.csv`. All confirmed boxes are drawn in red with `#<defect_id>` labels on the **cropped** image (boxes are in crop coordinates) → `<results-dir>/defect_overlays/<crop stem>.png`. If nothing is confirmed, no overlay is written.
5. **Summary.** Writes the JSON summary and prints `Done: X/N candidates classified, Y failed.`

## Outputs

Written by this script:

| File | Content |
|---|---|
| `pipeline_summary_<crop stem>.json` | `original_image`, `target_image` (the crop), good path, `preprocess` settings, model, prompt, `inference_seconds`, and per-candidate `status` (`ok`/`error`), `output` (VLM text), `is_defect`, `defect_id`, `box_xyxy`, plus `overlay_image` if drawn. |
| `pipeline_summary_<crop stem>.inference.json` | Raw per-candidate output from `inference.py`. |
| `<output-dir>/<stem>_crop<ext>` | Template-cropped test images (written by `template_crop.py`). |
| `defect_overlays/<crop stem>.png` | Cropped image with red boxes on confirmed defects. |

Written by `run.py` (see `results/test/` for a full example): `image_scores.csv`, `per_image/*.npz`, `all_comparisons/`, `segmentation_masks/`, `segmented_defects_retangle/`, `segmented_defects_byShape/`, `defect_crops.csv`, `defect_crop_summary.csv`, `metrics.json`, `runtime.json`, `run_config.json`, `segmentation_status.json`.

Example `results` entry:

```json
{
  "candidate": ".../segmented_defects_retangle/C2_2031/defect_001.png",
  "status": "ok",
  "output": "Yes, the defect is related to the adhesive tape...",
  "is_defect": true,
  "defect_id": 1,
  "box_xyxy": [1221, 324, 1572, 447]
}
```

## Things to know

- **Only `--input` and `--output` are forwarded to `run.py`.** Its threshold, min-area, padding, device and image-size options are *not* exposed here. Change them in `anomaly_clip_program/configuration.py` or run `run.py` yourself and then use `--skip-segmentation`.
- **Answer parsing is naive.** Only a leading "Yes" counts. An answer like "There is a defect…" or "No" is treated as not a defect. The VLM text is free-form, so check the summary for borderline cases.
- **The default prompt mentions "cannon"** and is not tied to your dataset. A leading question also tends to bias a VLM toward "Yes".
- **`--skip-segmentation` trusts what is on disk.** Stale crops from a previous run in the same `results-dir` will be classified too. When you pass `--results-dir`, give each image its own directory or clear old crops.
- **Target file names must be unique** (crops are saved by stem); otherwise the script exits with code 2. A failed crop (no match, template larger than target) aborts the run with `template_crop.py`'s exit code.
- **Reusing one `results-dir` for several images** is fine for the crops (they live in per-image sub-folders), but `defect_crops.csv`, `image_scores.csv` and other CSV/JSON files written by `run.py` are overwritten per run.
- **Failure behaviour.** If `inference.py` crashes before writing its JSON, every candidate is marked `error` and the stderr tail is printed. If the run is only `--dry-run`, nothing is written.
- **Zero candidates is not "normal".** `segmentation_status.json` states it explicitly: no region found does not prove the image is good. The threshold is not calibrated.
- The AD-Copilot step downscales images to `--image_max_edge` (default 512) in `inference.py`, so small crops are fine but very large crops lose detail.
