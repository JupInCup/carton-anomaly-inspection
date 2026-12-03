# AnomalyCLIP + AD-Copilot: Two-Stage Industrial Defect Detection

A demo pipeline that finds defects in industrial images in two stages:

1. **Localise** — [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) produces an anomaly heatmap and cuts out *candidate* defect regions.
2. **Verify** — [AD-Copilot](https://huggingface.co/jiang-cc/AD-Copilot) (a vision-language model) compares each candidate with a known-good image and answers *"Is this a defect?"*.

Candidates answered "Yes" are drawn as red boxes on the image, and every answer is saved to a JSON summary.

Before the two stages, an optional **template-matching crop** aligns each test image to the region of interest by locating the good image inside it (OpenCV `matchTemplate`).

```
test image(s) ─► template_crop.py ─► run.py (AnomalyCLIP) ─► candidate crops
                       ▲                                           │
good image ────────────┴───────────────────────────────►  inference.py (AD-Copilot)
 (template + VLM reference)                                        │ "Yes, …" / "No, …"
                                                                   ▼
                                      red-box overlay + pipeline_summary_<image>.json
```

> This is a research/demo project. Thresholds are not calibrated, and an empty result does not prove an image is defect-free.

## Repository layout

| Path | Purpose |
|---|---|
| `scripts/run_defect_pipeline.py` | **Main entry point.** Chains the three steps below. |
| `scripts/template_crop.py` | Step 0: template matching + crop (also usable on its own). |
| `anomaly_clip_program/` | Step 1: AnomalyCLIP segmentation (`run.py`, `configuration.py`, `pipeline/`, `checkpoints/`). See its own [README](anomaly_clip_program/README.md). |
| `scripts/inference.py` | Step 2: AD-Copilot classification of candidate crops. |
| `scripts/evaluate_mmad.py` | MMAD benchmark evaluation for AD-Copilot (from the upstream project). |
| `pre_processing/` | Notebook (`pre_image.ipynb`) where the template-crop logic was prototyped. |
| `dataset/25ex/` | Example `good/` image and `test/` images. |
| `results/` | Default output folder. |
| `scripts/README.md`, `scripts/run_defect_pipeline_summary.html` | Detailed pipeline documentation. |

## Installation

Requires Python 3.12 and, by default, a CUDA GPU (AD-Copilot is a 7B model).

```bash
conda create -n proj-env python=3.12 -y
conda activate proj-env

# PyTorch with CUDA (adjust the index URL to your CUDA version)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Model weights:

- **AnomalyCLIP prompt checkpoint** — expected at `anomaly_clip_program/checkpoints/9_12_4_multiscale/epoch_15.pth` (path set in `anomaly_clip_program/configuration.py`).
- **AD-Copilot** (`jiang-cc/AD-Copilot`) — downloaded from Hugging Face on first run.

## Usage

Run from the repository root.

```bash
python scripts/run_defect_pipeline.py \
    --target-input dataset/25ex/test \
    --good-image   dataset/25ex/good/C2__132.jpg \
    --prompt "Is this a defect of carton"
```

Add `--dry-run` first to print every command without running anything.

| Argument | Default | Meaning |
|---|---|---|
| `--target-input` | required | Test image file(s) and/or folder(s). |
| `--good-image` | required | Defect-free reference; template for the crop step and reference for the VLM. |
| `--pre-process-method` | `TM_CCOEFF_NORMED` | OpenCV template-matching method (`TM_CCOEFF`, `TM_CCOEFF_NORMED`, `TM_CCORR`, `TM_CCORR_NORMED`, `TM_SQDIFF`, `TM_SQDIFF_NORMED`). |
| `--output-dir` | `results/test/pre_image` | Where cropped test images are saved. |
| `--padding L T R B` | `10 10 0 0` | Crop padding in pixels. |
| `--results-dir` | `results/test` | Output folder for segmentation, overlays and summaries. |
| `--prompt` | `Is this a defect of carton` | Question asked per candidate. **Edit the object name for your product.** |
| `--model-path` | `jiang-cc/AD-Copilot` | Vision-language model. |
| `--skip-preprocess` / `--skip-segmentation` / `--skip-classify-candidates` | off | Skip step 0 / 1 / 2. |
| `--dry-run`, `--verbose` | off | Print commands only / show model output. |

Run `python scripts/run_defect_pipeline.py --help` for the full list.

### Outputs

- `results/test/pre_image/<name>_crop.<ext>` — template-cropped test images.
- `results/test/defect_overlays/<name>_crop.png` — red boxes on confirmed defects.
- `results/test/pipeline_summary_<name>_crop.json` — per-candidate answer, `is_defect`, and bounding box.
- AnomalyCLIP outputs (heatmaps, masks, candidate crops, CSV/JSON metrics) under `results/test/`.

Run the crop step alone:

```bash
python scripts/template_crop.py \
    --pre-process-template dataset/25ex/good/C2__132.jpg \
    --target-input dataset/25ex/test \
    --output-dir results/test/pre_image
```

## Limitations

- The template crop finds a single best match; it is not scale- or rotation-invariant, so the good image must be at the same scale as the test images.
- Only `--input` and `--output` are forwarded to AnomalyCLIP's `run.py`; other segmentation settings live in `anomaly_clip_program/configuration.py`.
- A candidate counts as a defect only if the VLM answer starts with "Yes"; the default prompt is leading and mentions "carton".
- `--skip-segmentation` reuses whatever is on disk, including stale candidates.

## License

Released under the [Apache 2.0 License](LICENSE). AnomalyCLIP code in `anomaly_clip_program/` retains its original license (`anomaly_clip_program/LICENSE_AnomalyCLIP`).

## Acknowledgements and citation

This project builds on:

- **AD-Copilot** — Jiang et al., *AD-Copilot: A Vision-Language Assistant for Industrial Anomaly Detection via Visual In-context Comparison*, [arXiv:2603.13779](https://arxiv.org/abs/2603.13779) ([model](https://huggingface.co/jiang-cc/AD-Copilot)), itself built on [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL).
- **AnomalyCLIP** — Zhou et al., *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection* ([repository](https://github.com/zqhang/AnomalyCLIP)).

```bibtex
@article{jiang2026adcopilot,
  title   = {AD-Copilot: A Vision-Language Assistant for Industrial Anomaly
             Detection via Visual In-context Comparison},
  author  = {Jiang, Xi and Guo, Yue and Li, Jian and Liu, Yong and
             Gao, Bin-Bin and Deng, Hanqiu and Liu, Jun and Zhao, Heng
             and Wang, Chengjie and Zheng, Feng},
  journal = {arXiv preprint arXiv:2603.13779},
  year    = {2026}
}
```
