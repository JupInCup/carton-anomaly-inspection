# AnomalyCLIP program

Zero-shot AnomalyCLIP (ViT-L/14@336px + VisA prompt checkpoint) on one image or a folder.

```
program/
├── run.py              CLI entrypoint (argparse) -> loads config -> pipeline.runner.run_inference
├── configuration.py    Single source of truth (dataclasses); shared with AnomalyCLIP.ipynb
├── pipeline/
│   ├── types.py          ImageRecord / Sample / Prediction data containers
│   ├── interfaces.py     Stage contracts (Preprocessor, Detector, MapPostprocessor, Exporter)
│   ├── registry.py       name -> factory registry (used for exporters)
│   ├── input_loading.py  Stage 1: find images (file or folder, safe unique keys)
│   ├── preprocessing.py  Stage 2: CLIP resize/normalise
│   ├── detector.py       Stage 3: AnomalyCLIP score + anomaly map
│   ├── postprocessing.py Stage 4: Gaussian smoothing, heatmap -> regions
│   ├── exporters.py      Stage 5: scores CSV, per-image NPZ/PNG, summary, defect crops, metrics
│   ├── visualization.py  Original | Heatmap | Overlay plots
│   └── runner.py         Pipeline class, default wiring, seeding, run_inference()
├── AnomalyCLIP_lib/    Vendored upstream model code (only change: portable default cache path)
├── prompt_ensemble.py  Vendored upstream prompt learner
└── checkpoints/        Learned prompt checkpoint (epoch_15.pth)
```

## Run
```
python program/run.py --input path/to/image.png
python program/run.py --input path/to/folder --output results/my_run
python program/run.py --input folder --image-size 336 --threshold 0.6 --device cuda
python program/run.py --input folder --config my.json --set postprocess.sigma=2 --exporters scores_csv,comparison
```
Config precedence: defaults in `configuration.py` < `--config` JSON (partial) < flags / `--set section.field=value`.

## Swap or extend a stage
`build_pipeline(cfg, out_dir, device, detector=..., preprocessor=..., postprocessors=[...], exporters=[...])`
accepts any object that satisfies `pipeline/interfaces.py`. New exporters: decorate a factory
`(cfg, out_dir) -> Exporter` with `@EXPORTERS.register("name")` and list the name in `output.exporters`.

## Output (per run directory)
`image_scores.csv`, `all_comparisons/` (+`index.csv`), `per_image/*.npz`, `demo_comparison.png`,
`selected_predictions.npz`, `segmentation_masks/`, `segmented_defects_retangle/`, `segmented_defects_byShape/`,
`defect_crops.csv`, `defect_crop_summary.csv`, `metrics.json`, `run_config.json`, `runtime.json`.
Inputs are unlabeled, so AUROC/AP are N/A; scores are not calibrated probabilities.
