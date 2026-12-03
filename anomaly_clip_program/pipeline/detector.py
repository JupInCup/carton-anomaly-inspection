"""Stage 3 - AnomalyCLIP inference: image-level score and pixel-level anomaly map."""
from __future__ import annotations

import torch

import AnomalyCLIP_lib
from configuration import ModelConfig
from prompt_ensemble import AnomalyCLIP_PromptLearner
from .types import Prediction, Sample


class AnomalyCLIPDetector:
    """Zero-shot detector: CLIP ViT-L/14@336px + learned object-agnostic prompts."""

    def __init__(self, cfg: ModelConfig, device: str) -> None:
        self.cfg, self.device = cfg, device
        self.model = None
        self.text_features = None

    def load(self) -> None:
        cfg = self.cfg
        design = {"Prompt_length": cfg.n_ctx,
                  "learnabel_text_embedding_depth": cfg.depth,
                  "learnabel_text_embedding_length": cfg.t_n_ctx}
        model, _ = AnomalyCLIP_lib.load(cfg.backbone, device=self.device, design_details=design,
                                        download_root=cfg.cache_dir)
        model.eval()
        prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), design)
        checkpoint = torch.load(cfg.checkpoint_path, map_location="cpu")
        prompt_learner.load_state_dict(checkpoint["prompt_learner"])
        prompt_learner.to(self.device).eval()
        model.to(self.device)
        model.visual.DAPM_replace(DPAM_layer=cfg.dpam_layer)
        with torch.no_grad():
            prompts, tokenized, compound = prompt_learner(cls_id=None)
            text = model.encode_text_learn(prompts, tokenized, compound).float()
            text = torch.stack(torch.chunk(text, dim=0, chunks=2), dim=1)  # (1, 2, D): normal / abnormal
            self.text_features = text / text.norm(dim=-1, keepdim=True)
        self.model = model

    @torch.no_grad()
    def predict(self, sample: Sample) -> Prediction:
        if self.model is None:
            raise RuntimeError("Call load() before predict().")
        cfg, text = self.cfg, self.text_features
        image = sample.tensor.to(self.device)
        image_features, patch_features = self.model.encode_image(image, list(cfg.features_list),
                                                                 DPAM_layer=cfg.dpam_layer)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        probs = (image_features @ text.permute(0, 2, 1) / cfg.temperature).softmax(-1)
        score = float(probs[:, 0, 1].cpu().item())
        maps = []
        for patch in patch_features:
            patch = patch / patch.norm(dim=-1, keepdim=True)
            similarity, _ = AnomalyCLIP_lib.compute_similarity(patch, text[0])
            sim_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], cfg.image_size)
            maps.append((sim_map[..., 1] + 1 - sim_map[..., 0]) / 2.0)
        anomaly_map = torch.stack(maps).sum(dim=0).cpu().numpy()[0]
        return Prediction(sample, score, anomaly_map)
