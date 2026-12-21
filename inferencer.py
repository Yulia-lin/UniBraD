from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from unified_model.checkpoint import RoutingCheckpoint
from unified_model.config import BAGEL_MODEL, canonical_modality, canonical_task
from unified_model.modeling.loading import load_editing_inferencer
from unified_model.modeling.reconstruction.generation import generate_image
from unified_model.modeling.reconstruction.loading import load_reconstruction
from unified_model.modeling.retrieval.loading import load_retrieval


class UnifiedUniMind:
    def __init__(
        self,
        router: RoutingCheckpoint,
        device: str | torch.device = "cuda:0" if torch.cuda.is_available() else "cpu",
        seed: int = 42,
    ):
        self.router = router
        self.device = torch.device(device)
        self.seed = int(seed)
        self._bundles: dict[tuple[str, str], Any] = {}
        self._generation_route = None

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path | None = None,
        root: str | Path | None = None,
        device: str | torch.device = "cuda:0" if torch.cuda.is_available() else "cpu",
        seed: int = 42,
    ) -> "UnifiedUniMind":
        return cls(RoutingCheckpoint(checkpoint, root=root), device=device, seed=seed)

    def _set_seed(self, seed: int | None = None) -> None:
        value = self.seed if seed is None else int(seed)
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(value)
        torch.backends.cudnn.benchmark = False

    def _get_bundle(self, task: str, modality: str):
        key = (task, "fmri" if task == "editing" else modality)
        if key not in self._bundles:
            if task == "retrieval":
                self._bundles[key] = load_retrieval(self.router, modality, str(self.device))
            else:
                if self._generation_route is not None:
                    del self._bundles[self._generation_route]
                    self._generation_route = None
                    gc.collect()
                if task == "editing":
                    self._bundles[key] = load_editing_inferencer(BAGEL_MODEL, self.device)
                else:
                    self._bundles[key] = load_reconstruction(self.router, modality, str(self.device))
                self._generation_route = key
        return self._bundles[key]

    def _retrieval(self, modality: str, neural: torch.Tensor, **kwargs):
        bundle = self._get_bundle("retrieval", modality)
        model = bundle["model"]
        x = neural
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        x = x.to(self.device, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if modality == "fmri" and x.ndim == 2:
            x = x.unsqueeze(1)
        with torch.no_grad():
            ridge = model.ridge(x)
            clip_backbone, vae_backbone, clip_tokens = model.backbone(ridge)
            embedding = F.normalize(clip_tokens.flatten(1).float(), dim=-1)
        return {
            "task": "retrieval",
            "modality": modality,
            "embedding": embedding,
            "clip_tokens": clip_tokens,
            "vae_tokens": vae_backbone,
            "backbone_tokens": clip_backbone,
            "has_siglip_prior": bundle["has_siglip_prior"],
            "has_vae_prior": bundle["has_vae_prior"],
        }

    def _reconstruction(self, modality: str, neural: torch.Tensor | None, **kwargs):
        bundle = self._get_bundle("reconstruction", modality)
        seed = kwargs.pop("seed", self.seed)
        self._set_seed(seed)
        steps = int(kwargs.pop("num_timesteps", 50))
        image_size = int(kwargs.pop("image_size", 512))
        cfg_scale = float(kwargs.pop("cfg_scale", 4.0))
        timestep_shift = float(kwargs.pop("timestep_shift", 3.0))
        generator = kwargs.pop("generator", None)
        conditioning = {}
        if modality == "fmri":
            neural = kwargs.pop("voxels", neural)
            conditioning.update(
                roi_labels=torch.as_tensor(kwargs.pop("roi_labels")).to(self.device),
                subject_key=kwargs.pop("subject_key"),
            )
        elif neural is None:
            neural = kwargs.pop(modality)
        neural = torch.as_tensor(neural).to(self.device, dtype=torch.float32)
        if neural.ndim == 1:
            neural = neural.unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            image = generate_image(
                bundle,
                modality,
                neural,
                self.device,
                num_timesteps=steps,
                image_size=image_size,
                cfg_scale=cfg_scale,
                timestep_shift=timestep_shift,
                generator=generator,
                concept_prompt=kwargs.pop("concept_prompt", None),
                **conditioning,
            )
        result = {"task": "reconstruction", "modality": modality, "image": image}
        return result

    def _editing(self, image, prompt: str, **kwargs):
        inferencer = self._get_bundle("editing", "fmri")
        self._set_seed(kwargs.pop("seed", self.seed))
        output = inferencer(
            image=image,
            text=prompt,
            think=kwargs.pop("think", False),
            max_think_token_n=kwargs.pop("max_think_token_n", 1024),
            do_sample=kwargs.pop("do_sample", False),
            text_temperature=kwargs.pop("text_temperature", 0.3),
            cfg_text_scale=kwargs.pop("cfg_text_scale", 4.0),
            cfg_img_scale=kwargs.pop("cfg_img_scale", 2.0),
            cfg_interval=kwargs.pop("cfg_interval", [0.0, 1.0]),
            timestep_shift=kwargs.pop("timestep_shift", 3.0),
            num_timesteps=kwargs.pop("num_timesteps", 50),
            cfg_renorm_min=kwargs.pop("cfg_renorm_min", 0.0),
            cfg_renorm_type=kwargs.pop("cfg_renorm_type", "text_channel"),
        )
        return {"task": "editing", "image": output}

    def __call__(
        self,
        *,
        task: str,
        modality: str | None = None,
        neural: torch.Tensor | None = None,
        image: Any | None = None,
        prompt: str | None = None,
        **kwargs,
    ):
        task_key = canonical_task(task)
        if task_key == "editing":
            if image is None or prompt is None:
                raise ValueError("editing requires image and prompt")
            return self._editing(image, prompt, **kwargs)
        if modality is None:
            raise ValueError(f"{task_key} requires modality")
        modality_key = canonical_modality(modality)
        if task_key == "retrieval":
            if neural is None:
                neural = kwargs.pop(modality_key)
            return self._retrieval(modality_key, neural, **kwargs)
        return self._reconstruction(modality_key, neural, **kwargs)

    def load(self, task: str, modality: str):
        return self._get_bundle(canonical_task(task), canonical_modality(modality))

    def describe(self) -> dict[str, Any]:
        return self.router.describe()
