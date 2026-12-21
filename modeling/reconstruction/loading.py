from __future__ import annotations

from pathlib import Path

import torch

from ...checkpoint import RoutingCheckpoint, load_torch
from ...config import BAGEL_MODEL
from ..loading import apply_lora, load_bagel_model


def _load_lora(bagel_model, payload: dict) -> None:
    state = payload.get("lora_state_dict") or payload.get("bagel_model_state_dict", {})
    if state:
        bagel_model.load_state_dict(state, strict=False)


def _disable_dropout(module: torch.nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, torch.nn.Dropout):
            submodule.p = 0.0


def _load_shallow_encoder(modality: str, payload: dict, dependency: Path, device: torch.device):
    from .eeg_meg_bagel_adapter import EEGMEGRetrievalModel

    retrieval_payload = load_torch(dependency)
    retrieval = EEGMEGRetrievalModel(
        eeg_dim=int(retrieval_payload["eeg_dim"]),
        meg_dim=int(retrieval_payload["meg_dim"]),
        adapter_type=retrieval_payload.get("adapter_type", "shallow_siglip"),
        retrieval_dim=int(retrieval_payload.get("target_dim", 1152)),
        siglip_dim=1152,
        n_tokens=int(retrieval_payload.get("n_tokens", payload.get("n_tokens", 16))),
        fusion_hidden=512,
        dropout=0.1,
    )
    retrieval.load_state_dict(retrieval_payload["model_state_dict"], strict=True)

    class ShallowBagelEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.retrieval = retrieval
            self.n_tokens = int(retrieval_payload.get("n_tokens", payload.get("n_tokens", 16)))

        def forward(self, x):
            if modality == "eeg":
                return self.retrieval.adapter(eeg_x=x, meg_x=None)["tokens"]
            return self.retrieval.adapter(eeg_x=None, meg_x=x)["tokens"]

    encoder = ShallowBagelEncoder().to(device)
    encoder.load_state_dict(payload.get(f"{modality}_encoder_state_dict", {}), strict=False)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval()
    return encoder


def _subject_roi_info(state: dict) -> dict:
    result: dict[str, dict[int, int]] = {}
    for key, value in state.items():
        if not key.endswith(".weight") or not key.startswith("ridge_layers."):
            continue
        name = key.split(".", 2)[1]
        subject, roi = name.rsplit("_roi", 1)
        result.setdefault(subject.replace("_", "/", 1), {})[int(roi)] = int(value.shape[1])
    return result


def _load_fmri_encoder(payload: dict, dependency: Path, device: torch.device):
    from .fmri_bagel_adapter_vit import BrainVitEncoder
    from .fmri_pretrain import fMRICLIPPretrainModel

    phase1b = load_torch(dependency)
    ridge_state = phase1b["ridge_state_dict"]
    subject_roi_info = _subject_roi_info(ridge_state)
    fmri_model = fMRICLIPPretrainModel(
        subject_roi_info=subject_roi_info,
        roi_embed_dim=128,
        n_rois=9,
        clip_dim=768,
        mlp_hidden=2048,
        mlp_dropout=0.1,
        time_dim=256,
        denoiser_hidden=2048,
        diffusion_T=1000,
    )
    fmri_model.ridge.load_state_dict(ridge_state, strict=True)
    encoder = BrainVitEncoder(
        fmri_model,
        dataset_names=["things"],
        ridge_dim=1152,
        siglip_dim=1152,
        n_tokens=int(payload.get("n_tokens", 16)),
    ).to(device)
    encoder.brain_mixer.load_state_dict(phase1b["brain_mixer_state_dict"], strict=True)
    encoder.load_state_dict(payload.get("fmri_encoder_state_dict", {}), strict=False)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval()
    return encoder


def load_reconstruction(router: RoutingCheckpoint, modality: str, device: str):
    checkpoint = router.checkpoint("reconstruction", modality)
    payload = load_torch(checkpoint)
    device_obj = torch.device(device)
    bagel_model, vae_model, tokenizer, new_token_ids, _ = load_bagel_model(
        BAGEL_MODEL, device_obj, vae_dtype=torch.bfloat16
    )
    bagel_model = apply_lora(bagel_model)
    _load_lora(bagel_model, payload)
    if modality == "fmri":
        encoder = _load_fmri_encoder(payload, router.dependency(modality), device_obj)
    else:
        encoder = _load_shallow_encoder(modality, payload, router.dependency(modality), device_obj)
    bagel_model.train()
    _disable_dropout(bagel_model)
    vae_model.eval()
    return {
        "bagel_model": bagel_model,
        "encoder": encoder,
        "vae_model": vae_model,
        "tokenizer": tokenizer,
        "new_token_ids": new_token_ids,
        "modality": modality,
    }
