from __future__ import annotations

import torch
import torch.nn as nn

from unified_model.modeling.reconstruction.eeg_meg_bagel_adapter import EEGMEGShallowFusionSigLIPAdapter
from unified_model.modeling.reconstruction.fmri_bagel_adapter import DatasetAdapter


class FMRIShallowSigLIPEncoder(nn.Module):
    def __init__(
        self,
        fmri_model,
        dataset_names=None,
        ridge_dim: int = 1152,
        siglip_dim: int = 1152,
        n_tokens: int = 16,
        fusion_hidden: int = 512,
        dropout: float = 0.1,
        freeze_ridge: bool = True,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.siglip_dim = siglip_dim
        self.freeze_ridge = freeze_ridge

        self.ridge = fmri_model.ridge
        self.mlp = fmri_model.mlp
        for p in self.mlp.parameters():
            p.requires_grad = False
        if freeze_ridge:
            for p in self.ridge.parameters():
                p.requires_grad = False

        self.adapter = EEGMEGShallowFusionSigLIPAdapter(
            eeg_dim=ridge_dim,
            meg_dim=ridge_dim,
            siglip_dim=siglip_dim,
            n_tokens=n_tokens,
            fusion_hidden=fusion_hidden,
            dropout=dropout,
        )

        if dataset_names:
            self.dataset_adapters = nn.ModuleDict(
                {ds: DatasetAdapter(dim=siglip_dim) for ds in dataset_names}
            )
        else:
            self.dataset_adapters = None

    @property
    def token_expand(self):
        return self.adapter.token_expand

    def encode_fmri(self, voxels, roi_labels, subject_key, device) -> torch.Tensor:
        return self.encode_pooled_tokens(voxels, roi_labels, subject_key, device)[1]

    def encode_pooled_tokens(self, voxels, roi_labels, subject_key, device):
        if self.freeze_ridge:
            with torch.no_grad():
                h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        else:
            h_ridge = self.ridge(voxels, roi_labels, subject_key, device)

        h = self.adapter.eeg_proj(h_ridge)
        pooled = self.adapter.fuse_to_siglip(h)

        if self.dataset_adapters is not None:
            ds_name = subject_key.split("/")[0]
            if ds_name in self.dataset_adapters:
                pooled = self.dataset_adapters[ds_name](pooled)

        tokens = self.adapter.token_expand(pooled)
        tokens = tokens.view(pooled.shape[0], self.n_tokens, self.siglip_dim)
        return pooled, tokens

    def forward(self, voxels, roi_labels, subject_key, device) -> torch.Tensor:
        return self.encode_fmri(voxels, roi_labels, subject_key, device)
