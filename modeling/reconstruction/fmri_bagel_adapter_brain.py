"""fMRI → Bagel adapter: BrainMixerEncoder variant, aligned to SigLIP feature space.

Counterpart to fmri_bagel_adapter.py. Key differences:

  Original (s03b / adapter):
      frozen Ridge → frozen MLP → CLIP 768d
      → DatasetAdapter(768d) → FmriToLLMAdapter(in=768d) → N×3584d LLM tokens

  This file (s03c / brain):
      frozen Ridge → BrainMixerEncoder (trainable MLP-Mixer) → SigLIP 1152d
      → DatasetAdapter(1152d) → FmriToLLMAdapter(in=1152d) → N×3584d LLM tokens

Why SigLIP space?
  BAGEL uses SigLIP-So400M (hidden_size=1152) for visual understanding. Mapping
  fMRI into SigLIP space rather than CLIP space means the brain features share the
  same representation space as the images BAGEL has been trained on, which should
  produce better-aligned LLM tokens.

BrainMixerEncoder follows the BrainNetwork architecture used by the bundled retrieval runtime:
  alternating channel-mixing and token-mixing MLP blocks with residual connections,
  seq_len=1. Ridge output (1152d) → mixer → SigLIP embedding (1152d).

FmriToLLMAdapter and DatasetAdapter are shared with fmri_bagel_adapter.py,
but instantiated with fmri_dim=SIGLIP_DIM=1152 instead of CLIP_DIM=768.
"""

import torch
import torch.nn as nn

from .fmri_bagel_adapter import (
    FmriToLLMAdapter,
    DatasetAdapter,
    load_fmri_encoder,
    build_subject_roi_info_from_h5,
)


class BrainMixerEncoder(nn.Module):
    """Trainable MLP-Mixer backbone: Ridge output → SigLIP feature space.

    Input:  (B, ridge_dim)   default 1152 = 9 ROIs × 128
    Output: (B, siglip_dim)  default 1152 (SigLIP-So400M hidden_size)

    Architecture follows BrainModel.BrainNetwork / MindEye2:
        in_proj  →  unsqueeze to seq_len=1  →  N × [channel-MLP + token-MLP]  →  out_linear

    Channel-mixing (operates on feature dim h) is the effective computation.
    Token-mixing (seq_len=1) is a trivial 1×1 linear kept for BrainNetwork parity,
    which allows future loading of pretrained BrainNetwork weights.

    Args:
        ridge_dim:   Ridge output dim, default 1152
        siglip_dim:  SigLIP hidden_size output dim, default 1152
        hidden_dim:  mixer internal width, default 1152
        n_blocks:    number of (channel + token) mixer block pairs, default 4
        drop:        dropout rate inside each MLP, default 0.15
    """

    def __init__(
        self,
        ridge_dim: int = 1152,
        siglip_dim: int = 1152,
        hidden_dim: int = 1152,
        n_blocks: int = 4,
        drop: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.in_proj = nn.Linear(ridge_dim, hidden_dim)

        # Channel-mixing blocks: operate on feature dim h — main computation
        self.ch_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_blocks)])
        self.ch_mlps  = nn.ModuleList([
            self._mlp(hidden_dim, hidden_dim, drop) for _ in range(n_blocks)
        ])

        # Token-mixing blocks: seq_len=1, structural parity with BrainNetwork
        self.tok_norms = nn.ModuleList([nn.LayerNorm(1) for _ in range(n_blocks)])
        self.tok_mlps  = nn.ModuleList([
            self._mlp(1, 1, drop) for _ in range(n_blocks)
        ])

        self.out_linear = nn.Linear(hidden_dim, siglip_dim)

    @staticmethod
    def _mlp(in_dim: int, out_dim: int, drop: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, ridge_dim) Ridge output
        Returns:
            (B, siglip_dim) SigLIP-space embedding
        """
        x = self.in_proj(x).unsqueeze(1)    # (B, 1, hidden_dim)

        res1 = x
        res2 = x.permute(0, 2, 1)           # (B, hidden_dim, 1)
        for ch_norm, ch_mlp, tok_norm, tok_mlp in zip(
                self.ch_norms, self.ch_mlps, self.tok_norms, self.tok_mlps):
            x = ch_mlp(ch_norm(x)) + res1   # channel-mix + residual
            res1 = x
            x = x.permute(0, 2, 1)          # (B, hidden_dim, 1)
            x = tok_mlp(tok_norm(x)) + res2  # token-mix + residual
            res2 = x
            x = x.permute(0, 2, 1)          # (B, 1, hidden_dim)

        return self.out_linear(x.squeeze(1))  # (B, siglip_dim)


class FmriBagelEncoderBrain(nn.Module):
    """fMRI encoder using BrainMixerEncoder → SigLIP space → LLM tokens.

    Drop-in replacement for FmriBagelEncoder with same output interface:
        forward() → (B, N_tokens, llm_dim=3584)

    The MLP from fmri_model is frozen and unused; BrainMixerEncoder is trained
    from scratch to map fMRI into SigLIP space.

    Pipeline:
        voxels
          → [frozen] Ridge                   → (B, ridge_dim=1152)
          → [trainable] BrainMixerEncoder    → (B, siglip_dim=1152)
          → [trainable, optional] DatasetAdapter(1152d)
          → [trainable] FmriToLLMAdapter(in=1152d) → (B, N_tokens, 3584)
    """

    def __init__(
        self,
        fmri_model,
        adapter: FmriToLLMAdapter,
        dataset_names=None,
        ridge_dim: int = 1152,
        siglip_dim: int = 1152,
        brain_hidden_dim: int = 1152,
        brain_n_blocks: int = 4,
        brain_drop: float = 0.15,
    ):
        """
        Args:
            fmri_model:       pretrained fMRICLIPPretrainModel (Ridge frozen, MLP unused)
            adapter:          FmriToLLMAdapter with fmri_dim=siglip_dim=1152
            dataset_names:    list of dataset names for per-dataset DatasetAdapters
            ridge_dim:        Ridge output dim (default 1152)
            siglip_dim:       SigLIP hidden_size (default 1152)
            brain_hidden_dim: BrainMixerEncoder internal width (default 1152)
            brain_n_blocks:   BrainMixerEncoder mixer block pairs (default 4)
            brain_drop:       dropout in BrainMixerEncoder (default 0.15)
        """
        super().__init__()
        self.ridge = fmri_model.ridge
        self.adapter = adapter

        # Trainable MLP-Mixer: maps Ridge output → SigLIP space
        self.brain_mixer = BrainMixerEncoder(
            ridge_dim=ridge_dim,
            siglip_dim=siglip_dim,
            hidden_dim=brain_hidden_dim,
            n_blocks=brain_n_blocks,
            drop=brain_drop,
        )

        # Per-dataset adapters in SigLIP space (1152d, not 768d)
        if dataset_names:
            self.dataset_adapters = nn.ModuleDict({
                ds: DatasetAdapter(dim=siglip_dim) for ds in dataset_names
            })
        else:
            self.dataset_adapters = None

        # Freeze Ridge — used only as voxel-to-ROI projection
        for p in self.ridge.parameters():
            p.requires_grad = False

        # Freeze pretrained MLP — not used in forward, kept for checkpoint compat
        self.mlp = fmri_model.mlp
        for p in self.mlp.parameters():
            p.requires_grad = False

    def encode_fmri(self, voxels, roi_labels, subject_key, device) -> torch.Tensor:
        """voxels → SigLIP-space embedding (B, siglip_dim=1152)."""
        with torch.no_grad():
            h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        return self.brain_mixer(h_ridge)

    def forward(self, voxels, roi_labels, subject_key, device) -> torch.Tensor:
        """Full forward: voxels → N LLM tokens.

        Returns:
            (B, N_tokens, llm_dim=3584)
        """
        h_siglip = self.encode_fmri(voxels, roi_labels, subject_key, device)

        if self.dataset_adapters is not None:
            ds_name = subject_key.split("/")[0]
            if ds_name in self.dataset_adapters:
                h_siglip = self.dataset_adapters[ds_name](h_siglip)

        return self.adapter(h_siglip)
