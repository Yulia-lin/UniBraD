"""fMRI → Bagel adapter: BrainVitEncoder variant, passes fMRI through Bagel's image connector path.

Counterpart to fmri_bagel_adapter_brain.py. Key differences:

  s03c (brain / FmriToLLMAdapter):
      frozen Ridge → BrainMixerEncoder → SigLIP 1152d
      → DatasetAdapter → FmriToLLMAdapter (cross-attn) → N×3584d custom tokens

  s03d (vit / connector path):
      frozen Ridge → BrainMixerEncoder → SigLIP 1152d → token_expand
      → (B, N_tokens, 1152) → [frozen] bagel.connector (MLP 1152→3584)
      → [frozen] bagel.vit_pos_embed → Bagel's image understanding path (SOI…EOI)

Why use the connector path?
  The connector and vit_pos_embed were pretrained to bridge SigLIP visual tokens into LLM
  space. By routing fMRI features through this same path (instead of a randomly-initialized
  FmriToLLMAdapter), the LLM sees brain features with the same scale and positional coding
  as real SigLIP image patches — no new token-type adaptation needed.

N_tokens = 16: the brain "image" is treated as a tiny 4×4 virtual image (56×56px, P=14).
"""

import torch
import torch.nn as nn

from .fmri_bagel_adapter import (
    DatasetAdapter,
    load_fmri_encoder,
    build_subject_roi_info_from_h5,
)
from .fmri_bagel_adapter_brain import BrainMixerEncoder


# Virtual image config: 4×4 patches = 16 tokens
BRAIN_VIT_IMG_H = 56
BRAIN_VIT_IMG_W = 56
BRAIN_VIT_PATCH_SIZE = 14            # SigLIP patch size
BRAIN_VIT_N_TOKENS = (
    (BRAIN_VIT_IMG_H // BRAIN_VIT_PATCH_SIZE)
    * (BRAIN_VIT_IMG_W // BRAIN_VIT_PATCH_SIZE)
)  # 16


def compute_brain_vit_position_ids(max_num_patches_per_side: int = 70) -> torch.LongTensor:
    """Compute position IDs for the virtual brain-image in the vit_pos_embed grid.

    Uses the same formula as get_flattened_position_ids_extrapolate:
        pos = row * max_patches + col

    For a 4×4 virtual image in a 70×70 grid:
        [0, 1, 2, 3, 70, 71, 72, 73, 140, 141, 142, 143, 210, 211, 212, 213]

    Returns:
        LongTensor of shape (N_tokens,)
    """
    nh = BRAIN_VIT_IMG_H // BRAIN_VIT_PATCH_SIZE  # 4
    nw = BRAIN_VIT_IMG_W // BRAIN_VIT_PATCH_SIZE  # 4
    coords_h = torch.arange(nh)
    coords_w = torch.arange(nw)
    pos_ids = (coords_h[:, None] * max_num_patches_per_side + coords_w).flatten()
    return pos_ids


class BrainVitEncoder(nn.Module):
    """fMRI encoder → multi-token SigLIP-space features for Bagel's image connector path.

    Output: (B, N_tokens, siglip_dim=1152) raw SigLIP-space embeddings.
    These are fed externally to bagel_model.connector → vit_pos_embed → inserted at SOI…EOI.

    Pipeline inside this module:
        voxels
          → [frozen] Ridge                       → (B, ridge_dim=1152)
          → [trainable] BrainMixerEncoder        → (B, siglip_dim=1152)
          → [trainable, optional] DatasetAdapter → (B, siglip_dim)
          → [trainable] token_expand             → (B, N_tokens, siglip_dim)

    Args:
        fmri_model:       pretrained fMRICLIPPretrainModel (Ridge frozen, MLP unused)
        dataset_names:    list of dataset names for per-dataset DatasetAdapters
        ridge_dim:        Ridge output dim (default 1152)
        siglip_dim:       SigLIP hidden_size (default 1152)
        n_tokens:         number of visual tokens (default 16 = 4×4)
        brain_hidden_dim: BrainMixerEncoder internal width (default 1152)
        brain_n_blocks:   BrainMixerEncoder mixer block pairs (default 4)
        brain_drop:       BrainMixerEncoder dropout (default 0.15)
    """

    def __init__(
        self,
        fmri_model,
        dataset_names=None,
        ridge_dim: int = 1152,
        siglip_dim: int = 1152,
        n_tokens: int = BRAIN_VIT_N_TOKENS,
        brain_hidden_dim: int = 1152,
        brain_n_blocks: int = 4,
        brain_drop: float = 0.15,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.siglip_dim = siglip_dim

        self.ridge = fmri_model.ridge

        # BrainMixerEncoder: Ridge → single SigLIP-space vector
        self.brain_mixer = BrainMixerEncoder(
            ridge_dim=ridge_dim,
            siglip_dim=siglip_dim,
            hidden_dim=brain_hidden_dim,
            n_blocks=brain_n_blocks,
            drop=brain_drop,
        )

        # Per-dataset adapters (optional, in SigLIP space)
        if dataset_names:
            self.dataset_adapters = nn.ModuleDict({
                ds: DatasetAdapter(dim=siglip_dim) for ds in dataset_names
            })
        else:
            self.dataset_adapters = None

        # Expand single SigLIP vector → N_tokens different vectors
        # Each of the N_tokens output positions learns its own linear transform of the input.
        self.token_expand = nn.Linear(siglip_dim, n_tokens * siglip_dim)
        nn.init.normal_(self.token_expand.weight, std=0.02)
        nn.init.zeros_(self.token_expand.bias)

        # Freeze Ridge
        for p in self.ridge.parameters():
            p.requires_grad = False

        # Keep MLP frozen (unused, kept for checkpoint compatibility)
        self.mlp = fmri_model.mlp
        for p in self.mlp.parameters():
            p.requires_grad = False

    def encode_fmri(self, voxels, roi_labels, subject_key, device) -> torch.Tensor:
        """voxels → (B, N_tokens, siglip_dim) SigLIP-space multi-token features."""
        with torch.no_grad():
            h_ridge = self.ridge(voxels, roi_labels, subject_key, device)

        h = self.brain_mixer(h_ridge)  # (B, siglip_dim)

        if self.dataset_adapters is not None:
            ds_name = subject_key.split("/")[0]
            if ds_name in self.dataset_adapters:
                h = self.dataset_adapters[ds_name](h)

        tokens = self.token_expand(h)                             # (B, N*siglip_dim)
        tokens = tokens.view(h.shape[0], self.n_tokens, self.siglip_dim)  # (B, N, 1152)
        return tokens

    def forward(self, voxels, roi_labels, subject_key, device) -> torch.Tensor:
        """Returns (B, N_tokens, siglip_dim=1152) — feed into bagel_model.connector."""
        return self.encode_fmri(voxels, roi_labels, subject_key, device)
