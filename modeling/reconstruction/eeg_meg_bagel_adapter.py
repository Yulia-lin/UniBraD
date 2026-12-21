"""EEG/MEG → Bagel adapter modules for retrieval-first training.

The first comparison target is not full image generation. Instead we learn an
adapter that maps aligned EEG/MEG features to the same visual embedding space
used by BAGEL's connector path, then evaluate brain↔image/text retrieval.

Supported adapter families:
    - shallow_siglip:
        compact per-modality MLPs + gated fusion + token expansion to SigLIP
        space; this is the default baseline for EEG/MEG.
    - cross_attn_llm:
        higher-capacity fMRI-like adapter that projects a fused vector into LLM
        token space using learned queries and cross-attention.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None, dim: int) -> torch.Tensor:
    """Mean with optional binary mask on the reduction dimension."""
    if mask is None:
        return x.mean(dim=dim)
    weights = mask.float()
    while weights.ndim < x.ndim:
        weights = weights.unsqueeze(-1)
    denom = weights.sum(dim=dim).clamp_min(1.0)
    return (x * weights).sum(dim=dim) / denom


class ResidualMLP(nn.Module):
    """Small residual MLP used for compact modality projections."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, output_dim)
        self.res = nn.Sequential(
            nn.LayerNorm(output_dim),
            nn.Linear(output_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)
        return x + self.res(x)


class EEGMEGShallowFusionSigLIPAdapter(nn.Module):
    """Compact EEG/MEG fusion baseline aligned to SigLIP space.

    Flow:
        EEG flat features -> compact projector -> hidden
        MEG flat features -> compact projector -> hidden
        gated fusion -> BrainNetwork-style mixer -> (B, N, 1152) SigLIP tokens
        -> lightweight token refinement
    """

    def __init__(
        self,
        eeg_dim: int,
        meg_dim: int,
        siglip_dim: int = 1152,
        n_tokens: int = 16,
        fusion_hidden: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.siglip_dim = siglip_dim

        self.eeg_proj = ResidualMLP(eeg_dim, fusion_hidden, fusion_hidden, dropout=dropout)
        self.meg_proj = ResidualMLP(meg_dim, fusion_hidden, fusion_hidden, dropout=dropout)
        self.modality_gate = nn.Sequential(
            nn.LayerNorm(fusion_hidden * 2),
            nn.Linear(fusion_hidden * 2, fusion_hidden),
            nn.GELU(),
            nn.Linear(fusion_hidden, 2),
        )
        self.fuse_to_siglip = nn.Sequential(
            nn.LayerNorm(fusion_hidden),
            nn.Linear(fusion_hidden, siglip_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(siglip_dim, siglip_dim),
        )
        self.token_expand = nn.Linear(siglip_dim, n_tokens * siglip_dim)
        nn.init.normal_(self.token_expand.weight, std=0.02)
        nn.init.zeros_(self.token_expand.bias)

    def forward(
        self,
        eeg_x: torch.Tensor | None = None,
        meg_x: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if eeg_x is None and meg_x is None:
            raise ValueError("At least one of eeg_x or meg_x must be provided.")

        if eeg_x is None:
            eeg_x = meg_x.new_zeros(meg_x.shape[0], self.eeg_proj.in_proj.in_features)
            eeg_present = torch.zeros(meg_x.shape[0], device=meg_x.device)
            meg_present = torch.ones(meg_x.shape[0], device=meg_x.device)
        elif meg_x is None:
            meg_x = eeg_x.new_zeros(eeg_x.shape[0], self.meg_proj.in_proj.in_features)
            eeg_present = torch.ones(eeg_x.shape[0], device=eeg_x.device)
            meg_present = torch.zeros(eeg_x.shape[0], device=eeg_x.device)
        else:
            eeg_present = torch.ones(eeg_x.shape[0], device=eeg_x.device)
            meg_present = torch.ones(meg_x.shape[0], device=meg_x.device)

        eeg_h = self.eeg_proj(eeg_x)
        meg_h = self.meg_proj(meg_x)

        gate_logits = self.modality_gate(torch.cat([eeg_h, meg_h], dim=-1))
        gate_logits[:, 0] = gate_logits[:, 0] + (eeg_present - 1.0) * 1e4
        gate_logits[:, 1] = gate_logits[:, 1] + (meg_present - 1.0) * 1e4
        gates = torch.softmax(gate_logits, dim=-1)
        fused = gates[:, :1] * eeg_h + gates[:, 1:] * meg_h

        pooled = self.fuse_to_siglip(fused)
        tokens = self.token_expand(pooled).view(pooled.shape[0], self.n_tokens, self.siglip_dim)
        return {
            "pooled": pooled,
            "tokens": tokens,
            "fusion_gates": gates,
        }


class EEGMEGCrossAttentionLLMAdapter(nn.Module):
    """Higher-capacity fMRI-style adapter for EEG/MEG.

    EEG and MEG are projected separately, fused into a single hidden vector,
    then expanded into LLM-space tokens through learned queries.
    """

    def __init__(
        self,
        eeg_dim: int,
        meg_dim: int,
        llm_dim: int = 3584,
        n_tokens: int = 4,
        fusion_hidden: int = 512,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.llm_dim = llm_dim
        self.eeg_proj = ResidualMLP(eeg_dim, fusion_hidden, fusion_hidden, dropout=dropout)
        self.meg_proj = ResidualMLP(meg_dim, fusion_hidden, fusion_hidden, dropout=dropout)
        self.fuse = nn.Sequential(
            nn.LayerNorm(fusion_hidden * 2),
            nn.Linear(fusion_hidden * 2, llm_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(llm_dim, llm_dim),
        )
        self.queries = nn.Parameter(torch.randn(n_tokens, llm_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(llm_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(llm_dim)

    def forward(
        self,
        eeg_x: torch.Tensor | None = None,
        meg_x: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if eeg_x is None and meg_x is None:
            raise ValueError("At least one of eeg_x or meg_x must be provided.")

        if eeg_x is None:
            eeg_x = meg_x.new_zeros(meg_x.shape[0], self.eeg_proj.in_proj.in_features)
        if meg_x is None:
            meg_x = eeg_x.new_zeros(eeg_x.shape[0], self.meg_proj.in_proj.in_features)

        eeg_h = self.eeg_proj(eeg_x)
        meg_h = self.meg_proj(meg_x)
        kv = self.fuse(torch.cat([eeg_h, meg_h], dim=-1)).unsqueeze(1)
        q = self.queries.unsqueeze(0).expand(kv.shape[0], -1, -1)
        out, _ = self.cross_attn(q, kv, kv)
        tokens = self.norm(out + q)
        pooled = tokens.mean(dim=1)
        return {
            "pooled": pooled,
            "tokens": tokens,
        }


class EEGMEGRetrievalModel(nn.Module):
    """Wrap adapter outputs with retrieval projection heads.

    `brain_emb` is the retrieval representation used against image/text
    embedding targets. The underlying adapter tokens are preserved so the same
    model can later be plugged into BAGEL generation code.
    """

    def __init__(
        self,
        eeg_dim: int,
        meg_dim: int,
        adapter_type: str = "shallow_siglip",
        retrieval_dim: int = 1152,
        siglip_dim: int = 1152,
        llm_dim: int = 3584,
        n_tokens: int = 16,
        fusion_hidden: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.adapter_type = adapter_type
        if adapter_type == "shallow_siglip":
            self.adapter = EEGMEGShallowFusionSigLIPAdapter(
                eeg_dim=eeg_dim,
                meg_dim=meg_dim,
                siglip_dim=siglip_dim,
                n_tokens=n_tokens,
                fusion_hidden=fusion_hidden,
                dropout=dropout,
            )
            pooled_dim = siglip_dim
        elif adapter_type == "cross_attn_llm":
            self.adapter = EEGMEGCrossAttentionLLMAdapter(
                eeg_dim=eeg_dim,
                meg_dim=meg_dim,
                llm_dim=llm_dim,
                n_tokens=n_tokens,
                fusion_hidden=fusion_hidden,
                dropout=dropout,
            )
            pooled_dim = llm_dim
        else:
            raise ValueError(f"Unknown adapter_type: {adapter_type}")

        self.image_head = nn.Linear(pooled_dim, retrieval_dim)
        self.text_head = nn.Linear(pooled_dim, retrieval_dim)

    def forward(self, eeg_x: torch.Tensor | None = None, meg_x: torch.Tensor | None = None):
        out = self.adapter(eeg_x=eeg_x, meg_x=meg_x)
        pooled = out["pooled"]
        out["image_emb"] = F.normalize(self.image_head(pooled), dim=-1)
        out["text_emb"] = F.normalize(self.text_head(pooled), dim=-1)
        return out


def symmetric_contrastive_loss(
    brain_emb: torch.Tensor,
    target_emb: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Symmetric InfoNCE between brain embeddings and image/text targets."""
    logits = brain_emb @ target_emb.T / temperature.abs().clamp(min=1e-2)
    labels = torch.arange(brain_emb.shape[0], device=brain_emb.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
