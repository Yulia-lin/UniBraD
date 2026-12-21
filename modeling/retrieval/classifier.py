import torch
from torch import nn


class ClipClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes

        if hidden_dim and hidden_dim > 0:
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, num_classes),
            )

    def forward(self, clip_feat: torch.Tensor) -> torch.Tensor:
        if clip_feat.dim() == 3:
            if clip_feat.shape[-1] == self.in_dim:
                x = clip_feat.mean(dim=1)
            elif clip_feat.shape[1] == self.in_dim:
                x = clip_feat.mean(dim=-1)
            else:
                raise ValueError(f"Unexpected clip_ shape {tuple(clip_feat.shape)} for in_dim={self.in_dim}")
        elif clip_feat.dim() == 2:
            x = clip_feat
        else:
            raise ValueError(f"clip_ must be 2D or 3D, got {clip_feat.dim()}D")

        return self.head(x)
