import numpy as np
from torch import nn
import torch
from unified_model.modeling.retrieval.eeg_backbone import EEGProjectRidge as EEGProjectRidge


class ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x + self.f(x)


class EEGProjectRidge_TempConv(nn.Module):
    def __init__(
        self, z_dim=512, c_num=271, timesteps=(0, 201), patch_size=12, dropout=0.25, use_ln=True, padding=0
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.c_num = int(c_num)
        assert len(timesteps) == 2
        self.t0, self.t1 = int(timesteps[0]), int(timesteps[1])
        assert self.t1 > self.t0
        self.t_len = self.t1 - self.t0

        self.patch_size = int(patch_size)

        self.time_patch = nn.Conv1d(
            in_channels=self.c_num,
            out_channels=self.z_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=padding,
            bias=True,
        )

        self.norm = nn.LayerNorm(self.z_dim) if use_ln else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected [B, c_num, T], got {tuple(x.shape)}")
        B, C, T = x.shape
        if C != self.c_num:
            raise ValueError(f"Expected c_num={self.c_num}, got {C}")
        if T < self.t1:
            raise ValueError(f"Input T={T} < timesteps end={self.t1}")

        x = x[:, :, self.t0 : self.t1]
        x = self.time_patch(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.drop(x)
        return x


class EEGProjectLayer(nn.Module):
    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.3):
        super(EEGProjectLayer, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(
            nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop_proj),
                )
            ),
            nn.LayerNorm(proj_dim),
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        x = x.unsqueeze(1)
        return x
