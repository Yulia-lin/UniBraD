import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_gn_groups(ch: int, prefer: int = 32) -> int:
    """Pick a GroupNorm group number that divides ch."""
    g = min(prefer, ch)
    while g > 1 and (ch % g != 0):
        g -= 1
    return g


class ResBlock(nn.Module):
    def __init__(self, ch: int, gn_groups: int = 32, dropout: float = 0.0):
        super().__init__()
        g = _valid_gn_groups(ch, gn_groups)
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g, ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


class UpResBlock(nn.Module):
    """Nearest upsample x2 + conv projection + N resblocks."""
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_res: int = 2,
        gn_groups: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.res = nn.Sequential(
            *[ResBlock(out_ch, gn_groups=gn_groups, dropout=dropout) for _ in range(num_res)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self.proj(x)
        x = self.res(x)
        return x


class TorchLatentDecoder64(nn.Module):
    """
    x: [B, 1, 1024]  -> latent: [B, 64, 64, 64]
    8x8 seed + 3 upsample blocks: 8->16->32->64
    """
    def __init__(
        self,
        in_dim: int = 1024,
        seed_hw: int = 8,
        seed_ch: int = 128,          # 可调：128/256
        out_ch: int = 64,            # 目标 latent 通道
        num_res_per_up: int = 2,     # 可调：1/2/3
        gn_groups: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert seed_hw == 8, "To reach 64 with 3 upsamples, seed_hw must be 8."
        self.seed_hw = seed_hw
        self.seed_ch = seed_ch

        self.fc = nn.Linear(in_dim, seed_ch * seed_hw * seed_hw)

        # 8->16->32->64
        self.up1 = UpResBlock(seed_ch, seed_ch, num_res=num_res_per_up, gn_groups=gn_groups, dropout=dropout)
        self.up2 = UpResBlock(seed_ch,    seed_ch, num_res=num_res_per_up, gn_groups=gn_groups, dropout=dropout)
        self.up3 = UpResBlock(seed_ch,     64, num_res=num_res_per_up, gn_groups=gn_groups, dropout=dropout)

        self.out_conv = nn.Conv2d(64, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,1,1024]
        # if x.dim() != 3 or x.size(1) != 1 or x.size(2) != 1024:
        #     raise ValueError(f"Expected x as [B,1,1024], got {tuple(x.shape)}")

        b = x.size(0)
        # x = x.squeeze(1)                # [B,1024]
        x = self.fc(x)                  # [B, seed_ch*8*8]
        x = x.view(b, self.seed_ch, self.seed_hw, self.seed_hw)  # [B,seed_ch,8,8]

        x = self.up1(x)                 # [B,128,16,16]
        x = self.up2(x)                 # [B,128,32,32]
        x = self.up3(x)                 # [B, 64,64,64]
        x = self.out_conv(x)            # [B, 64,64,64]
        return x
