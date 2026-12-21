import torch
from torch import nn

from .torch_vae_decoder import TorchLatentDecoder64


class BrainNetwork(nn.Module):
    def __init__(self, h=1024, in_dim=15724, out_dim=768, out_dim_vae=768, seq_len=2, n_blocks=4, drop=.15, clip_size=768,
                 vae_size=64, blurry_recon=True, clip_scale=1, model_mode=0):
        super().__init__()
        self.seq_len = seq_len
        self.h = h
        self.clip_size = clip_size
        self.vae_size = vae_size
        self.blurry_recon = blurry_recon
        self.clip_scale = clip_scale
        self.mixer_blocks1 = nn.ModuleList([
            self.mixer_block1(h, drop) for _ in range(n_blocks)
        ])
        self.mixer_blocks2 = nn.ModuleList([
            self.mixer_block2(seq_len, drop) for _ in range(n_blocks)
        ])

        # Output linear layer
        self.backbone_linear = nn.Linear(h * seq_len, out_dim, bias=True)
        self.clip_proj = self.projector(clip_size, clip_size, h=clip_size)

        self.model_mode = model_mode
        if self.model_mode == 1:
            # self.bupsampler_linear = nn.Linear(h * seq_len, 1024, bias=True)
            self.bupsampler_linear = nn.Sequential(
                nn.LayerNorm(h * seq_len),
                nn.Linear(h * seq_len, 1024),  # 或者 512
            )

        if self.blurry_recon:
            self.bupsampler = TorchLatentDecoder64(
                in_dim=1024,
                seed_hw=8,
                seed_ch=256,  # 可调：128/256
                out_ch=64,
                num_res_per_up=2,  # 可调：1/2/3
                gn_groups=32,
                dropout=0.1,  # 你想要 dropout 再开，比如 0.1
            )

        # if self.blurry_recon:
        #     self.seed_hw = 8  # 8 -> 16 -> 32 -> 64 (3次上采样)
        #     self.seed_ch = 128
        #
        #     self.blin1 = nn.Linear(h * seq_len, self.seed_ch * self.seed_hw * self.seed_hw, bias=True)
        #     self.bdropout = nn.Dropout(0.3)
        #     self.bnorm = nn.GroupNorm(num_groups=1, num_channels=self.seed_ch)
        #     self.bupsampler = Decoder(
        #         in_channels=self.seed_ch,
        #         out_channels=64,
        #         up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
        #         block_out_channels=[self.seed_ch, self.seed_ch, self.seed_ch],
        #         layers_per_block=1,
        #     )
            # self.b_maps_projector = nn.Sequential(
            #     nn.Conv2d(64, 512, 1, bias=False),
            #     nn.GroupNorm(1, 512),
            #     nn.ReLU(True),
            #     nn.Conv2d(512, 512, 1, bias=False),
            #     nn.GroupNorm(1, 512),
            #     nn.ReLU(True),
            #     nn.Conv2d(512, 512, 1, bias=True),
            # )


            # self.blin1 = nn.Linear(h * seq_len, 4 * 28 * 28, bias=True)
            # self.bdropout = nn.Dropout(.3)
            # self.bnorm = nn.GroupNorm(1, 64)
            # self.bupsampler = Decoder(
            #     in_channels=64,
            #     out_channels=4,
            #     up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
            #     block_out_channels=[32, 64, 128],
            #     layers_per_block=1,
            # )
            # self.b_maps_projector = nn.Sequential(
            #     nn.Conv2d(64, 512, 1, bias=False),
            #     nn.GroupNorm(1, 512),
            #     nn.ReLU(True),
            #     nn.Conv2d(512, 512, 1, bias=False),
            #     nn.GroupNorm(1, 512),
            #     nn.ReLU(True),
            #     nn.Conv2d(512, 512, 1, bias=True),
            # )

    def projector(self, in_dim, out_dim, h=2048):
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Linear(in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, out_dim)
        )

    def mlp(self, in_dim, out_dim, drop):
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(out_dim, out_dim),
        )

    def mixer_block1(self, h, drop):
        return nn.Sequential(
            nn.LayerNorm(h),
            self.mlp(h, h, drop),  # Token mixing
        )

    def mixer_block2(self, seq_len, drop):
        return nn.Sequential(
            nn.LayerNorm(seq_len),
            self.mlp(seq_len, seq_len, drop)  # Channel mixing
        )

    def forward(self, x):
        # make empty tensors
        B = x.shape[0]
        c, b = torch.Tensor([0.]), torch.Tensor([[0.], [0.]])

        # Mixer blocks
        residual1 = x
        residual2 = x.permute(0, 2, 1)
        for block1, block2 in zip(self.mixer_blocks1, self.mixer_blocks2):
            x = block1(x) + residual1
            residual1 = x
            x = x.permute(0, 2, 1)

            x = block2(x) + residual2
            residual2 = x
            x = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        backbone = self.backbone_linear(x).reshape(len(x), -1, self.clip_size)
        if self.clip_scale > 0:
            c = self.clip_proj(backbone)

        # vae_backbone = self.vae_backbone_linear(x).reshape(len(x), -1, self.vae_size)
        # B = x.size(0)
        # x_flat = x.reshape(B, -1)  # [B, h * seq_len]
        # vae_seed = self.vae_seed_fc(x_flat)  # [B, 16*8*8]

        # x_flat_vae = x_flat.detach()
        # vae_seed = self.vae_seed_fc(x_flat_vae)

        # vae_seed = vae_seed.view(B, self.vae_seed_ch, self.vae_seed_hw, self.vae_seed_hw)  # [B,16,8,8]
        # vae_map = self.vae_decoder(vae_seed)  # [B, 64, 64, 64]
        # vae_backbone = vae_map.permute(0, 2, 3, 1).reshape(B, -1, self.vae_size)

        # 64x64x64
        b = torch.Tensor([[0.],[0.]])
        if self.blurry_recon:
            if self.model_mode == 1:
                x = self.bupsampler_linear(x)
            # b = self.blin1(x)
            # b = self.bdropout(b)
            # b = b.reshape(b.shape[0], self.seed_ch, self.seed_hw, self.seed_hw).contiguous()
            # b = self.bnorm(b)
            b = self.bupsampler(x)  # -> [B, 64, 64, 64]
            vae_backbone = b.permute(0, 2, 3, 1).reshape(B, -1, self.vae_size)

        return backbone, vae_backbone, c
