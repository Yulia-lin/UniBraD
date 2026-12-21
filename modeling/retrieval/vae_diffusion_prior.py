import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Utils
# -------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        """Sinusoidal position embedding.

        Args:
            t: (B,) int/float

        Returns:
            (B, dim)
        """
        half = self.dim // 2
        device = t.device
        dtype = t.dtype
        freqs = torch.exp(
            torch.arange(half, device=device, dtype=dtype) * (-math.log(10000.0) / (half - 1))
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


def exists(x):
    return x is not None


# -------------------------
# ResBlock with time + FiLM conditioning
# -------------------------
class ResBlockFiLM(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, cond_ch):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )

        self.norm2 = nn.GroupNorm(32, out_ch)
        # FiLM: produce gamma, beta
        self.cond_proj = nn.Conv2d(cond_ch, out_ch * 2, 1)

        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

    def forward(self, x, t_emb, cond_map):
        """ResBlock with time + FiLM conditioning.

        Args:
            x: (B, C, H, W)
            t_emb: (B, time_dim)
            cond_map: (B, cond_ch, H, W)
        """
        h = self.conv1(F.silu(self.norm1(x)))

        # add time embedding (broadcast to H,W)
        t = self.time_mlp(t_emb)[:, :, None, None]
        h = h + t

        # FiLM modulation before second conv
        h = F.silu(self.norm2(h))
        gamma_beta = self.cond_proj(cond_map)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        h = h * (1.0 + gamma) + beta

        h = self.conv2(h)
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


# -------------------------
# Conditional UNet Prior (symmetric, 1:1 skips)
# -------------------------
class UNetVaePrior(nn.Module):
    """Predict v / eps / x0 for latent diffusion prior:

    z_t + cond(brain_map) -> pred

    This version is strictly symmetric:
        - Every ResBlock in the down path produces exactly one skip.
        - Every ResBlock in the up path consumes exactly one skip.
    """
    def __init__(
        self,
        z_ch: int = 64,          # VAE latent channels
        cond_ch: int = 64,        # brain latent channels
        base_ch: int = 128,       # internal width (adjust for memory)
        ch_mult=(1, 2, 4, 4),
        num_res_blocks: int = 2,
        time_dim: int = 512,
        predict: str = "v",      # "v" or "eps" or "x0"
    ):
        super().__init__()
        assert predict in ["v", "eps", "x0"]
        self.predict = predict

        # time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        # project inputs to base channels
        self.in_proj = nn.Conv2d(z_ch, base_ch, 1)
        self.cond_in_proj = nn.Conv2d(cond_ch, base_ch, 1)

        # -------------------------
        # Down path
        # -------------------------
        down_blocks = []
        skip_channels = []  # record the channels of each skip feature
        in_ch = base_ch

        for i, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            # ResBlocks at this resolution
            for _ in range(num_res_blocks):
                down_blocks.append(
                    ResBlockFiLM(in_ch, out_ch, time_dim=time_dim, cond_ch=base_ch)
                )
                in_ch = out_ch
                skip_channels.append(in_ch)  # one skip per ResBlock
            # Downsample between scales (no skip)
            if i != len(ch_mult) - 1:
                down_blocks.append(Downsample(in_ch))
        self.down_blocks = nn.ModuleList(down_blocks)

        # -------------------------
        # Middle blocks
        # -------------------------
        self.mid1 = ResBlockFiLM(in_ch, in_ch, time_dim=time_dim, cond_ch=base_ch)
        self.mid2 = ResBlockFiLM(in_ch, in_ch, time_dim=time_dim, cond_ch=base_ch)

        # -------------------------
        # Up path (strict 1:1 with down ResBlocks)
        # -------------------------
        up_blocks = []
        # we'll pop from the end (LIFO) so that last ResBlock's skip is used first
        skip_channels = list(skip_channels)

        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                # each up ResBlock consumes one skip
                skip_ch = skip_channels.pop()
                up_blocks.append(
                    ResBlockFiLM(in_ch + skip_ch, out_ch, time_dim=time_dim, cond_ch=base_ch)
                )
                in_ch = out_ch
            if i != 0:
                up_blocks.append(Upsample(in_ch))
        self.up_blocks = nn.ModuleList(up_blocks)

        # final projection
        self.out_norm = nn.GroupNorm(32, in_ch)
        self.out_proj = nn.Conv2d(in_ch, z_ch, 1)

    def _downsample_cond(self, cond_base, h, w):
        """Resize condition map to (h, w) if necessary."""
        if cond_base.shape[-2:] == (h, w):
            return cond_base
        return F.interpolate(cond_base, size=(h, w), mode="nearest")

    def forward(self, z_noisy, t, brain_map):
        """Forward pass.

        Args:
            z_noisy: (B, z_ch, H, W)
            t: (B,) int or float (diffusion step)
            brain_map: (B, cond_ch, Hc, Wc)  # e.g., (64, 64) then we up/down sample
        """
        t_emb = self.time_embed(t)

        x = self.in_proj(z_noisy)
        cond_base = self.cond_in_proj(brain_map)

        # -------------------------
        # Down path
        # -------------------------
        skips = []
        for blk in self.down_blocks:
            if isinstance(blk, ResBlockFiLM):
                cond = self._downsample_cond(cond_base, x.shape[-2], x.shape[-1])
                x = blk(x, t_emb, cond)
                skips.append(x)  # one skip per ResBlock
            else:
                # Downsample does not produce a skip
                x = blk(x)

        # -------------------------
        # Middle
        # -------------------------
        cond = self._downsample_cond(cond_base, x.shape[-2], x.shape[-1])
        x = self.mid1(x, t_emb, cond)
        x = self.mid2(x, t_emb, cond)

        # -------------------------
        # Up path
        # -------------------------
        for blk in self.up_blocks:
            if isinstance(blk, ResBlockFiLM):
                # consume one skip per ResBlock
                skip = skips.pop()
                x = torch.cat([x, skip], dim=1)
                cond = self._downsample_cond(cond_base, x.shape[-2], x.shape[-1])
                x = blk(x, t_emb, cond)
            else:
                x = blk(x)

        x = self.out_proj(F.silu(self.out_norm(x)))
        return x


# -------------------------
# Simple cosine DDPM scheduler (v-pred friendly)
# -------------------------
class CosineNoiseScheduler:
    def __init__(self, num_steps=1000, s=0.008, device="cuda"):
        self.num_steps = num_steps
        self.device = device

        steps = torch.arange(num_steps + 1, dtype=torch.float32, device=device)
        f = torch.cos(((steps / num_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alpha_bar = f / f[0]
        self.alpha_bar = alpha_bar  # (T+1,)

    def sample_t(self, bsz):
        return torch.randint(1, self.num_steps + 1, (bsz,), device=self.device)

    def q_sample(self, x0, t, noise):
        """Forward process: x_t = sqrt(alpha_bar) * x0 + sqrt(1-alpha_bar) * eps."""
        ab = self.alpha_bar[t].view(-1, 1, 1, 1).to(x0.dtype)
        return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise

    def v_target(self, x0, t, noise):
        """v = sqrt(alpha_bar)*eps - sqrt(1-alpha_bar)*x0 (for v-pred)."""
        ab = self.alpha_bar[t].view(-1, 1, 1, 1).to(x0.dtype)
        return torch.sqrt(ab) * noise - torch.sqrt(1.0 - ab) * x0


# -------------------------
# Example training step (single loss)
# -------------------------
def diffusion_prior_loss_step(model, sched, z0, brain_map):
    """One diffusion prior training step for VAE latent.

    Args:
        model: UNetVaePrior
        sched: CosineNoiseScheduler
        z0: (B, z_ch, H, W)     # e.g., (B, 256, 64, 64)
        brain_map: (B, cond_ch, Hc, Wc)
    """
    bsz = z0.shape[0]
    t = sched.sample_t(bsz)
    noise = torch.randn_like(z0)
    zt = sched.q_sample(z0, t, noise)

    pred = model(zt, t.to(zt.dtype), brain_map)  # predict v/eps/x0 depending on model.predict

    if model.predict == "v":
        target = sched.v_target(z0, t, noise)
    elif model.predict == "eps":
        target = noise
    else:
        target = z0

    loss = F.mse_loss(pred, target)
    return loss


class FlowMatchingScheduler:
    def __init__(self, sigma_min=0.0):
        """
        Optimal Transport Conditional Flow Matching (OT-CFM)
        path: x_t = (1 - (1 - sigma_min) * t) * x_0 + t * x_1
        这里简化使用直观的 t: [0, 1] 插值，t=0 是噪声，t=1 是数据
        Standard OT path: x_t = (1-t) * x_0 + t * x_1
        这里 x_0 是噪声 (Standard Gaussian)，x_1 是数据 (Brain Latent / Image Emb)
        """
        self.sigma_min = sigma_min

    def sample_location_and_target(self, x1, x0=None):
        """
        x1: 真实数据 (Data)
        x0: 噪声 (Noise)，如果不传则自动生成
        """
        b, *dims = x1.shape
        if x0 is None:
            x0 = torch.randn_like(x1)

        t = torch.rand(b, device=x1.device).reshape(b, *([1] * len(dims)))
        t = t.clamp(1e-4, 1.0 - 1e-4)

        x_t = (1 - t) * x0 + t * x1
        target_v = x1 - x0
        return x_t, t.flatten(), target_v

def compute_flow_matching_loss(model, x1, condition, scheduler=None):
    """
    计算 Flow Matching Loss
    Args:
        model: 接受 (x, t, condition) 的网络
        x1: 真实数据
        condition: 条件 (Brain Embedding)
        scheduler: FM 调度器
    """
    if scheduler is None:
        scheduler = FlowMatchingScheduler()

    x_t, t, target_v = scheduler.sample_location_and_target(x1)
    pred_v = model(x_t, t, condition)
    loss = F.mse_loss(pred_v, target_v)
    return loss



@torch.no_grad()
def sample_flow_matching(
    model: nn.Module,
    condition: torch.Tensor,
    shape=None,
    steps: int = 50,
    x0=None,
    method: str = "heun",
) -> torch.Tensor:
    """Sample x1 from a Flow-Matching model (OT-CFM) by solving dx/dt = v_theta(x,t,cond).

    Training objective in this file uses OT path x_t = (1-t) x0 + t x1, target v = x1 - x0.
    This sampler integrates the learned velocity field from t=0 to t=1.

    Args:
        model: network that takes (x, t, condition) and predicts velocity v.
        condition: conditional tensor (e.g., brain latent map). Shape [B, Cc, H, W] (or broadcastable).
        shape: output latent shape. If None, uses condition.shape.
        steps: number of ODE steps from t=0 -> 1.
        x0: optional starting noise. If None, uses standard Gaussian with same dtype/device as condition.
        method: 'euler' or 'heun' (improved Euler / RK2). Heun is more stable.

    Returns:
        x: sampled tensor at t=1.
    """
    device = condition.device
    if shape is None:
        shape = condition.shape

    if x0 is None:
        x = torch.randn(shape, device=device, dtype=condition.dtype)
    else:
        x = x0.to(device=device, dtype=condition.dtype)

    steps = int(steps)
    if steps <= 0:
        return x

    dt = 1.0 / steps
    B = shape[0]

    for i in range(steps):
        t = torch.full((B,), i / steps, device=device, dtype=torch.float32)
        v1 = model(x, t, condition)

        if method.lower() == "euler":
            x = x + v1 * dt
        else:
            t2 = torch.full((B,), (i + 1) / steps, device=device, dtype=torch.float32)
            x_euler = x + v1 * dt
            v2 = model(x_euler, t2, condition)
            x = x + 0.5 * (v1 + v2) * dt

    return x
