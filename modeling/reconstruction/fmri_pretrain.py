"""fMRI → CLIP pretraining model: Per-subject Ridge + MLP + Diffusion Prior."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# Diffusion utilities
# ============================================================

class CosineNoiseSchedule:
    """Cosine beta schedule (Nichol & Dhariwal, 2021)."""

    def __init__(self, T: int = 1000, s: float = 0.008, device: str = "cpu"):
        self.T = T
        steps = torch.linspace(0, T, T + 1, dtype=torch.float64)
        alpha_bar = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        betas = betas.clamp(max=0.999)

        self.betas = betas.float()
        self.alphas = (1 - self.betas).float()
        self.alpha_bar = torch.cumprod(self.alphas, dim=0).float()
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1 - self.alpha_bar)

        # For reverse sampling
        self.sqrt_recip_alpha = torch.sqrt(1.0 / self.alphas)
        alpha_bar_prev = F.pad(self.alpha_bar[:-1], (1, 0), value=1.0)
        self.posterior_variance = self.betas * (1 - alpha_bar_prev) / (1 - self.alpha_bar)

        self._device = device

    def to(self, device):
        self._device = device
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(device)
        self.sqrt_recip_alpha = self.sqrt_recip_alpha.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        return self

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: add noise to x0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alpha_bar[t].unsqueeze(-1)
        sqrt_omab = self.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        return sqrt_ab * x0 + sqrt_omab * noise, noise

    @torch.no_grad()
    def p_sample(self, model, x_t, t, condition):
        """Single reverse diffusion step."""
        t_tensor = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        eps_pred = model(x_t, t_tensor, condition)

        beta_t = self.betas[t]
        sqrt_omab_t = self.sqrt_one_minus_alpha_bar[t]
        sqrt_recip_a_t = self.sqrt_recip_alpha[t]

        mean = sqrt_recip_a_t * (x_t - beta_t / sqrt_omab_t * eps_pred)

        if t > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(self.posterior_variance[t])
            return mean + sigma * noise
        return mean

    @torch.no_grad()
    def sample(self, model, condition, shape, n_steps=None):
        """Full reverse diffusion: generate from noise."""
        device = condition.device
        x = torch.randn(shape, device=device)
        steps = range(self.T - 1, -1, -1) if n_steps is None else \
            list(range(self.T - 1, -1, max(1, self.T // n_steps)))
        for t in steps:
            x = self.p_sample(model, x, t, condition)
        return x


# ============================================================
# Model components
# ============================================================

class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t.unsqueeze(-1).float() * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class MLPDiffusionPrior(nn.Module):
    """MLP-based denoiser for diffusion in CLIP embedding space."""

    def __init__(self, clip_dim: int = 768, cond_dim: int = 768,
                 time_dim: int = 256, hidden_dim: int = 2048):
        super().__init__()
        self.time_embed = SinusoidalTimestepEmbedding(time_dim)
        input_dim = clip_dim + time_dim + cond_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, clip_dim),
        )

    def forward(self, x_t, t, condition):
        t_emb = self.time_embed(t)
        h = torch.cat([x_t, t_emb, condition], dim=-1)
        return self.net(h)


class MLPBackbone(nn.Module):
    """Shared MLP that maps Ridge output to CLIP-dim conditioning vector."""

    def __init__(self, input_dim: int = 1152, clip_dim: int = 768,
                 hidden_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, clip_dim),
            nn.LayerNorm(clip_dim),
        )

    def forward(self, x):
        return self.net(x)


class SubjectRidgeLayers(nn.Module):
    """Per-subject, per-ROI linear projections.

    Each subject has 9 ROI-specific linear layers that project
    variable-count voxels to a fixed ROI_EMBED_DIM. Missing ROIs
    produce zero vectors.

    Ridge layers are stored on CPU and loaded to GPU on demand.
    """

    def __init__(self, subject_roi_info: dict, roi_embed_dim: int = 128, n_rois: int = 9):
        """
        Args:
            subject_roi_info: {subject_key: {roi_id: n_voxels, ...}, ...}
                e.g. {"nsd/subj01": {1: 7000, 2: 6500, ...}, ...}
            roi_embed_dim: output dim per ROI
            n_rois: number of ROIs (9)
        """
        super().__init__()
        self.roi_embed_dim = roi_embed_dim
        self.n_rois = n_rois
        self.out_dim = n_rois * roi_embed_dim

        # Create per-subject, per-ROI linear layers
        self.ridge_layers = nn.ModuleDict()
        for subj_key, roi_info in subject_roi_info.items():
            safe_key = subj_key.replace("/", "_")
            for roi_id, n_voxels in roi_info.items():
                layer_key = f"{safe_key}_roi{roi_id}"
                self.ridge_layers[layer_key] = nn.Linear(n_voxels, roi_embed_dim)

        self._subject_roi_info = subject_roi_info
        self._gpu_subject = None  # track which subject is on GPU

    def _get_safe_key(self, subj_key):
        return subj_key.replace("/", "_")

    def forward(self, voxels, roi_labels, subject_key, device):
        """
        Args:
            voxels: (batch, n_voxels) float32, all from same subject
            roi_labels: (n_voxels,) int8, ROI assignment
            subject_key: str like "nsd/subj01"
            device: target device

        Returns:
            (batch, n_rois * roi_embed_dim) concatenated ROI embeddings
        """
        B = voxels.shape[0]
        safe_key = self._get_safe_key(subject_key)
        roi_embeds = []

        for roi_id in range(1, self.n_rois + 1):
            layer_key = f"{safe_key}_roi{roi_id}"
            if layer_key in self.ridge_layers:
                layer = self.ridge_layers[layer_key]
                # Ensure layer is on the right device
                if next(layer.parameters()).device != device:
                    layer.to(device)

                mask = (roi_labels == roi_id)
                roi_voxels = voxels[:, mask]
                roi_embeds.append(layer(roi_voxels))
            else:
                roi_embeds.append(torch.zeros(B, self.roi_embed_dim, device=device))

        return torch.cat(roi_embeds, dim=-1)

    def offload_subject(self, subject_key):
        """Move a subject's Ridge layers back to CPU to save GPU memory."""
        safe_key = self._get_safe_key(subject_key)
        for key, layer in self.ridge_layers.items():
            if key.startswith(safe_key):
                layer.cpu()

    def load_subject(self, subject_key, device):
        """Pre-load a subject's Ridge layers to GPU."""
        safe_key = self._get_safe_key(subject_key)
        for key, layer in self.ridge_layers.items():
            if key.startswith(safe_key):
                layer.to(device)


class fMRICLIPPretrainModel(nn.Module):
    """Full model: Ridge → MLP → Diffusion Prior."""

    def __init__(self, subject_roi_info: dict,
                 roi_embed_dim: int = 128,
                 n_rois: int = 9,
                 clip_dim: int = 768,
                 mlp_hidden: int = 2048,
                 mlp_dropout: float = 0.1,
                 time_dim: int = 256,
                 denoiser_hidden: int = 2048,
                 diffusion_T: int = 1000):
        super().__init__()

        ridge_out = n_rois * roi_embed_dim

        self.ridge = SubjectRidgeLayers(subject_roi_info, roi_embed_dim, n_rois)
        self.mlp = MLPBackbone(ridge_out, clip_dim, mlp_hidden, mlp_dropout)
        self.diffusion_prior = MLPDiffusionPrior(clip_dim, clip_dim, time_dim, denoiser_hidden)
        self.noise_schedule = CosineNoiseSchedule(T=diffusion_T)

        self.clip_dim = clip_dim
        self.diffusion_T = diffusion_T

    def forward_ridge_mlp(self, voxels, roi_labels, subject_key, device):
        """Forward through Ridge + MLP only (Phase 1 or conditioning)."""
        h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        h = self.mlp(h_ridge)
        return h

    def forward_diffusion(self, h, clip_target, device):
        """Forward through diffusion (Phase 2).

        Returns:
            loss_diff: diffusion loss (MSE on predicted noise)
            loss_mse: auxiliary MSE loss between h and clip_target
        """
        B = h.shape[0]
        t = torch.randint(0, self.diffusion_T, (B,), device=device)
        noise = torch.randn_like(clip_target)

        x_t, _ = self.noise_schedule.q_sample(clip_target, t, noise)
        eps_pred = self.diffusion_prior(x_t, t, h)

        loss_diff = F.mse_loss(eps_pred, noise)
        loss_mse = F.mse_loss(h, clip_target)

        return loss_diff, loss_mse

    @torch.no_grad()
    def generate(self, voxels, roi_labels, subject_key, device, n_steps=50):
        """Generate CLIP embedding from fMRI via reverse diffusion."""
        h = self.forward_ridge_mlp(voxels, roi_labels, subject_key, device)
        self.noise_schedule.to(device)
        clip_pred = self.noise_schedule.sample(
            self.diffusion_prior, h,
            shape=(voxels.shape[0], self.clip_dim),
            n_steps=n_steps,
        )
        return clip_pred, h
