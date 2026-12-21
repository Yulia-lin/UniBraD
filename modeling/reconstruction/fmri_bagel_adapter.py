"""fMRI → Bagel adapter: frozen fMRI encoder + trainable projection to LLM space."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FmriToLLMAdapter(nn.Module):
    """Projects frozen fMRI encoder output (768d) into Bagel LLM token space (3584d).

    Expands a single fMRI CLIP embedding into N_tokens via learned queries + cross-attention.

    Flow:
        fMRI voxels → [frozen] Ridge+MLP → (B, 768)
        → proj (768→3584)
        → cross_attn(queries, proj_output) → (B, N_tokens, 3584)
    """

    def __init__(self, fmri_dim=768, llm_dim=3584, n_tokens=4, n_heads=8):
        super().__init__()
        self.n_tokens = n_tokens
        self.llm_dim = llm_dim

        # Project fMRI embedding to LLM dimension
        self.proj = nn.Sequential(
            nn.Linear(fmri_dim, llm_dim),
            nn.GELU(),
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, llm_dim),
        )

        # Learned query tokens
        self.queries = nn.Parameter(torch.randn(n_tokens, llm_dim) * 0.02)

        # Cross-attention: queries attend to projected fMRI embedding
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=llm_dim, num_heads=n_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(llm_dim)

    def forward(self, fmri_emb):
        """
        Args:
            fmri_emb: (B, 768) from frozen fMRI encoder

        Returns:
            (B, n_tokens, 3584) token embeddings for LLM sequence
        """
        B = fmri_emb.shape[0]

        # Project to LLM space: (B, 768) → (B, 1, 3584)
        kv = self.proj(fmri_emb).unsqueeze(1)

        # Expand queries: (n_tokens, 3584) → (B, n_tokens, 3584)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)

        # Cross-attention
        out, _ = self.cross_attn(q, kv, kv)
        out = self.norm(out + q)  # residual

        return out


class DatasetAdapter(nn.Module):
    """Per-dataset residual MLP: 768d → 1536d → 768d.

    Initialized as near-identity (last layer weight/bias = 0) so that it
    does not disturb the pretrained backbone at the start of training.

    ~2.4M parameters per dataset.
    """

    def __init__(self, dim=768, hidden_dim=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        # Zero-init last layer → identity mapping at init
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x):
        return x + self.net(x)


class FmriBagelEncoder(nn.Module):
    """Complete frozen fMRI encoder + trainable adapter.

    Wraps the pretrained Ridge+MLP (phase1_best.pt) and adds the LLM adapter
    plus optional per-dataset adapters that refine the 768d CLIP embedding
    before it is projected to LLM token space.
    """

    def __init__(self, fmri_model, adapter, dataset_names=None, freeze_ridge=False):
        """
        Args:
            fmri_model: pretrained fMRICLIPPretrainModel
            adapter: FmriToLLMAdapter (trainable)
            dataset_names: list of dataset name strings. If provided, one
                DatasetAdapter is created per dataset and stored in
                self.dataset_adapters (nn.ModuleDict).
            freeze_ridge: if True, freeze ridge layers (default False = trainable)
        """
        super().__init__()
        self.ridge = fmri_model.ridge
        self.mlp = fmri_model.mlp
        self.adapter = adapter
        self.freeze_ridge = freeze_ridge

        # Per-dataset adapters (optional)
        if dataset_names:
            self.dataset_adapters = nn.ModuleDict({
                ds: DatasetAdapter() for ds in dataset_names
            })
        else:
            self.dataset_adapters = None

        # Always freeze MLP; optionally freeze ridge
        for p in self.mlp.parameters():
            p.requires_grad = False
        if freeze_ridge:
            for p in self.ridge.parameters():
                p.requires_grad = False

    def encode_fmri(self, voxels, roi_labels, subject_key, device):
        """voxels → 768d CLIP embedding."""
        if self.freeze_ridge:
            with torch.no_grad():
                h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        else:
            h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        with torch.no_grad():
            h_clip = self.mlp(h_ridge)
        return h_clip

    def forward(self, voxels, roi_labels, subject_key, device):
        """Full forward: voxels → N LLM tokens.

        Automatically applies the per-dataset adapter (if any) based on the
        dataset name embedded in subject_key (e.g. "nsd/subj01" → "nsd").

        Returns:
            (B, n_tokens, 3584) token embeddings
        """
        h_clip = self.encode_fmri(voxels, roi_labels, subject_key, device)

        # Apply per-dataset adapter
        if self.dataset_adapters is not None:
            ds_name = subject_key.split("/")[0]
            if ds_name in self.dataset_adapters:
                h_clip = self.dataset_adapters[ds_name](h_clip)

        tokens = self.adapter(h_clip)
        return tokens


def load_fmri_encoder(checkpoint_path, subject_roi_info, device="cpu"):
    """Load pretrained fMRI encoder from phase1 checkpoint.

    Args:
        checkpoint_path: path to phase1_best.pt
        subject_roi_info: {subject_key: {roi_id: n_voxels}}
        device: device to load to

    Returns:
        fMRICLIPPretrainModel with loaded weights
    """
    from .fmri_pretrain import fMRICLIPPretrainModel

    model = fMRICLIPPretrainModel(
        subject_roi_info=subject_roi_info,
        roi_embed_dim=128,
        n_rois=9,
        clip_dim=768,
        mlp_hidden=2048,
        mlp_dropout=0.1,
        time_dim=256,
        denoiser_hidden=2048,
        diffusion_T=1000,
    )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model_state = model.state_dict()
    compatible = {k: v for k, v in state_dict.items()
                  if k in model_state and v.shape == model_state[k].shape}
    skipped = [k for k in state_dict if k in model_state and state_dict[k].shape != model_state[k].shape]
    if skipped:
        print(f"  Skipped {len(skipped)} shape-mismatched keys (random init): e.g. {skipped[:2]}")
    model.load_state_dict(compatible, strict=False)
    model.eval()

    return model


def build_subject_roi_info_from_h5(h5_paths):
    """Extract subject ROI info from per-dataset H5 files.

    Returns:
        {subject_key: {roi_id: n_voxels}}
    """
    import h5py
    import numpy as np

    subject_roi_info = {}
    for ds_name, h5_path in h5_paths.items():
        with h5py.File(h5_path, "r") as f:
            for subj_name in f.keys():
                roi_labels = f[subj_name]["roi_labels"][:].astype(np.int8)
                roi_info = {}
                for roi_id in range(1, 10):
                    n = int((roi_labels == roi_id).sum())
                    if n > 0:
                        roi_info[roi_id] = n
                subject_roi_info[f"{ds_name}/{subj_name}"] = roi_info

    return subject_roi_info
