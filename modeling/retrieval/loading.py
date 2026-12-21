from __future__ import annotations

import torch

from ...checkpoint import RoutingCheckpoint, load_torch


def _build_retrieval_model(state: dict, ckpt_name: str):
    from .brain_network import BrainNetwork
    from .vae_diffusion_prior import FlowMatchingScheduler, UNetVaePrior
    from .eeg_backbone import EEGProjectRidge

    class MindEyeModule(torch.nn.Module):
        pass

    model = MindEyeModule()
    if "MEG" in ckpt_name:
        model.ridge = EEGProjectRidge(z_dim=1024, c_num=271, timesteps=[0, 201])
    elif "EEG" in ckpt_name:
        model.ridge = EEGProjectRidge(z_dim=1024, c_num=63, timesteps=[0, 250])
    else:
        class FMRIRidge(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linears = torch.nn.ModuleList([torch.nn.Linear(7000, 1024)])

            def forward(self, x, subj_idx=0):
                return self.linears[subj_idx](x[:, 0]).unsqueeze(1)

        model.ridge = FMRIRidge()
    model.backbone = BrainNetwork(
        h=1024,
        in_dim=1024,
        seq_len=1,
        n_blocks=4,
        clip_size=1152,
        out_dim=1152 * 256,
        vae_size=64,
        out_dim_vae=64 * 4096,
        blurry_recon=True,
        clip_scale=1,
    )
    if any(key.startswith("diffusion_prior.") for key in state):
        from .diffusion_prior import BrainDiffusionPrior, PriorNetwork

        prior_network = PriorNetwork(
            dim=1152,
            depth=6,
            dim_head=36,
            heads=32,
            causal=False,
            num_tokens=256,
            learned_query_mode="pos_emb",
        )
        model.diffusion_prior = BrainDiffusionPrior(
            net=prior_network,
            image_embed_dim=1152,
            condition_on_text_encodings=False,
            timesteps=100,
            cond_drop_prob=0.2,
            image_embed_scale=None,
        )
    if any(key.startswith("vae_diffusion_prior.") for key in state):
        model.vae_diffusion_prior = UNetVaePrior(
            z_ch=64,
            cond_ch=64,
            base_ch=128,
            ch_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            time_dim=512,
            predict="v",
        )
        model.vae_diffusion_prior_scheduler = FlowMatchingScheduler()
    model.load_state_dict(state, strict=False)
    return model


def load_retrieval(router: RoutingCheckpoint, modality: str, device: str):
    entry = router.entry("retrieval", modality)
    checkpoint = router.checkpoint("retrieval", modality)
    payload = load_torch(checkpoint)
    state = payload.get(entry.get("state_dict_key", "model_state_dict"), payload)
    model = _build_retrieval_model(state, entry.get("ckpt_name", checkpoint.parent.name))
    model.to(device).eval()
    return {
        "model": model,
        "has_siglip_prior": any(k.startswith("diffusion_prior.") for k in state),
        "has_vae_prior": any(k.startswith("vae_diffusion_prior.") for k in state),
    }
