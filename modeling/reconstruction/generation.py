from __future__ import annotations

import torch
from PIL import Image

from ..loading import get_embed_tokens


LATENT_DOWNSAMPLE = 8
LATENT_PATCH_SIZE = 2
LATENT_CHANNEL = 16
PATCH_LATENT_DIM = 64


def brain_vit_position_ids(max_num_patches_per_side: int = 70) -> torch.LongTensor:
    rows = torch.arange(4)
    cols = torch.arange(4)
    return (rows[:, None] * max_num_patches_per_side + cols).flatten()


@torch.no_grad()
def _encode_brain_tokens(bundle: dict, modality: str, neural, device: torch.device, kwargs: dict):
    bagel_model = bundle["bagel_model"]
    encoder = bundle["encoder"]
    positions = brain_vit_position_ids().to(device)
    if modality == "fmri":
        features = encoder(
            neural,
            kwargs["roi_labels"],
            kwargs["subject_key"],
            device,
        )
    else:
        features = encoder(neural)
    connector = bagel_model.connector(features[0])
    return (connector + bagel_model.vit_pos_embed(positions)).to(torch.bfloat16)


@torch.no_grad()
def generate_image(bundle: dict, modality: str, neural, device: torch.device, **kwargs):
    bagel_model = bundle["bagel_model"]
    vae_model = bundle["vae_model"]
    tokenizer = bundle["tokenizer"]
    token_ids = bundle["new_token_ids"]
    image_size = int(kwargs.get("image_size", 512))
    num_timesteps = int(kwargs.get("num_timesteps", 50))
    timestep_shift = float(kwargs.get("timestep_shift", 3.0))
    cfg_scale = float(kwargs.get("cfg_scale", 4.0))
    generator = kwargs.get("generator")
    brain_tokens = _encode_brain_tokens(bundle, modality, neural, device, kwargs)
    n_brain = brain_tokens.shape[0]
    latent_h = image_size // (LATENT_DOWNSAMPLE * LATENT_PATCH_SIZE)
    n_latents = latent_h * latent_h
    concept_prompt = kwargs.get("concept_prompt")
    if concept_prompt:
        text_prompt = f"Generate an image of a {str(concept_prompt).replace('_', ' ')} from this brain activity:"
    else:
        text_prompt = "Generate the image from this brain activity:"
    text_ids = tokenizer.encode(text_prompt)
    bos_id = token_ids["bos_token_id"]
    soi_id = token_ids["start_of_image"]
    eoi_id = token_ids["end_of_image"]
    bos_pos = 0
    soi_pos = 1
    vit_start = 2
    vit_end = vit_start + n_brain
    eoi_pos = vit_end
    text_start = eoi_pos + 1
    text_end = text_start + len(text_ids)
    image_soi = text_end
    latent_start = image_soi + 1
    latent_end = latent_start + n_latents
    image_eoi = latent_end
    seq_len = image_eoi + 1
    packed_text_ids = torch.tensor(
        [bos_id, soi_id, eoi_id] + text_ids + [soi_id, eoi_id],
        device=device,
        dtype=torch.long,
    )
    packed_text_idx = torch.tensor(
        [bos_pos, soi_pos, eoi_pos] + list(range(text_start, text_end)) + [image_soi, image_eoi],
        device=device,
        dtype=torch.long,
    )
    packed_vit_idx = torch.arange(vit_start, vit_end, device=device, dtype=torch.long)
    packed_vae_idx = torch.arange(latent_start, latent_end, device=device, dtype=torch.long)
    packed_lat_pos = torch.arange(n_latents, device=device, dtype=torch.long)
    packed_pos_ids = torch.arange(seq_len, device=device, dtype=torch.long)
    x_t = torch.randn(
        n_latents,
        PATCH_LATENT_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    timesteps = torch.linspace(1, 0, num_timesteps + 1, device=device)
    timesteps = timestep_shift * timesteps / (1 + (timestep_shift - 1) * timesteps)
    t_value = 0.0

    def build_sequence(include_brain: bool):
        embeddings = get_embed_tokens(bagel_model)(packed_text_ids)
        sequence = embeddings.new_zeros(seq_len, bagel_model.hidden_size)
        sequence[packed_text_idx] = embeddings
        if include_brain:
            sequence[packed_vit_idx] = brain_tokens.to(embeddings.dtype)
        t = torch.full((n_latents,), t_value, device=device, dtype=torch.bfloat16)
        sequence[packed_vae_idx] = (
            bagel_model.vae2llm(x_t)
            + bagel_model.time_embedder(t)
            + bagel_model.latent_pos_embed(packed_lat_pos)
        )
        return sequence, embeddings.dtype

    def forward(sequence, embedding_dtype):
        extra = {}
        if bagel_model.use_moe:
            extra["packed_und_token_indexes"] = torch.cat([packed_text_idx, packed_vit_idx])
            extra["packed_gen_token_indexes"] = packed_vae_idx
        mask = [torch.zeros(seq_len, seq_len, device=device, dtype=embedding_dtype)]
        hidden = bagel_model.language_model(
            packed_sequence=sequence,
            sample_lens=[seq_len],
            attention_mask=mask,
            packed_position_ids=packed_pos_ids,
            **extra,
        )
        return bagel_model.llm2vae(hidden[packed_vae_idx])

    for index in range(num_timesteps):
        t_value = timesteps[index].item()
        delta = timesteps[index + 1] - timesteps[index]
        conditional, dtype = build_sequence(True)
        conditional_velocity = forward(conditional, dtype)
        velocity = conditional_velocity
        if cfg_scale > 1:
            unconditional, _ = build_sequence(False)
            unconditional_velocity = forward(unconditional, dtype)
            velocity = unconditional_velocity + cfg_scale * (velocity - unconditional_velocity)
            velocity = velocity * (torch.norm(conditional_velocity) / (torch.norm(velocity) + 1e-8)).clamp(max=1.0)
        x_t = x_t + velocity * delta
    latent = x_t.float().reshape(latent_h, latent_h, LATENT_PATCH_SIZE, LATENT_PATCH_SIZE, LATENT_CHANNEL)
    latent = torch.einsum("hwpqc->chpwq", latent).reshape(
        1, LATENT_CHANNEL, latent_h * LATENT_PATCH_SIZE, latent_h * LATENT_PATCH_SIZE
    )
    image = vae_model.decode(latent.to(torch.bfloat16))
    image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
    return Image.fromarray(image.to(torch.uint8).cpu().numpy())
