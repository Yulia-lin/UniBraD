import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from unified_model.modeling.loading import (
    apply_lora as apply_lora,
    get_embed_tokens,
    load_bagel_model as load_base,
)
from unified_model.training.reconstruction.settings import LAMBDA_GEN, LAMBDA_TEXT, MAX_TEXT_LEN, TIMESTEP_SHIFT


def load_bagel_model(model_path, device):
    return load_base(Path(model_path), device)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_bagel_components(bagel_model):
    for p in bagel_model.parameters():
        p.requires_grad = False

    for p in bagel_model.vae2llm.parameters():
        p.requires_grad = True
    for p in bagel_model.llm2vae.parameters():
        p.requires_grad = True

    for p in bagel_model.time_embedder.parameters():
        p.requires_grad = True
    for p in bagel_model.latent_pos_embed.parameters():
        p.requires_grad = True

    total = sum(p.numel() for p in bagel_model.parameters())
    trainable = sum(p.numel() for p in bagel_model.parameters() if p.requires_grad)
    print(f"Bagel: {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable (before LoRA)")


def build_packed_sequence_gen_vit(
    n_vit_tokens,
    vae_latent,
    tokenizer,
    new_token_ids,
    device,
    timestep_shift=3.0,
):
    n_lat = vae_latent.shape[1]
    bos_id = new_token_ids["bos_token_id"]
    soi_id = new_token_ids["start_of_image"]
    eoi_id = new_token_ids["end_of_image"]

    prompt = "Generate the image from this brain activity:"
    text_ids = tokenizer.encode(prompt)
    n_text = len(text_ids)

    N = n_vit_tokens
    T = n_text
    M = n_lat

    bos_pos = 0
    soi_pos = 1
    vit_start = 2
    vit_end = vit_start + N
    eoi_pos = vit_end
    text_start = eoi_pos + 1
    text_end = text_start + T
    soi_gen_pos = text_end
    lat_start = soi_gen_pos + 1
    lat_end = lat_start + M
    eoi_gen_pos = lat_end

    seq_len = eoi_gen_pos + 1

    packed_text_ids = torch.tensor(
        [bos_id, soi_id, eoi_id] + text_ids + [soi_id, eoi_id],
        device=device,
        dtype=torch.long,
    )
    packed_text_indexes = torch.tensor(
        [bos_pos, soi_pos, eoi_pos] + list(range(text_start, text_end)) + [soi_gen_pos, eoi_gen_pos],
        device=device,
        dtype=torch.long,
    )

    packed_vit_token_indexes = torch.arange(vit_start, vit_end, device=device, dtype=torch.long)

    packed_vae_token_indexes = torch.arange(lat_start, lat_end, device=device, dtype=torch.long)

    packed_latent_position_ids = torch.arange(M, device=device, dtype=torch.long)

    raw_t = torch.randn(1, device=device)
    t_scalar = torch.sigmoid(raw_t)
    t_scalar = timestep_shift * t_scalar / (1 + (timestep_shift - 1) * t_scalar)
    packed_timesteps = t_scalar.expand(M)

    mse_loss_indexes = torch.zeros(seq_len, device=device, dtype=torch.bool)
    mse_loss_indexes[lat_start:lat_end] = True

    packed_position_ids = torch.arange(seq_len, device=device, dtype=torch.long)

    sample_lens = [seq_len]
    split_lens = [seq_len]
    attn_modes = ["full"]

    return {
        "sequence_length": seq_len,
        "packed_text_ids": packed_text_ids,
        "packed_text_indexes": packed_text_indexes,
        "sample_lens": sample_lens,
        "packed_position_ids": packed_position_ids,
        "split_lens": [split_lens],
        "attn_modes": [attn_modes],
        "packed_vit_token_indexes": packed_vit_token_indexes,
        "packed_vae_token_indexes": packed_vae_token_indexes,
        "packed_latent_position_ids": packed_latent_position_ids,
        "packed_timesteps": packed_timesteps,
        "mse_loss_indexes": mse_loss_indexes,
        "vae_latent_clean": vae_latent.squeeze(0),
        "ce_loss_indexes": None,
        "packed_label_ids": None,
    }


def build_packed_sequence_und_vit(
    n_vit_tokens,
    caption,
    tokenizer,
    new_token_ids,
    device,
    max_text_len=128,
):
    bos_id = new_token_ids["bos_token_id"]
    eos_id = new_token_ids["eos_token_id"]
    soi_id = new_token_ids["start_of_image"]
    eoi_id = new_token_ids["end_of_image"]

    prompt = "Describe the visual content of this brain activity:"
    prompt_ids = tokenizer.encode(prompt)
    caption_ids = tokenizer.encode(caption)
    if len(caption_ids) > max_text_len:
        caption_ids = caption_ids[:max_text_len]

    N = n_vit_tokens
    P = len(prompt_ids)
    C = len(caption_ids)

    bos_pos = 0
    soi_pos = 1
    vit_start = 2
    vit_end = vit_start + N
    eoi_pos = vit_end
    prompt_start = eoi_pos + 1
    prompt_end = prompt_start + P
    cap_start = prompt_end
    cap_end = cap_start + C
    eos_pos = cap_end

    seq_len = eos_pos + 1

    packed_text_ids = torch.tensor(
        [bos_id, soi_id, eoi_id] + prompt_ids + caption_ids + [eos_id],
        device=device,
        dtype=torch.long,
    )
    packed_text_indexes = torch.tensor(
        [bos_pos, soi_pos, eoi_pos]
        + list(range(prompt_start, prompt_end))
        + list(range(cap_start, cap_end))
        + [eos_pos],
        device=device,
        dtype=torch.long,
    )

    packed_vit_token_indexes = torch.arange(vit_start, vit_end, device=device, dtype=torch.long)

    ce_loss_indexes = torch.zeros(seq_len, device=device, dtype=torch.bool)

    ce_loss_indexes[prompt_end - 1 : cap_end] = True

    label_ids = caption_ids + [eos_id]
    packed_label_ids = torch.tensor(label_ids, device=device, dtype=torch.long)

    packed_position_ids = torch.arange(seq_len, device=device, dtype=torch.long)

    sample_lens = [seq_len]
    split_lens = [seq_len]
    attn_modes = ["causal"]

    return {
        "sequence_length": seq_len,
        "packed_text_ids": packed_text_ids,
        "packed_text_indexes": packed_text_indexes,
        "sample_lens": sample_lens,
        "packed_position_ids": packed_position_ids,
        "split_lens": [split_lens],
        "attn_modes": [attn_modes],
        "packed_vit_token_indexes": packed_vit_token_indexes,
        "packed_vae_token_indexes": None,
        "packed_latent_position_ids": None,
        "packed_timesteps": None,
        "mse_loss_indexes": None,
        "vae_latent_clean": None,
        "ce_loss_indexes": ce_loss_indexes,
        "packed_label_ids": packed_label_ids,
    }


def forward_step_vit(
    bagel_model,
    fmri_encoder,
    batch,
    tokenizer,
    new_token_ids,
    device,
    brain_vit_pos_ids,
):
    voxels = batch["voxels"].to(device)
    roi_labels = batch["roi_labels"]
    subject_key = batch["subject_key"]
    vae_latents = batch["vae_latent"].to(device)
    captions = batch["caption"]
    tasks = batch["task"]

    B = voxels.shape[0]
    total_loss = torch.tensor(0.0, device=device)
    loss_dict = {"mse": 0.0, "ce": 0.0}

    for i in range(B):
        brain_feats = fmri_encoder(voxels[i : i + 1], roi_labels, subject_key, device)

        brain_feats_1d = brain_feats[0]
        connector_out = bagel_model.connector(brain_feats_1d)
        pos_emb = bagel_model.vit_pos_embed(brain_vit_pos_ids.to(device))
        brain_vit_tokens = connector_out + pos_emb

        N = brain_vit_tokens.shape[0]
        task = tasks[i]

        if task == "gen":
            seq_input = build_packed_sequence_gen_vit(
                N,
                vae_latents[i : i + 1],
                tokenizer,
                new_token_ids,
                device,
                timestep_shift=TIMESTEP_SHIFT,
            )

            seq_len = seq_input["sequence_length"]

            packed_text_emb = get_embed_tokens(bagel_model)(seq_input["packed_text_ids"])
            packed_sequence = packed_text_emb.new_zeros(seq_len, bagel_model.hidden_size)
            packed_sequence[seq_input["packed_text_indexes"]] = packed_text_emb

            packed_sequence[seq_input["packed_vit_token_indexes"]] = brain_vit_tokens.to(
                packed_text_emb.dtype
            )

            vae_lat = seq_input["vae_latent_clean"].to(device, dtype=packed_text_emb.dtype)
            noise = torch.randn_like(vae_lat)
            t = seq_input["packed_timesteps"].to(device, dtype=packed_text_emb.dtype)
            noisy_lat = (1 - t[:, None]) * vae_lat + t[:, None] * noise
            t_emb = bagel_model.time_embedder(t)
            pos_emb_lat = bagel_model.latent_pos_embed(seq_input["packed_latent_position_ids"])
            packed_lat = bagel_model.vae2llm(noisy_lat) + t_emb + pos_emb_lat
            packed_sequence[seq_input["packed_vae_token_indexes"]] = packed_lat

            extra_inputs = {}
            if bagel_model.use_moe:
                und_indexes = torch.cat(
                    [
                        seq_input["packed_text_indexes"],
                        seq_input["packed_vit_token_indexes"],
                    ],
                    dim=0,
                )
                extra_inputs.update(
                    packed_und_token_indexes=und_indexes,
                    packed_gen_token_indexes=seq_input["packed_vae_token_indexes"],
                )

            nested_masks = [torch.zeros(seq_len, seq_len, device=device, dtype=packed_text_emb.dtype)]

            last_hidden = bagel_model.language_model(
                packed_sequence=packed_sequence,
                sample_lens=seq_input["sample_lens"],
                attention_mask=nested_masks,
                packed_position_ids=seq_input["packed_position_ids"],
                **extra_inputs,
            )

            mse_mask = seq_input["mse_loss_indexes"]
            pred_lat = bagel_model.llm2vae(last_hidden[mse_mask])
            target = noise - vae_lat
            has_t = t > 0
            if has_t.any():
                mse_loss = F.mse_loss(pred_lat[has_t], target[has_t])
            else:
                mse_loss = F.mse_loss(pred_lat, target)

            total_loss = total_loss + LAMBDA_GEN * mse_loss
            loss_dict["mse"] += mse_loss.item()

        else:
            seq_input = build_packed_sequence_und_vit(
                N,
                captions[i],
                tokenizer,
                new_token_ids,
                device,
                max_text_len=MAX_TEXT_LEN,
            )

            seq_len = seq_input["sequence_length"]

            packed_text_emb = get_embed_tokens(bagel_model)(seq_input["packed_text_ids"])
            packed_sequence = packed_text_emb.new_zeros(seq_len, bagel_model.hidden_size)
            packed_sequence[seq_input["packed_text_indexes"]] = packed_text_emb

            packed_sequence[seq_input["packed_vit_token_indexes"]] = brain_vit_tokens.to(
                packed_text_emb.dtype
            )

            extra_inputs = {}
            if bagel_model.use_moe:
                und_indexes = torch.cat(
                    [
                        seq_input["packed_text_indexes"],
                        seq_input["packed_vit_token_indexes"],
                    ],
                    dim=0,
                )
                extra_inputs.update(
                    packed_und_token_indexes=und_indexes,
                    packed_gen_token_indexes=None,
                )

            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=packed_text_emb.dtype),
                diagonal=1,
            )
            nested_masks = [causal_mask]

            last_hidden = bagel_model.language_model(
                packed_sequence=packed_sequence,
                sample_lens=seq_input["sample_lens"],
                attention_mask=nested_masks,
                packed_position_ids=seq_input["packed_position_ids"],
                **extra_inputs,
            )

            ce_mask = seq_input["ce_loss_indexes"]
            if ce_mask is not None and ce_mask.any():
                ce_preds = bagel_model.language_model.lm_head(last_hidden[ce_mask])
                ce_loss = F.cross_entropy(ce_preds, seq_input["packed_label_ids"])
                total_loss = total_loss + LAMBDA_TEXT * ce_loss
                loss_dict["ce"] += ce_loss.item()

    total_loss = total_loss / B
    loss_dict = {k: v / B for k, v in loss_dict.items()}
    return total_loss, loss_dict
