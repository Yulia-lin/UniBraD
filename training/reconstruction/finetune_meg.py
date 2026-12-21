from __future__ import annotations

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


from unified_model.config import RECONSTRUCTION_DEPENDENCIES
from unified_model.training.reconstruction.settings import (
    BAGEL_MODEL_PATH,
    BATCH_SIZE,
    EEG_MEG_DROPOUT,
    EEG_MEG_FUSION_HIDDEN,
    GRAD_ACCUM_STEPS,
    INPUTS,
    LAMBDA_GEN,
    LAMBDA_TEXT,
    LEARNING_RATE,
    LOG_EVERY_STEPS,
    MAX_STEPS,
    MAX_TEXT_LEN,
    NUM_WORKERS,
    OUTPUTS,
    PRETRAINING_DATA,
    RANDOM_SEED,
    SAVE_EVERY_STEPS,
    SIGLIP_DIM,
    STAGE1_EPOCHS,
    STAGE2_EPOCHS,
    TASK_MIX_RATIO,
    TIMESTEP_SHIFT,
    VAE_LATENTS_DIR,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from unified_model.modeling.reconstruction.eeg_meg_bagel_adapter import EEGMEGRetrievalModel
from unified_model.modeling.reconstruction.fmri_bagel_adapter_vit import compute_brain_vit_position_ids


from unified_model.data.reconstruction.meg_dataset import MEGBagelGenerationDataset, collate_fn, worker_init_fn
from unified_model.training.reconstruction.bagel_steps import (
    load_bagel_model,
    freeze_bagel_components,
    apply_lora,
    get_embed_tokens,
    set_seed,
)
from unified_model.training.reconstruction.bagel_steps import build_packed_sequence_gen_vit, build_packed_sequence_und_vit


DEFAULT_MEG_CKPT = str(RECONSTRUCTION_DEPENDENCIES["meg"])
DEFAULT_TARGET_NPZ = str(INPUTS / "eeg_meg_targets" / "meg_siglip_targets.npz")
DEFAULT_SPLIT_JSON = str(INPUTS / "eeg_meg_targets" / "meg_siglip_official_train_splits.json")
DEFAULT_MEG_BAGEL_CKPT_DIR = os.path.join(OUTPUTS, "bagel_checkpoints_meg_image_only_siglip")


class MEGBagelEncoder(torch.nn.Module):
    def __init__(self, retrieval_ckpt: str, n_tokens: int, device):
        super().__init__()
        ckpt = torch.load(retrieval_ckpt, map_location="cpu", weights_only=False)
        adapter_type = ckpt.get("adapter_type", "shallow_siglip")
        modality = ckpt.get("modality", "meg")
        ckpt_n_tokens = int(ckpt.get("n_tokens", n_tokens))
        if adapter_type != "shallow_siglip":
            raise ValueError(f"Expected shallow_siglip checkpoint, got {adapter_type!r}.")
        if modality not in ("meg", "both"):
            raise ValueError(f"Expected a MEG-compatible checkpoint, got modality={modality!r}.")

        self.retrieval = EEGMEGRetrievalModel(
            eeg_dim=int(ckpt["eeg_dim"]),
            meg_dim=int(ckpt["meg_dim"]),
            adapter_type=adapter_type,
            retrieval_dim=int(ckpt.get("target_dim", SIGLIP_DIM)),
            siglip_dim=SIGLIP_DIM,
            n_tokens=ckpt_n_tokens,
            fusion_hidden=EEG_MEG_FUSION_HIDDEN,
            dropout=EEG_MEG_DROPOUT,
        )
        self.retrieval.load_state_dict(ckpt["model_state_dict"], strict=True)

        for p in self.retrieval.parameters():
            p.requires_grad = False
        for p in self.retrieval.adapter.token_expand.parameters():
            p.requires_grad = True

        self.n_tokens = ckpt_n_tokens
        self.to(device)

    def forward(self, meg_x):
        out = self.retrieval.adapter(eeg_x=None, meg_x=meg_x)
        return out["tokens"]


def forward_step_meg(bagel_model, meg_encoder, batch, tokenizer, new_token_ids, device, brain_vit_pos_ids):
    meg = batch["meg"].to(device)
    vae_latents = batch["vae_latent"].to(device)
    captions = batch["caption"]
    tasks = batch["task"]

    total_loss = torch.tensor(0.0, device=device)
    loss_dict = {"mse": 0.0, "ce": 0.0}

    for i in range(meg.shape[0]):
        brain_feats = meg_encoder(meg[i : i + 1])[0]
        connector_out = bagel_model.connector(brain_feats)
        pos_emb = bagel_model.vit_pos_embed(brain_vit_pos_ids.to(device))
        brain_vit_tokens = connector_out + pos_emb
        n_tokens = brain_vit_tokens.shape[0]

        if tasks[i] == "gen":
            seq_input = build_packed_sequence_gen_vit(
                n_tokens,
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
            packed_lat = (
                bagel_model.vae2llm(noisy_lat)
                + bagel_model.time_embedder(t)
                + bagel_model.latent_pos_embed(seq_input["packed_latent_position_ids"])
            )
            packed_sequence[seq_input["packed_vae_token_indexes"]] = packed_lat

            extra_inputs = {}
            if bagel_model.use_moe:
                extra_inputs.update(
                    packed_und_token_indexes=torch.cat(
                        [seq_input["packed_text_indexes"], seq_input["packed_vit_token_indexes"]],
                        dim=0,
                    ),
                    packed_gen_token_indexes=seq_input["packed_vae_token_indexes"],
                )
            last_hidden = bagel_model.language_model(
                packed_sequence=packed_sequence,
                sample_lens=seq_input["sample_lens"],
                attention_mask=[torch.zeros(seq_len, seq_len, device=device, dtype=packed_text_emb.dtype)],
                packed_position_ids=seq_input["packed_position_ids"],
                **extra_inputs,
            )
            mse_mask = seq_input["mse_loss_indexes"]
            pred_lat = bagel_model.llm2vae(last_hidden[mse_mask])
            target = noise - vae_lat
            mse_loss = F.mse_loss(pred_lat, target)
            total_loss = total_loss + LAMBDA_GEN * mse_loss
            loss_dict["mse"] += mse_loss.item()
        else:
            seq_input = build_packed_sequence_und_vit(
                n_tokens,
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
                extra_inputs.update(
                    packed_und_token_indexes=torch.cat(
                        [seq_input["packed_text_indexes"], seq_input["packed_vit_token_indexes"]],
                        dim=0,
                    ),
                    packed_gen_token_indexes=None,
                )
            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=packed_text_emb.dtype),
                diagonal=1,
            )
            last_hidden = bagel_model.language_model(
                packed_sequence=packed_sequence,
                sample_lens=seq_input["sample_lens"],
                attention_mask=[causal_mask],
                packed_position_ids=seq_input["packed_position_ids"],
                **extra_inputs,
            )
            ce_mask = seq_input["ce_loss_indexes"]
            if ce_mask is not None and ce_mask.any():
                ce_preds = bagel_model.language_model.lm_head(last_hidden[ce_mask])
                ce_loss = F.cross_entropy(ce_preds, seq_input["packed_label_ids"])
                total_loss = total_loss + LAMBDA_TEXT * ce_loss
                loss_dict["ce"] += ce_loss.item()

    total_loss = total_loss / meg.shape[0]
    loss_dict = {k: v / meg.shape[0] for k, v in loss_dict.items()}
    return total_loss, loss_dict


def save_checkpoint(path, bagel_model, meg_encoder, optimizer, scheduler, epoch, step, args):
    lora_state = {
        k: v.cpu()
        for k, v in bagel_model.state_dict().items()
        if "lora" in k or "vae2llm" in k or "llm2vae" in k or "time_embedder" in k or "latent_pos_embed" in k
    }
    meg_state = {k: v.cpu() for k, v in meg_encoder.state_dict().items()}
    ckpt = {
        "epoch": epoch,
        "step": step,
        "global_step": step,
        "encoder_type": "meg_shallow_siglip",
        "meg_retrieval_ckpt": args.meg_ckpt,
        "lora_state_dict": lora_state,
        "bagel_model_state_dict": lora_state,
        "meg_encoder_state_dict": meg_state,
        "n_tokens": args.n_tokens,
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(ckpt, path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--meg_ckpt", type=str, default=DEFAULT_MEG_CKPT)
    p.add_argument("--target_npz", type=str, default=DEFAULT_TARGET_NPZ)
    p.add_argument("--split_json", type=str, default=DEFAULT_SPLIT_JSON)
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--ckpt_dir", type=str, default=DEFAULT_MEG_BAGEL_CKPT_DIR)
    p.add_argument("--n_tokens", type=int, default=16)
    p.add_argument("--epochs", type=int, default=STAGE1_EPOCHS + STAGE2_EPOCHS)
    p.add_argument("--max_steps", type=int, default=MAX_STEPS)
    p.add_argument(
        "--meg_lr_multiplier",
        type=float,
        default=1.0,
        help="LR multiplier for retrieval-trained MEG token_expand.",
    )
    p.add_argument(
        "--freeze_meg_token_expand",
        action="store_true",
        help="Keep the retrieval-trained MEG token_expand frozen during BAGEL fine-tuning.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(RANDOM_SEED)
    device = torch.device(args.device)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    print("=" * 60)
    print("MEG -> BAGEL fine-tune [shallow_siglip connector route]")
    print(f"Device:       {args.device}")
    print(f"MEG ckpt:     {args.meg_ckpt}")
    print(f"Checkpoint:   {args.ckpt_dir}")
    print("=" * 60)

    print("\n[1/4] Loading MEG BAGEL dataset...")
    dataset = MEGBagelGenerationDataset(
        target_npz=args.target_npz,
        split_json=args.split_json,
        split=args.split,
        vae_latents_h5=os.path.join(VAE_LATENTS_DIR, "things_vae_latents.h5"),
        vae_stim2idx_json=os.path.join(VAE_LATENTS_DIR, "things_stim2idx.json"),
        captions_json=os.path.join(PRETRAINING_DATA, "captions/things_captions.json"),
        task_mix_ratio=TASK_MIX_RATIO,
    )
    print(f"Dataset: {len(dataset)} MEG concepts with VAE latents/captions")

    print("\n[2/4] Loading Bagel...")

    bagel_model, _, tokenizer, new_token_ids, _ = load_bagel_model(BAGEL_MODEL_PATH, device)
    freeze_bagel_components(bagel_model)
    bagel_model = apply_lora(bagel_model)

    print("\n[3/4] Loading MEG shallow_siglip adapter...")
    meg_encoder = MEGBagelEncoder(args.meg_ckpt, args.n_tokens, device)
    if args.freeze_meg_token_expand:
        for p in meg_encoder.retrieval.adapter.token_expand.parameters():
            p.requires_grad = False

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )

    print("\n[4/4] Training...")
    meg_params = [p for p in meg_encoder.parameters() if p.requires_grad]
    bagel_params = [p for p in bagel_model.parameters() if p.requires_grad]
    trainable_params = [
        {"params": meg_params, "lr": LEARNING_RATE * args.meg_lr_multiplier, "name": "meg_token_expand"},
        {"params": bagel_params, "lr": LEARNING_RATE, "name": "bagel_lora"},
    ]
    print(
        f"Trainable MEG params: {sum(p.numel() for p in meg_params):,}  lr={LEARNING_RATE * args.meg_lr_multiplier:.2e}"
    )
    print(f"Trainable BAGEL params: {sum(p.numel() for p in bagel_params):,}  lr={LEARNING_RATE:.2e}")
    optimizer = torch.optim.AdamW(trainable_params, weight_decay=WEIGHT_DECAY)

    total_steps = min(len(loader) * args.epochs // GRAD_ACCUM_STEPS, args.max_steps)
    warmup_steps = min(WARMUP_STEPS, max(1, total_steps // 10))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    brain_vit_pos_ids = compute_brain_vit_position_ids(max_num_patches_per_side=70).to(device)

    global_step = 0
    best_loss = float("inf")
    history = []
    log_losses = {"mse": 0.0, "ce": 0.0, "total": 0.0}
    optimizer.zero_grad()
    bagel_model.train()
    meg_encoder.train()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_batches = 0
        pbar = tqdm(loader, desc=f"meg_train Epoch {epoch + 1}/{args.epochs}")
        for batch_idx, batch in enumerate(pbar):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, loss_dict = forward_step_meg(
                    bagel_model, meg_encoder, batch, tokenizer, new_token_ids, device, brain_vit_pos_ids
                )
                loss = loss / GRAD_ACCUM_STEPS

            loss.backward()
            log_losses["mse"] += loss_dict["mse"]
            log_losses["ce"] += loss_dict["ce"]
            log_losses["total"] += loss.item() * GRAD_ACCUM_STEPS
            epoch_loss += loss.item() * GRAD_ACCUM_STEPS
            epoch_batches += 1

            if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in meg_encoder.parameters() if p.requires_grad]
                    + [p for p in bagel_model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % LOG_EVERY_STEPS == 0:
                    avg = {k: v / LOG_EVERY_STEPS for k, v in log_losses.items()}
                    pbar.set_postfix(
                        loss=f"{avg['total']:.4f}",
                        mse=f"{avg['mse']:.4f}",
                        ce=f"{avg['ce']:.4f}",
                        lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                        step=global_step,
                    )
                    log_losses = {"mse": 0.0, "ce": 0.0, "total": 0.0}

                if global_step % SAVE_EVERY_STEPS == 0:
                    path = os.path.join(args.ckpt_dir, f"meg_train_step_{global_step}.pt")
                    save_checkpoint(
                        path, bagel_model, meg_encoder, optimizer, scheduler, epoch, global_step, args
                    )
                    print(f"\nSaved: {path}")

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        avg_epoch_loss = epoch_loss / max(epoch_batches, 1)
        print(f"\nmeg_train Epoch {epoch + 1}/{args.epochs} - avg loss: {avg_epoch_loss:.4f}")
        history.append(
            {
                "epoch": epoch + 1,
                "avg_loss": float(avg_epoch_loss),
                "global_step": int(global_step),
                "meg_lr": float(optimizer.param_groups[0]["lr"]),
                "bagel_lr": float(optimizer.param_groups[1]["lr"]),
                "meg_lr_multiplier": float(args.meg_lr_multiplier),
                "freeze_meg_token_expand": bool(args.freeze_meg_token_expand),
            }
        )
        with open(os.path.join(args.ckpt_dir, "train_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            path = os.path.join(args.ckpt_dir, "meg_train_best.pt")
            save_checkpoint(path, bagel_model, meg_encoder, optimizer, scheduler, epoch, global_step, args)
            print(f"New best: {best_loss:.4f} -> {path}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_path = os.path.join(args.ckpt_dir, "final.pt")
    save_checkpoint(final_path, bagel_model, meg_encoder, None, None, -1, global_step, args)
    dataset.close()
    print(f"\nDone. Final checkpoint: {final_path}")
    print(f"Total optimizer steps: {global_step}")


if __name__ == "__main__":
    main()
