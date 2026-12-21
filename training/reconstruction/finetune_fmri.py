import os
import math
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


from unified_model.config import RECONSTRUCTION_DEPENDENCIES
from unified_model.training.reconstruction.settings import (
    BAGEL_MODEL_PATH,
    BATCH_SIZE,
    DATASET_LOSS_WEIGHTS,
    DEVICE,
    EEG_MEG_DROPOUT,
    EEG_MEG_FUSION_HIDDEN,
    FMRI_ENCODER_CKPT,
    GRAD_ACCUM_STEPS,
    LEARNING_RATE,
    LOG_EVERY_STEPS,
    MAX_STEPS,
    NUM_WORKERS,
    OUTPUTS,
    PER_DATASET_DIR,
    PRETRAINING_DATA,
    RANDOM_SEED,
    RIDGE_OUT_DIM,
    SAVE_EVERY_STEPS,
    SIGLIP_DIM,
    STAGE1_EPOCHS,
    STAGE2_EPOCHS,
    TASK_MIX_RATIO,
    VAE_LATENTS_DIR,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from unified_model.modeling.reconstruction.fmri_bagel_adapter import (
    load_fmri_encoder,
    build_subject_roi_info_from_h5,
)
from unified_model.modeling.reconstruction.fmri_bagel_adapter_vit import (
    BrainVitEncoder,
    compute_brain_vit_position_ids,
    BRAIN_VIT_N_TOKENS,
)
from unified_model.modeling.reconstruction.fmri_shallow_siglip_adapter import FMRIShallowSigLIPEncoder


from unified_model.data.reconstruction.fmri_dataset import (
    MultiFmriBagelDataset,
    MultiCaptionLoader,
    MultiSubjectBatchSampler,
    collate_fn,
    worker_init_fn,
)
from unified_model.training.reconstruction.bagel_steps import load_bagel_model, freeze_bagel_components, apply_lora, set_seed
from unified_model.training.reconstruction.bagel_steps import forward_step_vit


DEVICE = "cuda:0"


def build_run_configs():
    fmri = os.path.join(PER_DATASET_DIR, "things.h5")
    config = {
        "name": "things",
        "fmri_h5": fmri,
        "vae_latents_h5": os.path.join(VAE_LATENTS_DIR, "things_vae_latents.h5"),
        "vae_stim2idx": os.path.join(VAE_LATENTS_DIR, "things_stim2idx.json"),
        "split_source": "trial_type",
    }
    return ["things"], [config], {"things": fmri}


def parse_subject_list(value):
    if value is None:
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    return set(items) if items else None


def _subject_selected(ds_name, subj_name, subject_set):
    if subject_set is None:
        return True
    return subj_name in subject_set or f"{ds_name}/{subj_name}" in subject_set


def apply_subject_filter(dataset, include_subjects=None, exclude_subjects=None):
    old_n = len(dataset.index_map)
    new_index_map = []
    kept_subject_meta = {}

    for ds_name, subj_name, trial_idx in dataset.index_map:
        if include_subjects is not None and not _subject_selected(ds_name, subj_name, include_subjects):
            continue
        if exclude_subjects is not None and _subject_selected(ds_name, subj_name, exclude_subjects):
            continue
        new_index_map.append((ds_name, subj_name, trial_idx))
        kept_subject_meta[(ds_name, subj_name)] = dataset.subject_meta[(ds_name, subj_name)]

    dataset.index_map = new_index_map
    dataset.subject_meta = kept_subject_meta
    kept_subjects = sorted(f"{ds}/{subj}" for ds, subj in kept_subject_meta)
    print(
        f"  Subject filter applied: {old_n} -> {len(dataset.index_map)} trials, {len(kept_subjects)} subjects"
    )
    if kept_subjects:
        print(f"  Kept subjects: {', '.join(kept_subjects)}")
    if len(dataset.index_map) == 0:
        raise RuntimeError("Subject filtering removed all samples.")
    return dataset


def save_checkpoint(
    path,
    bagel_model,
    fmri_encoder,
    optimizer,
    scheduler,
    epoch,
    step,
    phase1b_ckpt_path,
    encoder_type="brain_vit_frozen_mixer",
):
    lora_state = {
        k: v.cpu()
        for k, v in bagel_model.state_dict().items()
        if "lora" in k or "vae2llm" in k or "llm2vae" in k or "time_embedder" in k or "latent_pos_embed" in k
    }

    excluded = ("ridge", "mlp")
    if encoder_type == "brain_vit_frozen_mixer":
        excluded = excluded + ("brain_mixer",)
    fmri_state = {
        k: v.cpu() for k, v in fmri_encoder.state_dict().items() if not any(part in k for part in excluded)
    }
    ckpt = {
        "epoch": epoch,
        "step": step,
        "global_step": step,
        "encoder_type": encoder_type,
        "phase1b_ckpt": phase1b_ckpt_path,
        "lora_state_dict": lora_state,
        "fmri_encoder_state_dict": fmri_state,
        "bagel_model_state_dict": lora_state,
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(ckpt, path)


def load_frozen_frontend_from_ckpt(fmri_encoder, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if "ridge_state_dict" in ckpt:
        missing, unexpected = fmri_encoder.ridge.load_state_dict(ckpt["ridge_state_dict"], strict=False)
        if missing:
            print(f"    ridge missing keys: {len(missing)}")
        if unexpected:
            print(f"    ridge unexpected keys: {len(unexpected)}")
        print(f"  ridge loaded from: {ckpt_path}")

    if "shallow_adapter_state_dict" in ckpt:
        if not hasattr(fmri_encoder, "adapter"):
            raise TypeError("Stage-1 checkpoint is shallow, but fMRI encoder has no adapter.")
        missing, unexpected = fmri_encoder.adapter.load_state_dict(
            ckpt["shallow_adapter_state_dict"], strict=True
        )
        if missing:
            print(f"    shallow adapter missing keys: {missing}")
        if unexpected:
            print(f"    shallow adapter unexpected keys: {unexpected}")
        print(
            f"  shallow adapter loaded from: {ckpt_path}  "
            f"(val_cos={ckpt.get('val_cos', '?')}, train_ridge={ckpt.get('train_ridge', False)})"
        )
    else:
        if "brain_mixer_state_dict" not in ckpt:
            raise KeyError(f"No brain_mixer_state_dict or shallow_adapter_state_dict found in {ckpt_path}")
        missing, unexpected = fmri_encoder.brain_mixer.load_state_dict(
            ckpt["brain_mixer_state_dict"], strict=True
        )
        if missing:
            print(f"    brain_mixer missing keys: {missing}")
        if unexpected:
            print(f"    brain_mixer unexpected keys: {unexpected}")
        print(
            f"  brain_mixer loaded from: {ckpt_path}  "
            f"(val_cos={ckpt.get('val_cos', '?')}, train_ridge={ckpt.get('train_ridge', False)})"
        )
    return ckpt


def build_dataloader(dataset, batch_size, seed, temperature=None, dataset_filter=None):
    sampler = MultiSubjectBatchSampler(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        temperature=temperature,
        dataset_filter=dataset_filter,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    ), sampler


def train_stage(
    stage_name,
    bagel_model,
    fmri_encoder,
    dataset,
    tokenizer,
    new_token_ids,
    device,
    brain_vit_pos_ids,
    n_epochs,
    lr_factor,
    temperature,
    dataset_filter,
    ckpt_dir,
    phase1b_ckpt_path,
    global_step=0,
    max_steps=0,
    resume_ckpt=None,
):
    dataloader, sampler = build_dataloader(
        dataset,
        BATCH_SIZE,
        RANDOM_SEED,
        temperature=temperature,
        dataset_filter=dataset_filter,
    )
    n_batches = len(sampler)
    if n_batches == 0:
        print(f"  {stage_name}: No batches, skipping.")
        return global_step

    base_lr = LEARNING_RATE * lr_factor

    trainable_params = []
    encoder_type = getattr(fmri_encoder, "checkpoint_encoder_type", "brain_vit_frozen_mixer")
    brain_mixer = getattr(fmri_encoder, "brain_mixer", None)

    if brain_mixer is not None:
        mixer_params = [p for p in brain_mixer.parameters() if p.requires_grad]
        if mixer_params:
            trainable_params.append({"params": mixer_params, "lr": base_lr * 10, "name": "brain_mixer"})

    expand_params = [p for p in fmri_encoder.token_expand.parameters() if p.requires_grad]
    if expand_params:
        trainable_params.append({"params": expand_params, "lr": base_lr * 10, "name": "token_expand"})

    if fmri_encoder.dataset_adapters is not None:
        ds_params = []
        for ds_name, ds_adapter in fmri_encoder.dataset_adapters.items():
            if dataset_filter is None or ds_name in dataset_filter:
                ds_params.extend([p for p in ds_adapter.parameters() if p.requires_grad])
        if ds_params:
            trainable_params.append({"params": ds_params, "lr": base_lr * 10, "name": "dataset_adapters"})

    lora_params = [p for p in bagel_model.parameters() if p.requires_grad]
    if lora_params:
        trainable_params.append({"params": lora_params, "lr": base_lr, "name": "bagel_lora"})

    optimizer = torch.optim.AdamW(trainable_params, weight_decay=WEIGHT_DECAY)

    total_steps = n_batches * n_epochs // GRAD_ACCUM_STEPS
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
        if global_step >= max_steps:
            print(
                f"  {stage_name}: global_step={global_step} already reached max_steps={max_steps}, skipping."
            )
            return global_step
        remaining_steps = max_steps - global_step
    else:
        remaining_steps = total_steps
    warmup_steps = min(WARMUP_STEPS, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if resume_ckpt is not None:
        opt_state = resume_ckpt.get("optimizer_state_dict")
        sched_state = resume_ckpt.get("scheduler_state_dict")
        if opt_state:
            optimizer.load_state_dict(opt_state)
            print("  optimizer state restored.")
        if sched_state:
            scheduler.load_state_dict(sched_state)
            print("  scheduler state restored.")

    n_mixer = sum(p.numel() for p in brain_mixer.parameters()) if brain_mixer is not None else 0
    n_expand = sum(p.numel() for p in fmri_encoder.token_expand.parameters())
    n_mixer_trainable = (
        sum(p.numel() for p in brain_mixer.parameters() if p.requires_grad) if brain_mixer is not None else 0
    )
    n_adapter = (
        sum(p.numel() for p in fmri_encoder.adapter.parameters()) if hasattr(fmri_encoder, "adapter") else 0
    )
    n_adapter_trainable = (
        sum(p.numel() for p in fmri_encoder.adapter.parameters() if p.requires_grad)
        if hasattr(fmri_encoder, "adapter")
        else 0
    )
    print(f"\n{'=' * 60}")
    print(f"{stage_name}: {n_epochs} epochs, {n_batches} batches/epoch, LR={base_lr:.1e}")
    print(f"  brain_vit_pos_ids: {brain_vit_pos_ids.tolist()}")
    print(f"  n_vit_tokens: {fmri_encoder.n_tokens}")
    print(f"  Total optimizer steps: {total_steps},  Remaining: {remaining_steps},  Warmup: {warmup_steps}")
    if brain_mixer is not None:
        print(f"  brain_mixer: {n_mixer / 1e6:.2f}M params  ({n_mixer_trainable} trainable — FROZEN)")
    if n_adapter:
        print(f"  shallow_adapter: {n_adapter / 1e6:.2f}M params  ({n_adapter_trainable} trainable)")
    print(f"  token_expand: {n_expand / 1e6:.2f}M params  (trainable)")
    print(f"{'=' * 60}")

    bagel_model.train()
    fmri_encoder.train()
    fmri_encoder.ridge.eval()
    fmri_encoder.mlp.eval()
    if brain_mixer is not None:
        brain_mixer.eval()
    if hasattr(fmri_encoder, "adapter"):
        fmri_encoder.adapter.eval()

    stage_step = 0
    best_loss = float("inf")
    log_losses = {"mse": 0.0, "ce": 0.0, "total": 0.0}

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(dataloader, desc=f"{stage_name} Epoch {epoch + 1}/{n_epochs}")
        for batch_idx, batch in enumerate(pbar):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, loss_dict = forward_step_vit(
                    bagel_model,
                    fmri_encoder,
                    batch,
                    tokenizer,
                    new_token_ids,
                    device,
                    brain_vit_pos_ids,
                )
                ds_name = batch["subject_key"].split("/")[0]
                ds_weight = DATASET_LOSS_WEIGHTS.get(ds_name, 1.0)
                loss = loss * ds_weight / GRAD_ACCUM_STEPS

            loss.backward()

            log_losses["mse"] += loss_dict["mse"]
            log_losses["ce"] += loss_dict["ce"]
            log_losses["total"] += loss.item() * GRAD_ACCUM_STEPS

            if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(
                    list(fmri_encoder.parameters()) + list(bagel_model.parameters()),
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                stage_step += 1

                if global_step % LOG_EVERY_STEPS == 0:
                    avg = {k: v / LOG_EVERY_STEPS for k, v in log_losses.items()}
                    lr = optimizer.param_groups[0]["lr"]
                    pbar.set_postfix(
                        loss=f"{avg['total']:.4f}",
                        mse=f"{avg['mse']:.4f}",
                        ce=f"{avg['ce']:.4f}",
                        lr=f"{lr:.2e}",
                        step=global_step,
                        ds=ds_name,
                    )
                    log_losses = {"mse": 0.0, "ce": 0.0, "total": 0.0}

                if global_step % SAVE_EVERY_STEPS == 0:
                    p = os.path.join(ckpt_dir, f"{stage_name}_step_{global_step}.pt")
                    save_checkpoint(
                        p,
                        bagel_model,
                        fmri_encoder,
                        optimizer,
                        scheduler,
                        epoch,
                        global_step,
                        phase1b_ckpt_path,
                        encoder_type=encoder_type,
                    )
                    print(f"\nSaved: {p}")

                if max_steps > 0 and global_step >= max_steps:
                    print(f"\nReached max_steps={max_steps} for {stage_name}.")
                    break

            epoch_loss += loss.item() * GRAD_ACCUM_STEPS
            epoch_steps += 1

        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        print(f"\n{stage_name} Epoch {epoch + 1}/{n_epochs} — avg loss: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            p = os.path.join(ckpt_dir, f"{stage_name}_best.pt")
            save_checkpoint(
                p,
                bagel_model,
                fmri_encoder,
                optimizer,
                scheduler,
                epoch,
                global_step,
                phase1b_ckpt_path,
                encoder_type=encoder_type,
            )
            print(f"New best: {best_loss:.4f}  →  {p}")

        if max_steps > 0 and global_step >= max_steps:
            break

    return global_step


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max_steps", type=int, default=MAX_STEPS)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--device", type=str, default=DEVICE)
    p.add_argument("--dataset", type=str, default="things", choices=["things"])
    p.add_argument("--encoder_ckpt", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument(
        "--phase1b_ckpt", type=str, default=None, help="Phase 1b SigLIP checkpoint to load brain_mixer from"
    )
    p.add_argument(
        "--encoder_type",
        type=str,
        default="brain_mixer",
        choices=["brain_mixer", "shallow_siglip"],
        help="fMRI stage-1 front-end to use before BAGEL connector.",
    )
    p.add_argument("--brain_n_blocks", type=int, default=4)
    p.add_argument("--brain_hidden", type=int, default=1152)
    p.add_argument("--n_tokens", type=int, default=BRAIN_VIT_N_TOKENS)
    p.add_argument(
        "--holdout_subject", type=str, default=None, help="Leave one subject out during training, e.g. subj08"
    )
    p.add_argument(
        "--train_subjects",
        type=str,
        default=None,
        help="Comma-separated subject names to include in training",
    )
    p.add_argument(
        "--exclude_subjects",
        type=str,
        default=None,
        help="Comma-separated subject names to exclude from training",
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(RANDOM_SEED)
    device = torch.device(args.device)
    dataset_names, dataset_configs, h5_paths = build_run_configs()
    ckpt_dir = args.ckpt_dir or (OUTPUTS / "finetune" / "fmri")
    enc_ckpt = args.encoder_ckpt or FMRI_ENCODER_CKPT
    p1b_ckpt = args.phase1b_ckpt or str(RECONSTRUCTION_DEPENDENCIES["fmri"])
    os.makedirs(ckpt_dir, exist_ok=True)

    include_subjects = parse_subject_list(args.train_subjects)
    exclude_subjects = parse_subject_list(args.exclude_subjects)
    if args.holdout_subject:
        exclude_subjects = set() if exclude_subjects is None else set(exclude_subjects)
        exclude_subjects.add(args.holdout_subject)

    brain_vit_pos_ids = compute_brain_vit_position_ids(max_num_patches_per_side=70).to(device)
    checkpoint_encoder_type = (
        "fmri_shallow_siglip" if args.encoder_type == "shallow_siglip" else "brain_vit_frozen_mixer"
    )

    print("=" * 60)
    print("fMRI → Bagel-7B-MoT")
    print(f"  encoder_type: {checkpoint_encoder_type}")
    print(f"  front-end:    pretrained stage1, FROZEN")
    print(f"  trainable:   token_expand + dataset_adapters + Bagel LoRA")
    print(f"  n_vit_tokens: {args.n_tokens}  (4×4 virtual 56×56 image)")
    print("=" * 60)
    print(f"Datasets:        {dataset_names}")
    print(f"Device:          {args.device}")
    print(f"Encoder ckpt:    {enc_ckpt}")
    print(f"Phase 1b ckpt:   {p1b_ckpt}")
    print(f"Checkpoint dir:  {ckpt_dir}")
    if include_subjects is not None:
        print(f"Train subjects:  {sorted(include_subjects)}")
    if exclude_subjects is not None:
        print(f"Excluded subj:   {sorted(exclude_subjects)}")

    print("\n[1/5] Loading Bagel model...")
    bagel_model, vae_model, tokenizer, new_token_ids, bagel_config = load_bagel_model(
        BAGEL_MODEL_PATH, device
    )

    print("\n[2/5] Freezing Bagel components and applying LoRA...")
    freeze_bagel_components(bagel_model)
    bagel_model = apply_lora(bagel_model)

    print(f"\n[3/5] Building fMRI encoder (n_tokens={args.n_tokens})...")
    subject_roi_info = build_subject_roi_info_from_h5(h5_paths)
    fmri_model = load_fmri_encoder(enc_ckpt, subject_roi_info, device="cpu")

    if args.encoder_type == "shallow_siglip":
        fmri_encoder = FMRIShallowSigLIPEncoder(
            fmri_model,
            dataset_names=dataset_names,
            ridge_dim=RIDGE_OUT_DIM,
            siglip_dim=SIGLIP_DIM,
            n_tokens=args.n_tokens,
            fusion_hidden=EEG_MEG_FUSION_HIDDEN,
            dropout=EEG_MEG_DROPOUT,
            freeze_ridge=True,
        ).to(device)
    else:
        fmri_encoder = BrainVitEncoder(
            fmri_model,
            dataset_names=dataset_names,
            ridge_dim=RIDGE_OUT_DIM,
            siglip_dim=SIGLIP_DIM,
            n_tokens=args.n_tokens,
            brain_hidden_dim=args.brain_hidden,
            brain_n_blocks=args.brain_n_blocks,
        ).to(device)
    fmri_encoder.checkpoint_encoder_type = checkpoint_encoder_type

    print(f"\n  Loading frozen front-end from: {p1b_ckpt}")
    p1b = load_frozen_frontend_from_ckpt(fmri_encoder, p1b_ckpt)

    if hasattr(fmri_encoder, "brain_mixer"):
        for param in fmri_encoder.brain_mixer.parameters():
            param.requires_grad = False
        frozen_name = "brain_mixer"
    else:
        for param in fmri_encoder.adapter.parameters():
            param.requires_grad = False
        for param in fmri_encoder.token_expand.parameters():
            param.requires_grad = True
        frozen_name = "shallow_adapter"
    val_cos = p1b.get("val_cos", "?")
    val_cos_str = f"{val_cos:.4f}" if isinstance(val_cos, (int, float)) else str(val_cos)
    print(f"  {frozen_name} frozen. (stage1 val_cos={val_cos_str})")

    trainable_fmri = sum(p.numel() for p in fmri_encoder.parameters() if p.requires_grad)
    trainable_bagel = sum(p.numel() for p in bagel_model.parameters() if p.requires_grad)
    expand_p = sum(p.numel() for p in fmri_encoder.token_expand.parameters())
    print(
        f"  Trainable: fMRI encoder={trainable_fmri / 1e6:.2f}M "
        f"(token_expand={expand_p / 1e6:.2f}M), "
        f"Bagel LoRA={trainable_bagel / 1e6:.2f}M"
    )

    resume_ckpt = None
    resume_global_step = 0
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        fmri_state = resume_ckpt.get("fmri_encoder_state_dict", {})
        if fmri_state:
            fmri_encoder.load_state_dict(fmri_state, strict=False)
        bagel_state = resume_ckpt.get("bagel_model_state_dict", {})
        if bagel_state:
            bagel_model.load_state_dict(bagel_state, strict=False)
        resume_global_step = int(resume_ckpt.get("global_step", resume_ckpt.get("step", 0)) or 0)
        print(f"  Resumed from step {resume_global_step}")

    print(f"\n[4/5] Loading {args.dataset} train split...")
    caption_loader = MultiCaptionLoader(
        nsd_stim_info_path=None,
        coco_captions_dir=None,
        blip2_captions_dir=os.path.join(PRETRAINING_DATA, "captions"),
    )
    dataset = MultiFmriBagelDataset(
        dataset_configs=dataset_configs,
        caption_loader=caption_loader,
        task_mix_ratio=TASK_MIX_RATIO,
        split="train",
        nsd_stim_info_path=None,
    )
    dataset = apply_subject_filter(
        dataset,
        include_subjects=include_subjects,
        exclude_subjects=exclude_subjects,
    )
    print(f"Dataset: {len(dataset)} {args.dataset} train trials")

    n_epochs = STAGE1_EPOCHS + STAGE2_EPOCHS
    global_step = resume_global_step

    print("\n" + "#" * 60)
    print(f"# s03e-compatible route: frozen {frozen_name} + trainable token_expand + Bagel LoRA")
    print(f"# Epochs: {n_epochs},  LR: {LEARNING_RATE:.1e},  Max steps: {args.max_steps}")
    print("#" * 60)

    global_step = train_stage(
        stage_name=f"{args.dataset}_train",
        bagel_model=bagel_model,
        fmri_encoder=fmri_encoder,
        dataset=dataset,
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
        device=device,
        brain_vit_pos_ids=brain_vit_pos_ids,
        n_epochs=n_epochs,
        lr_factor=1.0,
        temperature=None,
        dataset_filter=None,
        ckpt_dir=ckpt_dir,
        phase1b_ckpt_path=p1b_ckpt,
        global_step=global_step,
        max_steps=args.max_steps,
        resume_ckpt=resume_ckpt,
    )

    final_path = os.path.join(ckpt_dir, "final.pt")
    save_checkpoint(
        final_path,
        bagel_model,
        fmri_encoder,
        None,
        None,
        -1,
        global_step,
        p1b_ckpt,
        encoder_type=checkpoint_encoder_type,
    )
    print(f"\nDone. Final checkpoint: {final_path}")
    print(f"Total optimizer steps: {global_step}")
    dataset.close()


if __name__ == "__main__":
    main()
