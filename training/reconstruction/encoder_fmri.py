from unified_model.config import INPUTS, OUTPUTS


import argparse
import json
import os
import time
from collections import defaultdict

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from unified_model.training.reconstruction.settings import (
    PER_DATASET_DIR,
    RIDGE_OUT_DIM,
    SIGLIP_DIM,
)
from unified_model.training.reconstruction.pretrain_settings import (
    DIFFUSION_T,
    DENOISER_HIDDEN_DIM,
    EARLY_STOPPING_PATIENCE,
    MLP_DROPOUT,
    MLP_HIDDEN_DIM,
    N_ROIS,
    NUM_WORKERS,
    PHASE1_WEIGHT_DECAY,
    RANDOM_SEED,
    ROI_EMBED_DIM,
    SCHEDULER_ETA_MIN,
    TIME_EMBED_DIM,
)
from unified_model.modeling.reconstruction.fmri_pretrain import fMRICLIPPretrainModel
from unified_model.training.reconstruction.fmri_losses import (
    BRAIN_DROP,
    BRAIN_HIDDEN_DIM,
    BRAIN_N_BLOCKS,
    InfoNCELoss,
    Phase1bModel,
    SubjectBatchSampler,
    collate_fn,
    evaluate,
    worker_init_fn,
)


THINGS_H5 = os.path.join(PER_DATASET_DIR, "things.h5")
SIGLIP_TARGETS_DIR = os.path.join(INPUTS, "pretraining_data/siglip_targets")
SIGLIP_EMB_PATH = os.path.join(SIGLIP_TARGETS_DIR, "things_siglip_emb.npy")
SIGLIP_IDX_PATH = os.path.join(SIGLIP_TARGETS_DIR, "things_stim2idx.json")
CHECKPOINT_DIR = os.path.join(OUTPUTS, "pretrain_checkpoints")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_subject_list(value):
    if value is None:
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    return set(items) if items else None


def subject_selected(ds_name, subj_name, subject_set):
    if subject_set is None:
        return True
    return subj_name in subject_set or f"{ds_name}/{subj_name}" in subject_set


def build_subject_roi_info(h5_path, include_subjects=None, exclude_subjects=None):
    info = {}
    with h5py.File(h5_path, "r") as f:
        for subj in sorted(f.keys()):
            if include_subjects is not None and not subject_selected("things", subj, include_subjects):
                continue
            if exclude_subjects is not None and subject_selected("things", subj, exclude_subjects):
                continue
            roi_labels = f[subj]["roi_labels"][:].astype(np.int8)
            roi_counts = {}
            for roi_id in range(1, 10):
                n = int((roi_labels == roi_id).sum())
                if n > 0:
                    roi_counts[roi_id] = n
            info[f"things/{subj}"] = roi_counts
    if not info:
        raise RuntimeError("No THINGS-fMRI subjects left after filtering.")
    return info


class ThingsSigLIPDataset(Dataset):
    def __init__(
        self,
        h5_path,
        siglip_emb_path,
        siglip_idx_path,
        split="train",
        val_ratio=0.1,
        seed=42,
        include_subjects=None,
        exclude_subjects=None,
    ):
        self.h5_path = h5_path
        self.split = split
        self._h5 = None

        self.siglip_emb = np.load(siglip_emb_path).astype(np.float32)
        with open(siglip_idx_path) as f:
            self.stim2idx = {str(k): int(v) for k, v in json.load(f).items()}

        with h5py.File(h5_path, "r") as f:
            subjects = sorted(f.keys())

        subjects = [
            s
            for s in subjects
            if (include_subjects is None or subject_selected("things", s, include_subjects))
            and (exclude_subjects is None or not subject_selected("things", s, exclude_subjects))
        ]
        if not subjects:
            raise RuntimeError("No subjects selected for THINGS-fMRI.")

        train_stims = set()
        with h5py.File(h5_path, "r") as f:
            for subj in subjects:
                stim = [x.decode() if isinstance(x, bytes) else str(x) for x in f[subj]["stimulus_id"][:]]
                trial_type = [
                    x.decode() if isinstance(x, bytes) else str(x) for x in f[subj]["trial_type"][:]
                ]
                train_stims.update(s for s, tt in zip(stim, trial_type) if tt == "train")

        rng = np.random.RandomState(seed)
        train_stim_list = sorted(s for s in train_stims if s in self.stim2idx)
        rng.shuffle(train_stim_list)
        n_val = max(1, int(len(train_stim_list) * val_ratio))
        val_stims = set(train_stim_list[:n_val])

        self.trials = []
        self.subject_to_indices = defaultdict(list)
        self.roi_labels = {}
        with h5py.File(h5_path, "r") as f:
            for subj in subjects:
                grp = f[subj]
                self.roi_labels[subj] = grp["roi_labels"][:].astype(np.int8)
                stim = [x.decode() if isinstance(x, bytes) else str(x) for x in grp["stimulus_id"][:]]
                trial_type = [x.decode() if isinstance(x, bytes) else str(x) for x in grp["trial_type"][:]]
                for trial_idx, (sid, tt) in enumerate(zip(stim, trial_type)):
                    if sid not in self.stim2idx:
                        continue
                    keep = False
                    if split == "train":
                        keep = tt == "train" and sid not in val_stims
                    elif split == "val":
                        keep = tt == "train" and sid in val_stims
                    elif split == "test":
                        keep = tt == "test"
                    else:
                        raise ValueError(f"Unknown split: {split}")
                    if keep:
                        flat_idx = len(self.trials)
                        self.trials.append((subj, trial_idx, sid))
                        self.subject_to_indices[subj].append(flat_idx)

        n_unique = len(set(t[2] for t in self.trials))
        print(
            f"  {split}: {len(self.trials)} trials, "
            f"{len(self.subject_to_indices)} subjects, {n_unique} unique stimuli"
        )
        if not self.trials:
            raise RuntimeError(f"Empty THINGS-fMRI {split} split.")

    @property
    def _f(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, idx):
        subj, trial_idx, stim_id = self.trials[idx]
        betas = self._f[subj]["betas"][trial_idx].astype(np.float32)
        emb_idx = self.stim2idx[stim_id]
        return {
            "voxels": betas,
            "roi_labels": self.roi_labels[subj],
            "siglip_target": self.siglip_emb[emb_idx],
            "subject_key": f"things/{subj}",
            "stim_id": stim_id,
        }

    def close(self):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None


def load_optional_phase1(fmri_model, ckpt_path):
    if not ckpt_path:
        return
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model_state = fmri_model.state_dict()
    compatible = {
        k: v for k, v in state.items() if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)
    }
    fmri_model.load_state_dict(compatible, strict=False)
    print(f"  Loaded {len(compatible)} compatible tensors from {ckpt_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--h5_path", type=str, default=THINGS_H5)
    p.add_argument("--siglip_emb", type=str, default=SIGLIP_EMB_PATH)
    p.add_argument("--siglip_idx", type=str, default=SIGLIP_IDX_PATH)
    p.add_argument("--ckpt_dir", type=str, default=CHECKPOINT_DIR)
    p.add_argument("--save_name", type=str, default="phase1b_siglip_things_best.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr_ridge", type=float, default=1e-3)
    p.add_argument("--lr_mixer", type=float, default=5e-4)
    p.add_argument("--lambda_nce", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--phase1_ckpt", type=str, default=None)
    p.add_argument("--freeze_ridge", action="store_true")
    p.add_argument("--train_subjects", type=str, default=None)
    p.add_argument("--exclude_subjects", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(RANDOM_SEED)
    device = torch.device(args.device)
    include_subjects = parse_subject_list(args.train_subjects)
    exclude_subjects = parse_subject_list(args.exclude_subjects)

    print("=" * 60)
    print("THINGS-fMRI Stage 1: Ridge + BrainMixer -> SigLIP")
    print("=" * 60)
    print(f"  H5:       {args.h5_path}")
    print(f"  SigLIP:   {args.siglip_emb}")
    print(f"  Device:   {args.device}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Ridge:    {'frozen' if args.freeze_ridge else 'trainable'}")

    train_ds = ThingsSigLIPDataset(
        args.h5_path,
        args.siglip_emb,
        args.siglip_idx,
        split="train",
        include_subjects=include_subjects,
        exclude_subjects=exclude_subjects,
    )
    val_ds = ThingsSigLIPDataset(
        args.h5_path,
        args.siglip_emb,
        args.siglip_idx,
        split="val",
        include_subjects=include_subjects,
        exclude_subjects=exclude_subjects,
    )
    test_ds = ThingsSigLIPDataset(
        args.h5_path,
        args.siglip_emb,
        args.siglip_idx,
        split="test",
        include_subjects=include_subjects,
        exclude_subjects=exclude_subjects,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=SubjectBatchSampler(train_ds, args.batch_size, shuffle=True),
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=SubjectBatchSampler(val_ds, args.batch_size, shuffle=False),
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_sampler=SubjectBatchSampler(test_ds, args.batch_size, shuffle=False),
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )

    subject_roi_info = build_subject_roi_info(args.h5_path, include_subjects, exclude_subjects)
    fmri_model = fMRICLIPPretrainModel(
        subject_roi_info=subject_roi_info,
        roi_embed_dim=ROI_EMBED_DIM,
        n_rois=N_ROIS,
        clip_dim=768,
        mlp_hidden=MLP_HIDDEN_DIM,
        mlp_dropout=MLP_DROPOUT,
        time_dim=TIME_EMBED_DIM,
        denoiser_hidden=DENOISER_HIDDEN_DIM,
        diffusion_T=DIFFUSION_T,
    )
    load_optional_phase1(fmri_model, args.phase1_ckpt)

    model = Phase1bModel(
        fmri_model,
        ridge_dim=RIDGE_OUT_DIM,
        siglip_dim=SIGLIP_DIM,
        hidden_dim=BRAIN_HIDDEN_DIM,
        n_blocks=BRAIN_N_BLOCKS,
        drop=BRAIN_DROP,
        freeze_ridge=args.freeze_ridge,
    ).to(device)

    nce_loss_fn = InfoNCELoss(temperature=args.temperature).to(device)
    optimizer_groups = []
    if any(p.requires_grad for p in model.ridge.parameters()):
        optimizer_groups.append(
            {
                "params": [p for p in model.ridge.parameters() if p.requires_grad],
                "lr": args.lr_ridge,
            }
        )
    optimizer_groups.append({"params": list(model.brain_mixer.parameters()), "lr": args.lr_mixer})
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=PHASE1_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=SCHEDULER_ETA_MIN
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    save_path = os.path.join(args.ckpt_dir, args.save_name)
    best_val_loss = float("inf")
    patience = 0

    print("\nBaseline test evaluation...")
    test_mse, test_nce, test_cos = evaluate(model, test_loader, device, nce_loss_fn, args.lambda_nce)
    print(f"  Test: mse={test_mse:.4f}, nce={test_nce:.4f}, cos={test_cos:.4f}")

    for epoch in range(args.epochs):
        model.train()
        train_mse_sum = 0.0
        train_nce_sum = 0.0
        n_steps = 0
        prev_subject = None
        t0 = time.time()

        for batch in train_loader:
            voxels = batch["voxels"].to(device)
            roi_labels = batch["roi_labels"].to(device)
            siglip_target = batch["siglip_target"].to(device)
            subject_key = batch["subject_key"]

            if prev_subject and prev_subject != subject_key:
                model.ridge.offload_subject(prev_subject)
            prev_subject = subject_key

            h = model(voxels, roi_labels, subject_key, device)
            loss_mse = F.mse_loss(h, siglip_target)
            loss_nce = nce_loss_fn(h, siglip_target)
            loss = loss_mse + args.lambda_nce * loss_nce

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_mse_sum += loss_mse.item()
            train_nce_sum += loss_nce.item()
            n_steps += 1

        scheduler.step()
        val_mse, val_nce, val_cos = evaluate(model, val_loader, device, nce_loss_fn, args.lambda_nce)
        val_total = val_mse + args.lambda_nce * val_nce
        elapsed = time.time() - t0
        lr_m = optimizer_groups[-1]["lr"] if not optimizer.param_groups else optimizer.param_groups[-1]["lr"]
        print(
            f"  Epoch {epoch + 1:03d}/{args.epochs} | "
            f"tr_mse={train_mse_sum / max(n_steps, 1):.4f} "
            f"tr_nce={train_nce_sum / max(n_steps, 1):.4f} | "
            f"vl_mse={val_mse:.4f} vl_nce={val_nce:.4f} vl_cos={val_cos:.4f} | "
            f"lr={lr_m:.1e} | {elapsed:.0f}s"
        )

        if val_total < best_val_loss:
            best_val_loss = val_total
            patience = 0
            torch.save(
                {
                    "epoch": epoch,
                    "dataset": "things",
                    "h5_path": args.h5_path,
                    "siglip_emb": args.siglip_emb,
                    "siglip_idx": args.siglip_idx,
                    "brain_mixer_state_dict": model.brain_mixer.state_dict(),
                    "ridge_state_dict": model.ridge.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": val_total,
                    "val_mse": val_mse,
                    "val_nce": val_nce,
                    "val_cos": val_cos,
                    "lambda_nce": args.lambda_nce,
                    "temperature": args.temperature,
                    "train_ridge": not args.freeze_ridge,
                    "brain_n_blocks": BRAIN_N_BLOCKS,
                },
                save_path,
            )
            print(f"    Saved best: {save_path} (val_total={val_total:.4f})")
        else:
            patience += 1

        if patience >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    print("\nFinal official test evaluation...")
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
        model.brain_mixer.load_state_dict(ckpt["brain_mixer_state_dict"])
        model.ridge.load_state_dict(ckpt["ridge_state_dict"], strict=False)
    test_mse, test_nce, test_cos = evaluate(model, test_loader, device, nce_loss_fn, args.lambda_nce)
    print(f"  Test: mse={test_mse:.4f}, nce={test_nce:.4f}, cos={test_cos:.4f}")
    print(f"Done. Best checkpoint: {save_path}")

    train_ds.close()
    val_ds.close()
    test_ds.close()


if __name__ == "__main__":
    main()
