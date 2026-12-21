import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unified_model.training.reconstruction.settings import (
    EEG_MEG_ADAPTER_DEFAULT,
    EEG_MEG_DROPOUT,
    EEG_MEG_FUSION_HIDDEN,
    EEG_MEG_RETRIEVAL_BATCH_SIZE,
    EEG_MEG_RETRIEVAL_CKPT_DIR,
    EEG_MEG_RETRIEVAL_EPOCHS,
    EEG_MEG_RETRIEVAL_LR,
    EEG_MEG_TEXT_LOSS_WEIGHT,
    EEG_MEG_IMAGE_LOSS_WEIGHT,
    RANDOM_SEED,
)
from unified_model.data.reconstruction.concept_dataset import (
    EEGMEGBagelRetrievalDataset,
    collate_fn,
    load_split_indices,
    load_aligned_eeg_meg_targets,
    subset_aligned,
)
from unified_model.modeling.reconstruction.eeg_meg_bagel_adapter import (
    EEGMEGRetrievalModel,
    symmetric_contrastive_loss,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--target_npz",
        type=str,
        required=True,
        help="NPZ with concept names and image/text retrieval targets",
    )
    p.add_argument(
        "--adapter_type",
        type=str,
        default=EEG_MEG_ADAPTER_DEFAULT,
        choices=["shallow_siglip", "cross_attn_llm"],
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=EEG_MEG_RETRIEVAL_BATCH_SIZE)
    p.add_argument("--epochs", type=int, default=EEG_MEG_RETRIEVAL_EPOCHS)
    p.add_argument("--lr", type=float, default=EEG_MEG_RETRIEVAL_LR)
    p.add_argument("--ckpt_dir", type=str, default=EEG_MEG_RETRIEVAL_CKPT_DIR)
    p.add_argument(
        "--split_json", type=str, required=True, help="JSON file with train/val/test concept indices"
    )
    p.add_argument(
        "--modality",
        type=str,
        default="both",
        choices=["both", "eeg", "meg"],
        help="Train with both modalities, EEG only, or MEG only.",
    )
    p.add_argument(
        "--token_loss_weight",
        type=float,
        default=0.0,
        help="Extra SigLIP-space InfoNCE on mean adapter tokens. "
        "Useful for BAGEL generation because token_expand feeds the connector.",
    )
    return p.parse_args()


def model_forward(model, batch, device, modality):
    eeg = batch["eeg"].to(device) if modality in ("both", "eeg") else None
    meg = batch["meg"].to(device) if modality in ("both", "meg") else None
    return model(eeg_x=eeg, meg_x=meg)


def compute_loss(model, batch, device, temperature, modality, token_loss_weight=0.0, return_parts=False):
    image_emb = F.normalize(batch["image_emb"].to(device), dim=-1)
    out = model_forward(model, batch, device, modality)
    loss = EEG_MEG_IMAGE_LOSS_WEIGHT * symmetric_contrastive_loss(out["image_emb"], image_emb, temperature)
    parts = {"image": float(loss.detach().cpu()), "token": 0.0, "text": 0.0}
    if token_loss_weight > 0.0 and "tokens" in out and out["tokens"].shape[-1] == image_emb.shape[-1]:
        token_emb = F.normalize(out["tokens"].mean(dim=1), dim=-1)
        token_loss = symmetric_contrastive_loss(token_emb, image_emb, temperature)
        loss = loss + token_loss_weight * token_loss
        parts["token"] = float(token_loss.detach().cpu())
    if "text_emb" in batch:
        text_emb = F.normalize(batch["text_emb"].to(device), dim=-1)
        text_loss = symmetric_contrastive_loss(out["text_emb"], text_emb, temperature)
        loss = loss + EEG_MEG_TEXT_LOSS_WEIGHT * text_loss
        parts["text"] = float(text_loss.detach().cpu())
    if return_parts:
        return loss, parts
    return loss


@torch.no_grad()
def evaluate(model, loader, device, temperature, token_loss_weight=0.0):
    model.eval()
    running = 0.0
    parts = {"image": 0.0, "token": 0.0, "text": 0.0}
    n_batches = 0
    for batch in loader:
        loss, batch_parts = compute_loss(
            model,
            batch,
            device,
            temperature,
            model.modality,
            token_loss_weight=token_loss_weight,
            return_parts=True,
        )
        running += loss.item()
        for key in parts:
            parts[key] += batch_parts[key]
        n_batches += 1
    denom = max(n_batches, 1)
    return running / denom, {key: value / denom for key, value in parts.items()}


def main():
    args = parse_args()
    set_seed(RANDOM_SEED)
    device = torch.device(args.device)
    if args.ckpt_dir == EEG_MEG_RETRIEVAL_CKPT_DIR:
        args.ckpt_dir = os.path.join(args.ckpt_dir, f"{args.adapter_type}_{args.modality}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    aligned = load_aligned_eeg_meg_targets(args.target_npz, modality=args.modality)
    train_aligned = subset_aligned(aligned, load_split_indices(args.split_json, "train"))
    val_aligned = subset_aligned(aligned, load_split_indices(args.split_json, "val"))
    train_dataset = EEGMEGBagelRetrievalDataset(train_aligned)
    val_dataset = EEGMEGBagelRetrievalDataset(val_aligned)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = EEGMEGRetrievalModel(
        eeg_dim=aligned["eeg"].shape[1],
        meg_dim=aligned["meg"].shape[1],
        adapter_type=args.adapter_type,
        retrieval_dim=aligned["image_emb"].shape[1],
        fusion_hidden=EEG_MEG_FUSION_HIDDEN,
        dropout=EEG_MEG_DROPOUT,
    ).to(device)
    model.modality = args.modality
    temperature = torch.nn.Parameter(torch.tensor(0.07, device=device))
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + [temperature],
        lr=args.lr,
        weight_decay=1e-4,
    )

    best_val = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        part_sums = {"image": 0.0, "token": 0.0, "text": 0.0}
        for batch in train_loader:
            loss, parts = compute_loss(
                model,
                batch,
                device,
                temperature,
                args.modality,
                token_loss_weight=args.token_loss_weight,
                return_parts=True,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            for key in part_sums:
                part_sums[key] += parts[key]

        train_loss = running / max(len(train_loader), 1)
        train_parts = {key: value / max(len(train_loader), 1) for key, value in part_sums.items()}
        val_loss, val_parts = evaluate(model, val_loader, device, temperature, args.token_loss_weight)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_parts": train_parts,
                "val_parts": val_parts,
            }
        )
        print(
            f"Epoch {epoch + 1:03d} | train={train_loss:.4f} | val={val_loss:.4f} "
            f"| tr_img={train_parts['image']:.4f} tr_tok={train_parts['token']:.4f} "
            f"| vl_img={val_parts['image']:.4f} vl_tok={val_parts['token']:.4f}"
        )
        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "adapter_type": args.adapter_type,
                "modality": args.modality,
                "model_state_dict": model.state_dict(),
                "temperature": float(temperature.detach().cpu()),
                "eeg_dim": aligned["eeg"].shape[1],
                "meg_dim": aligned["meg"].shape[1],
                "target_dim": aligned["image_emb"].shape[1],
                "best_val_loss": val_loss,
                "split_json": args.split_json,
                "token_loss_weight": args.token_loss_weight,
            }
            torch.save(ckpt, os.path.join(args.ckpt_dir, "best.pt"))
            with open(os.path.join(args.ckpt_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
