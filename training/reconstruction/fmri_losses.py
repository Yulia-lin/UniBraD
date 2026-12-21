import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler
from unified_model.modeling.reconstruction.fmri_bagel_adapter_brain import BrainMixerEncoder
from unified_model.training.reconstruction.settings import RIDGE_OUT_DIM, SIGLIP_DIM

BRAIN_N_BLOCKS = 4

BRAIN_HIDDEN_DIM = 1152

BRAIN_DROP = 0.15


class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, pred, target):
        pred = F.normalize(pred, dim=-1)
        target = F.normalize(target, dim=-1)
        logits = pred @ target.T / self.temperature
        labels = torch.arange(len(pred), device=pred.device)
        loss_fwd = F.cross_entropy(logits, labels)
        loss_bwd = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_fwd + loss_bwd)


class SubjectBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        batches = []
        for subj, indices in self.dataset.subject_to_indices.items():
            arr = np.array(indices)
            if self.shuffle:
                self.rng.shuffle(arr)
            for start in range(0, len(arr), self.batch_size):
                batch = arr[start : start + self.batch_size].tolist()
                if batch:
                    batches.append(batch)
        if self.shuffle:
            self.rng.shuffle(batches)
        yield from batches

    def __len__(self):
        total = 0
        for indices in self.dataset.subject_to_indices.values():
            total += (len(indices) + self.batch_size - 1) // self.batch_size
        return total


def collate_fn(batch):
    return {
        "voxels": torch.from_numpy(np.stack([b["voxels"] for b in batch])),
        "roi_labels": torch.from_numpy(batch[0]["roi_labels"]),
        "siglip_target": torch.from_numpy(np.stack([b["siglip_target"] for b in batch])),
        "subject_key": batch[0]["subject_key"],
        "stim_ids": [b["stim_id"] for b in batch],
    }


def worker_init_fn(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset._h5 = None


class Phase1bModel(nn.Module):
    def __init__(
        self,
        fmri_model,
        ridge_dim=RIDGE_OUT_DIM,
        siglip_dim=SIGLIP_DIM,
        hidden_dim=BRAIN_HIDDEN_DIM,
        n_blocks=BRAIN_N_BLOCKS,
        drop=BRAIN_DROP,
        freeze_ridge=True,
    ):
        super().__init__()
        self.ridge = fmri_model.ridge
        self.freeze_ridge = freeze_ridge
        if freeze_ridge:
            for p in self.ridge.parameters():
                p.requires_grad = False

        self.brain_mixer = BrainMixerEncoder(
            ridge_dim=ridge_dim,
            siglip_dim=siglip_dim,
            hidden_dim=hidden_dim,
            n_blocks=n_blocks,
            drop=drop,
        )

    def forward(self, voxels, roi_labels, subject_key, device):
        if self.freeze_ridge:
            with torch.no_grad():
                h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        else:
            h_ridge = self.ridge(voxels, roi_labels, subject_key, device)
        h = self.brain_mixer(h_ridge)
        return h


def evaluate(model, loader, device, nce_loss_fn, lambda_nce):
    model.eval()
    total_mse, total_nce, total_cos = 0, 0, 0
    n = 0

    with torch.no_grad():
        for batch in loader:
            voxels = batch["voxels"].to(device)
            roi_labels = batch["roi_labels"].to(device)
            siglip_target = batch["siglip_target"].to(device)
            subject_key = batch["subject_key"]

            h = model(voxels, roi_labels, subject_key, device)

            mse = F.mse_loss(h, siglip_target)
            nce = nce_loss_fn(h, siglip_target)
            cos = F.cosine_similarity(h, siglip_target, dim=-1).mean()

            total_mse += mse.item()
            total_nce += nce.item()
            total_cos += cos.item()
            n += 1

    return (total_mse / max(n, 1), total_nce / max(n, 1), total_cos / max(n, 1))
