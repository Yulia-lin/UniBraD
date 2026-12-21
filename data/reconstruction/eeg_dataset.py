from __future__ import annotations

import json
import random

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from unified_model.data.reconstruction.concept_dataset import load_aligned_eeg_meg_targets, load_split_indices, subset_aligned


class EEGBagelGenerationDataset(Dataset):
    def __init__(
        self,
        target_npz: str,
        split_json: str,
        split: str,
        vae_latents_h5: str,
        vae_stim2idx_json: str,
        captions_json: str,
        task_mix_ratio: float = 0.5,
    ):
        aligned = load_aligned_eeg_meg_targets(target_npz, modality="eeg")
        split_indices = load_split_indices(split_json, split)
        aligned = subset_aligned(aligned, split_indices)

        with open(vae_stim2idx_json) as f:
            self.stim2idx = {str(k): int(v) for k, v in json.load(f).items()}
        with open(captions_json) as f:
            self.captions = {str(k): str(v) for k, v in json.load(f).items()}

        keep = [i for i, c in enumerate(aligned["concepts"]) if str(c) in self.stim2idx]
        if not keep:
            raise RuntimeError(f"No EEG concepts in split={split} overlap with {vae_stim2idx_json}.")

        keep = np.asarray(keep, dtype=np.int64)
        self.concepts = aligned["concepts"][keep].astype(str)
        self.eeg = aligned["eeg"][keep].astype(np.float32)
        self.vae_latents_h5 = vae_latents_h5
        self.task_mix_ratio = float(task_mix_ratio)
        self._vae_handle = None

    def __len__(self):
        return len(self.concepts)

    def _vae_file(self):
        if self._vae_handle is None:
            self._vae_handle = h5py.File(self.vae_latents_h5, "r")
        return self._vae_handle

    def __getitem__(self, idx):
        concept = str(self.concepts[idx])
        vae_idx = self.stim2idx[concept]
        vae_latent = self._vae_file()["latents"][vae_idx]
        caption = self.captions.get(concept, f"A photograph of a {concept.replace('_', ' ')}.")
        task = "gen" if random.random() < self.task_mix_ratio else "und"
        return {
            "concept": concept,
            "eeg": self.eeg[idx],
            "vae_latent": vae_latent.astype(np.float32),
            "caption": caption,
            "task": task,
        }

    def close(self):
        if self._vae_handle is not None:
            self._vae_handle.close()
            self._vae_handle = None


def collate_fn(batch):
    return {
        "concept": [b["concept"] for b in batch],
        "eeg": torch.from_numpy(np.stack([b["eeg"] for b in batch])),
        "vae_latent": torch.from_numpy(np.stack([b["vae_latent"] for b in batch])),
        "caption": [b["caption"] for b in batch],
        "task": [b["task"] for b in batch],
    }


def worker_init_fn(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_vae_handle"):
        info.dataset._vae_handle = None
