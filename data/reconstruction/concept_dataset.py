import numpy as np
import torch
from torch.utils.data import Dataset
from unified_model.data.features import split_features


def load_target_embeddings(npz_path: str) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    if "concepts" not in data or "image_emb" not in data:
        raise ValueError("Target embeddings npz must contain 'concepts' and 'image_emb'.")
    out = {
        "concepts": np.asarray(data["concepts"]).astype(str),
        "image_emb": np.asarray(data["image_emb"], dtype=np.float32),
        "text_emb": np.asarray(data["text_emb"], dtype=np.float32) if "text_emb" in data else None,
    }
    return out


def load_aligned_eeg_meg_targets(target_npz: str, modality: str = "both") -> dict:
    def concept_table(name):
        if modality not in (name, "both"):
            return {}, 0
        x, concepts = split_features(name, "train")
        return dict(zip(concepts, x)), x.shape[1]

    eeg_by_name, eeg_dim = concept_table("eeg")
    meg_by_name, meg_dim = concept_table("meg")
    targets = load_target_embeddings(target_npz)
    target_by_name = {
        concept: {
            "image_emb": targets["image_emb"][i],
            "text_emb": None if targets["text_emb"] is None else targets["text_emb"][i],
        }
        for i, concept in enumerate(targets["concepts"])
    }

    shared_sets = [set(target_by_name)]
    if modality in ("both", "eeg"):
        shared_sets.append(set(eeg_by_name))
    if modality in ("both", "meg"):
        shared_sets.append(set(meg_by_name))
    shared = sorted(set.intersection(*shared_sets))
    if not shared:
        raise RuntimeError(f"No shared concepts found for modality={modality}.")

    eeg = (
        np.stack([eeg_by_name[name] for name in shared]).astype(np.float32)
        if modality in ("both", "eeg")
        else np.zeros((len(shared), eeg_dim), dtype=np.float32)
    )
    meg = (
        np.stack([meg_by_name[name] for name in shared]).astype(np.float32)
        if modality in ("both", "meg")
        else np.zeros((len(shared), meg_dim), dtype=np.float32)
    )
    image_emb = np.stack([target_by_name[name]["image_emb"] for name in shared]).astype(np.float32)
    text_emb = None
    if targets["text_emb"] is not None:
        text_emb = np.stack([target_by_name[name]["text_emb"] for name in shared]).astype(np.float32)

    return {
        "concepts": np.asarray(shared),
        "eeg": eeg,
        "meg": meg,
        "image_emb": image_emb,
        "text_emb": text_emb,
    }


def make_concept_splits(concepts, train_ratio=0.7, val_ratio=0.15, seed=42) -> dict:
    concepts = np.asarray(concepts)
    if len(concepts) < 3:
        raise ValueError("Need at least 3 concepts to create train/val/test splits.")
    rng = np.random.RandomState(seed)
    idx = np.arange(len(concepts))
    rng.shuffle(idx)

    n_total = len(idx)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total:
        n_val = max(1, n_total - n_train - 1)
    n_test = n_total - n_train - n_val
    if n_test <= 0:
        n_test = 1
        if n_train > n_val:
            n_train -= 1
        else:
            n_val -= 1

    train_idx = np.sort(idx[:n_train])
    val_idx = np.sort(idx[n_train : n_train + n_val])
    test_idx = np.sort(idx[n_train + n_val :])
    return {
        "train": train_idx.tolist(),
        "val": val_idx.tolist(),
        "test": test_idx.tolist(),
        "concepts": concepts.tolist(),
    }


def subset_aligned(aligned: dict, split_indices) -> dict:
    idx = np.asarray(split_indices, dtype=int)
    out = {
        "concepts": aligned["concepts"][idx],
        "eeg": aligned["eeg"][idx],
        "meg": aligned["meg"][idx],
        "image_emb": aligned["image_emb"][idx],
        "text_emb": None if aligned["text_emb"] is None else aligned["text_emb"][idx],
    }
    return out


def load_split_indices(split_json: str, split_name: str) -> list[int]:
    import json

    with open(split_json) as f:
        split_obj = json.load(f)
    if split_name not in split_obj:
        raise KeyError(f"Split '{split_name}' not found in {split_json}")
    return split_obj[split_name]


class EEGMEGBagelRetrievalDataset(Dataset):
    def __init__(self, aligned: dict):
        self.concepts = aligned["concepts"]
        self.eeg = aligned["eeg"]
        self.meg = aligned["meg"]
        self.image_emb = aligned["image_emb"]
        self.text_emb = aligned["text_emb"]

    def __len__(self):
        return len(self.concepts)

    def __getitem__(self, idx):
        item = {
            "concept": str(self.concepts[idx]),
            "eeg": self.eeg[idx],
            "meg": self.meg[idx],
            "image_emb": self.image_emb[idx],
        }
        if self.text_emb is not None:
            item["text_emb"] = self.text_emb[idx]
        return item


def collate_fn(batch):
    out = {
        "concept": [b["concept"] for b in batch],
        "eeg": torch.from_numpy(np.stack([b["eeg"] for b in batch])),
        "meg": torch.from_numpy(np.stack([b["meg"] for b in batch])),
        "image_emb": torch.from_numpy(np.stack([b["image_emb"] for b in batch])),
    }
    if "text_emb" in batch[0]:
        out["text_emb"] = torch.from_numpy(np.stack([b["text_emb"] for b in batch]))
    return out
