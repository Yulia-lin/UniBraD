import os
import json
import random
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset, Sampler
from collections import defaultdict


class MultiCaptionLoader:
    def __init__(self, nsd_stim_info_path, coco_captions_dir, blip2_captions_dir):
        import csv

        self.nsd2coco = {}
        if nsd_stim_info_path and os.path.exists(nsd_stim_info_path):
            with open(nsd_stim_info_path) as f:
                for row in csv.DictReader(f):
                    self.nsd2coco[int(row["nsdId"])] = int(row["cocoId"])

        self.coco_captions = {}
        if coco_captions_dir:
            for fname in ["captions_train2014.json", "captions_val2014.json", "captions_val2017.json"]:
                fpath = os.path.join(coco_captions_dir, fname)
                if not os.path.exists(fpath):
                    continue
                with open(fpath) as f:
                    data = json.load(f)
                for ann in data["annotations"]:
                    img_id = ann["image_id"]
                    cap = ann["caption"].strip()
                    self.coco_captions.setdefault(img_id, []).append(cap)

        self.blip2_captions = {}
        if blip2_captions_dir and os.path.exists(blip2_captions_dir):
            for fname in os.listdir(blip2_captions_dir):
                if fname.endswith("_captions.json"):
                    ds_name = fname.replace("_captions.json", "")
                    with open(os.path.join(blip2_captions_dir, fname)) as f:
                        self.blip2_captions[ds_name] = json.load(f)

        n_nsd = len(self.nsd2coco)
        n_blip = {k: len(v) for k, v in self.blip2_captions.items()}
        print(f"MultiCaptionLoader: NSD={n_nsd} mappings, BLIP-2={n_blip}")

    def get_caption(self, dataset_name, stim_id):
        if dataset_name == "nsd":
            nsd_id = int(stim_id)
            coco_id = self.nsd2coco.get(nsd_id)
            if coco_id is not None:
                caps = self.coco_captions.get(coco_id, [])
                if caps:
                    return random.choice(caps)
            return "A photograph of a natural scene."

        ds_caps = self.blip2_captions.get(dataset_name, {})
        cap = ds_caps.get(str(stim_id))
        if cap:
            return cap

        if dataset_name == "nod":
            return f"A photograph of an object."
        elif dataset_name == "things":
            return f"A photograph of a {stim_id}."
        else:
            return "A photograph."


def load_shared1000_ids(stim_info_path):
    import csv

    shared_ids = set()
    if stim_info_path and os.path.exists(stim_info_path):
        with open(stim_info_path) as f:
            for row in csv.DictReader(f):
                if row["shared1000"].strip().lower() == "true":
                    shared_ids.add(int(row["nsdId"]))
    return shared_ids


def build_test_stim_ids(ds_name, fmri_h5_path, test_ratio=0.1, seed=42):
    rng = np.random.RandomState(seed)
    all_stim = set()
    with h5py.File(fmri_h5_path, "r") as f:
        for subj in f.keys():
            raw = f[subj]["stimulus_id"][:]
            for s in raw:
                sid = s.decode() if isinstance(s, bytes) else str(s)
                all_stim.add(sid)

    stim_list = sorted(all_stim)
    rng.shuffle(stim_list)
    n_test = max(1, int(len(stim_list) * test_ratio))
    test_set = set(stim_list[:n_test])
    return test_set


class MultiFmriBagelDataset(Dataset):
    def __init__(
        self,
        dataset_configs,
        caption_loader,
        task_mix_ratio=0.5,
        split="train",
        nsd_stim_info_path=None,
        test_ratio=0.1,
        split_seed=42,
    ):
        self.caption_loader = caption_loader
        self.task_mix_ratio = task_mix_ratio
        self.split = split

        shared1000 = set()
        if nsd_stim_info_path:
            shared1000 = load_shared1000_ids(nsd_stim_info_path)

        self.ds_vae_stim2idx = {}
        self.ds_vae_h5_paths = {}
        self.ds_fmri_h5_paths = {}

        self._test_stim_sets = {}

        self.subject_meta = {}
        self.index_map = []

        for cfg in dataset_configs:
            ds = cfg["name"]
            fmri_h5 = cfg["fmri_h5"]
            vae_h5 = cfg["vae_latents_h5"]
            stim2idx_path = cfg["vae_stim2idx"]
            split_source = cfg.get("split_source", "auto")

            if not os.path.exists(fmri_h5):
                print(f"  Warning: {fmri_h5} not found, skipping {ds}")
                continue
            if not os.path.exists(vae_h5):
                print(f"  Warning: {vae_h5} not found, skipping {ds}")
                continue
            if not os.path.exists(stim2idx_path):
                print(f"  Warning: {stim2idx_path} not found, skipping {ds}")
                continue

            self.ds_fmri_h5_paths[ds] = fmri_h5
            self.ds_vae_h5_paths[ds] = vae_h5

            with open(stim2idx_path) as f:
                raw = json.load(f)
            self.ds_vae_stim2idx[ds] = {str(k): v for k, v in raw.items()}

            vae_stim_set = set(self.ds_vae_stim2idx[ds].keys())

            if ds in ("nod", "things", "bold5000") and split != "all" and split_source != "trial_type":
                test_stims = build_test_stim_ids(
                    ds,
                    fmri_h5,
                    test_ratio=test_ratio,
                    seed=split_seed,
                )
                self._test_stim_sets[ds] = test_stims

            with h5py.File(fmri_h5, "r") as f:
                for subj in sorted(f.keys()):
                    grp = f[subj]
                    n_trials = grp["betas"].shape[0]
                    n_voxels = grp["betas"].shape[1]
                    roi_labels = grp["roi_labels"][:].astype(np.int8)
                    stim_raw = grp["stimulus_id"][:]
                    stim_ids = [s.decode() if isinstance(s, bytes) else str(s) for s in stim_raw]

                    h5_splits = None
                    if ds in ("vim1", "god") and "split" in grp:
                        raw_splits = grp["split"][:]
                        h5_splits = [s.decode() if isinstance(s, bytes) else str(s) for s in raw_splits]

                    h5_trial_types = None
                    if split_source == "trial_type" and "trial_type" in grp:
                        raw_trial_types = grp["trial_type"][:]
                        h5_trial_types = [
                            s.decode() if isinstance(s, bytes) else str(s) for s in raw_trial_types
                        ]

                    valid_trials = []
                    for i, sid in enumerate(stim_ids):
                        if str(sid) not in vae_stim_set:
                            continue

                        if split != "all":
                            if h5_trial_types is not None:
                                trial_type = h5_trial_types[i]
                                if split == "train" and trial_type != "train":
                                    continue
                                if split == "test" and trial_type != "test":
                                    continue
                            elif ds == "nsd":
                                try:
                                    nsd_id = int(sid)
                                except ValueError:
                                    continue
                                if split == "train" and nsd_id in shared1000:
                                    continue
                                if split == "test" and nsd_id not in shared1000:
                                    continue
                            elif ds in ("nod", "things", "bold5000"):
                                is_test = sid in self._test_stim_sets.get(ds, set())
                                if split == "train" and is_test:
                                    continue
                                if split == "test" and not is_test:
                                    continue
                            elif ds in ("vim1", "god") and h5_splits is not None:
                                trial_split = h5_splits[i]
                                if split == "train" and trial_split in ("val", "test"):
                                    continue
                                if split == "test" and trial_split not in ("val", "test"):
                                    continue

                        valid_trials.append(i)

                    key = (ds, subj)
                    self.subject_meta[key] = {
                        "n_voxels": n_voxels,
                        "roi_labels": roi_labels,
                        "stim_ids": stim_ids,
                    }

                    for trial_idx in valid_trials:
                        self.index_map.append((ds, subj, trial_idx))

            ds_trials = sum(1 for d, s, t in self.index_map if d == ds)
            ds_subjs = sum(1 for k in self.subject_meta if k[0] == ds)
            print(f"  {ds}: {ds_trials} trials, {ds_subjs} subjects, {len(vae_stim_set)} VAE stimuli")

        total_trials = len(self.index_map)
        total_subjs = len(self.subject_meta)
        print(
            f"MultiFmriBagelDataset: {total_trials} total trials, "
            f"{total_subjs} subjects across {len(self.ds_fmri_h5_paths)} datasets"
        )

        self._fmri_handles = {}
        self._vae_handles = {}

    def __len__(self):
        return len(self.index_map)

    def _get_fmri_h5(self, ds):
        if ds not in self._fmri_handles:
            self._fmri_handles[ds] = h5py.File(self.ds_fmri_h5_paths[ds], "r")
        return self._fmri_handles[ds]

    def _get_vae_h5(self, ds):
        if ds not in self._vae_handles:
            self._vae_handles[ds] = h5py.File(self.ds_vae_h5_paths[ds], "r")
        return self._vae_handles[ds]

    def __getitem__(self, idx):
        ds, subj, trial_idx = self.index_map[idx]
        meta = self.subject_meta[(ds, subj)]

        fmri_f = self._get_fmri_h5(ds)
        voxels = fmri_f[subj]["betas"][trial_idx].astype(np.float32)

        stim_id = meta["stim_ids"][trial_idx]
        vae_idx = self.ds_vae_stim2idx[ds][str(stim_id)]
        vae_f = self._get_vae_h5(ds)
        vae_latent = vae_f["latents"][vae_idx]

        caption = self.caption_loader.get_caption(ds, stim_id)

        task = "gen" if random.random() < self.task_mix_ratio else "und"

        return {
            "voxels": voxels,
            "roi_labels": meta["roi_labels"],
            "subject_key": f"{ds}/{subj}",
            "vae_latent": vae_latent.astype(np.float32),
            "caption": caption,
            "stimulus_id": stim_id,
            "task": task,
        }

    def close(self):
        for f in self._fmri_handles.values():
            f.close()
        self._fmri_handles.clear()
        for f in self._vae_handles.values():
            f.close()
        self._vae_handles.clear()


class MultiSubjectBatchSampler(Sampler):
    def __init__(self, dataset, batch_size=1, shuffle=True, seed=42, temperature=None, dataset_filter=None):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)
        self.temperature = temperature

        self.subject_indices = defaultdict(list)
        for flat_idx, (ds, subj, _) in enumerate(dataset.index_map):
            if dataset_filter is not None and ds not in dataset_filter:
                continue
            self.subject_indices[(ds, subj)].append(flat_idx)

        self._ds_batches = defaultdict(list)
        ds_sample_counts = defaultdict(int)
        for (ds, subj), indices in self.subject_indices.items():
            ds_sample_counts[ds] += len(indices)

        if temperature is not None and len(ds_sample_counts) > 1:
            ds_names = sorted(ds_sample_counts.keys())
            counts = np.array([ds_sample_counts[d] for d in ds_names], dtype=float)
            probs = counts ** (1.0 / temperature)
            probs /= probs.sum()
            self._ds_probs = {d: p for d, p in zip(ds_names, probs)}
            print(f"Temperature sampling (T={temperature}):")
            for d in ds_names:
                print(
                    f"  {d}: {ds_sample_counts[d]} samples, "
                    f"weight={self._ds_probs[d]:.3f} "
                    f"(vs uniform={1 / len(ds_names):.3f})"
                )
        else:
            self._ds_probs = None

    def __iter__(self):
        ds_batches = defaultdict(list)
        for (ds, subj), indices in self.subject_indices.items():
            indices = np.array(indices)
            if self.shuffle:
                self.rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size].tolist()
                if batch:
                    ds_batches[ds].append(batch)

        if self._ds_probs is not None:
            total_batches = sum(len(v) for v in ds_batches.values())

            for ds in ds_batches:
                self.rng.shuffle(ds_batches[ds])

            ds_names = sorted(ds_batches.keys())
            ds_probs = np.array([self._ds_probs.get(d, 0) for d in ds_names])
            ds_probs /= ds_probs.sum()
            ds_cursors = {d: 0 for d in ds_names}

            for _ in range(total_batches):
                chosen_ds = self.rng.choice(ds_names, p=ds_probs)

                if ds_cursors[chosen_ds] >= len(ds_batches[chosen_ds]):
                    self.rng.shuffle(ds_batches[chosen_ds])
                    ds_cursors[chosen_ds] = 0
                yield ds_batches[chosen_ds][ds_cursors[chosen_ds]]
                ds_cursors[chosen_ds] += 1
        else:
            all_batches = []
            for batches in ds_batches.values():
                all_batches.extend(batches)
            if self.shuffle:
                self.rng.shuffle(all_batches)
            yield from all_batches

    def __len__(self):
        return sum((len(v) + self.batch_size - 1) // self.batch_size for v in self.subject_indices.values())


def collate_fn(batch):
    return {
        "voxels": torch.from_numpy(np.stack([b["voxels"] for b in batch])),
        "roi_labels": torch.from_numpy(batch[0]["roi_labels"]),
        "subject_key": batch[0]["subject_key"],
        "vae_latent": torch.from_numpy(np.stack([b["vae_latent"] for b in batch])),
        "caption": [b["caption"] for b in batch],
        "stimulus_id": [b["stimulus_id"] for b in batch],
        "task": [b["task"] for b in batch],
    }


def worker_init_fn(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None:
        ds = info.dataset
        ds._fmri_handles.clear()
        ds._vae_handles.clear()
