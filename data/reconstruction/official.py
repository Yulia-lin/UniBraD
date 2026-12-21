import json

import h5py
import numpy as np

from unified_model.config import INPUTS, things
from unified_model.data.features import split_features


def official_samples(modality):
    root = INPUTS / "pretraining_data"
    captions = json.loads((root / "captions/things_captions.json").read_text())
    if modality == "fmri":
        valid = json.loads((root / "vae_latents/things_stim2idx.json").read_text())
        seen = set()
        idx = 0
        with h5py.File(root / "per_dataset/things.h5") as data:
            for subject in sorted(data):
                group = data[subject]
                labels = group["roi_labels"][:]
                for trial, (split, key) in enumerate(
                    zip(group["trial_type"].asstr()[:], group["stimulus_id"].asstr()[:])
                ):
                    if split != "test" or key not in valid:
                        continue
                    if key not in seen:
                        seen.add(key)
                        options = {"roi_labels": labels, "subject_key": "things/" + subject}
                        yield (
                            idx,
                            key,
                            group["betas"][trial].astype(np.float32),
                            captions.get(key, f"A photograph of a {key}."),
                            options,
                        )
                    idx += 1
        return
    features, names = split_features(modality, "test")
    for idx, (vec, key) in enumerate(zip(features, names)):
        yield idx, str(key), vec, captions.get(key, f"A photograph of a {key.replace('_', ' ')}."), {}


def reference_folders(modality):
    if modality == "fmri":
        root = things("fmri") / "images"
        return [
            {p.name: p for p in (root / split).iterdir() if p.is_dir()}
            for split in ("test_images", "training_images")
        ]
    root = things("eeg")
    return [
        {p.name.partition("_")[2]: p for p in (root / split).iterdir() if p.is_dir()}
        for split in ("training_images", "test_images")
    ]


def reference_image(key, folders, modality):
    for mapping in folders:
        if key not in mapping:
            continue
        folder = mapping[key]
        if modality == "fmri":
            candidates = sorted(p for ext in ("*.jpg", "*.jpeg", "*.JPEG", "*.png") for p in folder.glob(ext))
            if candidates:
                return candidates[0]
        else:
            for ext in ("*.jpg", "*.jpeg", "*.JPEG", "*.JPG", "*.png"):
                candidates = sorted(folder.glob(ext))
                if candidates:
                    return candidates[0]
    raise FileNotFoundError(f"Missing reference image for {key}")
