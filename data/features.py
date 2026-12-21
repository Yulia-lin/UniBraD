import h5py
import numpy as np

from unified_model.config import SUBJECTS, things
from unified_model.data.signals import read_signal
from unified_model.data.windows import HIERARCHY_LEVELS, TEMPORAL_HIERARCHY


def concept_names(folder):
    entries = []
    for path in folder.iterdir():
        prefix, sep, name = path.name.partition("_")
        if path.is_dir() and sep and prefix.isdigit():
            entries.append((int(prefix), name))
    if not entries:
        raise ValueError(f"No numbered concept folders in {folder}")
    return np.asarray([name for _, name in sorted(entries)])


def subject_windows(modality, split, subject, count):
    name = "training" if split == "train" else "test"
    suffix = "npy" if modality == "eeg" else "pkl"
    path = things(modality) / subject / f"preprocessed_{modality}_{name}.{suffix}"
    packed = path.with_suffix(".h5")
    if split == "train" and packed.is_file():
        with h5py.File(packed, "r") as signal:
            return signal["training_windows"][:]
    obj = read_signal(path)
    x = obj["preprocessed_eeg_data" if modality == "eeg" else "meg_data"]
    if split == "test":
        x = np.asarray(x, dtype=np.float32)
    times = obj["times"][-x.shape[-1] :]
    if modality == "meg" or split == "train":
        x = x.reshape(count, -1, *x.shape[1:])
    if len(x) != count:
        raise ValueError(f"{path} has {len(x)} rows for {count} concepts")
    axes = (1, 2, 4) if modality == "eeg" and split == "train" else (1, 3)
    windows = []
    for level in HIERARCHY_LEVELS:
        lo, hi = TEMPORAL_HIERARCHY[level]
        mask = (times >= lo / 1000) & (times < hi / 1000)
        if not mask.any():
            raise ValueError(f"No time points in {level} for {path}")
        windows.append(x[..., mask].mean(axis=axes).astype(np.float32))
    return np.concatenate(windows, axis=1)


def split_features(modality, split):
    folder = things(modality) / ("training_images" if split == "train" else "test_images")
    names = concept_names(folder)
    subjects = []
    for i in range(1, SUBJECTS[modality] + 1):
        x = subject_windows(modality, split, f"sub-{i:02d}", len(names))
        levels = []
        for level in np.split(x, len(HIERARCHY_LEVELS), axis=1):
            level = np.ascontiguousarray(level)
            levels.append((level - level.mean(0)) / np.maximum(level.std(0), 1e-6))
        subjects.append(np.concatenate(levels, axis=1))
    return np.mean(subjects, axis=0).astype(np.float32), names
