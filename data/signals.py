import pickle
from pathlib import Path

import h5py
import numpy as np


def read_signal(path):
    path = Path(path)
    packed = path.with_suffix(".h5")
    if packed.is_file():
        with h5py.File(packed, "r") as data:
            return {
                k: data[k].asstr()[:] if h5py.check_string_dtype(data[k].dtype) else data[k][()] for k in data
            }
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=True)
    with path.open("rb") as stream:
        return pickle.load(stream)
