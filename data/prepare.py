import argparse
import os
import pickle
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from unified_model.data.features import concept_names
from unified_model.config import DATA
from unified_model.data.windows import TEMPORAL_HIERARCHY


def pack_signal(source, destination, concepts):
    if source.suffix == ".npy":
        record = np.load(source, allow_pickle=True)
        key, axes = "preprocessed_eeg_data", (1, 2, 4)
    else:
        with source.open("rb") as stream:
            record = pickle.load(stream)
        key, axes = "meg_data", (1, 3)
    signal = record[key]
    with h5py.File(destination, "w") as packed:
        chunks = (1, *signal.shape[1:]) if signal[0].nbytes < 2**20 else (1, 1, *signal.shape[2:])
        values = packed.create_dataset(
            key, shape=signal.shape, dtype="float32", chunks=chunks, compression="lzf", shuffle=True
        )
        for i in range(0, len(signal), 64):
            values[i : i + 64] = signal[i : i + 64].astype(np.float32)
        packed["times"] = record["times"]
        packed.create_dataset(
            "ch_names", data=np.asarray(record["ch_names"], dtype=object), dtype=h5py.string_dtype()
        )
        if "training" in source.name:
            times = np.asarray(record["times"])[-signal.shape[-1] :]
            grouped = signal.reshape(concepts, -1, *signal.shape[1:])
            levels = []
            for lo, hi in TEMPORAL_HIERARCHY.values():
                mask = (times >= lo / 1000) & (times < hi / 1000)
                rows = [
                    grouped[i : i + 32, ..., mask].mean(axis=axes).astype(np.float32)
                    for i in range(0, concepts, 32)
                ]
                levels.append(np.concatenate(rows))
            packed["training_windows"] = np.concatenate(levels, axis=1)
    with h5py.File(destination, "r") as packed:
        for i in range(0, len(signal), 128):
            if not np.array_equal(
                packed[key][i : i + 128], signal[i : i + 128].astype(np.float32), equal_nan=True
            ):
                raise ValueError(f"Signal verification failed at {source}, row {i}")


def main():
    parser = argparse.ArgumentParser(
        description="Import the original THINGS signals, images and BAGEL feature shards"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.output.resolve()
    if source == dest or dest.is_relative_to(source):
        parser.error("Choose a destination outside the source tree")
    for folder in ("THINGS", "Bagel_Feats"):
        root = source / folder
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.stat().st_size == 0:
                continue
            target = dest / path.relative_to(source)
            signal = path.name.startswith("preprocessed_") and path.suffix in (".npy", ".pkl")
            if signal:
                target = target.with_suffix(".h5")
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent) as temp:
                if signal:
                    count = len(concept_names(path.parent.parent / "training_images"))
                    pack_signal(path, temp.name, count)
                else:
                    shutil.copyfile(path, temp.name)
                os.link(temp.name, target)


if __name__ == "__main__":
    main()
