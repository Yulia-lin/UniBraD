import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image

from unified_model import UnifiedUniMind
from unified_model.scripts.compare import compare
from unified_model.config import BASELINES, INPUTS, RESULTS
from unified_model.inference import save_output


def validation_signal(task, modality, inputs):
    if inputs is not None:
        return np.load(inputs / f"{task}_{modality}.npy", allow_pickle=False)
    if task == "reconstruction" and modality == "fmri":
        return np.load(INPUTS / "validation_fmri.npy", allow_pickle=False)
    widths = {"retrieval": {"eeg": 15750, "meg": 54471, "fmri": 7000},
              "reconstruction": {"eeg": 252, "meg": 1084}}
    return np.random.default_rng(42).standard_normal((1, widths[task][modality]), dtype=np.float32)


def validation_roi(inputs):
    if inputs is not None:
        return np.load(inputs / "roi.npy", allow_pickle=False)
    import h5py
    with h5py.File(INPUTS / "pretraining_data/per_dataset/things.h5", "r") as data:
        return data["sub-01/roi_labels"][:]


def main():
    parser = argparse.ArgumentParser(description="Validate seven inference routes on a single model instance")
    parser.add_argument("inputs", nargs="?", type=Path, help="Directory of custom validation inputs")
    parser.add_argument("outputs", nargs="?", type=Path, default=RESULTS / "smoke")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject-key", default="things/sub-01")
    parser.add_argument("--prompt", default="animated_style")
    args = parser.parse_args()
    if args.inputs is not None and args.inputs.resolve() == args.outputs.resolve():
        parser.error("Choose a separate output directory to preserve the input image")
    if args.reference and args.reference.resolve() == args.outputs.resolve():
        parser.error("Choose a separate output directory to preserve the reference")
    model = UnifiedUniMind.from_pretrained(device=args.device, seed=args.seed)

    def record(filename, result):
        output = args.outputs / filename
        save_output(result, output)
        if args.reference and not compare(args.reference / filename, output):
            raise SystemExit(f"Different output: {filename}")
        print(f"{'Matched' if args.reference else 'Saved'} {output}", flush=True)

    for modality in ("eeg", "meg", "fmri"):
        for task in ("retrieval", "reconstruction"):
            stem = f"{task}_{modality}"
            neural = validation_signal(task, modality, args.inputs)
            options = {}
            if task == "reconstruction" and modality == "fmri":
                options["roi_labels"] = validation_roi(args.inputs)
                options["subject_key"] = args.subject_key
            result = model(task=task, modality=modality, neural=neural, **options)
            suffix = ".npz" if task == "retrieval" else ".png"
            record(stem + suffix, result)

    editing_image = args.inputs / "editing.png" if args.inputs else BASELINES / "eeg/images/gen_0010_batter.png"
    with Image.open(editing_image) as source:
        record("editing.png", model(task="editing", image=source.convert("RGB"), prompt=args.prompt))


if __name__ == "__main__":
    main()
