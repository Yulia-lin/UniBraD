from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from unified_model.inferencer import UnifiedUniMind


def save_output(result, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if result["task"] == "retrieval":
        arrays = {name: value.detach().cpu().numpy() for name, value in result.items() if torch.is_tensor(value)}
        with path.open("wb") as dest:
            np.savez(dest, **arrays)
    else:
        image = result["image"]
        if result["task"] == "editing":
            image = image["image"]
        image.save(path, format="PNG")


def run(model, args, parser):
    if args.task is None or args.output is None:
        parser.error("run requires --task and --output")
    suffix = ".npz" if args.task == "retrieval" else ".png"
    if args.output.suffix.lower() != suffix:
        parser.error(f"{args.task} output must end in {suffix}")

    if args.task == "editing":
        if args.image is None or not args.prompt:
            parser.error("editing requires --image and --prompt")
        with Image.open(args.image) as source:
            result = model(task="editing", image=source.convert("RGB"), prompt=args.prompt,
                           num_timesteps=args.num_timesteps)
    else:
        if args.modality is None or args.neural is None:
            parser.error(f"{args.task} requires --modality and --neural")
        neural = np.load(args.neural, allow_pickle=False)
        options = {}
        if args.task == "reconstruction":
            if neural.ndim != 1 and not (neural.ndim == 2 and neural.shape[0] == 1):
                parser.error("reconstruction requires a single neural feature vector")
            options.update(num_timesteps=args.num_timesteps, image_size=args.image_size,
                           cfg_scale=args.cfg_scale, concept_prompt=args.concept_prompt)
            if args.modality == "fmri":
                if args.roi_labels is None or not args.subject_key:
                    parser.error("fMRI reconstruction requires --roi-labels and --subject-key")
                options.update(roi_labels=np.load(args.roi_labels, allow_pickle=False),
                               subject_key=args.subject_key)
        result = model(task=args.task, modality=args.modality, neural=neural, **options)

    save_output(result, args.output)
    print(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description="UniMind retrieval, reconstruction and image editing")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--root", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("command", choices=["describe", "verify", "load", "run"])
    parser.add_argument("--task", choices=["retrieval", "reconstruction", "editing"])
    parser.add_argument("--modality", choices=["fmri", "eeg", "meg"])
    parser.add_argument("--neural", type=Path, help="Neural features in NumPy .npy format")
    parser.add_argument("--roi-labels", type=Path, help="One integer ROI label per fMRI voxel (.npy)")
    parser.add_argument("--subject-key")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--concept-prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = args.device or ("cuda:0" if args.command == "run" and torch.cuda.is_available() else "cpu")
    model = UnifiedUniMind.from_pretrained(args.checkpoint, root=args.root, device=device, seed=args.seed)
    if args.command == "run":
        run(model, args, parser)
        return
    if args.command == "describe":
        print(json.dumps(model.describe(), indent=2, ensure_ascii=False))
        return
    if args.command == "verify":
        missing = model.router.verify()
        if missing:
            raise SystemExit("Missing files:\n" + "\n".join(missing))
        print("all checkpoint files are available")
        return
    if not args.task or not args.modality:
        raise SystemExit("load requires --task and --modality")
    value = model.load(args.task, args.modality)
    if isinstance(value, dict):
        print(json.dumps({"task": args.task, "modality": args.modality, "loaded": True}, ensure_ascii=False))
    else:
        print(json.dumps({"task": args.task, "modality": args.modality, "loaded": True, "type": type(value).__name__}, ensure_ascii=False))


if __name__ == "__main__":
    main()
