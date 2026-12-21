import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from unified_model import UnifiedUniMind
from unified_model.checkpoint import EvaluationWeights
from unified_model.config import RESULTS
from unified_model.data.reconstruction.official import official_samples, reference_folders, reference_image
from unified_model.modeling.reconstruction.captions import generate_caption, generate_caption_from_eeg
from unified_model.modeling.reconstruction.generation import brain_vit_position_ids


@torch.inference_mode()
def reconstruct(args):
    device = torch.device(args.device)
    weights = EvaluationWeights("reconstruction", args.modality, args.checkpoint, args.encoder_checkpoint)
    model = UnifiedUniMind(weights, device=device, seed=args.seed)
    root = args.output or RESULTS / "reconstruction" / args.modality
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    folders = reference_folders(args.modality)
    positions = brain_vit_position_ids().to(device)
    rows = []
    for idx, key, vector, caption_ref, options in official_samples(args.modality):
        seed = args.seed + idx
        generated = model(
            task="reconstruction",
            modality=args.modality,
            neural=vector,
            seed=seed,
            num_timesteps=args.steps,
            **options,
        )["image"]
        bundle = model.load("reconstruction", args.modality)
        x = torch.from_numpy(vector).to(device)
        common = (bundle["tokenizer"], bundle["new_token_ids"], device, positions)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if args.modality == "fmri":
                caption = generate_caption(
                    bundle["bagel_model"],
                    bundle["encoder"],
                    x[None],
                    torch.as_tensor(options["roi_labels"], device=device),
                    options["subject_key"],
                    *common,
                )
            else:
                caption = generate_caption_from_eeg(bundle["bagel_model"], bundle["encoder"], x, *common)
        gen_path = images / f"gen_{idx:04d}_{key}.png"
        ref_path = images / f"ref_{idx:04d}_{key}.png"
        generated.save(gen_path)
        with Image.open(reference_image(key, folders, args.modality)) as ref:
            ref.convert("RGB").save(ref_path)
        rows.append(
            dict(
                idx=idx,
                concept=key,
                seed=seed,
                caption_gen=caption,
                caption_ref=caption_ref,
                gen_path=gen_path.relative_to(root).as_posix(),
                ref_path=ref_path.relative_to(root).as_posix(),
            )
        )
        if args.limit and len(rows) >= args.limit:
            break
    path = root / "results.json"
    path.write_text(json.dumps({"samples": rows}, indent=2))
    print(f"Saved {len(rows)} samples to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", required=True, choices=("fmri", "eeg", "meg"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--encoder-checkpoint", type=Path)
    args = parser.parse_args()
    if args.limit < 0 or args.steps < 1:
        parser.error("limit must be nonnegative and steps must be positive")
    reconstruct(args)


if __name__ == "__main__":
    main()
