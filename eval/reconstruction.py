from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import scipy.spatial
import torch
from PIL import Image
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity
from torchvision import transforms
from torchvision.models.feature_extraction import create_feature_extractor


from unified_model.config import BASELINES, METRIC_WEIGHTS, RESULTS

DEFAULT_CLIP_STATE = METRIC_WEIGHTS / "open_clip_model.safetensors"
MODALITY_DIRS = {name: BASELINES / name for name in ("fmri", "eeg", "meg")}


IMAGE_KEYS = ("SSIM", "AlexNet(2)", "AlexNet(5)", "Inception", "CLIP", "SwAV")
CAPTION_KEYS = (
    "BLEU1",
    "BLEU2",
    "BLEU3",
    "BLEU4",
    "METEOR",
    "ROUGE",
    "CIDEr",
    "SPICE",
    "CLIP-S",
    "RefCLIP-S",
)


def metric_selection(value):
    groups = {key.lower(): (key,) for key in IMAGE_KEYS}
    groups.update(
        {
            "all": (*IMAGE_KEYS, "captions"),
            "images": IMAGE_KEYS,
            "captions": ("captions",),
            "low": ("SSIM",),
            "alex": IMAGE_KEYS[1:3],
            "alex2": IMAGE_KEYS[1:2],
            "alex5": IMAGE_KEYS[2:3],
        }
    )
    selected = set()
    for token in value.lower().split(","):
        name = token.strip()
        if name not in groups:
            raise argparse.ArgumentTypeError(f"Unknown metric or group: {name!r}")
        selected.update(groups[name])
    return selected


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modalities", default="fmri,eeg,meg", help="Comma-separated modalities.")
    p.add_argument("--output_dir", default=str(RESULTS / "metrics"))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_samples", type=int, default=0, help="0 means all matched samples.")
    p.add_argument(
        "--metrics",
        default="all",
        type=metric_selection,
        help="Comma-separated image metric names or groups: images, alex, captions, all.",
    )
    p.add_argument("--clip_state", default=str(DEFAULT_CLIP_STATE))
    p.add_argument(
        "--allow_download", action="store_true", help="Allow torchvision/torch.hub weight downloads."
    )
    p.add_argument("--fmri_dir", default=None, help="Override fMRI result directory.")
    p.add_argument("--eeg_dir", default=None, help="Override EEG result directory.")
    p.add_argument("--meg_dir", default=None, help="Override MEG result directory.")
    return p.parse_args()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA requested as {value}, but CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(value)


def load_results(result_dir: Path) -> dict:
    with open(result_dir / "results.json", "r", encoding="utf-8") as f:
        return json.load(f)


def sample_image_paths(result_dir: Path, sample: dict) -> tuple[Path | None, Path | None]:
    if sample.get("gen_path") and sample.get("ref_path"):
        return result_dir / sample["gen_path"], result_dir / sample["ref_path"]
    idx = int(sample["idx"])
    concept = sample.get("concept")
    if concept:
        return (
            result_dir / "images" / f"gen_{idx:04d}_{concept}.png",
            result_dir / "images" / f"ref_{idx:04d}_{concept}.png",
        )
    gen_matches = sorted((result_dir / "images").glob(f"gen_{idx:04d}_*.png"))
    ref_matches = sorted((result_dir / "images").glob(f"ref_{idx:04d}_*.png"))
    if gen_matches and ref_matches:
        return gen_matches[0], ref_matches[0]
    return None, None


def collect_pairs(result_dir: Path, max_samples: int = 0) -> list[dict]:
    obj = load_results(result_dir)
    rows = []
    for sample in obj.get("samples", []):
        gen_path, ref_path = sample_image_paths(result_dir, sample)
        if gen_path is None or ref_path is None:
            raise ValueError(f"Missing image pair for sample {sample.get('idx')}")
        if not gen_path.is_file() or not ref_path.is_file():
            raise FileNotFoundError(f"Missing image in pair {gen_path}, {ref_path}")
        row = dict(sample)
        row["gen_abs_path"] = str(gen_path)
        row["ref_abs_path"] = str(ref_path)
        rows.append(row)
    if max_samples > 0:
        rows = rows[:max_samples]
    return rows


def load_tensor_images(rows: list[dict], size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    tf = transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ]
    )
    gens, refs = [], []
    for row in rows:
        gens.append(tf(Image.open(row["gen_abs_path"]).convert("RGB")))
        refs.append(tf(Image.open(row["ref_abs_path"]).convert("RGB")))
    return torch.stack(gens).clamp(0, 1), torch.stack(refs).clamp(0, 1)


def compute_ssim_metric(all_recons: torch.Tensor, all_images: torch.Tensor) -> float:
    resize = transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR)
    img_gray = rgb2gray(resize(all_images).permute(0, 2, 3, 1).cpu().numpy())
    rec_gray = rgb2gray(resize(all_recons).permute(0, 2, 3, 1).cpu().numpy())
    vals = [
        structural_similarity(
            rec, im, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0
        )
        for im, rec in zip(img_gray, rec_gray)
    ]
    return float(np.mean(vals))


def corr_identification_from_features(preds: np.ndarray, reals: np.ndarray) -> float:
    if len(reals) < 2:
        raise ValueError("Two-way identification requires at least two image pairs")
    preds = np.asarray(preds, dtype=np.float32)
    reals = np.asarray(reals, dtype=np.float32)
    preds = preds - preds.mean(axis=1, keepdims=True)
    reals = reals - reals.mean(axis=1, keepdims=True)
    preds = preds / np.maximum(np.linalg.norm(preds, axis=1, keepdims=True), 1e-8)
    reals = reals / np.maximum(np.linalg.norm(reals, axis=1, keepdims=True), 1e-8)
    sims = reals @ preds.T
    congruent = np.diag(sims)
    success = sims < congruent[None, :]
    success_cnt = np.sum(success, axis=0)
    return float(np.mean(success_cnt) / (len(reals) - 1))


@torch.no_grad()
def extract_features(
    images: torch.Tensor,
    model,
    preprocess,
    device: torch.device,
    layer: str | None = None,
    batch_size: int = 16,
) -> np.ndarray:
    feats = []
    for i in range(0, len(images), batch_size):
        batch = preprocess(images[i : i + batch_size]).to(device)
        out = model(batch)
        if layer is not None:
            out = out[layer]
        feats.append(out.float().flatten(1).cpu())
        del batch, out
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return torch.cat(feats, dim=0).numpy()


def pretrained(factory, weights, allow_download):
    path = METRIC_WEIGHTS / weights.url.rsplit("/", 1)[-1]
    if path.is_file():
        kwargs = (
            {"init_weights": False, "transform_input": True} if factory.__name__ == "inception_v3" else {}
        )
        model = factory(weights=None, **kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model
    if allow_download:
        return factory(weights=weights)
    raise FileNotFoundError(path)


def compute_alex_metrics(all_recons, all_images, device, batch_size, allow_download, selected):
    from torchvision.models import AlexNet_Weights, alexnet

    model = (
        create_feature_extractor(
            pretrained(alexnet, AlexNet_Weights.IMAGENET1K_V1, allow_download),
            return_nodes=["features.4", "features.11"],
        )
        .to(device)
        .eval()
    )
    preprocess = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    out = {}
    for key, name in [("features.4", "AlexNet(2)"), ("features.11", "AlexNet(5)")]:
        if name not in selected:
            continue
        pred = extract_features(all_recons, model, preprocess, device, key, batch_size)
        real = extract_features(all_images, model, preprocess, device, key, batch_size)
        out[name] = corr_identification_from_features(pred, real)
    del model
    return out


def compute_inception_metric(all_recons, all_images, device, batch_size, allow_download):
    from torchvision.models import Inception_V3_Weights, inception_v3

    model = (
        create_feature_extractor(
            pretrained(inception_v3, Inception_V3_Weights.DEFAULT, allow_download),
            return_nodes=["avgpool"],
        )
        .to(device)
        .eval()
    )
    preprocess = transforms.Compose(
        [
            transforms.Resize(342, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    pred = extract_features(all_recons, model, preprocess, device, "avgpool", batch_size)
    real = extract_features(all_images, model, preprocess, device, "avgpool", batch_size)
    del model
    return {"Inception": corr_identification_from_features(pred, real)}


def compute_swav_metric(all_recons, all_images, device, batch_size, allow_download):
    from torchvision.models import resnet50

    path = METRIC_WEIGHTS / "swav_800ep_pretrain.pth.tar"
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = resnet50(weights=None)
        missing, _ = model.load_state_dict(
            {k.removeprefix("module."): v for k, v in state.items()}, strict=False
        )
        if set(missing) - {"fc.weight", "fc.bias"}:
            raise ValueError(f"Incomplete SwAV backbone: {missing}")
    elif allow_download:
        model = torch.hub.load("facebookresearch/swav:main", "resnet50")
    else:
        raise FileNotFoundError(path)
    model = create_feature_extractor(model, return_nodes=["avgpool"]).to(device).eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    pred = extract_features(all_recons, model, preprocess, device, "avgpool", batch_size)
    real = extract_features(all_images, model, preprocess, device, "avgpool", batch_size)
    vals = [scipy.spatial.distance.correlation(real[i], pred[i]) for i in range(len(real))]
    del model
    return {"SwAV": float(np.mean(vals))}


def load_open_clip_model(device: torch.device, clip_state: str):
    import open_clip

    model = open_clip.create_model("ViT-L-14", pretrained=None)
    if clip_state and Path(clip_state).exists():
        import safetensors.torch

        state = safetensors.torch.load_file(clip_state)
        model.load_state_dict(state, strict=True)
    else:
        raise FileNotFoundError(clip_state)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    preprocess = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ]
    )
    return model, tokenizer, preprocess


@torch.no_grad()
def encode_clip_images(images, model, preprocess, device, batch_size):
    feats = []
    for i in range(0, len(images), batch_size):
        batch = preprocess(images[i : i + batch_size]).to(device)
        out = model.encode_image(batch)
        out = out / out.norm(dim=-1, keepdim=True)
        feats.append(out.float().cpu())
    return torch.cat(feats, dim=0).numpy()


@torch.no_grad()
def encode_clip_texts(texts, model, tokenizer, device, batch_size):
    feats = []
    for i in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[i : i + batch_size]).to(device)
        out = model.encode_text(tokens)
        out = out / out.norm(dim=-1, keepdim=True)
        feats.append(out.float().cpu())
    return torch.cat(feats, dim=0).numpy()


def compute_clip_image_metric(all_recons, all_images, device, batch_size, clip_state):
    model, _, preprocess = load_open_clip_model(device, clip_state)
    pred = encode_clip_images(all_recons, model, preprocess, device, batch_size)
    real = encode_clip_images(all_images, model, preprocess, device, batch_size)
    del model
    return {"CLIP": corr_identification_from_features(pred, real)}


def tokenize_captions(captions):
    from pycocoevalcap.tokenizer import ptbtokenizer

    jar = Path(ptbtokenizer.__file__).with_name(ptbtokenizer.STANFORD_CORENLP_3_4_1_JAR)
    sentences = "\n".join(caption.replace("\n", " ") for caption in captions) + "\n"
    result = subprocess.run(
        ["java", "-cp", str(jar), "edu.stanford.nlp.process.PTBTokenizer", "-preserveLines", "-lowerCase"],
        input=sentences, capture_output=True, encoding="utf-8", check=True,
    )
    lines = result.stdout.splitlines()
    if len(lines) != len(captions):
        raise ValueError(f"PTBTokenizer returned {len(lines)} lines for {len(captions)} captions")
    return {
        i: [" ".join(word for word in line.split() if word not in ptbtokenizer.PUNCTUATIONS)]
        for i, line in enumerate(lines)
    }


def compute_official_caption_metrics(gen_texts: list[str], ref_texts: list[str]) -> dict:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from unified_model.eval.spice import score_spice

    gts = tokenize_captions(ref_texts)
    res = tokenize_captions(gen_texts)

    out = {"caption_backend": "pycocoevalcap"}
    bleu_scores, _ = Bleu(4).compute_score(gts, res)
    out.update({f"BLEU{i}": float(value) for i, value in enumerate(bleu_scores, start=1)})
    for name, scorer_type in (("METEOR", Meteor), ("ROUGE", Rouge), ("CIDEr", Cider)):
        scorer = scorer_type()
        score, _ = scorer.compute_score(gts, res)
        out[name] = float(score)
        del scorer
    out["SPICE"] = score_spice(gts, res)
    return out


def compute_caption_metrics(rows: list[dict], all_images, device, batch_size, clip_state):
    valid = [row for row in rows if row.get("caption_gen") and row.get("caption_ref")]
    if len(valid) != len(rows):
        raise ValueError("Every scored sample requires caption_gen and caption_ref")

    gen_texts = [str(row["caption_gen"]) for row in valid]
    ref_texts = [str(row["caption_ref"]) for row in valid]
    out = {"available": True, "n_caption_samples": len(valid)}
    out.update(compute_official_caption_metrics(gen_texts, ref_texts))
    model, tokenizer, preprocess = load_open_clip_model(device, clip_state)
    row_to_idx = {id(row): i for i, row in enumerate(rows)}
    img_idx = [row_to_idx[id(row)] for row in valid]
    image_feats = encode_clip_images(all_images[img_idx], model, preprocess, device, batch_size)
    cand_feats = encode_clip_texts(gen_texts, model, tokenizer, device, batch_size)
    ref_feats = encode_clip_texts(ref_texts, model, tokenizer, device, batch_size)
    img_cos = np.sum(image_feats * cand_feats, axis=1)
    ref_cos = np.sum(cand_feats * ref_feats, axis=1)
    clip_s = 2.5 * np.maximum(img_cos, 0.0)
    ref_component = np.maximum(ref_cos, 0.0)
    ref_clip_s = (2 * clip_s * ref_component) / np.maximum(clip_s + ref_component, 1e-8)
    out["CLIP-S"] = float(np.mean(clip_s))
    out["RefCLIP-S"] = float(np.mean(ref_clip_s))
    del model
    return out


def compute_image_metrics(rows, all_recons, all_images, args, device):
    out = {"n_image_samples": len(rows)}
    if "SSIM" in args.metrics:
        out["SSIM"] = compute_ssim_metric(all_recons, all_images)
    if args.metrics.intersection(IMAGE_KEYS[1:3]):
        out.update(
            compute_alex_metrics(
                all_recons, all_images, device, args.batch_size, args.allow_download, args.metrics
            )
        )
    if "Inception" in args.metrics:
        out.update(
            compute_inception_metric(all_recons, all_images, device, args.batch_size, args.allow_download)
        )
    if "CLIP" in args.metrics:
        out.update(
            compute_clip_image_metric(all_recons, all_images, device, args.batch_size, args.clip_state)
        )
    if "SwAV" in args.metrics:
        out.update(compute_swav_metric(all_recons, all_images, device, args.batch_size, args.allow_download))
    return out


def write_summary_csv(results: dict, out_path: Path):
    keys = ["modality", "n_image_samples", "n_caption_samples"]
    for key in (*IMAGE_KEYS, *CAPTION_KEYS):
        if any(key in obj["image_metrics"] or key in obj["caption_metrics"] for obj in results.values()):
            keys.append(key)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for modality, obj in results.items():
            row = {"modality": modality}
            row.update(obj.get("image_metrics", {}))
            row.update(obj.get("caption_metrics", {}))
            writer.writerow({k: row.get(k) for k in keys})


def main():
    args = parse_args()
    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]

    print(f"Using device: {device}")
    print(f"Output: {out_dir}")
    all_results = {}
    modality_dirs = dict(MODALITY_DIRS)
    if args.fmri_dir:
        modality_dirs["fmri"] = Path(args.fmri_dir)
    if args.eeg_dir:
        modality_dirs["eeg"] = Path(args.eeg_dir)
    if args.meg_dir:
        modality_dirs["meg"] = Path(args.meg_dir)

    for modality in modalities:
        result_dir = modality_dirs[modality]
        print("\n" + "=" * 72)
        print(f"[{modality}] {result_dir}")
        rows = collect_pairs(result_dir, max_samples=args.max_samples)
        print(f"  matched image pairs: {len(rows)}")
        if not rows:
            raise ValueError(f"No matched image pairs in {result_dir}")
        all_recons, all_images = load_tensor_images(rows)
        image_metrics = compute_image_metrics(rows, all_recons, all_images, args, device)
        caption_metrics = (
            compute_caption_metrics(rows, all_images, device, args.batch_size, args.clip_state)
            if "captions" in args.metrics
            else {"available": False, "reason": "caption metrics not requested"}
        )

        all_results[modality] = {
            "result_dir": os.path.relpath(result_dir, out_dir),
            "image_metrics": image_metrics,
            "caption_metrics": caption_metrics,
        }
        with open(out_dir / f"{modality}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(all_results[modality], f, indent=2)
        print("  image:", image_metrics)
        print("  caption:", caption_metrics)

    with open(out_dir / "all_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    write_summary_csv(all_results, out_dir / "summary_metrics.csv")
    print(f"\nSaved {out_dir / 'all_metrics.json'}")
    print(f"Saved {out_dir / 'summary_metrics.csv'}")


if __name__ == "__main__":
    main()
