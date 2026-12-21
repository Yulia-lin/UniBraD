import argparse
import json
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from unified_model.config import BASELINES, METRIC_WEIGHTS, RESULTS


def compute_ssim(img1, img2):
    from skimage.metrics import structural_similarity

    a = np.array(img1.resize((256, 256)).convert("L"), dtype=np.float32)
    b = np.array(img2.resize((256, 256)).convert("L"), dtype=np.float32)
    return structural_similarity(a, b, data_range=255)


def clip_feat(img, clip_model, clip_prep, device):
    x = clip_prep(img).unsqueeze(0).to(device)
    with torch.no_grad():
        f = clip_model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
    return f[0].cpu().numpy()


def clip_txt_sim(gen, text, clip_model, clip_prep, clip_tok, device):
    img = clip_prep(gen).unsqueeze(0).to(device)
    txt = clip_tok([text]).to(device)
    with torch.no_grad():
        fi = clip_model.encode_image(img)
        fi = fi / fi.norm(dim=-1, keepdim=True)
        ft = clip_model.encode_text(txt)
        ft = ft / ft.norm(dim=-1, keepdim=True)
    return float((fi * ft).sum().item())


def compute_kway_retrieval(gen_feats, ref_feats, k_values=(2, 4, 10, 50, 100, 200), n_trials=10, seed=42):
    N = len(gen_feats)
    results = {}
    for k in k_values:
        if k > N:
            continue
        top1s, top5s = [], []
        for trial in range(n_trials):
            rng = np.random.RandomState(seed + trial)
            c1 = c5 = 0
            for i in range(N):
                others = [j for j in range(N) if j != i]
                dist = rng.choice(others, size=k - 1, replace=False)
                cands = np.concatenate([[i], dist])
                sims = gen_feats[i] @ ref_feats[cands].T
                rank = np.argsort(-sims)
                if rank[0] == 0:
                    c1 += 1
                if 0 in rank[:5]:
                    c5 += 1
            top1s.append(c1 / N)
            top5s.append(c5 / N)
        results[f"k{k}_top1"] = float(np.mean(top1s))
        results[f"k{k}_top1_std"] = float(np.std(top1s))
        if k >= 5:
            results[f"k{k}_top5"] = float(np.mean(top5s))
            results[f"k{k}_top5_std"] = float(np.std(top5s))
    return results


def compute_mindeye_retrieval(gen_feats, ref_feats, pool_size=300, n_trials=30, seed=42):
    N = len(gen_feats)
    pool_size = min(pool_size, N)
    fwd1s, fwd5s, bwd1s, bwd5s = [], [], [], []
    for trial in range(n_trials):
        rng = np.random.RandomState(seed + trial)
        f1 = f5 = b1 = b5 = 0
        for i in range(N):
            others = [j for j in range(N) if j != i]
            dist = rng.choice(others, min(pool_size - 1, len(others)), replace=False).tolist()
            pool = [i] + dist
            r_pool = ref_feats[pool]
            g_pool = gen_feats[pool]
            sf = gen_feats[i] @ r_pool.T
            rf = np.argsort(-sf)
            if rf[0] == 0:
                f1 += 1
            if 0 in rf[:5]:
                f5 += 1
            sb = ref_feats[i] @ g_pool.T
            rb = np.argsort(-sb)
            if rb[0] == 0:
                b1 += 1
            if 0 in rb[:5]:
                b5 += 1
        fwd1s.append(f1 / N)
        fwd5s.append(f5 / N)
        bwd1s.append(b1 / N)
        bwd5s.append(b5 / N)
    return {
        "img_retr_top1": float(np.mean(fwd1s)),
        "img_retr_top5": float(np.mean(fwd5s)),
        "brain_retr_top1": float(np.mean(bwd1s)),
        "brain_retr_top5": float(np.mean(bwd5s)),
        "pool_size": pool_size,
        "n_trials": n_trials,
        "n_samples": N,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", required=True, choices=["fmri", "eeg", "meg"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    mod = args.modality
    root = args.input or BASELINES / mod
    rows = json.loads((root / "results.json").read_text())["samples"]
    device = torch.device(args.device)
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained=str(METRIC_WEIGHTS / "open_clip_model.safetensors"), device=device
    )
    model.eval()
    tokenize = open_clip.get_tokenizer("ViT-L-14")
    per = []
    gf = []
    rf = []
    for row in rows:
        idx = row["idx"]
        if "gen_path" in row:
            gen = root / row["gen_path"]
            ref = root / row["ref_path"]
        else:
            (gen,) = list((root / "images").glob(f"gen_{idx:04d}_*.png"))
            (ref,) = list((root / "images").glob(f"ref_{idx:04d}_*.png"))
        with Image.open(gen) as src, Image.open(ref) as tar:
            image, target = src.convert("RGB"), tar.convert("RGB")
        g, r = [clip_feat(im, model, prep, device) for im in (image, target)]
        gf.append(g)
        rf.append(r)
        per.append(
            dict(
                idx=idx,
                ssim=float(compute_ssim(image, target)),
                clip_img=float(g @ r),
                clip_txt=clip_txt_sim(image, row["caption_ref"], model, prep, tokenize, device),
            )
        )
    summary = {"n_samples": len(per)}
    for key in ("ssim", "clip_img", "clip_txt"):
        values = [v[key] for v in per]
        summary[key + "_mean"] = float(np.mean(values))
        summary[key + "_std"] = float(np.std(values))
    gf, rf = np.stack(gf), np.stack(rf)
    summary["kway_retrieval"] = compute_kway_retrieval(
        gf, rf, k_values=(2, 4, 10, 50, 100, 200) if mod == "fmri" else (2, 4, 10, 50)
    )
    summary["mindeye_retrieval"] = compute_mindeye_retrieval(gf, rf)
    path = args.output or RESULTS / "metrics" / f"{mod}_online.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(summary=summary, samples=per), indent=2))


if __name__ == "__main__":
    main()
