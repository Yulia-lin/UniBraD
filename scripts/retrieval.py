import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from unified_model.checkpoint import EvaluationWeights
from unified_model.config import RESULTS, SUBJECTS, feature_dir
from unified_model.data.retrieval.signals import neural
from unified_model.eval.retrieval import retrieval_metrics
from unified_model.inferencer import UnifiedUniMind


@torch.inference_mode()
def evaluate(mod, model, device, out):
    ns = SUBJECTS[mod]
    n = 100 if mod == "fmri" else 200
    targets = np.load(feature_dir(mod) / "test_image_tokens_siglip_shard000.npy", mmap_mode="r")
    if mod == "meg":
        assert len(targets) == 2400
        targets = targets.reshape(200, 12, *targets.shape[1:]).mean(axis=1)
    subjects = {}
    for s in range(ns):
        subject = f"sub-{s + 1:02d}"
        x = neural(mod, subject)
        assert len(x) == n and np.prod(x.shape[1:]) == {"fmri": 7000, "eeg": 15750, "meg": 54471}[mod], (
            x.shape
        )
        pred = torch.cat([model(task="retrieval", modality=mod, neural=v)["embedding"] for v in x.split(16)])
        gt = targets[s * n : (s + 1) * n] if mod == "fmri" else targets
        gt = F.normalize(torch.tensor(gt, device=device, dtype=torch.float32).flatten(1), dim=-1)
        scores = pred @ gt.T
        subjects[subject] = retrieval_metrics(scores, seed=42 + s * 1000)
        print(mod, subject, subjects[subject], flush=True)
    avg = {k: float(np.mean([v[k] for v in subjects.values()])) for k in subjects[subject]}
    (out / f"retrieval_{mod}.json").write_text(
        json.dumps(dict(candidate_set=n, subjects=subjects, average=avg), indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description="Score the official cross-subject retrieval splits")
    parser.add_argument("--modality", choices=["all", *SUBJECTS], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=RESULTS / "retrieval_metrics")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.checkpoint and args.modality == "all":
        parser.error("Select a modality for --checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    model = UnifiedUniMind(EvaluationWeights("retrieval", args.modality, args.checkpoint), device=args.device)
    for modality in SUBJECTS if args.modality == "all" else [args.modality]:
        evaluate(modality, model, args.device, args.output)


if __name__ == "__main__":
    main()
