import random

import numpy as np
import torch


def nway(scores, k, seed):
    n = len(scores)
    if k == n:
        return float((scores.diagonal() >= scores.max(axis=1)).mean())
    rng = random.Random(seed)
    count = 0
    for i, row in enumerate(scores):
        pool = [j for j in range(n) if i != j]
        negatives = np.array([rng.sample(pool, k - 1) for _ in range(100)])
        count += np.count_nonzero(row[i] >= row[negatives].max(axis=1))
    return float(count / (n * 100))


def retrieval_metrics(scores, seed):
    n = len(scores)
    metrics = {}
    for direction, sim in (("b2i", scores), ("i2b", scores.T)):
        for k in (1, 5):
            metrics[f"{direction}_top{k}"] = (
                sim.topk(k).indices.eq(torch.arange(n, device=scores.device)[:, None]).any(dim=1).sum().item()
                / n
            )
        mat = sim.cpu().numpy()
        for k in (2, 4, 10, n):
            metrics[f"{direction}_{k}way"] = nway(mat, k, seed + k)
    return metrics
