import os
import random
import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed=0, cudnn_deterministic=True):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if cudnn_deterministic:
        torch.backends.cudnn.deterministic = True
    else:
        print("Note: not using cudnn.deterministic")


def batchwise_cosine_similarity(Z, B):
    Z = Z.flatten(1)
    B = B.flatten(1).T
    Z_norm = torch.linalg.norm(Z, dim=1, keepdim=True)
    B_norm = torch.linalg.norm(B, dim=0, keepdim=True)
    cosine_similarity = ((Z @ B) / (Z_norm @ B_norm)).T
    return cosine_similarity


def topk(similarities, labels, k=5):
    if k > similarities.shape[0]:
        k = similarities.shape[0]
    topsum = 0
    for i in range(k):
        topsum += torch.sum(torch.argsort(similarities, axis=1)[:, -(i + 1)] == labels) / len(labels)
    return topsum


def soft_clip_loss(preds, targs, temp=0.125):
    clip_clip = (targs @ targs.T) / temp
    brain_clip = (preds @ targs.T) / temp
    loss1 = -(brain_clip.log_softmax(-1) * clip_clip.softmax(-1)).sum(-1).mean()
    loss2 = -(brain_clip.T.log_softmax(-1) * clip_clip.softmax(-1)).sum(-1).mean()

    loss = (loss1 + loss2) / 2
    return loss


def mixco(voxels, beta=0.15, s_thresh=0.5, perm=None, betas=None, select=None):
    if perm is None:
        perm = torch.randperm(voxels.shape[0])
    voxels_shuffle = voxels[perm].to(voxels.device, dtype=voxels.dtype)
    if betas is None:
        betas = (
            torch.distributions.Beta(beta, beta)
            .sample([voxels.shape[0]])
            .to(voxels.device, dtype=voxels.dtype)
        )
    if select is None:
        select = (torch.rand(voxels.shape[0]) <= s_thresh).to(voxels.device)
    betas_shape = [-1] + [1] * (len(voxels.shape) - 1)
    voxels[select] = voxels[select] * betas[select].reshape(*betas_shape) + voxels_shuffle[select] * (
        1 - betas[select]
    ).reshape(*betas_shape)
    betas[~select] = 1
    return voxels, perm, betas, select


def mixco_clip_target(clip_target, perm, select, betas):
    B = clip_target.shape[0]
    device = clip_target.device
    dtype = clip_target.dtype

    perm = perm.view(-1).to(device)
    select = select.view(-1).to(device)
    betas = betas.view(-1).to(device=device, dtype=dtype)

    clip_target_shuffle = clip_target[perm]

    beta = betas.view(B, *([1] * (clip_target.ndim - 1)))

    clip_target[select] = clip_target[select] * beta[select] + clip_target_shuffle[select] * (
        1 - beta[select]
    )
    return clip_target


def mixco_nce(
    preds,
    targs,
    temp=0.1,
    perm=None,
    betas=None,
    select=None,
    distributed=False,
    accelerator=None,
    local_rank=None,
    bidirectional=True,
):
    brain_clip = (preds @ targs.T) / temp
    B = brain_clip.shape[0]
    device = brain_clip.device
    dtype = brain_clip.dtype

    if perm is not None and betas is not None and select is not None:
        perm = perm.view(-1).to(device)
        betas = betas.view(-1).to(device=device, dtype=dtype)
        select = select.view(-1).to(device)

        betas_eff = torch.ones_like(betas)
        betas_eff[select] = betas[select]

        probs = torch.diag(betas_eff)
        idx = torch.arange(B, device=device)
        probs[idx[select], perm[select]] = 1 - betas_eff[select]

        loss = -(brain_clip.log_softmax(-1) * probs).sum(-1).mean()
        if bidirectional:
            loss2 = -(brain_clip.T.log_softmax(-1) * probs.T).sum(-1).mean()
            loss = (loss + loss2) / 2
        return loss
    else:
        loss = F.cross_entropy(brain_clip, torch.arange(brain_clip.shape[0]).to(brain_clip.device))
        if bidirectional:
            loss2 = F.cross_entropy(brain_clip.T, torch.arange(brain_clip.shape[0]).to(brain_clip.device))
            loss = (loss + loss2) / 2
        return loss


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("param counts:\n{:,} total\n{:,} trainable".format(total, trainable))
    return trainable


def check_loss(loss):
    if loss.isnan().any():
        raise ValueError("NaN loss")


def cosine_anneal(start, end, steps):
    return end + (start - end) / 2 * (1 + torch.cos(torch.pi * torch.arange(steps) / (steps - 1)))


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()
