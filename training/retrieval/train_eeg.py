import os
import json
import argparse
import numpy as np
from unified_model.config import OUTPUTS, things, feature_dir
from unified_model.config import BAGEL_MODEL
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from accelerate import Accelerator
from unified_model.data.retrieval.eeg_dataset import EEGDataset
from torch.utils.data import DataLoader
from unified_model.modeling.retrieval.brain_network import BrainNetwork
from unified_model.modeling.retrieval.diffusion_prior import PriorNetwork, BrainDiffusionPrior
from unified_model.training.retrieval import losses as utils


class MindEyeModule(nn.Module):
    def __init__(self):
        super(MindEyeModule, self).__init__()

    def forward(self, x):
        return x


class RidgeRegression(torch.nn.Module):
    def __init__(self, input_sizes, out_features):
        super(RidgeRegression, self).__init__()
        self.out_features = out_features
        self.linears = torch.nn.ModuleList(
            [torch.nn.Linear(input_size, out_features) for input_size in input_sizes]
        )

    def forward(self, x, subj_idx=0):
        out = self.linears[subj_idx](x[:, 0]).unsqueeze(1)
        return out


def save_ckpt(outdir, tag, epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs, accelerator):
    ckpt_path = os.path.join(outdir, f"{tag}.pth")
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        accelerator.save(
            {
                "epoch": epoch,
                "model_state_dict": unwrapped_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
                "train_losses": losses,
                "test_losses": test_losses,
                "lrs": lrs,
            },
            ckpt_path,
        )

        print(f"\n---saved {ckpt_path} ckpt!---\n")


def save_logs(outdir, logs, epoch):
    logs_path = os.path.join(outdir, f"logs_epoch_{epoch}.json")
    with open(logs_path, "w") as f:
        json.dump(logs, f)
    print(f"--- Saved logs to {logs_path} ---")


def load_ckpt(
    tag, load_lr=True, load_optimizer=True, load_epoch=True, strict=True, outdir=None, multisubj_loading=False
):
    print(f"\n---loading {outdir}/{tag}.pth ckpt---\n")
    checkpoint = torch.load(outdir + "/last.pth", map_location="cpu")
    state_dict = checkpoint["model_state_dict"]
    if multisubj_loading:
        state_dict.pop("ridge.linears.0.weight", None)
    model.load_state_dict(state_dict, strict=strict)
    if load_epoch:
        globals()["epoch"] = checkpoint["epoch"]
        print("Epoch", epoch)
    if load_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if load_lr and ("lr_scheduler" in checkpoint) and checkpoint["lr_scheduler"] is not None:
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
    del checkpoint


def resume_ckpt(
    tag,
    load_lr=True,
    load_optimizer=True,
    load_epoch=True,
    strict=True,
    outdir=None,
    multisubj_loading=False,
    explicit_path=None,
):
    if explicit_path is not None:
        ckpt_path = explicit_path
    else:
        assert outdir is not None, "Either explicit_path or outdir must be provided."
        ckpt_path = os.path.join(outdir, f"{tag}.pth")

    print(f"\n---loading ckpt from {ckpt_path}---\n")
    checkpoint = torch.load(ckpt_path, map_location="cpu")

    state_dict = checkpoint["model_state_dict"]
    if multisubj_loading:
        state_dict.pop("ridge.linears.0.weight", None)
    model.load_state_dict(state_dict, strict=strict)

    if load_epoch and ("epoch" in checkpoint):
        globals()["epoch"] = int(checkpoint["epoch"])
        print("Restored epoch:", epoch)

    if "train_losses" in checkpoint:
        globals()["losses"] = checkpoint["train_losses"]
    if "test_losses" in checkpoint:
        globals()["test_losses"] = checkpoint["test_losses"]
    if "lrs" in checkpoint:
        globals()["lrs"] = checkpoint["lrs"]

    if load_optimizer and ("optimizer_state_dict" in checkpoint):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if load_lr and ("lr_scheduler" in checkpoint) and (checkpoint["lr_scheduler"] is not None):
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    del checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Training Configuration")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Bagel_Align_Model_EEG",
        help="name of model, used for ckpt saving and wandb logging (if enabled)",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(things("eeg")),
        help="Path to where NSD data is stored / where to download it to",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(BAGEL_MODEL),
        help="Download from https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT",
    )
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default=None,
        help="Path to a checkpoint file (*.pth) or a directory containing the ckpt (default tag is set by --resume_tag).",
    )
    parser.add_argument(
        "--feat_dir",
        type=str,
        default=str(feature_dir("eeg")),
        help="path to the extracted features for both SigLIP and VAE",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUTS / "retrieval"),
        help="Path to where NSD data is stored / where to download it to",
    )
    parser.add_argument(
        "--use_prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="whether to train diffusion prior (True) or just rely on retrieval part of the pipeline (False)",
    )
    parser.add_argument(
        "--use_vae_lowlevel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="whether to use low-level MSE loss",
    )

    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pre-load all batches of the epoch into CPU memory before GPU compute (like MindEye2)",
    )
    parser.add_argument(
        "--lambda_vae_reg", type=float, default=0.1, help="weight for direct VAE latent regression loss"
    )
    parser.add_argument(
        "--model_mode", type=int, default=0, help="0: Linear + ResiMLP; 1: TempConv + ResiMLP"
    )
    parser.add_argument("--n_blocks", type=int, default=4, help="block number")
    parser.add_argument(
        "--lambda_vae_flow", type=float, default=0.0, help="weight for VAE latent flow matching loss"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size can be increased by 10x if only training retreival submodule and not diffusion prior",
    )
    parser.add_argument(
        "--mixup_pct",
        type=float,
        default=0.33,
        help="proportion of way through training when to switch from BiMixCo to SoftCLIP",
    )
    parser.add_argument(
        "--bimixco_mode",
        type=int,
        default=0,
        help="0: use mix label for vae and prior; 1: follow MindEye2, only on the CLIP retrival; 2: only mix on clip",
    )
    parser.add_argument(
        "--clip_scale",
        type=float,
        default=1.0,
        help="multiply contrastive loss by this number",
    )
    parser.add_argument(
        "--prior_scale",
        type=float,
        default=30,
        help="multiply diffusion prior loss by this",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=150,
        help="number of epochs of training",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="cycle",
        choices=["cycle", "linear"],
    )
    parser.add_argument(
        "--ckpt_saving",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--ckpt_interval",
        type=int,
        default=2,
        help="save backup ckpt and reconstruct every x epochs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--max_lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument("--max_steps", type=int, default=0)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    data_type = torch.bfloat16
    accelerator = Accelerator(split_batches=False, mixed_precision="bf16")
    device = accelerator.device
    is_main = accelerator.is_main_process
    local_rank = accelerator.local_process_index
    global_rank = accelerator.process_index
    world_size = accelerator.num_processes
    print = accelerator.print
    print(
        f"PID={os.getpid()} device={device} local_rank={local_rank} global_rank={global_rank} world_size={world_size}"
    )
    seed = args.seed
    utils.seed_everything(seed)

    args.model_name += "_EEG"
    if args.model_mode == 1:
        args.model_name += "_TempConvMLP"
    else:
        args.model_name += "_LinearMLP"
    args.model_name += "_B" + str(args.n_blocks)

    args.model_name += "_BiMixCo" + str(args.mixup_pct)
    if args.bimixco_mode == 1:
        args.model_name += "_likeMindEye2"
    elif args.bimixco_mode == 2:
        args.model_name += "_onlyCLIP"
    args.model_name += "_CLIPDiF" + str(args.prior_scale)
    if args.lambda_vae_reg > 0:
        args.model_name += "_VaeReg" + str(args.lambda_vae_reg)

    if args.use_vae_lowlevel:
        args.model_name += "_VaeRegLowlevel"

    args.model_name += "_Flow" + str(args.lambda_vae_flow)

    outdir = os.path.abspath(f"{args.output_dir}/train_logs/{args.model_name}")
    if not os.path.exists(outdir) and args.ckpt_saving:
        os.makedirs(outdir, exist_ok=True)

    train_dataset = EEGDataset(
        args.data_path,
        subjects=[
            "sub-01",
            "sub-02",
            "sub-03",
            "sub-04",
            "sub-05",
            "sub-06",
            "sub-07",
            "sub-08",
            "sub-09",
            "sub-10",
        ],
        train=True,
        image_embedding_path=args.feat_dir,
        vae_latent_path=args.feat_dir,
    )

    test_dataset = EEGDataset(
        args.data_path,
        subjects=[
            "sub-01",
            "sub-02",
            "sub-03",
            "sub-04",
            "sub-05",
            "sub-06",
            "sub-07",
            "sub-08",
            "sub-09",
            "sub-10",
        ],
        train=False,
        image_embedding_path=args.feat_dir,
        vae_latent_path=args.feat_dir,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=False,
        pin_memory=True,
        prefetch_factor=2,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        drop_last=False,
        pin_memory=True,
        prefetch_factor=2,
    )

    clip_seq_dim = 256
    clip_emb_dim = 1152
    vae_seq_dim = 4096
    vae_emb_dim = 64

    from unified_model.modeling.retrieval.projections import EEGProjectRidge, EEGProjectRidge_TempConv

    if args.model_mode == 0:
        train_align_model = BrainNetwork(
            h=args.hidden_dim,
            in_dim=args.hidden_dim,
            seq_len=1,
            n_blocks=args.n_blocks,
            clip_size=clip_emb_dim,
            out_dim=clip_emb_dim * clip_seq_dim,
            vae_size=vae_emb_dim,
            out_dim_vae=vae_emb_dim * vae_seq_dim,
            blurry_recon=args.use_vae_lowlevel,
            clip_scale=1,
        ).to(device)
        model = MindEyeModule()
        model.ridge = EEGProjectRidge(z_dim=args.hidden_dim, c_num=63, timesteps=[0, 250])

        b = torch.randn((2, 63, 250))
        print(b.shape, model.ridge(b).shape)
        model.backbone = train_align_model

        b = torch.randn((2, 1, args.hidden_dim)).cuda()
        print("b.shape", b.shape)
        backbone_, vae_backbone_, clip_ = model.backbone(b)
        print(backbone_.shape, vae_backbone_.shape, clip_.shape)
    elif args.model_mode == 1:
        model = MindEyeModule()
        model.ridge = EEGProjectRidge_TempConv(
            z_dim=256,
            c_num=63,
            timesteps=(0, 250),
            patch_size=15,
            padding=3,
        )
        b = torch.randn((2, 63, 250))
        print(b.shape, model.ridge(b).shape)

        train_align_model = BrainNetwork(
            h=256,
            in_dim=args.hidden_dim,
            seq_len=16,
            n_blocks=args.n_blocks,
            clip_size=clip_emb_dim,
            out_dim=clip_emb_dim * clip_seq_dim,
            vae_size=vae_emb_dim,
            out_dim_vae=vae_emb_dim * vae_seq_dim,
            blurry_recon=args.use_vae_lowlevel,
            clip_scale=1,
            model_mode=args.model_mode,
        ).to(device)
        model.backbone = train_align_model
        b = torch.randn((2, 16, 256)).cuda()
        print("b.shape", b.shape)
        backbone_, vae_backbone_, clip_ = model.backbone(b)
        print(backbone_.shape, vae_backbone_.shape, clip_.shape)

    if args.use_prior:
        out_dim = clip_emb_dim
        depth = 6
        dim_head = 36
        heads = clip_emb_dim // 36
        timesteps = 100

        prior_network = PriorNetwork(
            dim=out_dim,
            depth=depth,
            dim_head=dim_head,
            heads=heads,
            causal=False,
            num_tokens=clip_seq_dim,
            learned_query_mode="pos_emb",
        )

        model.diffusion_prior = BrainDiffusionPrior(
            net=prior_network,
            image_embed_dim=out_dim,
            condition_on_text_encodings=False,
            timesteps=timesteps,
            cond_drop_prob=0.2,
            image_embed_scale=None,
        )
        utils.count_params(model.diffusion_prior)
        utils.count_params(model)

    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    opt_grouped_parameters = [
        {"params": [p for n, p in model.ridge.named_parameters()], "weight_decay": 1e-2},
        {
            "params": [
                p for n, p in model.backbone.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": 1e-2,
        },
        {
            "params": [p for n, p in model.backbone.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if args.use_prior:
        opt_grouped_parameters.extend(
            [
                {
                    "params": [
                        p
                        for n, p in model.diffusion_prior.named_parameters()
                        if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 1e-2,
                },
                {
                    "params": [
                        p
                        for n, p in model.diffusion_prior.named_parameters()
                        if any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.0,
                },
            ]
        )
    optimizer = torch.optim.AdamW(opt_grouped_parameters, lr=args.max_lr)

    num_iterations_per_epoch = len(train_loader)
    if args.lr_scheduler_type == "linear":
        lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, total_iters=int(np.floor(args.num_epochs * num_iterations_per_epoch)), last_epoch=-1
        )
    elif args.lr_scheduler_type == "cycle":
        total_steps = int(np.floor(args.num_epochs * num_iterations_per_epoch))
        print("total_steps", total_steps)
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.max_lr,
            total_steps=total_steps,
            final_div_factor=1000,
            last_epoch=-1,
            pct_start=2 / args.num_epochs,
        )
    else:
        lr_scheduler = None

    def _preload_epoch_batches(dataloader, max_steps: int = 0):
        cached = []
        max_steps = len(dataloader) if (max_steps is None or max_steps <= 0) else int(max_steps)

        preload_bar = tqdm(dataloader, ncols=120, disable=not is_main, desc=f"Preload")

        for i, batch in enumerate(preload_bar):
            if not isinstance(batch, (list, tuple)) or len(batch) < 6:
                raise RuntimeError("Expect fMRIDataset to return a tuple/list with at least 6 items.")

            fmri_cpu = batch[0]

            label = batch[1]

            clip_cpu = batch[4]
            vae_cpu = batch[5]
            cached.append((fmri_cpu, label, clip_cpu, vae_cpu))
            if (i + 1) >= max_steps:
                break
        return cached

    print("\nDone with model preparations!")
    num_params = utils.count_params(model)
    print(f"Total trainable params: {num_params / 1e6:.2f}M")

    epoch = 0
    losses, test_losses, lrs = [], [], []
    best_test_loss = 1e9
    torch.cuda.empty_cache()

    loaded_from_resume = False
    resume_ckpt_file = None
    if args.resume_ckpt is not None:
        print("resume from: ", args.resume_ckpt)
        if os.path.isdir(args.resume_ckpt):
            resume_ckpt_file = os.path.join(args.resume_ckpt, "last.pth")
        else:
            resume_ckpt_file = args.resume_ckpt
        resume_ckpt(
            tag="last",
            outdir=None,
            explicit_path=resume_ckpt_file,
            load_lr=True,
            load_optimizer=True,
            load_epoch=True,
            strict=True,
            multisubj_loading=False,
        )
        loaded_from_resume = True

    print(epoch)

    model, optimizer, train_loader, test_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, test_loader, lr_scheduler
    )

    raw_model = model.module if hasattr(model, "module") else model

    start_epoch = int(epoch) if loaded_from_resume else 0
    if loaded_from_resume:
        start_epoch = min(start_epoch + 1, args.num_epochs - 1)

    print(f"{args.model_name} starting with epoch {start_epoch} / {args.num_epochs}")
    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    soft_loss_temps = utils.cosine_anneal(
        0.004, 0.0075, args.num_epochs - int(args.mixup_pct * args.num_epochs)
    )

    def _finite(x):
        return torch.isfinite(x).all().item()

    def _chk(name, x):
        if not torch.isfinite(x).all():
            raise RuntimeError(f"[NaN/Inf] {name}: max={x.nan_to_num().abs().max().item()}")

    save_step = 0
    updates = 0
    for epoch in range(start_epoch, args.num_epochs):
        model.train()

        fwd_percent_correct = 0.0
        bwd_percent_correct = 0.0
        test_fwd_percent_correct = 0.0
        test_bwd_percent_correct = 0.0

        epoch_loss = 0.0
        epoch_loss_clip = 0.0
        epoch_loss_prior = 0.0

        epoch_loss_vae_prior = 0.0
        epoch_loss_vae_reg = 0.0
        epoch_loss_vae_flow = 0.0

        if args.preload:
            cached_batches = _preload_epoch_batches(train_loader)
            epoch_iter = cached_batches
        else:
            epoch_iter = train_loader

        train_bar = tqdm(epoch_iter, ncols=120, disable=not is_main)

        step_count = 0

        for batch in train_bar:
            if args.preload:
                fmri_cpu, label_cpu, clip_cpu, vae_cpu = batch
            else:
                fmri_cpu, label_cpu, clip_cpu, vae_cpu = batch[0], batch[1], batch[4], batch[5]

            fmri = fmri_cpu.to(device, dtype=data_type, non_blocking=True)
            label = label_cpu.to(device, dtype=torch.long, non_blocking=True)
            clip_target = clip_cpu.to(device, dtype=data_type, non_blocking=True)
            vae_latents = vae_cpu.to(device, dtype=data_type, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=data_type):
                voxel = fmri

                if epoch < int(args.mixup_pct * args.num_epochs) and args.bimixco_mode != 2:
                    voxel, perm, betas, select = utils.mixco(voxel)

                voxel_ridge = raw_model.ridge(voxel)

                backbone, vae_backbone, clip_voxels = raw_model.backbone(voxel_ridge)

                clip_voxels_norm = nn.functional.normalize(clip_voxels.flatten(1), dim=-1)
                clip_target_norm = nn.functional.normalize(clip_target.flatten(1), dim=-1)

                if epoch < int(args.mixup_pct * args.num_epochs):
                    if args.bimixco_mode == 2:
                        clip_voxels_norm, perm, betas, select = utils.mixco(clip_voxels_norm)
                    loss_clip = utils.mixco_nce(
                        clip_voxels_norm, clip_target_norm, temp=0.006, perm=perm, betas=betas, select=select
                    )
                else:
                    epoch_temp = soft_loss_temps[epoch - int(args.mixup_pct * args.num_epochs)]
                    loss_clip = utils.soft_clip_loss(clip_voxels_norm, clip_target_norm, temp=epoch_temp)
                loss = args.clip_scale * loss_clip

                if epoch < int(args.mixup_pct * args.num_epochs):
                    if args.bimixco_mode == 0:
                        clip_target = utils.mixco_clip_target(clip_target, perm, select, betas)
                        vae_latents = utils.mixco_clip_target(vae_latents, perm, select, betas)

                if args.use_prior:
                    loss_prior_siglip, prior_out = raw_model.diffusion_prior(
                        text_embed=backbone,
                        image_embed=clip_target,
                    )
                    loss_prior_siglip_scaled = loss_prior_siglip.float() * args.prior_scale
                    loss = loss + loss_prior_siglip_scaled
                else:
                    loss_prior_siglip = torch.tensor(0.0, device=device)

                if args.use_vae_lowlevel:
                    image_enc_pred = vae_backbone

                    vae_reg_loss = l1(image_enc_pred, vae_latents)
                    vae_loss = args.lambda_vae_reg * vae_reg_loss
                    vae_flow_loss = torch.tensor(0.0, device=device)
                else:
                    vae_loss = torch.tensor(0.0, device=device)
                    vae_reg_loss = torch.tensor(0.0, device=device)
                    vae_flow_loss = torch.tensor(0.0, device=device)
                loss = loss + vae_loss

                if args.clip_scale > 0:
                    labels = torch.arange(len(clip_voxels_norm)).to(clip_voxels_norm.device)
                    fwd_percent_correct += utils.topk(
                        utils.batchwise_cosine_similarity(clip_voxels_norm, clip_target_norm), labels, k=1
                    ).item()
                    bwd_percent_correct += utils.topk(
                        utils.batchwise_cosine_similarity(clip_target_norm, clip_voxels_norm), labels, k=1
                    ).item()

                if (
                    (not _finite(loss))
                    or (not _finite(loss_clip))
                    or (args.use_prior and not _finite(loss_prior_siglip))
                    or (args.use_vae_lowlevel and (not _finite(vae_reg_loss) or not _finite(vae_flow_loss)))
                ):
                    accelerator.print("\n[NaN/Inf detected]")
                    accelerator.print("loss:", loss.detach().float().item())
                    accelerator.print("loss_clip:", loss_clip.detach().float().item())
                    if args.use_prior:
                        accelerator.print("loss_prior_siglip:", loss_prior_siglip.detach().float().item())
                    if args.use_vae_lowlevel:
                        accelerator.print("vae_reg_loss:", vae_reg_loss.detach().float().item())
                        accelerator.print("vae_flow_loss:", vae_flow_loss.detach().float().item())

                    accelerator.print(
                        "fmri finite:",
                        torch.isfinite(fmri).all().item(),
                        "max:",
                        fmri.detach().float().abs().max().item(),
                    )
                    accelerator.print(
                        "clip_target finite:",
                        torch.isfinite(clip_target).all().item(),
                        "max:",
                        clip_target.detach().float().abs().max().item(),
                    )
                    accelerator.print(
                        "vae_latents finite:",
                        torch.isfinite(vae_latents).all().item(),
                        "max:",
                        vae_latents.detach().float().abs().max().item(),
                    )
                    raise RuntimeError("Stop on NaN/Inf for debugging.")

                utils.check_loss(loss)
                accelerator.backward(loss)
                optimizer.step()

                if lr_scheduler is not None:
                    lr_scheduler.step()

                step_count += 1
                updates += 1
                if args.max_steps and updates >= args.max_steps:
                    if args.ckpt_saving:
                        save_ckpt(
                            outdir,
                            "last",
                            epoch,
                            model,
                            optimizer,
                            lr_scheduler,
                            losses + [loss.item()],
                            test_losses,
                            lrs,
                            accelerator,
                        )
                    accelerator.print(f"Completed {updates} optimizer updates, loss={loss.item():.6f}")
                    raise SystemExit(0)

            losses.append(loss.item())
            lrs.append(optimizer.param_groups[0]["lr"])

            epoch_loss += loss.item()
            epoch_loss_clip += loss_clip.item()
            epoch_loss_prior += loss_prior_siglip.item()

            if args.use_vae_lowlevel:
                epoch_loss_vae_prior += vae_loss.item()
                epoch_loss_vae_reg += vae_reg_loss.item()
                epoch_loss_vae_flow += vae_flow_loss.item()

            train_bar.set_description(f"Epoch {epoch}")

        model.eval()
        raw_model = model.module if hasattr(model, "module") else model

        test_epoch_loss = torch.zeros((), device=device, dtype=torch.float32)
        test_fwd_correct = torch.zeros((), device=device, dtype=torch.float32)
        test_bwd_correct = torch.zeros((), device=device, dtype=torch.float32)
        test_num_batches = torch.zeros((), device=device, dtype=torch.float32)

        with torch.no_grad():
            for batch in test_loader:
                if not isinstance(batch, (list, tuple)):
                    raise RuntimeError("Expect dataset to return a tuple/list. Got non-sequence batch.")

                fmri = batch[0].to(device, dtype=data_type, non_blocking=True)
                clip_target = batch[4].to(device, dtype=data_type, non_blocking=True)
                vae_latents = batch[5].to(device, dtype=data_type, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=data_type):
                    voxel = fmri
                    voxel_ridge = raw_model.ridge(voxel)
                    backbone, vae_backbone, clip_voxels = raw_model.backbone(voxel_ridge)

                    clip_voxels_norm = nn.functional.normalize(
                        clip_voxels.flatten(1).float(), dim=-1, eps=1e-6
                    )
                    clip_target_norm = nn.functional.normalize(
                        clip_target.flatten(1).float(), dim=-1, eps=1e-6
                    )

                    loss_clip = utils.soft_clip_loss(clip_voxels_norm, clip_target_norm, temp=0.006)
                    loss = args.clip_scale * loss_clip

                    if args.use_prior:
                        loss_prior_siglip, _ = raw_model.diffusion_prior(
                            text_embed=backbone, image_embed=clip_target
                        )
                        loss = loss + loss_prior_siglip.float() * args.prior_scale

                    if args.use_vae_lowlevel:
                        vae_reg_loss_eval = l1(vae_backbone, vae_latents)
                        loss = loss + args.lambda_vae_reg * vae_reg_loss_eval

                utils.check_loss(loss)

                test_epoch_loss += loss.detach().float()
                test_num_batches += 1.0

                if args.clip_scale > 0:
                    labels = torch.arange(len(clip_voxels_norm), device=clip_voxels_norm.device)
                    test_fwd_correct += (
                        utils.topk(
                            utils.batchwise_cosine_similarity(clip_voxels_norm, clip_target_norm), labels, k=1
                        )
                        .detach()
                        .float()
                    )
                    test_bwd_correct += (
                        utils.topk(
                            utils.batchwise_cosine_similarity(clip_target_norm, clip_voxels_norm), labels, k=1
                        )
                        .detach()
                        .float()
                    )

        accelerator.wait_for_everyone()
        accelerator.reduce(test_epoch_loss, reduction="sum")
        accelerator.reduce(test_fwd_correct, reduction="sum")
        accelerator.reduce(test_bwd_correct, reduction="sum")
        accelerator.reduce(test_num_batches, reduction="sum")
        avg_test_loss = (test_epoch_loss / test_num_batches.clamp_min(1.0)).item()
        avg_test_fwd = (test_fwd_correct / test_num_batches.clamp_min(1.0)).item()
        avg_test_bwd = (test_bwd_correct / test_num_batches.clamp_min(1.0)).item()

        train_loss_tensor = torch.tensor(
            epoch_loss / max(len(train_loader), 1), device=device, dtype=torch.float32
        )
        accelerator.reduce(train_loss_tensor, reduction="sum")
        avg_train_loss = (train_loss_tensor / float(world_size)).item()

        if accelerator.is_main_process:
            test_losses.append(avg_test_loss)

            logs = {
                "train/loss": avg_train_loss,
                "test/loss": avg_test_loss,
                "train/lr": lrs[-1] if len(lrs) > 0 else optimizer.param_groups[0]["lr"],
                "train/num_steps": len(losses),
                "test/num_steps": len(test_losses),
                "train/loss_clip": epoch_loss_clip / max(len(train_loader), 1),
                "train/loss_prior_siglip": epoch_loss_prior / max(len(train_loader), 1),
                "train/loss_prior_vae": epoch_loss_vae_prior / max(len(train_loader), 1),
                "train/loss_vae_reg": epoch_loss_vae_reg / max(len(train_loader), 1),
                "train/loss_vae_flow": epoch_loss_vae_flow / max(len(train_loader), 1),
                "train/fwd_pct_correct": fwd_percent_correct / max(len(train_loader), 1),
                "train/bwd_pct_correct": bwd_percent_correct / max(len(train_loader), 1),
                "test/test_fwd_pct_correct": avg_test_fwd,
                "test/test_bwd_pct_correct": avg_test_bwd,
            }

            print(f"[Epoch {epoch}] {logs}")
            save_logs(outdir, logs, epoch)

            if args.ckpt_saving and (epoch % args.ckpt_interval == 0 or epoch == args.num_epochs - 1):
                if save_step == 0:
                    save_ckpt(
                        outdir,
                        "last",
                        epoch,
                        model,
                        optimizer,
                        lr_scheduler,
                        losses,
                        test_losses,
                        lrs,
                        accelerator,
                    )
                    save_step = 1
                else:
                    save_ckpt(
                        outdir,
                        "last_1",
                        epoch,
                        model,
                        optimizer,
                        lr_scheduler,
                        losses,
                        test_losses,
                        lrs,
                        accelerator,
                    )
                    save_step = 0

        accelerator.wait_for_everyone()
        torch.cuda.empty_cache()

    print("\n===Finished!===\n")
    if args.ckpt_saving:
        save_ckpt(
            outdir, "last", epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs, accelerator
        )

    if accelerator.is_main_process:
        plt.plot(losses)
        plt.xlabel("Steps")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.savefig(outdir + "/training_loss.png")
        plt.close()

        plt.plot(test_losses)
        plt.xlabel("Epochs")
        plt.ylabel("Test Loss")
        plt.title("Test Loss")
        plt.savefig(outdir + "/test_loss.png")
        plt.close()
