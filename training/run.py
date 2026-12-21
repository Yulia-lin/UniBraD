import argparse
import runpy
import sys

from unified_model.config import INPUTS, OUTPUTS


def main():
    parser = argparse.ArgumentParser(description="Run an official training stage")
    parser.add_argument("stage", choices=("retrieval", "encoder", "finetune"))
    parser.add_argument("modality", choices=("eeg", "fmri", "meg"))
    args, extra = parser.parse_known_args(sys.argv[1:3])
    mod = args.modality
    encoder = OUTPUTS / "encoders" / mod
    if args.stage == "retrieval":
        module = "retrieval.train_" + mod
        options = [
            "--model_name",
            "Bagel_Align_Low_VAEReg",
            "--prior_scale",
            "30",
            "--lambda_vae_flow",
            "0.0",
            "--lambda_vae_reg",
            "0.5",
            "--bimixco_mode",
            "0",
            "--mixup_pct",
            "0.0",
            "--use_vae_lowlevel",
            "--batch_size",
            {"fmri": "64", "meg": "32", "eeg": "96"}[mod],
        ]
        options += (
            ["--classifier_flag", "1", "--lambda_cls", "0.1"]
            if mod == "fmri"
            else ["--model_mode", "0", "--n_blocks", "4"]
        )
    elif args.stage == "encoder":
        options = ["--ckpt_dir", str(encoder)]
        if mod == "fmri":
            module = "reconstruction.encoder_fmri"
        else:
            module = "reconstruction.encoder_eeg_meg"
            targets = INPUTS / "eeg_meg_targets"
            options += [
                "--modality",
                mod,
                "--adapter_type",
                "shallow_siglip",
                "--batch_size",
                "256",
                "--target_npz",
                str(targets / f"{mod}_siglip_targets.npz"),
                "--split_json",
                str(targets / f"{mod}_siglip_official_train_splits.json"),
                "--token_loss_weight",
                "1.0" if mod == "eeg" else "0.0",
                "--epochs",
                "20" if mod == "eeg" else "15",
            ]
    else:
        module = "reconstruction.finetune_" + mod
        options = ["--ckpt_dir", str(OUTPUTS / "finetune" / mod)]
        if mod == "fmri":
            options += ["--dataset", "things"]
            checkpoint = encoder / "phase1b_siglip_things_best.pt"
            if checkpoint.is_file():
                options += ["--phase1b_ckpt", str(checkpoint)]
        else:
            options += ["--epochs", "228", "--max_steps", "50000"]
            if (encoder / "best.pt").is_file():
                options += [f"--{mod}_ckpt", str(encoder / "best.pt")]
    sys.argv = [sys.argv[0], *options, *extra, *sys.argv[3:]]
    runpy.run_module("unified_model.training." + module, run_name="__main__")


if __name__ == "__main__":
    main()
