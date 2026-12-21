from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
ROUTER = PACKAGE_ROOT / "checkpoints" / "unibrad_retrieval_reconstruction_fmri_eeg_meg_router.pt"
_LEGACY_ROUTER = ROUTER.with_name("unimind_retrieval_reconstruction_fmri_eeg_meg_router.pt")
if not ROUTER.exists() and _LEGACY_ROUTER.exists():
    ROUTER = _LEGACY_ROUTER


def _setting(name, default=None):
    return os.environ.get(f"UNIBRAD_{name}", os.environ.get(f"UNIMIND_{name}", default))


_BAGEL_CODE = _setting("BAGEL_CODE")
BAGEL_CODE = Path(_BAGEL_CODE).expanduser().resolve() if _BAGEL_CODE else None
BAGEL_MODEL = Path(_setting("BAGEL_MODEL", PACKAGE_ROOT / "assets" / "bagel_model")).expanduser().resolve()
BAGEL_FILES = ("ae.safetensors", "ema.safetensors", "llm_config.json", "vit_config.json",
               "tokenizer_config.json", "vocab.json", "merges.txt")


DATA = Path(_setting("DATA_ROOT", PACKAGE_ROOT / "data" / "datasets")).expanduser().resolve()
INPUTS = PACKAGE_ROOT / "data" / "processed"
METRIC_WEIGHTS = PACKAGE_ROOT / "assets" / "metric_weights"
BASELINES = PACKAGE_ROOT / "results" / "baselines"
RESULTS = Path(_setting("EVAL_OUTPUT", PACKAGE_ROOT / "results")).expanduser().resolve()
OUTPUTS = Path(_setting("EVAL_OUTPUT", PACKAGE_ROOT / "outputs")).expanduser().resolve()
NAMES = {"fmri": "fMRI", "eeg": "EEG", "meg": "MEG"}
SUBJECTS = {"fmri": 3, "eeg": 10, "meg": 4}


RETRIEVAL_CHECKPOINTS = {
    "fmri": PACKAGE_ROOT / "checkpoints/retrieval/Bagel_Align_Low_VAEReg_BiMixCo0.0_CLIPDiF30.0_VaeReg0.5_VaeRegLowlevel_Flow0.0_Cls0.1/last.pth",
    "eeg": PACKAGE_ROOT / "checkpoints/retrieval/Bagel_Align_Low_VAEReg_EEG_LinearMLP_B4_BiMixCo0.0_CLIPDiF30.0_VaeReg0.5_VaeRegLowlevel_Flow0.0/last.pth",
    "meg": PACKAGE_ROOT / "checkpoints/retrieval/Bagel_Align_Low_VAEReg_MEG_LinearMLP_B4_BiMixCo0.0_CLIPDiF30.0_VaeReg0.5_VaeRegLowlevel_Flow0.0/last.pth",
}

RECONSTRUCTION_CHECKPOINTS = {
    "fmri": PACKAGE_ROOT / "checkpoints/reconstruction/things_train_best.pt",
    "eeg": PACKAGE_ROOT / "checkpoints/reconstruction/eeg_train_best.pt",
    "meg": PACKAGE_ROOT / "checkpoints/reconstruction/meg_train_best.pt",
}

RECONSTRUCTION_DEPENDENCIES = {
    "fmri": PACKAGE_ROOT / "checkpoints/reconstruction_dependencies/phase1b_siglip_things_best.pt",
    "eeg": PACKAGE_ROOT / "checkpoints/reconstruction_dependencies/eeg_retrieval_best.pt",
    "meg": PACKAGE_ROOT / "checkpoints/reconstruction_dependencies/meg_retrieval_best.pt",
}

ALIASES = {
    "tasks": {
        "retrieve": "retrieval",
        "retrieval": "retrieval",
        "reconstruct": "reconstruction",
        "reconstruction": "reconstruction",
        "generate": "reconstruction",
        "edit": "editing",
        "editing": "editing",
    },
    "modalities": {
        "fmri": "fmri",
        "fMRI": "fmri",
        "eeg": "eeg",
        "EEG": "eeg",
        "meg": "meg",
        "MEG": "meg",
        "meg_linear_mlp": "meg",
    },
}


def canonical_task(value: str) -> str:
    key = str(value).strip()
    if key not in ALIASES["tasks"]:
        raise ValueError(f"Unsupported task: {value!r}")
    return ALIASES["tasks"][key]


def canonical_modality(value: str) -> str:
    key = str(value).strip()
    if key not in ALIASES["modalities"]:
        raise ValueError(f"Unsupported modality: {value!r}")
    return ALIASES["modalities"][key]


def things(modality):
    return DATA / "THINGS" / ("THINGS-" + NAMES[modality])


def feature_dir(modality):
    return DATA / "Bagel_Feats" / NAMES[modality]
