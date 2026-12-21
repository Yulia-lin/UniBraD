# 🧠 UniBraD

**Unified Multimodal Brain Decoding**

[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Data%20%26%20Checkpoints-yellow)](https://huggingface.co/yulin225/UniBraD/tree/main)

UniBraD uses a unified Python inferencer for fMRI, EEG and MEG retrieval, neural image reconstruction, and instruction-guided image editing.

## ✨ Features

- 🧠 **Multimodal Neural Decoding** — Supports fMRI, EEG and MEG.
- 🔍 **Brain-to-Image Retrieval** — Retrieves visual representations from neural signals.
- 🖼️ **Neural Image Reconstruction** — Reconstructs visual stimuli from brain activity.
- 🎨 **Instruction-Guided Image Editing** — Edits reconstructed images through natural language instructions.
- 🚀 **Unified Inference Interface** — Provides a single Python API and CLI for multiple decoding tasks.

## 📦 Data and Model Checkpoints

The datasets and pretrained model checkpoints are available on Hugging Face.

| Resource | Download |
| :--- | :---: |
| 📁 Datasets | [Hugging Face](https://huggingface.co/yulin225/UniBraD/tree/main) |
| 🤗 Pretrained Model Checkpoints | [Hugging Face](https://huggingface.co/yulin225/UniBraD/tree/main) |

Download the assets required for your task and preserve their directory layout relative to the checkout. In the paths below, `/root` means the directory containing this README, not a required absolute path.

| Resource | Default location |
| :--- | :--- |
| Routing checkpoint | `/root/checkpoints/unibrad_retrieval_reconstruction_fmri_eeg_meg_router.pt` |
| BAGEL model files | `/root/assets/bagel_model/` |
| Raw datasets | `/root/data/datasets/` |
| Processed inputs | `/root/data/processed/` |

Set `UNIBRAD_DATA_ROOT` to use a different raw dataset directory or `UNIBRAD_BAGEL_MODEL` to use a different BAGEL model directory. The bundled BAGEL code is used by default; set `UNIBRAD_BAGEL_CODE` for an external BAGEL checkout. Existing `UNIMIND_*` variables and the legacy router filename remain supported as fallbacks.

## ⚡ Quick Start

Run these commands from the directory containing this README. The GPU setup uses Python 3.10, CUDA-enabled PyTorch 2.5.1 and FlashAttention. Building FlashAttention from source requires a CUDA toolkit compatible with the PyTorch wheel.

### 🔧 Installation

```bash
python -m pip install --upgrade pip
python -m pip install "setuptools>=68,<81" wheel packaging ninja
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-deps -e .
```

The editable install maps the checkout root to the `unibrad` package, even if the checkout directory has a different name. The public inferencer class is still named `UnifiedUniMind`.

```bash
unibrad verify
unibrad describe
```

`verify` checks that the files referenced by the router are present. `describe` reports the resolved paths and stored metrics. Use `--checkpoint` to select another router and `--root` to resolve its relative paths from another directory. After installation, `python -m unibrad.inference` provides the same CLI.

## 🧩 Inference

The following example produces an EEG reconstruction from a synthetic feature vector, then edits that image on the same model instance. Replace the vector with a preprocessed EEG sample for a data-driven reconstruction.

```python
import numpy as np
from unibrad import UnifiedUniMind

model = UnifiedUniMind.from_pretrained(device="cuda:0", seed=42)

# Neural image reconstruction
features = np.random.default_rng(42).standard_normal(
    252, dtype=np.float32
)
image = model(
    task="reconstruction",
    modality="eeg",
    neural=features
)["image"]
image.save("reconstruction.png")

# Instruction-guided image editing
edited = model(
    task="editing",
    image=image,
    prompt="Render this image in an animated style."
)
edited["image"]["image"].save("editing.png")
```

### 🔍 Brain-to-Image Retrieval

```python
result = model(
    task="retrieval",
    modality="eeg",
    neural=signals
)
```

The returned dictionary contains:

- `embedding`: L2-normalized embedding
- `clip_tokens`: CLIP tokens
- `vae_tokens`: VAE tokens
- `backbone_tokens`: Backbone tokens
- `has_siglip_prior` and `has_vae_prior`: prior-availability flags

Reconstruction returns a PIL image at `result["image"]`. Editing preserves the BAGEL response dictionary at `result["image"]`, including its generated image and optional text.

### 🧠 Neural Input Formats

Retrieval accepts a batch of flattened vectors or a single flat vector. EEG and MEG also accept a batch with separate channel and time axes. Reconstruction generates one image per call.

The fMRI checkpoint expects ROI IDs 1–9 in the following order:

| ROI ID | ROI Name |
| :---: | :--- |
| 1 | V1 |
| 2 | V2 |
| 3 | V3 |
| 4 | hV4 |
| 5 | LOC |
| 6 | FFA |
| 7 | PPA |
| 8 | EBA |
| 9 | HVC |

> [!IMPORTANT]
> When a dataset uses another numbering, map its labels by ROI name and preserve the within-ROI voxel order.

### 💻 Command-Line Interface

**Brain-to-Image Retrieval**

```bash
unibrad run --task retrieval --modality eeg \
    --neural retrieval_eeg.npy \
    --output outputs/retrieval.npz
```

**Neural Image Reconstruction**

```bash
unibrad run --task reconstruction --modality fmri \
    --neural voxels.npy \
    --roi-labels roi.npy \
    --subject-key things/sub-01 \
    --output outputs/fmri.png
```

**Instruction-Guided Image Editing**

```bash
unibrad run --task editing \
    --image source.png \
    --prompt "Render this image in an animated style." \
    --output outputs/edited.png
```

The CLI reads NumPy `.npy` features. Retrieval saves the four output tensors to an `.npz` archive. The image routes save PNGs.

Default reconstruction parameters:

| Parameter | Default |
| :--- | :---: |
| Image resolution | 512 × 512 |
| Sampling steps | 50 |
| CFG scale | 4.0 |
| Timestep shift | 3.0 |

The Python API also accepts a device-local `generator` and a `concept_prompt`. Editing accepts BAGEL controls including `num_timesteps`, `cfg_text_scale`, `cfg_img_scale` and `think`.

## 🏋️ Training

Run the examples from the checkout root using the editable install above. From any other working directory, pass the absolute path of `scripts/run.py` to Python.

Default inputs resolve from the checkout. Training outputs and evaluation results resolve under `outputs/` and `results/` in the checkout root. Set `UNIBRAD_EVAL_OUTPUT` to override both output roots. Use `python scripts/run.py train <stage> <modality> --help` for trainer options.

```bash
# Retrieval training
python scripts/run.py train retrieval eeg

# Encoder training
python scripts/run.py train encoder eeg

# Model fine-tuning
python scripts/run.py train finetune eeg
```

Replace `eeg` with `fmri` or `meg` for the other modalities.

## 📊 Evaluation

### 🔍 Retrieval and Reconstruction

```bash
python scripts/run.py retrieval
python scripts/run.py reconstruction --modality eeg
```

For a single reconstruction, add `--limit 1`. Defaults are 512 pixels, 50 sampling steps, CFG 4.0 and seed 42 plus the official sample index.

### 📈 Quantitative Evaluation

```bash
python scripts/run.py score --modalities eeg \
    --eeg_dir results/reconstruction/eeg

python scripts/run.py score-online --modality eeg \
    --input results/reconstruction/eeg
```

### 🔄 Evaluate Custom Checkpoints

To evaluate newly trained weights, pass `--modality` and `--checkpoint` to retrieval or reconstruction. For reconstruction, also pass the matching first-stage encoder with `--encoder-checkpoint`.

```bash
python scripts/run.py reconstruction --modality eeg \
    --checkpoint outputs/finetune/eeg/eeg_train_best.pt \
    --encoder-checkpoint outputs/encoders/eeg/best.pt

python scripts/run.py score
```

### 📐 Evaluation Metrics

**Image Reconstruction Metrics**

| Metric | Direction |
| :--- | :---: |
| SSIM | ↑ |
| AlexNet(2) | ↑ |
| AlexNet(5) | ↑ |
| Inception | ↑ |
| CLIP | ↑ |
| SwAV | ↓ |

The AlexNet, Inception and CLIP columns report two-way identification accuracy on a 0–1 scale. SwAV reports the mean correlation distance between paired image features.

**Caption Metrics**

- BLEU1, BLEU2, BLEU3, BLEU4
- METEOR
- ROUGE (ROUGE-L)
- CIDEr
- SPICE
- CLIP-S
- RefCLIP-S

CLIP-S compares generated text with the reference image. RefCLIP-S also uses the reference text. Pass `--metrics images` or `--metrics captions` to score one group.

### 🧪 Fixed-Seed Evaluation

To score all 500 fixed-seed test reconstructions, run the following from the checkout root.

```bash
python scripts/run.py score \
    --fmri_dir results/fixed_seed/fmri \
    --eeg_dir results/fixed_seed/eeg \
    --meg_dir results/fixed_seed/meg \
    --output_dir results/fixed_seed/metrics
```
