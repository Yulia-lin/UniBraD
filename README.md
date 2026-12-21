# UniBraD

UniBraD uses one Python inferencer for fMRI, EEG and MEG retrieval, neural image reconstruction, and instruction-guided image editing. 

## Quick start

Run these commands from the directory containing this README. The GPU setup uses Python 3.10, CUDA-enabled PyTorch 2.5.1 and FlashAttention. Building FlashAttention from source requires a CUDA toolkit compatible with the PyTorch wheel.

```bash
python -m pip install "setuptools>=68,<81" wheel packaging ninja
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-deps -e .
unimind verify
unimind describe
```

`verify` checks for the routed weight files, encoder dependencies and BAGEL inference files. `describe` reports the resolved paths and the evaluation metrics stored in the binary router. After installation, `unimind`, `python inference.py` from this directory and `python -m unified_model.inference` expose the same CLI.

## Inference

The following example produces an EEG reconstruction from a synthetic feature vector, then edits that image on the same model instance. Replace the vector with a preprocessed EEG sample for a data-driven reconstruction.

```python
import numpy as np
from unified_model import UnifiedUniMind

model = UnifiedUniMind.from_pretrained(device="cuda:0", seed=42)
features = np.random.default_rng(42).standard_normal(252, dtype=np.float32)
image = model(task="reconstruction", modality="eeg", neural=features)["image"]
image.save("reconstruction.png")

edited = model(task="editing", image=image, prompt="Render this image in an animated style.")
edited["image"]["image"].save("editing.png")
```

For retrieval, call `model(task="retrieval", modality="eeg", neural=signals)`. The returned dictionary contains the L2-normalized `embedding`, `clip_tokens`, `vae_tokens`, `backbone_tokens` and prior-availability flags. Reconstruction returns a PIL image at `result["image"]`. Editing preserves the BAGEL response dictionary at `result["image"]`, including its generated image and optional text.

Retrieval accepts a batch of flattened vectors or a single flat vector. EEG and MEG also accept a batch with separate channel and time axes. Reconstruction generates one image per call. The fMRI checkpoint expects ROI IDs 1–9 in the order V1, V2, V3, hV4, LOC, FFA, PPA, EBA, HVC. When a dataset uses another numbering, map its labels by ROI name and preserve the within-ROI voxel order.

```bash
unimind run --task retrieval --modality eeg --neural retrieval_eeg.npy --output outputs/retrieval.npz
unimind run --task reconstruction --modality fmri --neural voxels.npy --roi-labels roi.npy \
  --subject-key things/sub-01 --output outputs/fmri.png
unimind run --task editing --image source.png --prompt "Render this image in an animated style." \
  --output outputs/edited.png
```

The CLI reads NumPy `.npy` features. Retrieval saves the four output tensors to an `.npz` archive. The image routes save PNGs. Reconstruction defaults to 512 pixels, 50 steps, CFG scale 4.0 and timestep shift 3.0. The Python API also accepts a device-local `generator` and a `concept_prompt`. Editing accepts BAGEL controls including `num_timesteps`, `cfg_text_scale`, `cfg_img_scale` and `think`.

## Training and evaluation

Run the examples from the checkout root using the editable install above. From any other working directory, pass the absolute path of `scripts/run.py` to Python. Default inputs resolve from the checkout. Training outputs and evaluation results resolve under `outputs/` and `results/` in the checkout root. Each trainer accepts the options shown by its own `--help`.

```bash
python scripts/run.py train retrieval eeg
python scripts/run.py train encoder eeg
python scripts/run.py train finetune eeg
python scripts/run.py retrieval
python scripts/run.py reconstruction --modality eeg
python scripts/run.py score --modalities eeg --eeg_dir results/reconstruction/eeg
python scripts/run.py score-online --modality eeg --input results/reconstruction/eeg
```

Replace `eeg` with `fmri` or `meg` for the other modalities. For a single reconstruction, add `--limit 1`. Defaults are 512 pixels, 50 sampling steps, CFG 4.0 and seed 42 plus the official sample index. To evaluate newly trained weights, pass `--modality` and `--checkpoint` to retrieval or reconstruction. For reconstruction, also pass the matching first-stage encoder with `--encoder-checkpoint`.

```bash
python scripts/run.py reconstruction --modality eeg \
  --checkpoint outputs/finetune/eeg/eeg_train_best.pt \
  --encoder-checkpoint outputs/encoders/eeg/best.pt
python scripts/run.py score
```

The image scores are SSIM ↑, AlexNet(2) ↑, AlexNet(5) ↑, Inception ↑, CLIP ↑ and SwAV ↓. The AlexNet, Inception and CLIP columns report two-way identification accuracy on a 0–1 scale. SwAV reports the mean correlation distance between paired image features. The caption scores are BLEU1, BLEU2, BLEU3, BLEU4, METEOR, ROUGE (ROUGE-L), CIDEr, SPICE, CLIP-S and RefCLIP-S. CLIP-S compares generated text with the reference image. RefCLIP-S also uses the reference text. Pass `--metrics images` or `--metrics captions` to score one group.

To score all 500 fixed-seed test reconstructions, run the following from the checkout root.

```bash
python scripts/run.py score --fmri_dir results/fixed_seed/fmri --eeg_dir results/fixed_seed/eeg --meg_dir results/fixed_seed/meg --output_dir results/fixed_seed/metrics
```