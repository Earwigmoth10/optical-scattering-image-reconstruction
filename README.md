# Deep Learning-Based Image Reconstruction Through Simulated Optical Scattering Media

![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Tests](https://img.shields.io/badge/tests-44%20passing-brightgreen) ![Data](https://img.shields.io/badge/data-simulated-orange)

A reproducible, **simulation-based** computational-imaging study. It asks whether a neural network can reconstruct recognisable images from intensity-only measurements distorted by a simplified coherent scattering model, and how well it generalises to scattering media and strengths it has not seen during training.

---

## Contents
1. [Research question](#research-question)
2. [Forward model](#forward-model)
3. [Data exploration](#data-exploration)
4. [Methods compared](#methods-compared)
5. [Dataset and protocol](#dataset-and-protocol)
6. [Results](#results)
7. [Repository layout](#repository-layout)
8. [Installation](#installation)
9. [Reproducing the work](#reproducing-the-work)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [References and citation](#references-and-citation)

---

## Research question
Can deep learning reconstruct useful visual information from images affected by different scattering conditions, and how well does it generalise to conditions not encountered in training?

## Forward model

```
y = |H x|² + n        H = √(1−α)·I + √α·G
```

`H` combines an unscattered part with a random, unit-energy, band-limited complex convolution `G`. Measurements include Poisson + Gaussian camera noise. `α` is the scattered-energy fraction (0 = none, 1 = fully developed speckle). Simulated speckle matches Gaussian-field theory (contrast ≈ 1, exponential intensity statistics). Details, and what the model does **not** represent, are in [`research/mathematical_model.md`](research/mathematical_model.md).

```mermaid
flowchart LR
  A[Fashion-MNIST 32x32] --> B[source-level split: train / val / test]
  B --> C["forward model |Hx|²+n<br/>random medium, strength α, noise"]
  C --> D[CNN / U-Net / ScatterNet]
  C --> E[phase retrieval, known H]
  D --> F[PSNR SSIM MSE MAE]
  E --> F
  F --> G[6 experiments: baselines, strength, noise, generalisation, ablation, data size]
```

## Data exploration
Notebook `01` inspects the simulated measurements before any model is trained.

**Original images vs. simulated measurements**

<img width="1425" height="421" alt="01_original_vs_measurement" src="https://github.com/user-attachments/assets/6c9f8cc1-43a7-43b7-ad2e-c5a9ca2d118a" />

**Effect of increasing scattering strength α**

<img width="1413" height="464" alt="02_scattering_strength_comparison" src="https://github.com/user-attachments/assets/886cc92c-3211-4b99-8244-077653476825" />

**Intensity statistics: simulated speckle vs. theory**

<img width="1157" height="532" alt="03_intensity_distribution" src="https://github.com/user-attachments/assets/69faf110-6140-4614-a157-f50ad7ddc363" />

**Noise levels (clean, low, medium, high)**

<img width="960" height="260" alt="04_noise_levels" src="https://github.com/user-attachments/assets/70092e3c-24a1-4a02-94b9-df02b1e308d1" />

**Different random media at the same scattering strength**

<img width="1076" height="239" alt="05_different_media_same_strength" src="https://github.com/user-attachments/assets/99f1fe6f-571c-4179-b791-6d46066af053" />

## Methods compared

| Method | Parameters | Notes |
|---|---|---|
| Raw measurement | – | Trivial reference: linear fit of measurement to image |
| Phase retrieval | – | Non-learned, projected-Adam on `‖\|Hx\|²−y‖²`; **given the exact H** (informational advantage), ignores noise |
| CNN | 429k | Convolutional encoder–decoder, no skip connections |
| U-Net | 482k | Encoder, bottleneck, decoder, skip connections |
| **Proposed ScatterNet** | 513k | U-Net + multi-scale dilated stem + residual blocks + attention gates (each switchable for ablation) |

## Dataset and protocol
- **Source images:** Fashion-MNIST (MIT licence), resized to 32×32.
- **Why synthetic:** real paired scattering datasets (e.g. Tian Lab's) could not be reached from the build environment ([`research/dataset_review.md`](research/dataset_review.md)).
- **Splits:** source images are split *before* simulation (4000 train / 500 val / 500 test), duplicates are excluded across splits, and each source image is observed once.
- **Training conditions:** 8 media, α ∈ {0.3, 0.5, 0.7}, "medium" noise.
- **Evaluation conditions:** additionally 4 **unseen** media and α ∈ {0.1, 0.9, 1.0}.

## Results
All numbers: simulated data, 500 test images, one training seed.

### Headline comparison
PSNR (dB) at α = 0.5, medium noise. Confidence intervals are 95 % bootstrap over test images and do not include training-seed variance.

| Method | Seen media | Unseen media |
|---|---|---|
| Raw measurement | 11.35 | 11.94 |
| Phase retrieval (known H) | 14.24 | 16.58 |
| CNN | 18.62 | 17.03 |
| U-Net | **19.94** | **17.66** |
| Proposed ScatterNet | 19.50 | 16.97 |

### Key findings
- Quality falls monotonically with scattering strength; at α ≥ 0.9 the blind networks are only ~1 dB above the raw-measurement reference.
- Unseen media cost the U-Net ≈ 2.3 dB (α = 0.5) with only 8 training media.
- With the exact operator and no noise, phase retrieval (23.8 dB) beats every network (≤ 17.7 dB); with realistic noise it degrades below them.
- **The proposed components gave no measurable benefit:** the ablated "plain" variant matched the U-Net and the full model. Near-ties (a few tenths of a dB) are within single-seed uncertainty.
- More training data helped steadily (500 → 4000 images: 15.1 → 17.0 dB on unseen media).

Full tables and discussion: [`research/final_research_report.md`](research/final_research_report.md), [`research/experiments.md`](research/experiments.md).

### Qualitative reconstructions

**Seen media, α = 0.3**

<img width="1332" height="1625" alt="comparison_seen_a0 3" src="https://github.com/user-attachments/assets/4544f555-db9f-4f69-b3c7-5049231a33e7" />

**Unseen media, α = 0.5**

<img width="1332" height="1625" alt="comparison_unseen_a0 5" src="https://github.com/user-attachments/assets/bed4c0bd-c456-463c-b15f-a122e7e2627d" />

**Unseen media, α = 0.9 (strong scattering)**

<img width="1332" height="1625" alt="comparison_unseen_a0 9" src="https://github.com/user-attachments/assets/5eb9e095-5cf8-40f0-9ab9-94b681aeb559" />

**Strength sweep on unseen media**

<img width="1185" height="924" alt="strength_sweep_unseen_media" src="https://github.com/user-attachments/assets/8ffac198-e68e-49cf-879a-3c639f7183a7" />

**Example reconstruction (measurement, reconstruction, ground truth)**

<img width="1076" height="374" alt="example_reconstruction" src="https://github.com/user-attachments/assets/c978991e-a70a-4e7d-8bc3-c18c38d86181" />

### Quantitative experiments

**Experiment 2: reconstruction quality vs. scattering strength**

| PSNR | SSIM |
|---|---|
| ![PSNR vs strength]<img width="734" height="578" alt="exp2_psnr_vs_scattering_strength" src="https://github.com/user-attachments/assets/fca7ec86-9624-4948-b8ac-7ed0be5ccbba" />| ![SSIM vs strength]<img width="737" height="578" alt="exp2_ssim_vs_scattering_strength" src="https://github.com/user-attachments/assets/511cac37-ac80-4cf9-8159-cf69dee98689" />|

**Experiment 3: noise robustness (unseen media, α = 0.5)**

![PSNR vs noise]<img width="731" height="578" alt="exp3_psnr_vs_noise" src="https://github.com/user-attachments/assets/9c939f9b-8bbb-4e1e-b634-bf980e96a777" />

**Experiment 6: effect of training-set size**

![PSNR vs training size]<img width="741" height="578" alt="exp6_psnr_vs_training_size" src="https://github.com/user-attachments/assets/8994508a-7c7d-4686-a050-c87f24fd4510" />

### Training behaviour

![Training curves]<img width="1634" height="573" alt="training_curves" src="https://github.com/user-attachments/assets/c58ba9e5-4ef3-48a3-9777-b271e2585d3b" />

## Repository layout
```
configs/        YAML configs (dataset, scattering, training, one per model)
src/            data/, scattering/ (operators, forward model, noise, speckle stats), models/, losses/,
                training/, evaluation/ (metrics, evaluate, robustness, figures), inference/, utils/
scripts/        prepare_dataset, generate_scattering_data, train, evaluate, run_experiments,
                reconstruct_image, build_report
tests/          pytest suite (44 tests)
notebooks/      01 data exploration, 05 results analysis (both executed)
research/       literature review, dataset review, mathematical model, limitations, experiments,
                final report, references.bib
results/        figures, reconstructions, metrics (CSV/markdown), training curves/histories
```
Omitted on purpose: notebooks 02–04 (simulation and baselines are covered by notebook 01 and the scripts; training is script-driven) and `research_proposal.md` / `methodology.md` (their content lives in the report and `mathematical_model.md`).

## Installation
Python ≥ 3.10. CPU is sufficient; a GPU is used automatically if present (`training.device: auto`).
```bash
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                                       # 44 tests, ~10 s
```

## Reproducing the work
```bash
# 1. Data
python scripts/prepare_dataset.py                         # downloads Fashion-MNIST (~30 MB, checksum-verified)
python scripts/generate_scattering_data.py                # simulate train/val/test sets

# 2. Training (about 5-9 min per model on 1 CPU core)
python scripts/train.py --config configs/cnn.yaml
python scripts/train.py --config configs/unet.yaml
python scripts/train.py --config configs/proposed_model.yaml
python scripts/train.py --config configs/unet.yaml --epochs 2 --n-train 500 --run-name smoke   # quick smoke test

# 3. Full experiment suite
python scripts/run_experiments.py --stage train --budget 235   # all 12 runs; resumable, repeat until complete
python scripts/evaluate.py                                # full evaluation grid -> results/metrics, results/figures
python scripts/build_report.py                            # regenerate research/experiments.md and the report

# 4. Inference
python scripts/reconstruct_image.py --run unet --test-index 3 --alpha 0.5 --diffusers unseen
python scripts/reconstruct_image.py --run proposed --input my_measurement.npy --out out.png
```
`--max-seconds` / `--budget` pause training after a time limit, and the same command resumes from `checkpoints/<run>/last.pt`. Seeds are fixed (training seed 0; simulation seeds in `configs/scattering.yaml`). CPU results are reproducible on the same software stack, but bit-exact equality across platforms is not guaranteed. Checkpoints and data are git-ignored. `reconstruct_image.py --input` expects a raw-intensity measurement (`.npy`, `.npz` or image) in the simulator's units.

## Limitations
- Simulation only: toy forward model, simple images, no real data.
- Only 8 + 4 media and one training seed per model; 20 training epochs.
- The phase-retrieval baseline knows H.
- Strength-generalisation numbers mix difficulty and generalisation.
- Several citations were not re-verified.

A model trained here is **not** validated for real optical hardware. Full list: [`research/limitations.md`](research/limitations.md).

## Future work
- Real paired scattering data
- Finite memory-effect and depth-dependent models
- Dynamic media and natural images
- Multiple seeds and more media
- Operator-conditioned networks
- Uncertainty estimation

## References and citation
Bibliography with per-entry verification notes: [`research/references.bib`](research/references.bib). Starting points: Li, Xue & Tian, *Optica* 5:1181 (2018); *Light: Sci. Appl.* 13:194 (2024); *Front. Imaging* 3:1336829 (2024); Xiao et al., Fashion-MNIST (arXiv:1708.07747). No published method is reproduced here.

To cite this software see [`CITATION.cff`](CITATION.cff) (replace the placeholder author before publishing).

**Licence:** MIT
