# Deep Learning-Based Image Reconstruction Through Simulated Optical Scattering Media

A reproducible, **simulation-based** computational-imaging study: can a network reconstruct recognisable images from
intensity-only measurements distorted by a simplified coherent scattering model, and how well does it generalise to scattering media and strengths it has not seen?

> **Status and scope.** All data are *simulated*. No real optical measurements were used, nothing here is published or experimentally validated, and the proposed architecture
> **did not outperform a plain U-Net** in these experiments (single training seed, 20 epochs, CPU only). See [Limitations](#limitations).

## Research question
Can deep learning reconstruct useful visual information from images affected by different scattering conditions, and how well does it generalise to conditions not encountered in training?

## Forward model
`y = |H x|² + n` with `H = √(1-α)·I + √α·G` (an unscattered part plus a random, unit-energy, band-limited complex convolution `G`), Poisson + Gaussian camera noise.
`α` = scattered-energy fraction (0 = none, 1 = fully developed speckle). Simulated speckle matches Gaussian-field theory (contrast ≈ 1, exponential statistics). Details and what the model does **not** represent:
[`research/mathematical_model.md`](research/mathematical_model.md).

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

## Methods compared
| Method | Notes |
|---|---|
| Raw measurement | trivial reference: linear fit of measurement to image |
| Phase retrieval | non-learned, projected-Adam on `‖\|Hx\|²−y‖²`; **given the exact H** (informational advantage), ignores noise |
| CNN (429k params) | conv encoder–decoder, no skips |
| U-Net (482k) | encoder, bottleneck, decoder, skips |
| Proposed ScatterNet (513k) | U-Net + multi-scale dilated stem + residual blocks + attention gates (each switchable) |

## Data
Source images: Fashion-MNIST (MIT licence), resized to 32×32. Real paired scattering datasets (e.g. Tian Lab's) could not be reached from the build environment, so synthetic data are used
([`research/dataset_review.md`](research/dataset_review.md)). Source images are split *before* simulation (4000 train / 500 val / 500 test), duplicates are excluded across splits, each source image is observed once.
Training: 8 media, α ∈ {0.3, 0.5, 0.7}, "medium" noise. Evaluation also uses 4 **unseen** media and α ∈ {0.1, 0.9, 1.0}.

## Results (simulated data, 500 test images, one training seed)
PSNR in dB at α = 0.5, medium noise (95 % bootstrap CI over test images; does not include training-seed variance):

| Method | seen media | unseen media |
|---|---|---|
| Raw measurement | 11.35 | 11.94 |
| Phase retrieval (known H) | 14.24 | 16.58 |
| CNN | 18.62 | 17.03 |
| U-Net | **19.94** | **17.66** |
| Proposed ScatterNet | 19.50 | 16.97 |

Main observations (full tables and discussion: [`research/final_research_report.md`](research/final_research_report.md), [`research/experiments.md`](research/experiments.md)):
* Quality falls monotonically with scattering strength; at α ≥ 0.9 the blind networks are only ~1 dB above the raw-measurement reference.
* Unseen media cost the U-Net ≈ 2.3 dB (α = 0.5) with only 8 training media.
* With the exact operator and no noise, phase retrieval (23.8 dB) beats every network (≤ 17.7 dB); with realistic noise it degrades below them.
* **The proposed components gave no measurable benefit**: the ablated "plain" variant matched the U-Net and the full model. Near-ties (a few tenths of a dB) are within single-seed uncertainty.
* More training data helped steadily (500 → 4000 images: 15.1 → 17.0 dB on unseen media).

![comparison](results/reconstructions/comparison_unseen_a0.5.png)
![strength](results/figures/exp2_psnr_vs_scattering_strength.png)

## Repository layout
```
configs/        YAML configs (dataset, scattering, training, one per model)
src/            data/, scattering/ (operators, forward model, noise, speckle stats), models/, losses/,
                training/, evaluation/ (metrics, evaluate, robustness, figures), inference/, utils/
scripts/        prepare_dataset, generate_scattering_data, train, evaluate, run_experiments, reconstruct_image, build_report
tests/          pytest suite (44 tests)
notebooks/      01 data exploration, 05 results analysis (both executed)
research/       literature review, dataset review, mathematical model, limitations, experiments, final report, references.bib
results/        figures, reconstructions, metrics (CSV/markdown), training curves/histories
```
Omitted on purpose: notebooks 02–04 (simulation and baselines are covered by notebook 01 and the scripts; training is script-driven) and
`research_proposal.md` / `methodology.md` (their content lives in the report and `mathematical_model.md`).

## Installation
Python ≥ 3.10. CPU is sufficient; a GPU is used automatically if present (`training.device: auto`).
```bash
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                                       # 44 tests, ~10 s
```

## Reproducing the work
```bash
python scripts/prepare_dataset.py                         # downloads Fashion-MNIST (~30 MB, checksum-verified)
python scripts/generate_scattering_data.py                # simulate train/val/test sets

python scripts/train.py --config configs/cnn.yaml         # individual models (about 5-9 min each on 1 CPU core)
python scripts/train.py --config configs/unet.yaml
python scripts/train.py --config configs/proposed_model.yaml
python scripts/train.py --config configs/unet.yaml --epochs 2 --n-train 500 --run-name smoke   # quick smoke test

python scripts/run_experiments.py --stage train --budget 235   # all 12 runs; resumable - repeat until it says complete
python scripts/evaluate.py                                # full evaluation grid -> results/metrics, results/figures (resumable: --budget N)
python scripts/build_report.py                            # regenerate research/experiments.md and the report from the metrics
python scripts/reconstruct_image.py --run unet --test-index 3 --alpha 0.5 --diffusers unseen
python scripts/reconstruct_image.py --run proposed --input my_measurement.npy --out out.png
```
`--max-seconds` / `--budget` pause training after a time limit and the same command resumes from `checkpoints/<run>/last.pt`. Seeds are fixed (training seed 0; simulation seeds in `configs/scattering.yaml`);
CPU results are reproducible on the same software stack, but bit-exact equality across platforms is not guaranteed. Checkpoints and data are git-ignored.
`reconstruct_image.py --input` expects a raw-intensity measurement (`.npy`, `.npz` or image) in the simulator's units.

## Limitations
Simulation only (toy forward model, simple images, no real data); 8 + 4 media; one training seed per model; 20 training epochs; the phase-retrieval baseline knows H;
strength-generalisation numbers mix difficulty and generalisation; several citations were not re-verified. A model trained here is **not** validated for real optical hardware. Full list: [`research/limitations.md`](research/limitations.md).

## Future work
Real paired scattering data; finite memory-effect and depth-dependent models; dynamic media; natural images; multiple seeds and more media; operator-conditioned networks; uncertainty estimation.

## References and citation
Bibliography with per-entry verification notes: [`research/references.bib`](research/references.bib). Starting points: Li, Xue & Tian, *Optica* 5:1181 (2018);
*Light: Sci. Appl.* 13:194 (2024); *Front. Imaging* 3:1336829 (2024); Xiao et al., Fashion-MNIST (arXiv:1708.07747). No published method is reproduced here.
To cite this software see [`CITATION.cff`](CITATION.cff) (replace the placeholder author before publishing). Licence: MIT.
