# Deep Learning-Based Image Reconstruction Through Simulated Optical Scattering Media

*A simulation-based computational imaging study. All data are simulated; no real optical measurements were used and nothing here has been experimentally validated or published.*

## 1. Abstract
We study whether convolutional networks can reconstruct images from intensity-only measurements `y = |Hx|² + n` produced by a simplified coherent, static, memory-effect scattering model with a controllable scattered-energy fraction α. Fashion-MNIST images (32×32) were used as objects, observed through 8 random media for training and 4 unseen media for testing. We compare a raw-measurement reference, a known-operator phase-retrieval baseline, a CNN, a U-Net and a proposed residual multi-scale attention U-Net ("ScatterNet"), each trained once for 20 epochs on one CPU core. In this setting the learned models reconstruct coarse structure well at weak-to-moderate scattering (e.g. U-Net 19.94 dB PSNR at α=0.5 through seen media, against 11.35 dB for the raw measurement), but quality falls steadily as α→1 and by ≈2.3 dB (U-Net, α=0.5) when moving to unseen media. **The proposed architecture did not outperform a plain U-Net**; ablations indicate that its extra components give no measurable benefit at this scale. With the exact operator and no noise, non-learned phase retrieval beats all blind networks; under realistic noise the networks are competitive or better. Conclusions are limited by simulation, simple images, a single training seed and few media.

## 2. Introduction
Light passing through a scattering medium produces speckle that mixes spatial information, and ordinary restoration (deblurring) does not apply. Learning-based methods can approximate the inverse mapping for a given class of media. We ask: *how well can a network reconstruct from different scattering conditions, and how well does it generalise to conditions not seen in training?*

## 3. Background
See `literature_review.md`. Key ingredients: speckle statistics, the transmission-matrix and memory-effect descriptions, deep-learning inversion of static diffusers (Li et al. 2018 and others), and the phase-retrieval view of intensity-only inversion.

## 4. Research problem
Given `y` (and no knowledge of `H`), estimate `x`. The problem is ill-posed twice: the phase of `Hx` is lost, and noise limits the information at strong scattering.

## 5. Research objectives
(1) Simplified physical model; (2) reproducible synthetic pipeline; (3) CNN, U-Net and improved architecture; (4) robustness to scattering strength and noise; (5) generalisation to unseen conditions; (6) documented limitations. All were attempted; objective "obtain real data" was not achievable (see §9).

## 6. Related work
`literature_review.md`; no published method is reproduced.

## 7. Scattering physics and assumptions
Coherent monochromatic light, flat-phase amplitude objects, static linear medium, intensity detector, periodic boundaries. Simulated speckle matches fully-developed-speckle theory (contrast 0.97–1.0; exponential statistics, KS distance ≈0.003). Not modelled: absorption, depth dependence, finite memory-effect range, polarisation, dynamics, detector effects. See `mathematical_model.md`.

## 8. Mathematical formulation
`H = √(1-α) I + √α G`, with `G` a random complex circular convolution (unit energy, band-limited); `y = Poisson(|Hx|²P)/P + N(0, σ²)`; α is the scattered-energy fraction. Training strengths α∈{0.3,0.5,0.7}; evaluation strengths α∈{0.1,0.3,0.5,0.7,0.9,1.0}.

![samples](../results/figures/01_original_vs_measurement.png)
![alpha](../results/figures/02_scattering_strength_comparison.png)
![hist](../results/figures/03_intensity_distribution.png)

## 9. Dataset and data preparation
Real paired scattering data could not be obtained in the build environment (the Tian Lab dataset host was unreachable), so Option B (synthetic) was used with Fashion-MNIST (MIT) sources. 4000/500/500 train/validation/test source images, split *before* simulation, with hash-verified absence of duplicates across splits; each source image is observed once. See `dataset_review.md`.

## 10. Proposed methodology
Train all networks with the same data, optimiser (Adam, lr 2e-3, cosine schedule, 20 epochs, batch 64, gradient clipping 1.0), loss `MSE + 0.2(1−SSIM)` and seed; evaluate all methods on identical simulated test conditions.

## 11. Model architectures
* **CNN** (429k params): strided conv encoder, two middle convs, transposed-conv decoder, no skips.
* **U-Net** (482k): three encoder levels, bottleneck, decoder with skip connections, GroupNorm, sigmoid output.
* **Proposed ScatterNet** (513k): U-Net plus (i) multi-scale dilated stem (motivation: speckle grain varies with condition), (ii) residual blocks, (iii) attention gates on skips (suppress speckle-dominated skip features). Each component is switchable for ablation.
* **Phase retrieval (known H)**: projected-Adam minimisation of `½‖|Hx|²−y‖²`, 3000 iterations (selected on validation images), exact operator supplied.

## 12. Training setup
Single seed (0), CPU only (1 core, no GPU), 20 epochs, best-validation checkpoint. Training runs:

| Run               |   Parameters |   Train images |   Epochs |   Best epoch |   Train time (s, 1 CPU core) |   Final val PSNR (dB) |
|:------------------|-------------:|---------------:|---------:|-------------:|-----------------------------:|----------------------:|
| abl_loss_mse      |      512,932 |           4000 |       20 |           15 |                          472 |                 19.59 |
| abl_loss_phys     |      512,932 |           4000 |       20 |           16 |                          591 |                 19.62 |
| abl_no_attention  |      507,441 |           4000 |       20 |           14 |                          468 |                 19.76 |
| abl_no_multiscale |      511,780 |           4000 |       20 |           14 |                          470 |                 19.9  |
| abl_no_residual   |      491,428 |           4000 |       20 |           16 |                          467 |                 19.77 |
| abl_plain         |      484,785 |           4000 |       20 |           15 |                          370 |                 20.15 |
| cnn               |      429,409 |           4000 |       20 |           19 |                          323 |                 18.83 |
| data_1000         |      512,932 |           1000 |       20 |           18 |                          142 |                 17.09 |
| data_2000         |      512,932 |           2000 |       20 |           17 |                          257 |                 18.51 |
| data_500          |      512,932 |            500 |       20 |           20 |                           75 |                 15.83 |
| proposed          |      512,932 |           4000 |       20 |           17 |                          533 |                 19.74 |
| unet              |      482,449 |           4000 |       20 |           17 |                          361 |                 20.11 |

## 13. Evaluation metrics
PSNR (dB, range 1), SSIM (11×11 Gaussian window, valid region; checked against scikit-image), MSE, MAE. They measure agreement with the reference image, not usefulness. CIs are bootstrap over test images only.

## 14. Experimental results (simulated data)

### Experiment 1 - baselines (α = 0.5, medium noise)
| Method                       | PSNR dB, seen media   |   SSIM, seen | PSNR dB, unseen media   |   SSIM, unseen |
|:-----------------------------|:----------------------|-------------:|:------------------------|---------------:|
| Raw measurement (linear fit) | 11.35 [11.14, 11.59]  |        0.221 | 11.94 [11.75, 12.16]    |          0.294 |
| Phase retrieval (known H)    | 14.24 [13.79, 14.75]  |        0.388 | 16.58 [16.22, 16.91]    |          0.521 |
| CNN                          | 18.62 [18.34, 18.89]  |        0.656 | 17.03 [16.77, 17.27]    |          0.6   |
| U-Net                        | 19.94 [19.67, 20.19]  |        0.722 | 17.66 [17.39, 17.96]    |          0.659 |
| Proposed (ScatterNet)        | 19.50 [19.21, 19.78]  |        0.696 | 16.97 [16.68, 17.27]    |          0.619 |

![recon](../results/reconstructions/comparison_unseen_a0.5.png)

### Experiment 2 - scattering strength
PSNR (dB), unseen media:

| Method                       |   α=0.1 |   α=0.3 |   α=0.5 |   α=0.7 |   α=0.9 |   α=1.0 |
|:-----------------------------|--------:|--------:|--------:|--------:|--------:|--------:|
| Raw measurement (linear fit) |   14.69 |   13.11 |   11.94 |   11.04 |   10.34 |   10.11 |
| Phase retrieval (known H)    |   24.21 |   19.43 |   16.58 |   14.12 |   12.81 |   11.59 |
| CNN                          |   21.47 |   19.68 |   17.03 |   14.13 |   11.75 |   11.28 |
| U-Net                        |   23.01 |   20.76 |   17.66 |   14.31 |   11.37 |   10.87 |
| Proposed (ScatterNet)        |   22.33 |   20.08 |   16.97 |   14.04 |   11.67 |   11.16 |

![psnr](../results/figures/exp2_psnr_vs_scattering_strength.png)
![sweep](../results/reconstructions/strength_sweep_unseen_media.png)

### Experiment 3 - noise robustness (unseen media, α = 0.5)
| Method                       |   clean |   low |   medium |   high |
|:-----------------------------|--------:|------:|---------:|-------:|
| Raw measurement (linear fit) |   11.95 | 11.89 |    11.94 |  11.78 |
| Phase retrieval (known H)    |   23.83 | 17.77 |    16.58 |  13.93 |
| CNN                          |   17.09 | 17.33 |    17.03 |  14.42 |
| U-Net                        |   17.74 | 17.8  |    17.66 |  14.59 |
| Proposed (ScatterNet)        |   17.03 | 17.23 |    16.97 |  14.3  |

![noise](../results/figures/exp3_psnr_vs_noise.png)

### Experiment 4 - generalisation (mean PSNR dB)
| Method                       |   seen media / seen strengths |   seen media / unseen strengths |   unseen media / seen strengths |   unseen media / unseen strengths |
|:-----------------------------|------------------------------:|--------------------------------:|--------------------------------:|----------------------------------:|
| Raw measurement (linear fit) |                         11.48 |                           11.49 |                           12.03 |                             11.71 |
| Phase retrieval (known H)    |                         15.02 |                           18.33 |                           16.71 |                             16.2  |
| CNN                          |                         18.54 |                           15.96 |                           16.95 |                             14.84 |
| U-Net                        |                         19.95 |                           16.67 |                           17.58 |                             15.08 |
| Proposed (ScatterNet)        |                         19.54 |                           16.77 |                           17.03 |                             15.05 |

### Experiment 5 - ablation (mean over α ∈ {0.3,0.5,0.7})
| Variant                                 |   PSNR seen |   PSNR unseen |   SSIM seen |   SSIM unseen |
|:----------------------------------------|------------:|--------------:|------------:|--------------:|
| Full proposed model                     |       19.54 |         17.03 |       0.697 |         0.603 |
| MSE loss only (no SSIM term)            |       19.39 |         16.58 |       0.633 |         0.539 |
| + measurement-consistency loss (w=0.05) |       19.37 |         16.87 |       0.686 |         0.593 |
| − residual blocks                       |       19.66 |         17.56 |       0.707 |         0.629 |
| − multi-scale stem                      |       19.65 |         17.38 |       0.707 |         0.62  |
| − attention gates                       |       19.54 |         17.23 |       0.703 |         0.606 |
| − all three (plain GroupNorm U-Net)     |       19.9  |         17.65 |       0.718 |         0.638 |
| U-Net (reference baseline)              |       19.95 |         17.58 |       0.72  |         0.634 |

### Experiment 6 - training-set size (α = 0.5)
|   Training images |   PSNR seen media |   PSNR unseen media |
|------------------:|------------------:|--------------------:|
|               500 |             15.65 |               15.1  |
|              1000 |             16.89 |               15.79 |
|              2000 |             18.32 |               16.58 |
|              4000 |             19.5  |               16.97 |

![data](../results/figures/exp6_psnr_vs_training_size.png)

Further tables: `experiments.md`, `results/metrics/`.

## 15. Discussion
* **Learned vs reference.** At every strength the networks beat the raw measurement. At α=0.5 the U-Net gains ≈8.6 dB (seen media) over the fitted raw measurement.
* **Strength.** Performance decreases monotonically with α for all networks; at α≥0.9 on unseen media the networks (≈11–12 dB) are only about 1 dB above the raw-measurement reference (≈10 dB), i.e. little is recovered blindly.
* **Generalisation.** Moving from the 8 training media to 4 unseen media costs the U-Net 2.3 dB at α=0.5, a clear generalisation gap with only 8 training media. The seen/unseen *strength* comparison conflates difficulty with generalisation (limitation 6).
* **Noise.** Models trained at medium noise are almost unaffected by clean/low noise and lose ≈2.6–3.1 dB at high noise. Known-operator phase retrieval is much better on clean data (it reaches 23.8 dB vs ≤17.7 dB for networks) but degrades quickly with noise because it ignores the noise model; at medium/high noise the networks are equal or better. This asymmetry (the baseline knows H) means it is a reference, not a fair competitor.
* **Proposed model.** It beat the CNN on seen media (19.50 vs 18.62 dB at α=0.5) but was on par with it on unseen media at α≥0.5, and it did **not** beat the U-Net. Removing any of its components, or all of them, gave equal or better PSNR. We therefore have no evidence that residual blocks, the multi-scale stem or attention gates help in this setting. Differences of a few tenths of dB are within what one seed and 500 test images can resolve (CIs ≈ ±0.3 dB), so we do not rank near-ties.
* **Losses.** Removing the SSIM term lowered SSIM clearly and PSNR slightly; the measurement-consistency loss did not improve PSNR (single seed).
* **Data.** Performance rose steadily from 500 to 4000 training images without clear saturation; more data (and more media) would likely help.
* **Qualitative.** Network reconstructions recover silhouettes and mean brightness but are blurred; fine texture is lost (see reconstruction figures).

## 16. Limitations
`limitations.md`: simulation only; simple images; few media; one seed; short training; baseline asymmetry; unverified citations.

## 17. Future work
Real paired data; richer physical models; dynamic media; natural images; more seeds/media; noise-aware phase retrieval; operator-conditioned networks; uncertainty estimation.

## 18. Conclusion
In a toy coherent-scattering simulation, convolutional networks learn a useful blind inverse at weak-to-moderate scattering and degrade at strong scattering and on unseen media. A residual multi-scale attention U-Net gave no advantage over a plain U-Net here. These findings are **simulated, single-seed and not validated on real optical data**.

## 19. References
See `references.bib` (verification status of each entry is in its `note` field).
