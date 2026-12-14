# Limitations

1. **Simulation only.** All data come from a toy forward model. No real scattering measurement was used; real-data performance is unknown.
   A model trained on synthetic data is not automatically valid for hardware (domain gap: operator statistics, memory-effect range, alignment, camera response, dynamics).
2. **Source images are simple.** Fashion-MNIST thumbnails (32x32, black backgrounds). Conclusions do not carry over to natural scenes or larger images.
3. **Few media.** 8 training media and 4 unseen media. Medium-to-medium variability is large (e.g. the phase-retrieval baseline behaves very differently on the two sets), so
   "generalisation to unseen media" is estimated from a small sample of media.
4. **Single training seed.** Each model was trained once (seed 0). The reported intervals are bootstrap intervals over the 500 test images
   and do **not** capture training-seed variance. Differences of a few tenths of a dB between models (including most ablation differences) should not be interpreted.
5. **Short training.** 20 epochs per model (CPU-only build environment, 1 core). Validation curves were still improving slightly for several models; larger budgets could change the ordering.
6. **Unseen-strength averages mix difficulty and generalisation.** The "unseen" strengths include both easier (0.1) and much harder (0.9, 1.0) conditions, so the seen/unseen strength comparison in Experiment 4 cannot isolate generalisation from intrinsic difficulty.
7. **Information loss at strong scattering.** As `alpha -> 1` the ballistic component vanishes and blind reconstruction approaches the level of a trivial reference; this reflects both the physics of the model and the networks' limits.
8. **Baseline asymmetry.** Phase retrieval receives the exact operator; networks do not. It also ignores noise. Its comparison with the networks is informative but not like-for-like.
9. **No perceptual loss, no uncertainty estimates.** Reconstructions are point estimates. Networks trained on one image class may produce class-typical content that is not supported by the measurement; this risk was not quantified here.
10. **Metrics.** PSNR/SSIM measure agreement with the reference image, not scientific usefulness; SSIM is computed on an 11x11-window valid region.
11. **Unverified citations.** Several references are cited from background knowledge (see `references.bib`).
12. **Computation.** All training/evaluation ran on one CPU core; absolute training times (about 1.3-10 minutes per run) are specific to that machine.

## Future work

Real paired data (e.g. the Tian Lab diffuser data once accessible); finite memory-effect and depth-dependent models; dynamic media; natural images; multiple seeds and more media;
noise-aware phase-retrieval baselines; networks that take the known operator as input; uncertainty-aware reconstruction; a sim-to-real study.
