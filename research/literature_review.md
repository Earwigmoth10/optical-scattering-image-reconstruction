# Literature review

**Scope and honesty note.** This is a focused review, not a systematic one. Publications whose bibliographic data
were checked against publisher / arXiv / author pages during this project are marked **[verified]**; others are
cited from background knowledge and marked **[not re-verified]** (see `references.bib`, field `note`). Nothing in this
repository reproduces a published method; where this project's design follows an idea from the literature, that is
stated as "inspired by".

## Starting-point references (from the project brief)

1. **Tian Lab (Boston University, Computational Imaging Systems Lab).** The URL in the brief is an image-hosting
   link rather than a research page, so it was not usable as a source. The relevant lab resources found are the lab
   website (sites.bu.edu/tianlab) and the GitHub organisation `bu-cisl`. **[verified]**
   - *Deep speckle correlation* (Li, Xue, Tian, Optica 5(10):1181, 2018; doi:10.1364/OPTICA.5.001181) **[verified]**: trains
     a network on speckle patterns from a small number of diffusers and tests on unseen diffusers, in the memory-effect regime.
     Code is public: `bu-cisl/Deep-Speckle-Correlation` (MIT). The dataset link on that page points to a host not reachable
     from this project's build environment, so it was **not** used.
   - *Robust single-shot 3D fluorescence imaging in scattering media with a simulator-trained neural network* (Alido et al.,
     Opt. Express 32, 2024) **[existence verified; complete author list/DOI to be added]**: relevant as precedent for training on
     simulated scattering and for the sim-to-real gap this project flags but does not address.
2. **Learning-based real-time imaging through dynamic scattering media** (Light: Science & Applications 13:194, 2024;
   doi:10.1038/s41377-024-01569-0) **[verified]**: addresses *dynamic* media; this project is restricted to *static* media.
3. **Computational optical imaging: challenges, opportunities, new trends, and emerging applications** (Frontiers in
   Imaging 3:1336829, 2024; doi:10.3389/fimag.2024.1336829) **[verified]**: broad context.

## Topics

**Speckle and scattering physics.** Fully developed speckle has negative-exponential intensity statistics and unit contrast
(Goodman, *Speckle Phenomena in Optics*) **[not re-verified]**; the simulator is checked against both (see `tests/test_scattering_model.py`).
The transmission-matrix description of a linear scattering medium (Popoff et al., PRL 104:100601, 2010) **[not re-verified]**
motivates the dense operator implemented here. The thin-scatterer/memory-effect regime motivates the shift-invariant operator used for training.

**Learning-based imaging through scattering.** Deep networks have been trained to invert speckle for static diffusers
(Li et al. 2018 above; Li, Deng, Lee, Sinha, Barbastathis, Optica 5:803, 2018 **[not re-verified]**) and multimode fibres
(Borhani et al., Optica 5:960, 2018 **[not re-verified]**). A recurring finding is that generalisation beyond the diffusers
seen in training is the central difficulty; this project's Experiment 4 asks the same question on a toy model.
A broad review: Barbastathis, Ozcan & Situ, Optica 6:921, 2019 **[not re-verified]**.

**Architectures.** U-Net (Ronneberger et al. 2015), residual learning (He et al. 2016), attention gates (Oktay et al. 2018),
group normalisation (Wu & He 2018) - all **[not re-verified]**. They are used as ingredients of the baselines and the proposed
model; whether they help *here* is an empirical question (Experiment 5).

**Physics-informed learning / classical inversion.** Intensity-only measurements make the inverse problem a phase-retrieval problem.
Wirtinger flow (Candès et al., IEEE TIT 61:1985, 2015) **[not re-verified]** is the canonical non-convex gradient method;
Baseline A here is a simple projected-Adam variant of the same idea, *not* a reproduction.

**Metrics.** SSIM (Wang et al., IEEE TIP 13:600, 2004) **[not re-verified]**; the implementation is cross-checked numerically against scikit-image.

## Gaps this project does and does not address

| Question from the literature | Status here |
|---|---|
| Learning on simulated scattering | Done (toy forward model). |
| Generalisation to unseen diffusers | Tested (4 unseen media; 8 training media). |
| Real experimental data | **Not available / not done.** |
| Dynamic media | Out of scope (static media only). |
| Beyond the memory effect | Out of scope (the operator is exactly shift-invariant). |
