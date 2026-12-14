# Dataset review

The build environment could reach only GitHub and PyPI (Zenodo, Google Drive, figshare, university hosts were unreachable), which
determined what could be *obtained*. Each candidate is assessed as far as it could be investigated.

| Candidate | Paired original + scattering measurement? | Multiple scattering conditions? | Accessible here? | Decision |
|---|---|---|---|---|
| Tian Lab Deep-Speckle-Correlation data (`bu-cisl`, Li et al. 2018) | Yes (per the paper: speckle patterns of displayed images through diffusers) | Yes (several diffusers) | **No** - the data link points to an unreachable host; size, format and licence of the data itself could not be confirmed | Not used. Recommended first target for real-data validation. |
| Other public speckle datasets | Not located / not verifiable in this project | - | No | Not used. |
| Fashion-MNIST (Xiao, Rasul, Vollgraf 2017) | n/a (source images only) | n/a | **Yes** - GitHub, 60,000 train + 10,000 test, 28x28 greyscale, ~30 MB, **MIT licence** [verified: arXiv page + repository README] | **Used as the source-image set.** |

**Chosen strategy: Option B - synthetic scattering data.** No real paired data could be obtained, so this is a *simulation-based
computational imaging study*. All measurements come from the forward model in `mathematical_model.md`; none is a real experimental measurement.

**Fashion-MNIST details.** Archives downloaded from the authors' GitHub repository; integrity checked by SHA-256 pins in the code, and the two
test-set archives were additionally confirmed against the MD5 values published in the repository README. Images are bilinearly resized from
28x28 to 32x32 and stored as 8-bit. Fashion-MNIST images are clean product thumbnails on black backgrounds: much simpler than natural scenes, so results do not
transfer to natural images.

**Splits (leakage control).** Source images are split *before* any scattering is simulated: 4,000 train and 500 validation images are drawn (seeded) from
the official training set, 500 test images from the official test set. Exact-duplicate image content is excluded across and within splits
(hash check, `tests/test_dataset.py`). Each source image is observed through exactly **one** random (medium, strength) pair, so no source image
generates more than one training sample. Evaluation conditions re-simulate the *test* images through the training media ("seen") and through
4 further media never used for training or validation ("unseen").

**Storage.** Raw 30 MB; processed 41 MB; simulated 41 MB; checkpoints ~90 MB (all git-ignored).
