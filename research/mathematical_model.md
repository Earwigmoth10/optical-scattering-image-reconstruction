# Mathematical model of the simulated measurement

## Forward model

For an object image `x` (real, non-negative amplitude, `N x N`, `N = 32`):

```
y = |H x|^2 + n
```

* `H x` is the complex optical field at the camera, `|.|^2` the intensity, `n` the camera noise.
* Coherent illumination, flat object phase (e.g. an amplitude SLM), static linear medium, intensity-only detector.
  Under *incoherent* illumination the model would not apply (intensities, not fields, would add).

## Operators (`src/scattering/operators.py`)

`H = sqrt(1-alpha) I + sqrt(alpha) G`, an unscattered ("ballistic") part plus a scattered part `G` of unit energy.
`alpha in [0,1]` is the **scattered-energy fraction**, the scattering-strength knob (0: no scattering, 1: fully developed speckle).

* **Memory-effect operator (used for all experiments).** `G` is circular convolution with a random complex PSF `g`: a circular complex Gaussian
  random field, band-limited by a circular pupil, `sum |g|^2 = 1`. In Fourier space `H_hat = sqrt(1-alpha) + sqrt(alpha) g_hat`, so
  `H x = IFFT( FFT(x) * H_hat )`. This is the thin-scatterer / optical memory-effect regime: the speckle pattern is a *shifted* copy when the object moves.
  Periodic boundary conditions are assumed.
* **Dense transmission-matrix operator (implemented, tested, not used for training).** `G` has i.i.d. `CN(0, 1/n)` entries, `n = N^2`
  (Popoff-style). It has no spatial structure, so convolutional networks have no matching inductive bias.
* **Calibration.** Each OTF is rescaled so that an object with a `1/f^2` power spectrum is transmitted with unit power gain. Without it, the
  transmitted power of smooth images varies strongly between random media (a few low-frequency gains dominate); with it a smaller variation remains
  (std of the energy ratio ~0.4-0.7 for 1/f test images). This models a per-medium exposure calibration; it does not change speckle structure.

Validation (`tests/test_scattering_model.py`): point-source speckle at `alpha=1` has contrast 0.97-1.0 and an intensity distribution within ~0.003
(KS distance) of the exponential law; operators are seed-reproducible; the convolution operator equals its dense circulant matrix.

## Noise (`src/scattering/noise.py`)

`I_meas = Poisson(I * P) / P + N(0, sigma_r^2)`, clipped at 0. `P` = peak photons at unit intensity; `sigma_r` read noise in intensity units.

| Level | P | sigma_r |
|---|---|---|
| clean | - | 0 |
| low | 2000 | 0.002 |
| medium (training) | 500 | 0.01 |
| high | 100 | 0.03 |

The mean measured intensity is ~0.16 (units where an object pixel is in [0,1]), so "medium" noise is a substantial fraction of the signal.

## What this simulation represents - and does not

**Represents:** a static, coherent, linear, memory-effect-type diffuser with controllable ballistic/scattered energy split, speckle statistics
consistent with Gaussian-field theory, and shot + read noise.

**Does not represent:** a specific physical medium; absorption; depth-dependent or anisotropic scattering; finite memory-effect range (the operator is
perfectly shift-invariant); polarisation; partial coherence; dynamic media; detector nonlinearity, pixel size/crosstalk; misalignment; optical
magnification or finite aperture beyond the pupil band-limit. **A simplified random operator does not model every scattering medium, and a model
trained on it is not validated for real hardware.**

## Why a non-learned baseline needs phase retrieval

Because the phase of `H x` is lost, `y` is a *nonlinear* function of `x`; a Tikhonov/Wiener linear inverse is not justified. Baseline A solves
`min_x 1/2 || |Hx|^2 - y ||^2, 0 <= x <= 1` with projected Adam (3000 iterations, chosen on validation images) using the **exact known** `H` of each sample - an informational advantage
over the blind networks - and ignores the noise statistics.

## Measurement-consistency loss

`L_phys = mean( (|H x_hat|^2 / c - y / c)^2 )`, `c` = training-set mean measurement. Since `E[y] = |H x|^2`, it is minimised in expectation by any `x_hat`
with the right noise-free intensity; it uses the operator only at training time. It cannot select among the many images that share one intensity pattern, and
it did not improve PSNR in Experiment 5.
