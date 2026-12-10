# GDFM worked examples

Run from an installed checkout:

```bash
python examples/example_twosided.py
python examples/example_onesided.py
python examples/example_lee.py
python examples/example_frequency.py
python examples/example_seasonality.py
```

Each of the first four examples uses the same 960-observation, 12-variable synthetic model driven by two AR(2) factors, contemporaneous and lagged loadings, and local AR(1) disturbances. The random-number stream is reproducible in Python, but is not the MATLAB stream. Each method displays decomposition and sensitivity/scenario figures; the seasonal example displays preprocessing and restoration. Use `gdfm.demos.example(method, plot=False)` for headless runs.

## TwoSided [1]

The finite projector `R.filters.common` represents $K(L)$, with lags `R.filters.lags`. The first example increases q by one, refits the dynamic projector and compares common paths and filter coefficients. To generate conditional scenarios using a fixed common path:

```python
from gdfm import residual_bootstrap
xi = residual_bootstrap(R.idiosyncratic, block_length=24, n_scenarios=5, rng=42)
Y = (R.common[:, :, None] + xi) * R.scale[None, :, None] + R.mean[None, :, None]
```

The joint circular moving-block bootstrap preserves cross-series alignment within each block. It is conditional on the fitted common path and can have discontinuities at block boundaries.

## OneSided [2]

The static factor coordinates are `R.factors = R.standardized @ R.filters.staticExtraction`. Their reconstruction is `R.factors @ R.loadings.T`. Scaling factor 1 demonstrates how a change in one shared coordinate propagates through the static loadings. The scenario example fits a finite OLS VAR, resamples complete innovation rows, and adds joint residual blocks. It is not the complete Forni forecasting construction.

## Lee [3]

The finite lag filters `R.filters.factorExtraction` and `R.loadings` implement $f=B(L)X$ and $\chi=A(L)f$. The example adds a magnitude-3 shock at sample index 79 (MATLAB sample 80), propagates the fitted VAR and then the dynamic loading. Because the loading has both leads and lags, this is an offline response, not a causal impulse-response estimator. For a new factor trajectory:

```python
import numpy as np
from gdfm import simulate_var, apply_filter, residual_bootstrap

rng = np.random.default_rng(42)
p = R.var.varLags
noise = np.zeros_like(R.factors)
noise[p:] = rng.normal(size=(len(noise)-p, R.settings.q)) @ R.shockLoading.T
Fnew = simulate_var(R.var, noise, R.factors[:p])
common = apply_filter(Fnew, R.loadings, R.filters.lags)
xi = residual_bootstrap(R.idiosyncratic, 24, 1, rng)[:, :, 0]
Y = (common + xi) * R.scale + R.mean
```

The simulation conditions on the initial observed factor states. Gaussian shock independence and the fitted VAR are modeling assumptions. Cholesky normalization alone does not identify causal structural shocks.

## Frequency [4]

The example multiplies the common CPSD by a smooth positive even frequency weight while retaining the idiosyncratic CPSD. It projects the modified spectrum onto the PSD cone and reports the size of this correction. This is downstream scenario preparation, not a change to spectral estimation. It then compares full and reduced-rank static PCA projections and separately generates new Gaussian time-series samples:

```python
import numpy as np
from gdfm import prepare_psd_spectrum, spectral_synthesis
w = R.spectral.omega
weight = 1 + 1.5 * np.exp(-0.5 * ((np.abs(w)-0.8)/0.35)**2)
S, correction = prepare_psd_spectrum(R.spectral.idio + R.spectral.common*weight, w)
Ystd, info = spectral_synthesis(S, w, T=960, n_scenarios=30, rng=42)
Y = Ystd * R.scale[None, :, None] + R.mean[None, :, None]
```

The sampler interpolates to FFT frequencies, generates conjugate-symmetric Gaussian Fourier coefficients, and applies an inverse FFT. The expected finite-grid covariance is reported in `info.targetCovariance`. Sampling requires an even time length and a valid PSD target. Covariance-to-target error assesses the sampler; the separate comparison with the original data is not expected to be small after changing the target spectrum. Neither static projection nor the Gaussian example implements the GAN in [4].

## Seasonality [5]

The example adds a known 24-step periodic component and a linear trend, applies STL with trend removal, fits Lee GDFM, and restores both components to five conditional residual-bootstrap scenarios. The preprocessing function works with all four methods. It is separate from factor extraction and can use multiple known periods through MSTL.

The reconstruction error of seasonal restoration verifies addition/subtraction, not the accuracy of the estimated seasonal profile. Use the known seasonal profile in the figure to assess the illustrative extraction. All restored paths cover the same observed horizon.

References [1]–[5] are listed in the [main README](../README.md).
