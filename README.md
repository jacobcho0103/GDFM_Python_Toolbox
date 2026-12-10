# Generalized Dynamic Factor Model (GDFM) — Python Toolbox

A NumPy-based implementation of the GDFM MATLAB Toolbox for multivariate time-series analysis. It provides four GDFM representations, dynamic factor-number screening, optional seasonal adjustment, and worked demonstrations of component modification and scenario generation. The estimation algorithms follow the MATLAB reference repository; the Python API exposes the same principal array dimensions and result fields.

**MATLAB reference toolbox authors:** Young-ho Cho, Duehee Lee, and Ross Baldick.

## Installation

Python 3.10 or later is required. From the extracted repository directory:

```bash
python -m pip install -e ".[test]"
python -m gdfm.cli
python -m pytest -q
```

NumPy provides the numerical estimators, statsmodels supplies STL/MSTL, and Matplotlib provides the figures. Pytest is used for regression tests. For a normal installation without the test dependency, use `python -m pip install .`.

To display all five demonstrations:

```bash
python -m gdfm.cli --plot
```

The individual scripts in `examples/` can also be run after installation. The four estimators and scenario utilities do not require PyTorch, TensorFlow, or an accelerator.

## Methods

Let `X` be a finite real `T × n` matrix, where rows are observations and columns are variables. The estimator centers every column and standardizes by the sample standard deviation by default. Column-vector notation is used in the equations, while NumPy stores observations in rows.

| Method | Principal calculation | Main outputs |
|---|---|---|
| TwoSided [1] | $\widehat\chi_t=K(L)x_t$ | Dynamic projector, estimated common and idiosyncratic paths, finite-filter factors |
| OneSided [2] | $F=X_{\mathrm{std}}P_r$, $\widehat X^\chi=FA_0^{\mathsf T}$ | Contemporaneous static factors, loadings, generalized eigenvalues, finite OLS VAR |
| Lee [3] | $f_t=B(L)x_t$, $\widehat\chi_t=A(L)f_t$ | Dynamic filters, factors, loadings, Yule–Walker VAR, innovations and Cholesky-normalized shocks |
| Frequency [4] | $S^X(\omega)=S^\chi(\omega)+S^\xi(\omega)$, $S^\chi(\omega)=A(\omega)B(\omega)S^X(\omega)$ | CPSD matrices, spectral loadings, extraction filters, matrix-valued spectral factors |

TwoSided and Lee use finite two-sided filters (including leads) with zero boundary padding. OneSided is a contemporaneous in-sample estimator associated with [2], not the full Forni forecasting procedure. Lee estimates a finite factor VAR by Yule–Walker equations; its Cholesky-normalized shocks have whitened contemporaneous second moments but are not uniquely identified structural shocks.

### Analyze a time series

```python
from gdfm import extract, select_q
from gdfm.demos import demo_data

X, truth = demo_data()
q, screening = select_q(X, q_max=5, m=16, f=40)
R = extract(X, method="Lee", q=q, r=q, m=16, f=40, var_lags=2)

chi = R.commonWithMean          # T × n, original units, includes sample mean
xi = R.idiosyncraticOriginal   # T × n, original units
F = R.factors                   # T × q
A = R.loadings                  # n × q × (2m+1)
shocks = R.shocks               # T × q; first p rows are NaN
```

`Result` is a dictionary supporting attribute access: `R.factors` and `R["factors"]` are equivalent. Arrays use `float64` or `complex128` by default. `select_q` chooses the largest adjacent ratio of mean dynamic eigenvalues, an exploratory spectral-gap heuristic rather than a formal optimal-factor estimator.

### Frequency representation and static projection

```python
R = extract(X, method="Frequency", q=2, m=16, f=40)
SX = R.spectral.full            # n × n × (2f+1)
SC = R.spectral.common
SI = R.spectral.idio
A = R.loadings                  # n × q × (2f+1)
B = R.filters.dynamic           # q × n × (2f+1)
F = R.factors                   # q × n × (2f+1), NOT time-series factors
Xhat = R.frequencyTimeSeries.projectedOriginal
```

At each frequency, $A=V_q$, $B=A^H$, $F=BS^X$ and $S^\chi=AF$. The estimator uses the covariance-sum spectrum convention (no $1/(2\pi)$ multiplier), Bartlett-weighted lag covariances, and a centered frequency grid. Unweighted truncated covariance estimation is available through `cov_method="Normal"`; negative spectral eigenvalues are not silently clipped during fitting.

The Frequency method leaves `R.common` and other time-domain common/idio fields as `None`. Its separate default SPCA postprocessing uses an inverse Fourier transform to obtain lag covariances and the zero-lag eigenvectors $P_r$, then projects $X_{\mathrm{std}}P_rP_r^\mathsf{T}$. `static_factors` is independent of dynamic `q`; all `n` static directions are retained by default. Full rank recovers the input, even with a changed CPSD. Reduced-rank projection can change when the selected eigenspace changes. This procedure does not synthesize a random realization with a target CPSD.

```python
R = extract(X, method="Frequency", q=2, m=16, f=40, static_factors=3)
```

### Seasonal preprocessing

STL [5] and multiple-season STL (MSTL) are provided by statsmodels, separately from the GDFM estimators. Supply known seasonal periods measured in observations. A minimum of three cycles of the longest period is required.

```python
from gdfm import preprocess_seasonality, restore_seasonality

Xadj, prep = preprocess_seasonality(X, periods=[24, 168], remove_trend=True)
q, screening = select_q(Xadj, m=16, f=40)
R = extract(Xadj, method="Lee", q=q, m=16, f=40, var_lags=2)
Xrestored = restore_seasonality(Xadj, prep)
```

The default removes seasonality only; `remove_trend=True` removes the estimated trend as well. Same-horizon scenarios in adjusted-data original units can be restored using the same function. Future seasonal paths require an extrapolation rule. STL/MSTL and MATLAB's `trenddecomp` have different implementations and can produce different estimates.

## Scenario demonstrations

The core estimator fits and returns components; scenario utilities operate separately on those results. All scenarios use the shape `T × n × N` to match MATLAB.

```python
from gdfm.demos import run_all_examples, example

results = run_all_examples(include_seasonality=True, plot=False)
Rlee = results.Lee
Ylee = Rlee.scenarios            # 960 × 12 × 5
Rfreq = results.Frequency
Yfreq = Rfreq.scenarios          # 960 × 12 × 30
```

| Example | Sensitivity | Scenario mechanism |
|---|---|---|
| TwoSided | Change q and the dynamic projector | Fixed common path with joint residual block bootstrap |
| OneSided | Scale the first static factor | Finite OLS VAR, resampled joint innovations and residual blocks |
| Lee | Perturb a normalized shock | Gaussian innovations through the fitted VAR and dynamic loading, plus residual blocks |
| Frequency | Modify common CPSD by an even frequency weight; compare static projections | PSD preparation and Gaussian Fourier synthesis |
| Seasonality | Remove periodic structure and trend | Lee conditional scenarios with deterministic component restoration |

See [examples/README.md](examples/README.md) for methods, diagnostics and the direct generation APIs. These are illustrative stochastic models, not validated application-specific scenario generators or reproductions of the GAN in [4].

## Using the toolbox with AI libraries

The library returns standard NumPy arrays and does not impose an AI framework. Time-domain factors can be used as low-dimensional modeling inputs; generated scenarios can be transposed to the common batch-first format:

```python
import numpy as np

Y = results.Lee.scenarios                       # (T, n, N)
Y_batch = np.moveaxis(Y, -1, 0).astype(np.float32) # (N, T, n)
np.save("lee_scenarios.npy", Y_batch)

# Optional, if PyTorch is installed:
# import torch
# tensor = torch.from_numpy(Y_batch)
```

Frequency factors are complex matrix-valued spectral quantities, not time-domain features. A model may represent them using real and imaginary channels or another explicitly defined complex representation. Keep the original spectral symmetry and positive-semidefinite constraints in mind if modifying spectra.

**Offline versus predictive use:** the estimators use full-sample covariances and some use future observations. Do not fit them across training and held-out data when evaluating prediction. Fit preprocessing and extraction on training data only; the package does not implement a causal streaming transform or differentiable GDFM fitting.

## MATLAB to Python interface

| MATLAB function | Python equivalent |
|---|---|
| `GDFM_Extract` | `gdfm.extract` |
| `GDFM_SpectralCore` | `gdfm.spectral_core` |
| `GDFM_ApplyFilter` | `gdfm.apply_filter` |
| `GDFM_OneSidedFactors`, `GDFM_LeeDynamic` | `gdfm.core.one_sided_factors`, `gdfm.core.lee_dynamic` |
| `GDFM_FactorVAR` | `gdfm.factor_var` |
| `GDFM_FrequencySPCA` | `gdfm.frequency_spca` |
| `GDFM_SelectQ` | `gdfm.select_q` |
| `GDFM_PreprocessSeasonality`, `GDFM_RestoreSeasonality` | `gdfm.preprocess_seasonality`, `gdfm.restore_seasonality` |
| `GDFM_DemoResidualBootstrap`, `GDFM_DemoSimulateVAR` | `gdfm.residual_bootstrap`, `gdfm.simulate_var` |
| `GDFM_DemoSpectralSynthesis`, `GDFM_DemoScenarioDiagnostics` | `gdfm.spectral_synthesis`, `gdfm.scenario_diagnostics` |
| `GDFM_RunAllExamples`, `GDFM_CheckInstallation` | `gdfm.demos.run_all_examples`, `gdfm.cli.check_installation` |

`extract` arguments: `method`, `q`, `r`, `m`, `f`, `cov_method`, `var_lags`, `standardize`, and `static_factors`. Defaults follow the MATLAB reference. Python indices are zero-based, so zero frequency is at index `f`, and the first valid VAR innovation is at index `p`. Unavailable outputs are `None` rather than empty MATLAB matrices. The seeded synthetic generators have equivalent model specifications but use NumPy random streams, not MATLAB random streams. Eigenvectors can differ by phase/sign or rotations of repeated eigenspaces. Direct numerical cross-language comparison should use identical data and compare invariant quantities, not arbitrary individual eigenvectors. The Python test suite checks mathematical identities, recovery and scenario workflows; it does not assert bitwise MATLAB parity.

## Validation

Run `python -m pytest -q`. The suite checks spectral identities and symmetry, lag-filter boundaries, time-series reconstruction, full and reduced SPCA, known-VAR coefficient recovery, covariance whitening, 12 AR(1) oracle cases, two additional AR(2) diagnostics, Gaussian spectral synthesis, all examples and STL/MSTL restoration. The analytic spectral oracle is a finite-sample estimation diagnostic. Finite filters are approximations; recovery need not outperform the noisy baseline on every dataset. See [VALIDATION.md](VALIDATION.md) for the tested environment and results.

## References

[1] M. Forni, M. Hallin, M. Lippi, and L. Reichlin, “The generalized dynamic-factor model: Identification and estimation,” *Rev. Econ. Stat.*, vol. 82, no. 4, pp. 540–554, Nov. 2000, doi: [10.1162/003465300559037](https://doi.org/10.1162/003465300559037).

[2] M. Forni, M. Hallin, M. Lippi, and L. Reichlin, “The generalized dynamic factor model: One-sided estimation and forecasting,” *J. Amer. Stat. Assoc.*, vol. 100, no. 471, pp. 830–840, Sep. 2005, doi: [10.1198/016214504000002050](https://doi.org/10.1198/016214504000002050).

[3] D. Lee and R. Baldick, “Load and wind power scenario generation through the generalized dynamic factor model,” *IEEE Trans. Power Syst.*, vol. 32, no. 1, pp. 400–410, Jan. 2017, doi: [10.1109/TPWRS.2016.2562718](https://doi.org/10.1109/TPWRS.2016.2562718).

[4] Y.-H. Cho, H. Zhu, J. Im, D. Lee, and R. Baldick, “Wind power scenario generation based on the generalized dynamic factor model and generative adversarial network,” *IEEE Trans. Power Syst.*, vol. 41, no. 2, pp. 1135–1147, Mar. 2026, doi: [10.1109/TPWRS.2025.3615610](https://doi.org/10.1109/TPWRS.2025.3615610).

[5] R. B. Cleveland, W. S. Cleveland, J. E. McRae, and I. Terpenning, “STL: A seasonal-trend decomposition procedure based on Loess,” *J. Official Stat.*, vol. 6, no. 1, pp. 3–73, 1990.

Citation metadata for this software is provided in [CITATION.cff](CITATION.cff).
