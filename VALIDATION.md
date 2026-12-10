# Numerical validation

The Python implementation was developed against the uploaded MATLAB repository snapshot `74fb2e1d317a701a790c5141fea3590dfae223e3`. The test suite consolidates the numerical checks from the MATLAB tests into Python tests, using NumPy random-number streams and independently evaluated mathematical identities.

Tested environment: Python 3.13, NumPy 2.3.5, SciPy 1.17.0 (statsmodels dependency), statsmodels 0.14.6, Matplotlib 3.10.8.

- 25 pytest cases passed, including 12 combinations of AR(1) oracle data sample lengths, noise levels and seeds from the MATLAB stress-test design. The three time-domain methods improved upon the noisy baseline for those 12 cases.
- All five demonstrations executed; all nine figures rendered using Matplotlib's noninteractive Agg backend.
- Default full-rank Frequency SPCA relative projection error: approximately 6.32e-16.
- Default Frequency Gaussian synthesis (30 paths): relative ensemble covariance-to-target error approximately 0.0080.
- Default seasonal/trend restoration relative error: approximately 2.78e-17.
- Additional AR(2) sensitivity cases (seed 37, noise SD 0.25): Lee's common recovery error relative to the noisy baseline was approximately 1.161 at T=800 and 1.015 at T=1600. These cases illustrate the limits of finite-filter estimation; they are reported as diagnostics rather than universal recovery guarantees.

These checks assess the implemented equations and example workflows. MATLAB was not available in the Python test environment, so a direct same-input, cross-language numerical comparison was not executed. Random streams, eigenvector phases/rotations and STL implementations may differ between languages. Application-specific scenario realism is outside these synthetic tests.
