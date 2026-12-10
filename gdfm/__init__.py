"""Generalized Dynamic Factor Model toolbox for NumPy-based workflows."""
from .core import (Result, extract, spectral_core, apply_filter, factor_var,
                   frequency_spca, select_q, spectral_to_lag)
from .preprocessing import preprocess_seasonality, restore_seasonality
from .scenarios import (residual_bootstrap, simulate_var, spectral_synthesis,
                        prepare_psd_spectrum, scenario_diagnostics)
__all__ = ['Result','extract','spectral_core','apply_filter','factor_var','frequency_spca','select_q','spectral_to_lag','preprocess_seasonality','restore_seasonality','residual_bootstrap','simulate_var','spectral_synthesis','prepare_psd_spectrum','scenario_diagnostics']
