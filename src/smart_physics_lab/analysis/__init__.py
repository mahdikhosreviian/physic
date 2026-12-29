"""Scientific signal analysis."""

from .fitting import SinusoidFit, fit_damped_sinusoid
from .oscillation import (
    OscillationAnalysis,
    Spectrum,
    analyze_oscillation,
    compute_spectrum,
    estimate_damping_from_peaks,
    estimate_period_from_peaks,
)

__all__ = [
    "OscillationAnalysis",
    "SinusoidFit",
    "Spectrum",
    "analyze_oscillation",
    "compute_spectrum",
    "estimate_damping_from_peaks",
    "estimate_period_from_peaks",
    "fit_damped_sinusoid",
]
