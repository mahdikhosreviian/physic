"""Unit tests for the oscillation analysis pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from smart_physics_lab.analysis.oscillation import analyze_oscillation
from smart_physics_lab.data.schema import DataValidationError, TimeSeries
from smart_physics_lab.data.synthetic import generate_oscillator


def make_signal(**overrides):
    parameters = {
        "frequency_hz": 2.0,
        "amplitude_m": 0.02,
        "duration_s": 10.0,
        "sampling_rate_hz": 200.0,
        "noise_std_m_s2": 0.02,
        "seed": 42,
    }
    parameters.update(overrides)
    return generate_oscillator(**parameters)


def test_fft_finds_known_frequency() -> None:
    analysis = analyze_oscillation(make_signal())
    assert analysis.frequency_hz.value == pytest.approx(2.0, rel=1e-3)
    assert analysis.spectral_frequency_hz.value == pytest.approx(2.0, rel=1e-2)
    assert analysis.methods_agree


def test_period_and_frequency_are_consistent() -> None:
    analysis = analyze_oscillation(make_signal())
    assert analysis.period_s.value == pytest.approx(
        1.0 / analysis.frequency_hz.value, rel=1e-12
    )
    assert analysis.angular_frequency_rad_s.value == pytest.approx(
        2.0 * np.pi * analysis.frequency_hz.value, rel=1e-12
    )


def test_period_uncertainty_is_reported() -> None:
    analysis = analyze_oscillation(make_signal())
    assert analysis.period_s.uncertainty is not None
    assert analysis.period_s.uncertainty > 0.0
    assert analysis.frequency_hz.uncertainty is not None
    assert analysis.frequency_hz.uncertainty > 0.0


def test_damping_is_estimated_on_damped_signal() -> None:
    analysis = analyze_oscillation(
        make_signal(beta_s1=0.5, noise_std_m_s2=0.01)
    )
    assert analysis.damping_beta_s1 is not None
    assert analysis.damping_beta_s1.value == pytest.approx(0.5, rel=0.15)


def test_undamped_signal_does_not_force_a_damping_model() -> None:
    analysis = analyze_oscillation(make_signal(beta_s1=0.0))
    if analysis.damping_beta_s1 is not None:
        assert abs(analysis.damping_beta_s1.value) < 0.05


def test_constant_signal_is_rejected() -> None:
    time_s = np.arange(100, dtype=float) / 100.0
    ts = TimeSeries(time_s=time_s, values=np.ones_like(time_s))
    with pytest.raises(DataValidationError):
        analyze_oscillation(ts)


def test_too_short_signal_is_rejected() -> None:
    time_s = np.arange(10, dtype=float) / 200.0
    ts = TimeSeries(time_s=time_s, values=np.sin(2.0 * np.pi * 2.0 * time_s))
    with pytest.raises(DataValidationError):
        analyze_oscillation(ts)


def test_peaks_are_returned_for_plotting() -> None:
    analysis = analyze_oscillation(make_signal())
    assert analysis.peak_count >= 3
    assert analysis.peak_times_s.shape == analysis.peak_values.shape
    assert analysis.peak_times_s.size == analysis.peak_count


def test_sinusoid_fit_is_attached() -> None:
    analysis = analyze_oscillation(make_signal())
    assert analysis.sinusoid_fit is not None
    assert analysis.sinusoid_fit.frequency_hz.value == pytest.approx(
        2.0, rel=1e-3
    )
