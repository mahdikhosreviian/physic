"""Unit tests for the nonlinear damped-sinusoid fit."""

from __future__ import annotations

import numpy as np
import pytest

from smart_physics_lab.analysis.fitting import fit_damped_sinusoid
from smart_physics_lab.data.schema import DataValidationError, TimeSeries, validate_timeseries
from smart_physics_lab.data.synthetic import generate_oscillator


def test_fit_recovers_frequency_and_damping() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=0.5,
        noise_std_m_s2=0.01,
        seed=21,
    )
    report = validate_timeseries(ts)
    fit = fit_damped_sinusoid(ts, report, initial_frequency_hz=2.0)
    assert fit is not None
    assert fit.frequency_hz.value == pytest.approx(2.0, rel=0.01)
    assert fit.damping_beta_s1 is not None
    assert fit.damping_beta_s1.value == pytest.approx(0.5, rel=0.1)
    assert fit.r_squared > 0.99


def test_fit_does_not_invent_damping_for_undamped_signal() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=0.0,
        noise_std_m_s2=0.01,
        seed=22,
    )
    report = validate_timeseries(ts)
    fit = fit_damped_sinusoid(ts, report, initial_frequency_hz=2.0)
    assert fit is not None
    assert fit.frequency_hz.value == pytest.approx(2.0, rel=1e-3)
    assert fit.damping_beta_s1 is None or abs(fit.damping_beta_s1.value) < 0.05


def test_fit_handles_offset_and_phase() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=0.2,
        phase_rad=1.0,
        offset_m_s2=0.5,
        noise_std_m_s2=0.005,
        seed=23,
    )
    report = validate_timeseries(ts)
    fit = fit_damped_sinusoid(ts, report, initial_frequency_hz=2.0)
    assert fit is not None
    assert fit.offset.value == pytest.approx(0.5, abs=0.05)
    assert fit.frequency_hz.value == pytest.approx(2.0, rel=0.01)
    assert fit.damping_beta_s1 is not None
    assert fit.damping_beta_s1.value == pytest.approx(0.2, rel=0.2)


def test_fit_rejects_invalid_data() -> None:
    time_s = np.arange(100, dtype=float) / 100.0
    values = np.sin(2.0 * np.pi * 2.0 * time_s)
    values[10] = np.nan
    ts = TimeSeries(time_s=time_s, values=values)
    report = validate_timeseries(ts)
    with pytest.raises(DataValidationError):
        fit_damped_sinusoid(ts, report, initial_frequency_hz=2.0)
