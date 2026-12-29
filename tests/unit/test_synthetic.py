"""Unit tests for the synthetic oscillator generator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from smart_physics_lab.data.synthetic import generate_oscillator


def test_undamped_acceleration_matches_analytic_formula() -> None:
    frequency_hz = 2.0
    amplitude_m = 0.02
    sampling_rate_hz = 200.0
    ts = generate_oscillator(
        frequency_hz=frequency_hz,
        amplitude_m=amplitude_m,
        duration_s=2.0,
        sampling_rate_hz=sampling_rate_hz,
        beta_s1=0.0,
        noise_std_m_s2=0.0,
    )
    omega0 = 2.0 * math.pi * frequency_hz
    expected_at_zero = -amplitude_m * omega0**2
    assert ts.values[0] == pytest.approx(expected_at_zero, rel=1e-12)

    sample = 37
    t = ts.time_s[sample]
    expected = -amplitude_m * omega0**2 * math.cos(omega0 * t)
    assert ts.values[sample] == pytest.approx(expected, rel=1e-12)


def test_synthetic_signal_is_labelled() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=1.0,
        sampling_rate_hz=100.0,
        seed=1,
    )
    assert ts.source == "synthetic"
    assert "SYNTHETIC" in ts.label
    assert ts.metadata["data_class"] == "synthetic"
    parameters = ts.metadata["parameters"]
    assert parameters["frequency_hz"] == pytest.approx(2.0)
    assert parameters["damped_frequency_hz"] == pytest.approx(2.0, rel=1e-12)


def test_damped_signal_decays() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=0.5,
        noise_std_m_s2=0.0,
    )
    first_second = np.max(np.abs(ts.values[:200]))
    last_second = np.max(np.abs(ts.values[-200:]))
    assert last_second < 0.05 * first_second


def test_noise_changes_values_but_keeps_length() -> None:
    clean = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=1.0,
        sampling_rate_hz=100.0,
        noise_std_m_s2=0.0,
        seed=7,
    )
    noisy = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=1.0,
        sampling_rate_hz=100.0,
        noise_std_m_s2=0.05,
        seed=7,
    )
    assert clean.values.shape == noisy.values.shape
    assert not np.allclose(clean.values, noisy.values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequency_hz": 0.0},
        {"amplitude_m": -0.1},
        {"duration_s": 0.0},
        {"sampling_rate_hz": 0.0},
        {"noise_std_m_s2": -0.1},
    ],
)
def test_invalid_parameters_raise(kwargs: dict) -> None:
    base = {
        "frequency_hz": 2.0,
        "amplitude_m": 0.02,
        "duration_s": 1.0,
        "sampling_rate_hz": 100.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        generate_oscillator(**base)


def test_overdamped_parameters_raise() -> None:
    with pytest.raises(ValueError):
        generate_oscillator(
            frequency_hz=1.0,
            amplitude_m=0.02,
            duration_s=1.0,
            sampling_rate_hz=100.0,
            beta_s1=2.0 * math.pi,
        )
