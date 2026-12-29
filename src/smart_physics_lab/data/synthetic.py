"""Synthetic oscillator signals for testing and UI development.

Every signal produced here is explicitly labelled ``source="synthetic"``.
Synthetic data is for validating the analysis code only and must never be
reported as a laboratory measurement.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .schema import TimeSeries


def generate_oscillator(
    *,
    frequency_hz: float,
    amplitude_m: float,
    duration_s: float,
    sampling_rate_hz: float,
    beta_s1: float = 0.0,
    phase_rad: float = 0.0,
    noise_std_m_s2: float = 0.0,
    offset_m_s2: float = 0.0,
    seed: int | None = None,
) -> TimeSeries:
    """Generate a labelled synthetic mass-spring oscillator acceleration signal.

    The displacement is modelled as

        x(t) = A exp(-beta t) cos(omega_d t + phi)

    and the returned signal is the exact second derivative, i.e. the
    acceleration an ideal accelerometer would measure (plus optional white
    noise and a constant offset).

    ``frequency_hz`` is the *natural* frequency ``f0 = omega0 / (2*pi)``.
    The damped frequency is ``f_d = f0 * sqrt(1 - (beta/omega0)^2)``.

    Parameters are validated; only underdamped oscillators are generated.
    """
    for name, value in {
        "frequency_hz": frequency_hz,
        "amplitude_m": amplitude_m,
        "duration_s": duration_s,
        "sampling_rate_hz": sampling_rate_hz,
    }.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    if not math.isfinite(beta_s1) or beta_s1 < 0:
        raise ValueError("beta_s1 must be a non-negative finite number")
    if not math.isfinite(noise_std_m_s2) or noise_std_m_s2 < 0:
        raise ValueError("noise_std_m_s2 must be a non-negative finite number")
    if not math.isfinite(phase_rad):
        raise ValueError("phase_rad must be finite")
    if not math.isfinite(offset_m_s2):
        raise ValueError("offset_m_s2 must be finite")

    omega0 = 2.0 * math.pi * frequency_hz
    if beta_s1 >= omega0:
        raise ValueError(
            "only underdamped oscillators are supported "
            "(beta_s1 must be smaller than omega0)"
        )

    omega_d = math.sqrt(omega0**2 - beta_s1**2)
    n = int(math.floor(duration_s * sampling_rate_hz)) + 1
    if n < 2:
        raise ValueError(
            "duration_s and sampling_rate_hz produce fewer than 2 samples"
        )

    time_s = np.arange(n, dtype=float) / sampling_rate_hz
    theta = omega_d * time_s + phase_rad
    envelope = amplitude_m * np.exp(-beta_s1 * time_s)
    acceleration = envelope * (
        (beta_s1**2 - omega_d**2) * np.cos(theta)
        + 2.0 * beta_s1 * omega_d * np.sin(theta)
    )

    rng = np.random.default_rng(seed)
    if noise_std_m_s2 > 0:
        acceleration = acceleration + rng.normal(0.0, noise_std_m_s2, size=n)
    acceleration = acceleration + offset_m_s2

    damped_frequency_hz = omega_d / (2.0 * math.pi)
    parameters: dict[str, Any] = {
        "frequency_hz": float(frequency_hz),
        "damped_frequency_hz": float(damped_frequency_hz),
        "period_s": float(1.0 / frequency_hz),
        "damped_period_s": float(2.0 * math.pi / omega_d),
        "amplitude_m": float(amplitude_m),
        "duration_s": float(duration_s),
        "sampling_rate_hz": float(sampling_rate_hz),
        "beta_s1": float(beta_s1),
        "phase_rad": float(phase_rad),
        "noise_std_m_s2": float(noise_std_m_s2),
        "offset_m_s2": float(offset_m_s2),
        "seed": seed,
    }
    label = (
        f"SYNTHETIC oscillator acceleration (f0={frequency_hz:g} Hz, "
        f"beta={beta_s1:g} 1/s) - not a real measurement"
    )
    return TimeSeries(
        time_s=time_s,
        values=acceleration,
        quantity="acceleration",
        unit="m/s^2",
        source="synthetic",
        label=label,
        metadata={
            "data_class": "synthetic",
            "generator": "smart_physics_lab.data.synthetic.generate_oscillator",
            "formula": (
                "x(t)=A*exp(-beta*t)*cos(omega_d*t+phi); "
                "values are d2x/dt2"
            ),
            "parameters": parameters,
        },
    )
