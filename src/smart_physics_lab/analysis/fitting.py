"""Nonlinear least-squares fit of a damped sinusoid to acceleration data.

This is an optional third estimate.  It uses all samples and the full
damped-sinusoid model, but it is never allowed to silently replace the
peak/FFT estimates.  If the fit does not converge or the damping is not
statistically significant, the result is omitted with a diagnostic note.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from ..data.schema import TimeSeries, ValidationReport
from ..types import Estimate


@dataclass(frozen=True)
class SinusoidFit:
    """Result of a nonlinear damped-sinusoid fit."""

    frequency_hz: Estimate
    damping_beta_s1: Estimate | None
    amplitude: Estimate
    offset: Estimate
    phase_rad: Estimate
    r_squared: float
    rmse: float
    details: dict[str, Any] = field(default_factory=dict)


def _model(
    t: np.ndarray,
    offset: float,
    amplitude: float,
    beta: float,
    omega: float,
    phi: float,
) -> np.ndarray:
    return offset + amplitude * np.exp(-beta * t) * np.cos(omega * t + phi)


def _safe_errors(covariance: np.ndarray | None) -> np.ndarray:
    if covariance is None or not np.all(np.isfinite(covariance)):
        return np.full(5, np.nan)
    diagonal = np.diag(covariance)
    return np.where(
        diagonal >= 0.0,
        np.sqrt(np.maximum(diagonal, 0.0)),
        np.nan,
    )


def fit_damped_sinusoid(
    ts: TimeSeries,
    report: ValidationReport,
    *,
    initial_frequency_hz: float,
    initial_beta_s1: float = 0.0,
) -> SinusoidFit | None:
    """Fit ``offset + A*exp(-beta*t)*cos(omega*t+phi)`` to the signal.

    The time origin is shifted to the first sample for numerical conditioning;
    ``beta`` and ``omega`` are unaffected, while the reported phase is relative
    to that origin.  Returns ``None`` when the fit cannot be performed or does
    not converge.
    """
    report.require_valid()
    t = np.asarray(ts.time_s, dtype=float)
    y = np.asarray(ts.values, dtype=float)
    if t.size < 16 or initial_frequency_hz <= 0.0:
        return None

    time_origin = float(t[0])
    t_relative = t - time_origin
    centered = y - float(np.median(y))
    robust_range = float(
        np.percentile(centered, 99.0) - np.percentile(centered, 1.0)
    )
    if robust_range <= 0.0:
        return None

    omega_initial = 2.0 * math.pi * initial_frequency_hz
    beta_initial = max(float(initial_beta_s1), 0.01)
    initial = [
        float(np.median(y)),
        robust_range / 2.0,
        beta_initial,
        omega_initial,
        0.0,
    ]
    lower = [
        float(np.min(y)) - robust_range,
        0.0,
        0.0,
        0.5 * omega_initial,
        -2.0 * math.pi,
    ]
    upper = [
        float(np.max(y)) + robust_range,
        10.0 * robust_range,
        0.5 * omega_initial,
        1.5 * omega_initial,
        2.0 * math.pi,
    ]

    try:
        parameters, covariance = curve_fit(
            _model,
            t_relative,
            y,
            p0=initial,
            bounds=(lower, upper),
            maxfev=20000,
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return None

    if not np.all(np.isfinite(parameters)):
        return None
    offset, amplitude, beta, omega, phi = (float(value) for value in parameters)
    if amplitude <= 0.0 or omega <= 0.0:
        return None

    fitted = _model(t_relative, *parameters)
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    rmse = math.sqrt(ss_res / y.size)
    errors = _safe_errors(covariance)

    def estimate(
        value: float,
        error: float,
        unit: str,
        method: str,
        details: dict[str, Any] | None = None,
    ) -> Estimate:
        uncertainty = float(error) if np.isfinite(error) else None
        return Estimate(
            value=value,
            uncertainty=uncertainty,
            unit=unit,
            method=method,
            details=details or {},
        )

    frequency = omega / (2.0 * math.pi)
    frequency_error = (
        float(errors[3]) / (2.0 * math.pi)
        if np.isfinite(errors[3])
        else None
    )
    frequency_estimate = Estimate(
        value=frequency,
        uncertainty=frequency_error,
        unit="Hz",
        method="nonlinear least-squares damped-sinusoid fit",
        details={
            "omega_rad_s": omega,
            "omega_uncertainty_rad_s": (
                float(errors[3]) if np.isfinite(errors[3]) else None
            ),
            "r_squared": r_squared,
            "rmse_m_s2": rmse,
            "time_origin_s": time_origin,
        },
    )

    beta_error = float(errors[2]) if np.isfinite(errors[2]) else None
    damping: Estimate | None = None
    if (
        beta > 0.0
        and beta_error is not None
        and beta > 2.0 * beta_error
        and r_squared >= 0.5
    ):
        damping = Estimate(
            value=beta,
            uncertainty=beta_error,
            unit="1/s",
            method="nonlinear least-squares damped-sinusoid fit",
            details={
                "r_squared": r_squared,
                "beta_over_uncertainty": beta / beta_error if beta_error > 0 else None,
            },
        )

    amplitude_estimate = estimate(
        amplitude,
        float(errors[1]),
        "m/s^2",
        "nonlinear least-squares damped-sinusoid fit",
        {"note": "acceleration amplitude, not displacement amplitude"},
    )
    offset_estimate = estimate(
        offset,
        float(errors[0]),
        "m/s^2",
        "nonlinear least-squares damped-sinusoid fit",
    )
    phase_estimate = estimate(
        phi,
        float(errors[4]),
        "rad",
        "nonlinear least-squares damped-sinusoid fit",
        {"note": "phase is relative to the first sample"},
    )

    details: dict[str, Any] = {
        "model": "offset + amplitude*exp(-beta*t)*cos(omega*t+phi)",
        "n_samples": int(t.size),
        "time_origin_s": time_origin,
        "parameters": {
            "offset_m_s2": offset,
            "amplitude_m_s2": amplitude,
            "beta_s1": beta,
            "omega_rad_s": omega,
            "phase_rad": phi,
        },
        "parameter_errors": {
            "offset_m_s2": float(errors[0]) if np.isfinite(errors[0]) else None,
            "amplitude_m_s2": float(errors[1]) if np.isfinite(errors[1]) else None,
            "beta_s1": beta_error,
            "omega_rad_s": float(errors[3]) if np.isfinite(errors[3]) else None,
            "phase_rad": float(errors[4]) if np.isfinite(errors[4]) else None,
        },
        "r_squared": r_squared,
        "rmse_m_s2": rmse,
        "damping_is_significant": damping is not None,
        "note": (
            "Covariance-based uncertainties assume independent, identically "
            "distributed residuals. They do not include calibration, mounting "
            "or model errors."
        ),
    }
    return SinusoidFit(
        frequency_hz=frequency_estimate,
        damping_beta_s1=damping,
        amplitude=amplitude_estimate,
        offset=offset_estimate,
        phase_rad=phase_estimate,
        r_squared=r_squared,
        rmse=rmse,
        details=details,
    )
