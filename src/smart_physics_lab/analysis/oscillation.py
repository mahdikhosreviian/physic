"""Oscillation analysis: spectral estimate, peak-interval period, damping.

The module deliberately provides two independent frequency estimates:

1. the dominant FFT peak (after optional resampling onto a uniform grid), and
2. the median interval between detected acceleration peaks.

They are cross-checked.  The peak-interval estimate is used as the primary
period when at least three peaks are available because it is usually more
precise for clean oscillatory records; the FFT result remains in the output as
a transparent cross-check.  Neither method is allowed to hide its assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import find_peaks, windows

from ..data.schema import (
    DataValidationError,
    TimeSeries,
    ValidationReport,
    ensure_uniform,
    validate_timeseries,
)
from ..types import Estimate
from .fitting import SinusoidFit, fit_damped_sinusoid


@dataclass(frozen=True)
class Spectrum:
    """Amplitude spectrum and its dominant peak."""

    frequencies_hz: np.ndarray
    amplitudes: np.ndarray
    peak_frequency_hz: float
    resolution_hz: float
    window: str
    resampled: bool


@dataclass(frozen=True)
class OscillationAnalysis:
    """Structured result of an oscillation analysis."""

    period_s: Estimate
    frequency_hz: Estimate
    angular_frequency_rad_s: Estimate
    spectral_frequency_hz: Estimate
    damping_beta_s1: Estimate | None
    sinusoid_fit: SinusoidFit | None
    peak_count: int
    methods_agree: bool
    warnings: tuple[str, ...]
    quality: dict[str, Any]
    spectrum: Spectrum
    peak_times_s: np.ndarray
    peak_values: np.ndarray


def _estimate_noise_sigma(values: np.ndarray) -> float:
    """Robust white-noise estimate from second differences.

    For white noise with standard deviation ``sigma``, the second difference
    has variance ``6 * sigma**2``.  A MAD-based estimator is used so that the
    smooth oscillation and occasional outliers do not dominate the estimate.
    The value is diagnostic only; it is not used as a formal uncertainty.
    """
    y = np.asarray(values, dtype=float)
    if y.size < 3:
        return 0.0
    d2 = np.diff(y, n=2)
    median = float(np.median(d2))
    mad = float(np.median(np.abs(d2 - median)))
    return 1.4826 * mad / math.sqrt(6.0)


def compute_spectrum(ts: TimeSeries, report: ValidationReport) -> Spectrum:
    """Compute a one-sided amplitude spectrum with a Hann window."""
    uniform = ensure_uniform(ts, report)
    y = np.asarray(uniform.values, dtype=float)
    n = y.size
    if n < 8:
        raise DataValidationError(
            "at least 8 uniform samples are required for spectral analysis"
        )

    y = y - float(np.mean(y))
    window = windows.hann(n, sym=False)
    amplitude = 2.0 * np.abs(np.fft.rfft(y * window)) / float(np.sum(window))
    frequencies = np.fft.rfftfreq(n, d=1.0 / uniform.sampling_rate_hz)

    if amplitude.size < 2:
        raise DataValidationError("signal is too short for spectral analysis")

    search = amplitude.copy()
    search[0] = 0.0  # ignore the DC bin
    k = int(np.argmax(search))
    if k == 0 or not math.isfinite(float(amplitude[k])) or float(amplitude[k]) <= 0.0:
        raise DataValidationError("no oscillatory component was found in the signal")

    resolution = float(frequencies[1] - frequencies[0])

    # Parabolic interpolation on log amplitude reduces the picket-fence bias.
    delta = 0.0
    if 0 < k < amplitude.size - 1:
        eps = 1e-300
        a = math.log(max(float(amplitude[k - 1]), eps))
        b = math.log(max(float(amplitude[k]), eps))
        c = math.log(max(float(amplitude[k + 1]), eps))
        denominator = a - 2.0 * b + c
        if abs(denominator) > 1e-12:
            delta = 0.5 * (a - c) / denominator
            delta = float(np.clip(delta, -0.5, 0.5))

    peak_frequency = float((k + delta) * resolution)
    return Spectrum(
        frequencies_hz=frequencies,
        amplitudes=amplitude,
        peak_frequency_hz=peak_frequency,
        resolution_hz=resolution,
        window="hann",
        resampled=uniform.was_resampled,
    )


def _refine_peak_times(
    time_s: np.ndarray, values: np.ndarray, peaks: np.ndarray
) -> np.ndarray:
    """Refine peak times with a local parabola through three samples.

    Acceleration peaks are flat, so white noise can move the discrete maximum
    by one or two samples.  A three-point quadratic fit gives a sub-sample
    vertex and substantially reduces that quantisation jitter.  If the local
    fit is not a maximum, the original sample time is kept.
    """
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(values, dtype=float)
    refined = t[peaks].copy()
    for position, peak in enumerate(peaks):
        index = int(peak)
        if index <= 0 or index >= y.size - 1:
            continue
        t_local = t[index - 1 : index + 2]
        y_local = y[index - 1 : index + 2]
        try:
            a, b, _ = np.polyfit(t_local, y_local, 2)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if not np.isfinite(a) or not np.isfinite(b) or a >= 0.0:
            continue
        vertex = -b / (2.0 * a)
        if t_local[0] <= vertex <= t_local[2]:
            refined[position] = vertex
    return refined


def estimate_period_from_peaks(
    ts: TimeSeries,
    report: ValidationReport,
    *,
    initial_frequency_hz: float,
) -> tuple[Estimate | None, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Estimate the period from the median interval between signal peaks.

    Peak prominence is chosen from a robust noise estimate and the signal
    range; the minimum peak distance is set to 40% of the FFT period so that
    noise ripples cannot masquerade as oscillations.  Peak times are refined
    to sub-sample resolution with a local parabola.  Returns ``None`` when
    fewer than three peaks are detected.
    """
    y = np.asarray(ts.values, dtype=float)
    centered = y - float(np.median(y))
    robust_range = float(
        np.percentile(centered, 99.0) - np.percentile(centered, 1.0)
    )
    warnings: list[str] = []
    if robust_range <= 0.0:
        return (
            None,
            np.array([], dtype=int),
            np.array([], dtype=float),
            ("signal has no usable dynamic range; peak detection skipped",),
        )

    noise_sigma = _estimate_noise_sigma(centered)
    prominence = max(5.0 * noise_sigma, 0.05 * robust_range)
    rate = report.sampling_rate_hz
    if rate <= 0 or initial_frequency_hz <= 0:
        return (
            None,
            np.array([], dtype=int),
            np.array([], dtype=float),
            (
                "sampling rate or initial frequency is not positive; "
                "peak detection skipped",
            ),
        )

    distance = max(1, int(0.4 * (1.0 / initial_frequency_hz) * rate))
    peaks, _ = find_peaks(centered, prominence=prominence, distance=distance)

    if peaks.size < 3:
        warnings.append(
            f"peak detection found only {peaks.size} peak(s); "
            "peak-based period estimate skipped"
        )
        return None, peaks, np.asarray(ts.time_s, dtype=float)[peaks], tuple(warnings)

    peak_times = _refine_peak_times(ts.time_s, centered, peaks)
    intervals = np.diff(peak_times)
    period = float(np.median(intervals))
    n_intervals = int(intervals.size)

    # Sampling quantisation gives every peak time an uncertainty of about
    # dt/sqrt(12); the difference of two peaks therefore contributes
    # 2*dt^2/12 to the interval variance.
    dt = report.median_dt_s
    quantisation_variance = 2.0 * dt**2 / 12.0
    if n_intervals >= 3:
        statistical_variance = float(np.var(intervals, ddof=1))
        uncertainty = math.sqrt(
            (statistical_variance + quantisation_variance) / n_intervals
        )
    else:
        uncertainty = math.sqrt(quantisation_variance / n_intervals)
        warnings.append(
            "period uncertainty is based on sampling quantisation only "
            "(too few intervals for a statistical estimate)"
        )

    details: dict[str, Any] = {
        "n_peaks": int(peaks.size),
        "n_intervals": n_intervals,
        "prominence": float(prominence),
        "noise_sigma_estimate": float(noise_sigma),
        "interval_std_s": (
            float(np.std(intervals, ddof=1)) if n_intervals >= 2 else None
        ),
        "interval_min_s": float(np.min(intervals)),
        "interval_max_s": float(np.max(intervals)),
        "initial_frequency_hz": float(initial_frequency_hz),
        "subsample_peak_refinement": True,
    }
    return (
        Estimate(
            value=period,
            uncertainty=uncertainty,
            unit="s",
            method="peak-interval median",
            details=details,
        ),
        peaks,
        peak_times,
        tuple(warnings),
    )


def estimate_damping_from_peaks(
    ts: TimeSeries,
    peaks: np.ndarray,
    *,
    peak_times_s: np.ndarray | None = None,
) -> tuple[Estimate | None, tuple[str, ...]]:
    """Estimate the decay rate ``beta`` from a log-linear fit of peak amplitudes.

    The fit is only reported when the decay is statistically significant
    (``beta > 2 * standard_error``) and the fit is reasonable (``R^2 >= 0.5``).
    Otherwise ``None`` is returned with an explanatory warning.  This guard
    prevents forcing a damping model onto undamped or very noisy data.

    ``peak_times_s`` may contain sub-sample refined peak times; the peak
    amplitudes themselves are taken from the sampled values at ``peaks``.
    """
    if peaks.size < 4:
        return None, ("damping not estimated: fewer than 4 peaks",)
    if peak_times_s is not None and len(peak_times_s) != peaks.size:
        raise ValueError("peak_times_s must have the same length as peaks")

    y = np.asarray(ts.values, dtype=float)
    centered = y - float(np.median(y))
    t = (
        np.asarray(peak_times_s, dtype=float)
        if peak_times_s is not None
        else np.asarray(ts.time_s, dtype=float)[peaks]
    )
    amplitudes = np.abs(centered[peaks])

    valid = np.isfinite(t) & np.isfinite(amplitudes) & (amplitudes > 0.0)
    t = t[valid]
    amplitudes = amplitudes[valid]
    if t.size < 4:
        return None, ("damping not estimated: fewer than 4 usable peaks",)

    log_amplitudes = np.log(amplitudes)
    slope, intercept = np.polyfit(t, log_amplitudes, 1)
    fitted = slope * t + intercept
    residual = log_amplitudes - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((log_amplitudes - np.mean(log_amplitudes)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0

    dof = int(t.size) - 2
    if dof <= 0:
        return None, ("damping not estimated: insufficient degrees of freedom",)

    variance = ss_res / dof
    sxx = float(np.sum((t - np.mean(t)) ** 2))
    if sxx <= 0.0:
        return None, ("damping not estimated: peak times have no spread",)

    slope_se = math.sqrt(variance / sxx)
    beta = -float(slope)

    if beta <= 0.0 or r_squared < 0.5 or beta < 2.0 * slope_se:
        warning = (
            "no statistically significant damping detected "
            f"(beta={beta:.4g} 1/s, 1-sigma={slope_se:.4g} 1/s, "
            f"R^2={r_squared:.3f})"
        )
        return None, (warning,)

    details: dict[str, Any] = {
        "n_peaks_used": int(t.size),
        "r_squared": float(r_squared),
        "slope_1_s": float(slope),
        "intercept": float(intercept),
        "peak_time_span_s": float(t[-1] - t[0]),
        "first_to_last_amplitude_ratio": float(amplitudes[0] / amplitudes[-1]),
    }
    return (
        Estimate(
            value=beta,
            uncertainty=slope_se,
            unit="1/s",
            method="log-linear fit of peak amplitudes",
            details=details,
        ),
        (),
    )


def analyze_oscillation(
    ts: TimeSeries, report: ValidationReport | None = None
) -> OscillationAnalysis:
    """Run the full oscillation analysis on a validated time series."""
    if report is None:
        report = validate_timeseries(ts)
    report.require_valid()

    spectrum = compute_spectrum(ts, report)

    peak_estimate, peaks, peak_times, peak_warnings = estimate_period_from_peaks(
        ts, report, initial_frequency_hz=spectrum.peak_frequency_hz
    )

    spectral_frequency = Estimate(
        value=spectrum.peak_frequency_hz,
        uncertainty=0.5 * spectrum.resolution_hz,
        unit="Hz",
        method="FFT dominant peak (Hann window)",
        details={
            "frequency_resolution_hz": spectrum.resolution_hz,
            "window": spectrum.window,
            "resampled_for_uniform_grid": spectrum.resampled,
        },
    )

    warnings: list[str] = [issue.message for issue in report.warnings]
    warnings.extend(peak_warnings)

    if peak_estimate is not None:
        period = peak_estimate
        frequency_value = 1.0 / period.value
        frequency_uncertainty = (
            period.uncertainty / period.value**2
            if period.uncertainty is not None
            else None
        )
        frequency = Estimate(
            value=frequency_value,
            uncertainty=frequency_uncertainty,
            unit="Hz",
            method="derived from peak-interval period",
            details={"period_method": period.method},
        )
        tolerance_hz = max(
            0.02 * spectral_frequency.value, 0.5 * spectrum.resolution_hz
        )
        difference_hz = abs(frequency_value - spectral_frequency.value)
        methods_agree = difference_hz <= tolerance_hz
        if not methods_agree:
            warnings.append(
                "peak-based and FFT frequency estimates disagree: "
                f"{frequency_value:.6g} Hz vs {spectral_frequency.value:.6g} Hz "
                f"(difference {difference_hz:.6g} Hz, tolerance {tolerance_hz:.6g} Hz)"
            )
    else:
        frequency = spectral_frequency
        period_value = 1.0 / frequency.value
        period_uncertainty = (
            frequency.uncertainty / frequency.value**2
            if frequency.uncertainty is not None
            else None
        )
        period = Estimate(
            value=period_value,
            uncertainty=period_uncertainty,
            unit="s",
            method="derived from FFT frequency",
            details={"frequency_method": frequency.method},
        )
        methods_agree = False
        warnings.append(
            "peak-based period estimate is unavailable; "
            "the FFT result is the only frequency estimate"
        )

    omega_value = 2.0 * math.pi * frequency.value
    omega_uncertainty = (
        2.0 * math.pi * frequency.uncertainty
        if frequency.uncertainty is not None
        else None
    )
    angular_frequency = Estimate(
        value=omega_value,
        uncertainty=omega_uncertainty,
        unit="rad/s",
        method="2*pi*frequency",
        details={"frequency_method": frequency.method},
    )

    damping, damping_warnings = estimate_damping_from_peaks(
        ts, peaks, peak_times_s=peak_times
    )
    warnings.extend(damping_warnings)

    sinusoid_fit: SinusoidFit | None = None
    try:
        sinusoid_fit = fit_damped_sinusoid(
            ts,
            report,
            initial_frequency_hz=frequency.value,
            initial_beta_s1=(
                damping.value if damping is not None else 0.0
            ),
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        warnings.append(f"sinusoid fit skipped: {exc}")

    if sinusoid_fit is None:
        warnings.append(
            "nonlinear sinusoid fit did not converge; "
            "peak/FFT estimates remain valid"
        )
    else:
        fit_difference = abs(
            sinusoid_fit.frequency_hz.value - frequency.value
        )
        fit_tolerance = max(
            0.02 * sinusoid_fit.frequency_hz.value,
            0.5 * spectrum.resolution_hz,
        )
        if fit_difference > fit_tolerance:
            warnings.append(
                "peak-based and sinusoid-fit frequencies disagree: "
                f"{frequency.value:.6g} Hz vs "
                f"{sinusoid_fit.frequency_hz.value:.6g} Hz "
                f"(difference {fit_difference:.6g} Hz, "
                f"tolerance {fit_tolerance:.6g} Hz)"
            )

    duration_s = report.duration_s
    n_cycles = frequency.value * duration_s
    samples_per_cycle = (
        report.sampling_rate_hz / frequency.value if frequency.value > 0 else 0.0
    )
    if n_cycles < 3.0:
        warnings.append(
            f"only {n_cycles:.2f} oscillation cycle(s) in the record; "
            "the period estimate may be unreliable"
        )
    if samples_per_cycle < 8.0:
        warnings.append(
            f"only {samples_per_cycle:.1f} samples per cycle; "
            "peak detection and FFT may be biased"
        )

    y = np.asarray(ts.values, dtype=float)
    max_count = int(np.count_nonzero(y == np.max(y)))
    min_count = int(np.count_nonzero(y == np.min(y)))
    clipping_count = max(max_count, min_count)
    clipping_fraction = clipping_count / y.size
    if clipping_count >= max(3, int(0.01 * y.size)):
        warnings.append(
            f"possible clipping/saturation: {clipping_count} samples "
            "sit at an extreme value"
        )

    quality: dict[str, Any] = {
        "n_cycles": float(n_cycles),
        "samples_per_cycle": float(samples_per_cycle),
        "signal_peak_to_peak": float(np.ptp(y)),
        "noise_sigma_estimate": float(_estimate_noise_sigma(y - np.median(y))),
        "clipping_fraction": float(clipping_fraction),
        "duration_s": float(duration_s),
    }
    if sinusoid_fit is not None:
        quality["sinusoid_fit_r_squared"] = float(sinusoid_fit.r_squared)
        quality["sinusoid_fit_rmse_m_s2"] = float(sinusoid_fit.rmse)

    return OscillationAnalysis(
        period_s=period,
        frequency_hz=frequency,
        angular_frequency_rad_s=angular_frequency,
        spectral_frequency_hz=spectral_frequency,
        damping_beta_s1=damping,
        sinusoid_fit=sinusoid_fit,
        peak_count=int(peaks.size),
        methods_agree=bool(methods_agree),
        warnings=tuple(dict.fromkeys(warnings)),
        quality=quality,
        spectrum=spectrum,
        peak_times_s=peak_times,
        peak_values=(
            np.interp(peak_times, ts.time_s, ts.values)
            if peak_times.size
            else np.array([], dtype=float)
        ),
    )
