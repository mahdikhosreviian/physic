"""Canonical time-series data model and validation.

All analysis code receives data through :class:`TimeSeries`.  The canonical
CSV format is::

    time_s,acceleration_m_s2

with time in seconds (strictly increasing) and acceleration in m/s^2.
Only SI units are accepted in version 0.1; unit conversion is intentionally
postponed until the acquisition layer is implemented and can be validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

VALID_SOURCES = ("synthetic", "manual", "sensor", "file")


class DataValidationError(ValueError):
    """Raised when input data cannot be used for scientific analysis."""


@dataclass(frozen=True)
class TimeSeries:
    """A validated-by-construction container for one scalar time series.

    ``source`` is part of the scientific contract: ``"synthetic"`` data must
    never be presented as a real measurement, and ``"sensor"`` must only be
    used for data that was actually acquired from hardware.
    """

    time_s: np.ndarray
    values: np.ndarray
    quantity: str = "acceleration"
    unit: str = "m/s^2"
    source: str = "file"
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", np.asarray(self.time_s, dtype=float))
        object.__setattr__(self, "values", np.asarray(self.values, dtype=float))


@dataclass(frozen=True)
class ValidationIssue:
    """One error or warning produced by data validation."""

    level: str  # "error" or "warning"
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Sampling statistics and validation issues for a time series."""

    n_samples: int
    duration_s: float
    median_dt_s: float
    mean_dt_s: float
    dt_std_s: float
    sampling_rate_hz: float
    jitter_ratio: float
    max_gap_s: float
    gap_count: int
    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "warning")

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def require_valid(self) -> None:
        """Raise :class:`DataValidationError` if any error-level issue exists."""
        if self.errors:
            message = "; ".join(
                f"{issue.code}: {issue.message}" for issue in self.errors
            )
            raise DataValidationError(message)


@dataclass(frozen=True)
class UniformSeries:
    """A series resampled onto a uniform time grid (for FFT analysis)."""

    time_s: np.ndarray
    values: np.ndarray
    sampling_rate_hz: float
    was_resampled: bool


def validate_timeseries(
    ts: TimeSeries,
    *,
    min_samples: int = 32,
    jitter_warning_ratio: float = 0.05,
    gap_factor: float = 5.0,
) -> ValidationReport:
    """Validate a time series and compute sampling statistics.

    Errors make the series unusable for analysis; warnings indicate conditions
    that require attention but do not by themselves invalidate the measurement
    (for example timestamp jitter or short gaps).
    """
    t = np.asarray(ts.time_s, dtype=float)
    y = np.asarray(ts.values, dtype=float)

    if t.ndim != 1 or y.ndim != 1:
        raise DataValidationError("time_s and values must be one-dimensional arrays")
    if t.shape != y.shape:
        raise DataValidationError(
            "time_s and values must have the same length "
            f"(got {t.size} and {y.size})"
        )

    issues: list[ValidationIssue] = []
    n = int(t.size)

    if not ts.quantity.strip():
        issues.append(
            ValidationIssue("error", "missing_quantity", "quantity must not be empty")
        )
    if not ts.unit.strip():
        issues.append(ValidationIssue("error", "missing_unit", "unit must not be empty"))
    if ts.source not in VALID_SOURCES:
        issues.append(
            ValidationIssue(
                "error",
                "unknown_source",
                f"source must be one of {VALID_SOURCES}, got {ts.source!r}",
            )
        )

    if n < min_samples:
        issues.append(
            ValidationIssue(
                "error",
                "too_few_samples",
                f"at least {min_samples} samples are required, got {n}",
            )
        )

    finite_time = np.isfinite(t)
    finite_values = np.isfinite(y)
    n_non_finite = int(np.count_nonzero(~finite_time | ~finite_values))
    if n_non_finite:
        issues.append(
            ValidationIssue(
                "error",
                "non_finite_values",
                f"{n_non_finite} sample(s) contain NaN or infinity",
            )
        )

    duration_s = 0.0
    median_dt = 0.0
    mean_dt = 0.0
    dt_std = 0.0
    sampling_rate = 0.0
    jitter_ratio = 0.0
    max_gap = 0.0
    gap_count = 0

    if n >= 2 and finite_time.all():
        duration_s = float(t[-1] - t[0])
        dt = np.diff(t)
        if np.any(dt <= 0):
            issues.append(
                ValidationIssue(
                    "error",
                    "time_not_strictly_increasing",
                    "time_s must be strictly increasing",
                )
            )
        positive = dt[dt > 0]
        if positive.size:
            median_dt = float(np.median(positive))
            mean_dt = float(np.mean(positive))
            dt_std = float(np.std(positive, ddof=0))
            sampling_rate = 1.0 / median_dt if median_dt > 0 else 0.0
            jitter_ratio = dt_std / median_dt if median_dt > 0 else 0.0
            max_gap = float(np.max(positive))
            gap_count = int(np.count_nonzero(positive > gap_factor * median_dt))
            if jitter_ratio > jitter_warning_ratio:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "irregular_sampling",
                        (
                            f"sampling interval jitter is {jitter_ratio:.1%} "
                            f"(warning threshold {jitter_warning_ratio:.0%}); "
                            "FFT analysis will resample onto a uniform grid"
                        ),
                    )
                )
            if gap_count:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "time_gaps",
                        (
                            f"{gap_count} gap(s) exceed {gap_factor:g}x the median "
                            f"sampling interval (largest gap {max_gap:.6g} s)"
                        ),
                    )
                )

    if finite_values.all() and n >= 2 and float(np.ptp(y)) == 0.0:
        issues.append(
            ValidationIssue(
                "error",
                "constant_signal",
                "all values are identical; there is no oscillatory signal to analyse",
            )
        )

    return ValidationReport(
        n_samples=n,
        duration_s=duration_s,
        median_dt_s=median_dt,
        mean_dt_s=mean_dt,
        dt_std_s=dt_std,
        sampling_rate_hz=sampling_rate,
        jitter_ratio=jitter_ratio,
        max_gap_s=max_gap,
        gap_count=gap_count,
        issues=tuple(issues),
    )


def ensure_uniform(ts: TimeSeries, report: ValidationReport) -> UniformSeries:
    """Return the series on a uniform grid, interpolating only if necessary.

    FFT analysis assumes uniform sampling.  When timestamps are irregular the
    signal is linearly interpolated onto a grid with the median sampling rate;
    the returned ``was_resampled`` flag is propagated to the analysis result so
    that the user knows interpolation was involved.
    """
    report.require_valid()
    t = np.asarray(ts.time_s, dtype=float)
    y = np.asarray(ts.values, dtype=float)
    dt = np.diff(t)

    if dt.size and np.allclose(dt, dt[0], rtol=1e-6, atol=0.0):
        return UniformSeries(
            time_s=t,
            values=y,
            sampling_rate_hz=1.0 / float(dt[0]),
            was_resampled=False,
        )

    rate = report.sampling_rate_hz
    if rate <= 0:
        raise DataValidationError("cannot resample: sampling rate is not positive")

    n_uniform = int(np.floor((t[-1] - t[0]) * rate)) + 1
    if n_uniform < 2:
        raise DataValidationError("cannot resample: time span is too short")

    t_uniform = t[0] + np.arange(n_uniform, dtype=float) / rate
    y_uniform = np.interp(t_uniform, t, y)
    return UniformSeries(
        time_s=t_uniform,
        values=y_uniform,
        sampling_rate_hz=rate,
        was_resampled=True,
    )
