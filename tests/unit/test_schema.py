"""Unit tests for the canonical data model and validation."""

from __future__ import annotations

import numpy as np
import pytest

from smart_physics_lab.data.schema import (
    DataValidationError,
    TimeSeries,
    validate_timeseries,
)


def make_series(n: int = 100, rate: float = 100.0, **kwargs) -> TimeSeries:
    time_s = np.arange(n, dtype=float) / rate
    values = np.sin(2.0 * np.pi * 2.0 * time_s)
    return TimeSeries(time_s=time_s, values=values, **kwargs)


def test_valid_series_passes() -> None:
    report = validate_timeseries(make_series())
    assert report.is_valid
    assert report.n_samples == 100
    assert report.sampling_rate_hz == pytest.approx(100.0)
    assert report.jitter_ratio == pytest.approx(0.0, abs=1e-12)
    assert report.gap_count == 0


def test_nan_is_rejected() -> None:
    ts = make_series()
    values = ts.values.copy()
    values[10] = np.nan
    bad = TimeSeries(time_s=ts.time_s, values=values)
    report = validate_timeseries(bad)
    assert not report.is_valid
    assert any(issue.code == "non_finite_values" for issue in report.errors)
    with pytest.raises(DataValidationError):
        report.require_valid()


def test_non_monotonic_time_is_rejected() -> None:
    ts = make_series()
    time_s = ts.time_s.copy()
    time_s[50] = time_s[49]
    report = validate_timeseries(TimeSeries(time_s=time_s, values=ts.values))
    assert any(
        issue.code == "time_not_strictly_increasing" for issue in report.errors
    )


def test_too_few_samples_is_rejected() -> None:
    report = validate_timeseries(make_series(n=10))
    assert any(issue.code == "too_few_samples" for issue in report.errors)


def test_irregular_sampling_is_a_warning() -> None:
    rng = np.random.default_rng(0)
    dt = rng.uniform(0.008, 0.012, size=199)
    time_s = np.concatenate([[0.0], np.cumsum(dt)])
    ts = TimeSeries(time_s=time_s, values=np.sin(2.0 * np.pi * 2.0 * time_s))
    report = validate_timeseries(ts)
    assert report.is_valid
    assert any(
        issue.code == "irregular_sampling" for issue in report.warnings
    )
    assert report.jitter_ratio > 0.05


def test_gap_is_detected() -> None:
    ts = make_series(n=200, rate=100.0)
    keep = np.ones(ts.time_s.size, dtype=bool)
    keep[50:100] = False
    gap_ts = TimeSeries(
        time_s=ts.time_s[keep],
        values=ts.values[keep],
    )
    report = validate_timeseries(gap_ts)
    assert report.is_valid
    assert report.gap_count >= 1
    assert any(issue.code == "time_gaps" for issue in report.warnings)


def test_constant_signal_is_rejected() -> None:
    ts = make_series()
    report = validate_timeseries(
        TimeSeries(time_s=ts.time_s, values=np.ones_like(ts.values))
    )
    assert any(issue.code == "constant_signal" for issue in report.errors)


def test_missing_unit_is_rejected() -> None:
    report = validate_timeseries(make_series(unit=""))
    assert any(issue.code == "missing_unit" for issue in report.errors)


def test_unknown_source_is_rejected() -> None:
    report = validate_timeseries(make_series(source="unknown"))
    assert any(issue.code == "unknown_source" for issue in report.errors)


def test_shape_mismatch_raises() -> None:
    ts = make_series()
    with pytest.raises(DataValidationError):
        validate_timeseries(
            TimeSeries(time_s=ts.time_s, values=ts.values[:-1])
        )
