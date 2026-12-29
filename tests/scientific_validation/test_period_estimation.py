"""Scientific validation: does the analysis recover known synthetic values?

These tests are the numerical contract of the analysis core.  They use
synthetic signals with known parameters and explicit tolerances.  They do not
claim any experimental accuracy for the future hardware setup.
"""

from __future__ import annotations

import numpy as np
import pytest

from smart_physics_lab.analysis.oscillation import analyze_oscillation
from smart_physics_lab.data.schema import TimeSeries, validate_timeseries
from smart_physics_lab.data.synthetic import generate_oscillator


@pytest.mark.parametrize("frequency_hz", [0.5, 1.0, 2.0, 5.0])
def test_period_accuracy_on_clean_signal(frequency_hz: float) -> None:
    ts = generate_oscillator(
        frequency_hz=frequency_hz,
        amplitude_m=0.01,
        duration_s=12.0,
        sampling_rate_hz=200.0,
        noise_std_m_s2=0.0,
        seed=1,
    )
    analysis = analyze_oscillation(ts)
    assert analysis.period_s.value == pytest.approx(1.0 / frequency_hz, rel=0.01)
    assert analysis.frequency_hz.value == pytest.approx(frequency_hz, rel=0.01)
    assert analysis.methods_agree


@pytest.mark.parametrize("noise_std", [0.01, 0.05, 0.2])
def test_frequency_robust_to_white_noise(noise_std: float) -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=12.0,
        sampling_rate_hz=200.0,
        noise_std_m_s2=noise_std,
        seed=2,
    )
    analysis = analyze_oscillation(ts)
    assert analysis.frequency_hz.value == pytest.approx(2.0, rel=0.02)


def test_damping_accuracy_on_known_signal() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=0.5,
        noise_std_m_s2=0.01,
        seed=3,
    )
    analysis = analyze_oscillation(ts)
    assert analysis.damping_beta_s1 is not None
    assert analysis.damping_beta_s1.value == pytest.approx(0.5, rel=0.15)


def test_undamped_signal_has_no_significant_damping() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=0.0,
        noise_std_m_s2=0.01,
        seed=4,
    )
    analysis = analyze_oscillation(ts)
    assert analysis.damping_beta_s1 is None or abs(
        analysis.damping_beta_s1.value
    ) < 0.05


def test_timestamp_jitter_is_flagged_and_period_survives() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=12.0,
        sampling_rate_hz=200.0,
        noise_std_m_s2=0.0,
        seed=5,
    )
    rng = np.random.default_rng(6)
    dt = np.median(np.diff(ts.time_s))
    jittered_time = ts.time_s + rng.uniform(-0.3, 0.3, size=ts.time_s.size) * dt
    order = np.argsort(jittered_time)
    jittered = TimeSeries(
        time_s=jittered_time[order],
        values=ts.values[order],
        source="synthetic",
        label="SYNTHETIC jitter test",
    )
    report = validate_timeseries(jittered)
    assert report.is_valid
    assert any(
        issue.code == "irregular_sampling" for issue in report.warnings
    )
    analysis = analyze_oscillation(jittered, report)
    assert analysis.period_s.value == pytest.approx(0.5, rel=0.02)
    assert analysis.spectrum.resampled


def test_gap_is_flagged_before_analysis() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        noise_std_m_s2=0.0,
        seed=7,
    )
    keep = np.ones(ts.time_s.size, dtype=bool)
    keep[500:700] = False
    gapped = TimeSeries(
        time_s=ts.time_s[keep],
        values=ts.values[keep],
        source="synthetic",
        label="SYNTHETIC gap test",
    )
    report = validate_timeseries(gapped)
    assert report.gap_count >= 1
    assert any(issue.code == "time_gaps" for issue in report.warnings)


def test_short_record_triggers_cycle_warning() -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=1.2,
        sampling_rate_hz=200.0,
        noise_std_m_s2=0.0,
        seed=8,
    )
    analysis = analyze_oscillation(ts)
    assert any("cycle" in warning for warning in analysis.warnings)


def test_low_samples_per_cycle_triggers_warning() -> None:
    ts = generate_oscillator(
        frequency_hz=5.0,
        amplitude_m=0.01,
        duration_s=4.0,
        sampling_rate_hz=20.0,
        noise_std_m_s2=0.0,
        seed=9,
    )
    analysis = analyze_oscillation(ts)
    assert any(
        "samples per cycle" in warning for warning in analysis.warnings
    )
