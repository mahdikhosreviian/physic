"""Unit tests for result serialisation and the PDF report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from smart_physics_lab.analysis.oscillation import analyze_oscillation
from smart_physics_lab.data.schema import validate_timeseries
from smart_physics_lab.data.synthetic import generate_oscillator
from smart_physics_lab.physics.oscillator import spring_constant_from_period
from smart_physics_lab.reporting.pdf import write_pdf_report
from smart_physics_lab.reporting.result import (
    add_synthetic_validation,
    build_result,
    write_json,
    write_summary_csv,
)


def make_analysis(*, beta_s1: float = 0.4):
    ts = generate_oscillator(
        frequency_hz=3.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        beta_s1=beta_s1,
        noise_std_m_s2=0.01,
        seed=31,
    )
    report = validate_timeseries(ts)
    analysis = analyze_oscillation(ts, report)
    spring = spring_constant_from_period(
        mass_kg=0.2,
        period_s=analysis.period_s.value,
        u_mass_kg=0.001,
        u_period_s=analysis.period_s.uncertainty,
    )
    return ts, report, analysis, spring


def test_synthetic_validation_contains_truth_and_estimates() -> None:
    ts, report, analysis, spring = make_analysis(beta_s1=0.4)
    result = add_synthetic_validation(
        build_result(ts, report, analysis, spring), ts, analysis, mass_kg=0.2
    )
    validation = result["synthetic_validation"]

    assert validation["true_parameters"]["damping_beta_s1"] == pytest.approx(0.4)
    assert validation["true_parameters"]["spring_constant_n_m"] == pytest.approx(
        0.2 * (2.0 * 3.141592653589793 * 3.0) ** 2, rel=1e-12
    )
    assert validation["estimates"]["spring_constant_n_m"] == pytest.approx(
        spring.value
    )
    for key in (
        "frequency_hz",
        "period_s",
        "damping_beta_s1",
        "spring_constant_n_m",
    ):
        assert key in validation["relative_errors"]
        assert validation["relative_errors"][key] < 0.05


def test_json_and_summary_are_written(tmp_path: Path) -> None:
    ts, report, analysis, spring = make_analysis()
    result = add_synthetic_validation(
        build_result(ts, report, analysis, spring), ts, analysis, mass_kg=0.2
    )
    json_path = write_json(tmp_path / "analysis.json", result)
    summary_path = write_summary_csv(result, tmp_path / "summary.csv")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dataset"]["is_synthetic"] is True
    assert payload["analysis"]["sinusoid_fit"] is not None
    summary = summary_path.read_text(encoding="utf-8")
    assert "sinusoid_fit_frequency" in summary
    assert "spring_constant" in summary


def test_pdf_report_is_written(tmp_path: Path) -> None:
    ts, report, analysis, spring = make_analysis()
    result = add_synthetic_validation(
        build_result(ts, report, analysis, spring), ts, analysis, mass_kg=0.2
    )
    path = write_pdf_report(
        tmp_path / "report.pdf",
        ts,
        report,
        analysis,
        spring_constant=spring,
        result=result,
    )
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 5000
