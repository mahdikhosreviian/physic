"""End-to-end tests for the command-line interface."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from smart_physics_lab.data.io import write_csv
from smart_physics_lab.data.synthetic import generate_oscillator

SRC = Path(__file__).resolve().parents[2] / "src"


def run_cli(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SRC)
    environment["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, "-m", "smart_physics_lab.cli", *arguments],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


def test_demo_writes_labelled_synthetic_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo"
    result = run_cli(["demo", "--out", str(out_dir)])
    assert result.returncode == 0, result.stderr

    for name in (
        "synthetic_acceleration.csv",
        "dataset_metadata.json",
        "analysis.json",
        "summary.csv",
        "report.pdf",
        "acceleration_vs_time.png",
        "amplitude_spectrum.png",
        "detected_peaks.csv",
    ):
        assert (out_dir / name).is_file(), name
        assert (out_dir / name).stat().st_size > 0, name

    payload = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["is_synthetic"] is True
    assert "SYNTHETIC" in payload["dataset"]["label"]
    assert payload["dataset"]["disclaimer"]
    assert payload["analysis"]["frequency_hz"]["value"] == pytest.approx(
        2.0, rel=0.01
    )
    assert payload["analysis"]["sinusoid_fit"] is not None
    assert payload["analysis"]["sinusoid_fit"]["frequency_hz"]["value"] == pytest.approx(
        2.0, rel=0.01
    )
    assert payload["synthetic_validation"]["relative_errors"]["frequency_hz"] < 0.01

    summary = (out_dir / "summary.csv").read_text(encoding="utf-8")
    assert "period" in summary
    assert "spring_constant" in summary
    assert "sinusoid_fit_frequency" in summary


def test_analyze_csv_computes_spring_constant(tmp_path: Path) -> None:
    ts = generate_oscillator(
        frequency_hz=2.0,
        amplitude_m=0.02,
        duration_s=10.0,
        sampling_rate_hz=200.0,
        noise_std_m_s2=0.01,
        seed=11,
    )
    input_path = write_csv(ts, tmp_path / "input.csv")
    out_dir = tmp_path / "analysis"
    result = run_cli(
        [
            "analyze",
            "--input",
            str(input_path),
            "--out",
            str(out_dir),
            "--mass",
            "0.2",
            "--u-mass",
            "0.001",
            "--source",
            "manual",
            "--label",
            "test record",
        ]
    )
    assert result.returncode == 0, result.stderr

    payload = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["source"] == "manual"
    assert payload["dataset"]["is_synthetic"] is False
    assert "synthetic_validation" not in payload
    assert payload["physics"]["spring_constant_n_m"] is not None
    assert payload["physics"]["spring_constant_n_m"]["value"] > 0


def test_invalid_csv_exits_with_code_2(tmp_path: Path) -> None:
    input_path = tmp_path / "short.csv"
    input_path.write_text(
        "time_s,acceleration_m_s2\n0,1\n0.01,2\n", encoding="utf-8"
    )
    result = run_cli(
        ["analyze", "--input", str(input_path), "--out", str(tmp_path / "out")]
    )
    assert result.returncode == 2
    assert "too_few_samples" in result.stderr
