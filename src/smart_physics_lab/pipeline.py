"""Shared analysis pipeline used by the CLI and the local web interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analysis.oscillation import OscillationAnalysis, analyze_oscillation
from .data.schema import TimeSeries, ValidationReport, validate_timeseries
from .physics.oscillator import spring_constant_from_period
from .reporting.pdf import write_pdf_report
from .reporting.result import (
    add_synthetic_validation,
    build_result,
    write_json,
    write_peaks_csv,
    write_summary_csv,
)
from .types import Estimate
from .visualization.plots import plot_spectrum, plot_time_series


@dataclass(frozen=True)
class AnalysisRun:
    """Everything produced by one complete analysis run."""

    ts: TimeSeries
    report: ValidationReport
    analysis: OscillationAnalysis
    spring_constant: Estimate | None
    result: dict[str, Any]
    outputs: dict[str, Path]


def run_analysis(
    ts: TimeSeries,
    out_dir: str | Path,
    *,
    mass_kg: float | None = None,
    u_mass_kg: float | None = None,
) -> AnalysisRun:
    """Validate, analyse and write all output artifacts for one dataset.

    The pipeline is deliberately independent of the CLI and the web layer so
    both use exactly the same scientific code path.
    """
    report = validate_timeseries(ts)
    report.require_valid()
    analysis = analyze_oscillation(ts, report)

    spring_constant = None
    if mass_kg is not None:
        spring_constant = spring_constant_from_period(
            mass_kg=mass_kg,
            period_s=analysis.period_s.value,
            u_mass_kg=u_mass_kg,
            u_period_s=analysis.period_s.uncertainty,
        )

    result = build_result(ts, report, analysis, spring_constant)
    result = add_synthetic_validation(result, ts, analysis, mass_kg=mass_kg)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "analysis_json": write_json(out_dir / "analysis.json", result),
        "summary_csv": write_summary_csv(result, out_dir / "summary.csv"),
        "report_pdf": write_pdf_report(
            out_dir / "report.pdf",
            ts,
            report,
            analysis,
            spring_constant=spring_constant,
            result=result,
        ),
        "time_plot": plot_time_series(
            ts, analysis, out_dir / "acceleration_vs_time.png"
        ),
        "spectrum_plot": plot_spectrum(
            analysis.spectrum,
            out_dir / "amplitude_spectrum.png",
            source=ts.source,
        ),
        "peaks_csv": write_peaks_csv(analysis, out_dir / "detected_peaks.csv"),
    }
    return AnalysisRun(
        ts=ts,
        report=report,
        analysis=analysis,
        spring_constant=spring_constant,
        result=result,
        outputs=outputs,
    )
