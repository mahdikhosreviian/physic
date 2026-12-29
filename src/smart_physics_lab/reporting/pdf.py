"""A4 PDF lab report generation (English text, headless backend).

The report is deliberately conservative:

* every estimate is shown with its uncertainty and method;
* warnings from the analysis are reproduced verbatim;
* model limitations are stated explicitly;
* synthetic datasets carry a prominent disclaimer and, when available, a
  clearly separated synthetic-validation table.

The PDF is built with :class:`matplotlib.backends.backend_pdf.PdfPages` so the
project does not need an extra report-generation dependency.
"""

from __future__ import annotations

import datetime as dt
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # must be set before importing pyplot

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from .. import __version__
from ..analysis.oscillation import OscillationAnalysis
from ..data.schema import TimeSeries, ValidationReport
from ..types import Estimate
from ..visualization.plots import draw_spectrum, draw_time_series

PAGE_SIZE = (8.27, 11.69)  # A4 portrait, inches
ACCENT = "#1f4e79"
MUTED = "#555555"
ALERT = "#b00020"

LIMITATIONS = (
    "The analysis assumes an ideal linear spring, viscous damping, SI units "
    "and a single measurement axis. Spring mass, dry friction, nonlinear "
    "damping and amplitude-dependent effects are not modelled. Reported "
    "uncertainties are statistical only; calibration, mounting and model "
    "errors are not included. Peak-based results require enough cycles and "
    "adequate signal-to-noise ratio. FFT results require (or are resampled "
    "to) a uniform time grid. A synthetic dataset validates the software, "
    "not the physical experiment."
)


def _fmt_value(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}g}"


def _fmt_uncertainty(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3g}"


def _format_timestamp(value: str) -> str:
    """Render an ISO timestamp compactly for the report header."""
    try:
        parsed = dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return value
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc)
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _row_from_estimate(
    label: str, estimate: Estimate | None, *, fallback: str
) -> list[str]:
    if estimate is None:
        return [label, fallback, "", "", ""]
    return [
        label,
        _fmt_value(estimate.value),
        _fmt_uncertainty(estimate.uncertainty),
        estimate.unit,
        estimate.method,
    ]


def _summary_rows(
    analysis: OscillationAnalysis,
    spring_constant: Estimate | None,
) -> list[list[str]]:
    rows = [
        _row_from_estimate(
            "Period (peak interval)", analysis.period_s, fallback="not estimated"
        ),
        _row_from_estimate(
            "Frequency", analysis.frequency_hz, fallback="not estimated"
        ),
        _row_from_estimate(
            "Angular frequency",
            analysis.angular_frequency_rad_s,
            fallback="not estimated",
        ),
        _row_from_estimate(
            "FFT frequency",
            analysis.spectral_frequency_hz,
            fallback="not estimated",
        ),
        _row_from_estimate(
            "Damping beta (peaks)",
            analysis.damping_beta_s1,
            fallback="not significant",
        ),
        _row_from_estimate(
            "Spring constant", spring_constant, fallback="not calculated"
        ),
    ]
    fit = analysis.sinusoid_fit
    if fit is None:
        rows.append(["Frequency (sinusoid fit)", "not fitted", "", "", ""])
        rows.append(["Damping beta (sinusoid fit)", "not fitted", "", "", ""])
    else:
        rows.append(
            _row_from_estimate(
                "Frequency (sinusoid fit)",
                fit.frequency_hz,
                fallback="not fitted",
            )
        )
        rows.append(
            _row_from_estimate(
                "Damping beta (sinusoid fit)",
                fit.damping_beta_s1,
                fallback="not significant",
            )
        )
    return rows


def _add_table(
    fig: Figure,
    rows: list[list[str]],
    *,
    rect: list[float],
    font_size: float = 7.5,
    column_widths: list[float] | None = None,
) -> None:
    ax = fig.add_axes(rect)
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Quantity", "Value", "u", "Unit", "Method"],
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=column_widths or [0.23, 0.12, 0.11, 0.09, 0.45],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.35)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_facecolor("#e8eef5")
            cell.set_text_props(weight="bold")


def _wrapped_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False)


def _summary_page(
    pdf: PdfPages,
    ts: TimeSeries,
    report: ValidationReport,
    analysis: OscillationAnalysis,
    spring_constant: Estimate | None,
    generated_utc: str,
) -> None:
    fig = plt.figure(figsize=PAGE_SIZE)
    is_synthetic = ts.source == "synthetic"

    fig.text(0.07, 0.955, "Smart Physics Lab", fontsize=22, weight="bold", color=ACCENT)
    fig.text(
        0.07,
        0.925,
        "Mass-spring oscillator - analysis report",
        fontsize=13,
        color="#222222",
    )
    fig.text(
        0.07,
        0.905,
        (
            f"Software version {__version__}  |  generated "
            f"{_format_timestamp(generated_utc)}"
        ),
        fontsize=8,
        color=MUTED,
    )

    y = 0.872
    if is_synthetic:
        fig.text(
            0.07,
            y,
            "SYNTHETIC DATA - code-validation artifact, not a real measurement.",
            fontsize=9.5,
            weight="bold",
            color=ALERT,
        )
        y -= 0.024

    dataset_lines = [
        f"Dataset: {ts.label or ts.source}  [{ts.source}]",
        (
            f"Samples: {report.n_samples}  |  duration: {report.duration_s:.6g} s"
            f"  |  sampling rate: {report.sampling_rate_hz:.6g} Hz"
        ),
        (
            f"Quantity: {ts.quantity} ({ts.unit})  |  median dt:"
            f" {report.median_dt_s:.6g} s  |  jitter: {report.jitter_ratio:.2%}"
        ),
    ]
    for line in dataset_lines:
        fig.text(0.07, y, line, fontsize=8.5, color="#222222")
        y -= 0.018

    fig.text(0.07, 0.775, "Estimated quantities", fontsize=11, weight="bold", color=ACCENT)
    _add_table(
        fig,
        _summary_rows(analysis, spring_constant),
        rect=[0.06, 0.53, 0.88, 0.23],
    )

    fig.text(0.07, 0.49, "Warnings", fontsize=11, weight="bold", color=ACCENT)
    warning_lines: list[str] = []
    for warning in analysis.warnings:
        warning_lines.extend(_wrapped_lines(f"- {warning}", 112))
    if not warning_lines:
        warning_lines = ["- none"]
    max_warning_lines = 16
    if len(warning_lines) > max_warning_lines:
        hidden = len(warning_lines) - max_warning_lines
        warning_lines = warning_lines[:max_warning_lines]
        warning_lines.append(f"- ... {hidden} more line(s); see analysis.json.")
    y = 0.468
    for line in warning_lines:
        fig.text(0.075, y, line, fontsize=7.8, color="#222222")
        y -= 0.0145

    limitations_top = max(0.26, y - 0.03)
    fig.text(
        0.07,
        limitations_top,
        "Model assumptions and limitations",
        fontsize=11,
        weight="bold",
        color=ACCENT,
    )
    y = limitations_top - 0.022
    for line in _wrapped_lines(LIMITATIONS, 108):
        fig.text(0.075, y, line, fontsize=7.6, color="#333333")
        y -= 0.0135

    fig.text(
        0.07,
        0.04,
        "Primary period: median peak interval. Cross-checks: FFT and nonlinear sinusoid fit.",
        fontsize=7.5,
        color=MUTED,
    )
    pdf.savefig(fig)
    plt.close(fig)


def _plots_page(
    pdf: PdfPages,
    ts: TimeSeries,
    analysis: OscillationAnalysis,
    *,
    subtitle: str,
) -> None:
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(
        0.07,
        0.94,
        "Measured signal and spectrum",
        fontsize=14,
        weight="bold",
        color=ACCENT,
    )
    fig.text(0.07, 0.915, subtitle, fontsize=8, color=MUTED)

    time_ax = fig.add_axes([0.08, 0.56, 0.84, 0.28])
    draw_time_series(time_ax, ts, analysis)
    spectrum_ax = fig.add_axes([0.08, 0.17, 0.84, 0.28])
    draw_spectrum(spectrum_ax, analysis.spectrum, source=ts.source)

    if ts.source == "synthetic":
        fig.text(
            0.07,
            0.07,
            "SYNTHETIC DATA - not a real measurement.",
            fontsize=9,
            weight="bold",
            color=ALERT,
        )
    pdf.savefig(fig)
    plt.close(fig)


def _synthetic_validation_page(
    pdf: PdfPages, validation: dict[str, Any]
) -> None:
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(
        0.07,
        0.94,
        "Synthetic-data validation",
        fontsize=14,
        weight="bold",
        color=ACCENT,
    )
    fig.text(
        0.07,
        0.915,
        "Comparison with the known generator parameters - not an experimental accuracy claim.",
        fontsize=8.5,
        color=ALERT,
    )

    y = 0.875
    for line in _wrapped_lines(str(validation.get("note", "")), 105):
        fig.text(0.07, y, line, fontsize=8, color="#222222")
        y -= 0.014

    true_parameters = validation.get("true_parameters", {})
    estimates = validation.get("estimates", {})
    relative_errors = validation.get("relative_errors", {})
    labels = (
        ("frequency_hz", "Frequency", "Hz"),
        ("period_s", "Period", "s"),
        ("damping_beta_s1", "Damping beta", "1/s"),
        ("spring_constant_n_m", "Spring constant", "N/m"),
    )
    rows: list[list[str]] = []
    for key, label, unit in labels:
        true_value = true_parameters.get(key)
        estimate = estimates.get(key)
        error = relative_errors.get(key)
        rows.append(
            [
                label,
                _fmt_value(true_value),
                _fmt_value(estimate),
                unit,
                "n/a" if error is None else f"{error:.3%}",
            ]
        )

    ax = fig.add_axes([0.06, 0.60, 0.88, 0.16])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Quantity", "Generator value", "Estimate", "Unit", "Relative error"],
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.26, 0.20, 0.20, 0.10, 0.24],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.6)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_facecolor("#e8eef5")
            cell.set_text_props(weight="bold")

    note = (
        "This table compares the analysis output with the parameters used to "
        "generate the synthetic signal. It measures software correctness on "
        "the tested parameter range only. It must not be presented as the "
        "accuracy of a laboratory measurement or of any future sensor."
    )
    y = 0.53
    for line in _wrapped_lines(note, 105):
        fig.text(0.07, y, line, fontsize=8, color="#333333")
        y -= 0.014

    pdf.savefig(fig)
    plt.close(fig)


def write_pdf_report(
    path: str | Path,
    ts: TimeSeries,
    report: ValidationReport,
    analysis: OscillationAnalysis,
    *,
    spring_constant: Estimate | None = None,
    result: dict[str, Any] | None = None,
) -> Path:
    """Write the A4 PDF analysis report and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    generated_utc = (
        result.get("software", {}).get("generated_utc")
        if result is not None
        else None
    ) or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    subtitle = (
        f"Source: {ts.source}  |  {report.n_samples} samples  |  "
        f"{report.duration_s:.6g} s at {report.sampling_rate_hz:.6g} Hz"
    )

    with PdfPages(path) as pdf:
        metadata = pdf.infodict()
        metadata["Title"] = "Smart Physics Lab - Mass-spring oscillator analysis report"
        metadata["Author"] = "Smart Physics Lab"
        metadata["Subject"] = "Oscillation analysis"
        metadata["Creator"] = f"smart-physics-lab {__version__}"

        _summary_page(
            pdf,
            ts,
            report,
            analysis,
            spring_constant,
            generated_utc,
        )
        _plots_page(
            pdf,
            ts,
            analysis,
            subtitle=subtitle,
        )
        validation = (
            result.get("synthetic_validation") if result is not None else None
        )
        if validation:
            _synthetic_validation_page(pdf, validation)

    return path
