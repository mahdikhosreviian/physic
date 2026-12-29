"""Structured result serialisation for JSON output."""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..analysis.oscillation import OscillationAnalysis
from ..data.schema import TimeSeries, ValidationReport
from ..types import Estimate


def to_jsonable(value: Any) -> Any:
    """Recursively convert dataclasses, numpy scalars/arrays and containers."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_dataset_metadata(ts: TimeSeries) -> dict[str, Any]:
    """Build a small JSON sidecar that documents the dataset provenance."""
    is_synthetic = ts.source == "synthetic"
    return {
        "label": ts.label,
        "source": ts.source,
        "quantity": ts.quantity,
        "unit": ts.unit,
        "is_synthetic": is_synthetic,
        "disclaimer": (
            "SYNTHETIC DATA - not a real measurement." if is_synthetic else None
        ),
        "metadata": to_jsonable(ts.metadata),
    }


def build_result(
    ts: TimeSeries,
    report: ValidationReport,
    analysis: OscillationAnalysis,
    spring_constant: Estimate | None = None,
) -> dict[str, Any]:
    """Assemble the complete JSON-serialisable analysis result."""
    is_synthetic = ts.source == "synthetic"
    dataset = {
        "label": ts.label,
        "source": ts.source,
        "quantity": ts.quantity,
        "unit": ts.unit,
        "n_samples": report.n_samples,
        "duration_s": report.duration_s,
        "sampling_rate_hz": report.sampling_rate_hz,
        "median_dt_s": report.median_dt_s,
        "mean_dt_s": report.mean_dt_s,
        "dt_std_s": report.dt_std_s,
        "jitter_ratio": report.jitter_ratio,
        "max_gap_s": report.max_gap_s,
        "gap_count": report.gap_count,
        "is_synthetic": is_synthetic,
        "disclaimer": (
            "SYNTHETIC DATA - not a real measurement." if is_synthetic else None
        ),
        "metadata": to_jsonable(ts.metadata),
        "validation": {
            "errors": [to_jsonable(issue) for issue in report.errors],
            "warnings": [to_jsonable(issue) for issue in report.warnings],
        },
    }

    analysis_data = {
        "period_s": to_jsonable(analysis.period_s),
        "frequency_hz": to_jsonable(analysis.frequency_hz),
        "angular_frequency_rad_s": to_jsonable(analysis.angular_frequency_rad_s),
        "spectral_frequency_hz": to_jsonable(analysis.spectral_frequency_hz),
        "damping_beta_s1": (
            to_jsonable(analysis.damping_beta_s1)
            if analysis.damping_beta_s1 is not None
            else None
        ),
        "sinusoid_fit": (
            to_jsonable(analysis.sinusoid_fit)
            if analysis.sinusoid_fit is not None
            else None
        ),
        "peak_count": analysis.peak_count,
        "methods_agree": analysis.methods_agree,
        "warnings": list(analysis.warnings),
        "quality": to_jsonable(analysis.quality),
        "spectrum": {
            "peak_frequency_hz": analysis.spectrum.peak_frequency_hz,
            "resolution_hz": analysis.spectrum.resolution_hz,
            "window": analysis.spectrum.window,
            "resampled_for_uniform_grid": analysis.spectrum.resampled,
        },
    }

    return {
        "software": {
            "name": "smart-physics-lab",
            "version": __version__,
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "dataset": dataset,
        "analysis": analysis_data,
        "physics": {
            "spring_constant_n_m": (
                to_jsonable(spring_constant)
                if spring_constant is not None
                else None
            )
        },
    }


def add_synthetic_validation(
    result: dict[str, Any],
    ts: TimeSeries,
    analysis: OscillationAnalysis,
    *,
    mass_kg: float | None = None,
) -> dict[str, Any]:
    """Add a truth comparison block for synthetic datasets only.

    This block is explicitly marked as synthetic validation.  It must never be
    copied into a report as if it were an experimental accuracy claim.
    """
    if ts.source != "synthetic":
        return result

    parameters = ts.metadata.get("parameters", {})
    true_frequency = parameters.get("damped_frequency_hz")
    true_period = parameters.get("damped_period_s")
    true_beta = parameters.get("beta_s1")

    spring_constant_block = result.get("physics", {}).get("spring_constant_n_m")
    estimates = {
        "frequency_hz": analysis.frequency_hz.value,
        "period_s": analysis.period_s.value,
        "damping_beta_s1": (
            analysis.damping_beta_s1.value
            if analysis.damping_beta_s1 is not None
            else None
        ),
        "spring_constant_n_m": (
            float(spring_constant_block["value"])
            if spring_constant_block is not None
            else None
        ),
    }
    relative_errors: dict[str, float] = {}
    if true_frequency is not None and true_frequency > 0:
        relative_errors["frequency_hz"] = (
            abs(analysis.frequency_hz.value - true_frequency) / true_frequency
        )
    if true_period is not None and true_period > 0:
        relative_errors["period_s"] = (
            abs(analysis.period_s.value - true_period) / true_period
        )
    if (
        true_beta is not None
        and true_beta > 0
        and analysis.damping_beta_s1 is not None
    ):
        relative_errors["damping_beta_s1"] = (
            abs(analysis.damping_beta_s1.value - true_beta) / true_beta
        )

    true_spring_constant = None
    if (
        mass_kg is not None
        and parameters.get("frequency_hz") is not None
        and spring_constant_block is not None
    ):
        natural_frequency = float(parameters["frequency_hz"])
        true_spring_constant = mass_kg * (2.0 * math.pi * natural_frequency) ** 2
        estimated = float(spring_constant_block["value"])
        if true_spring_constant > 0:
            relative_errors["spring_constant_n_m"] = (
                abs(estimated - true_spring_constant) / true_spring_constant
            )

    result["synthetic_validation"] = {
        "note": (
            "Comparison against the known generator parameters. This is "
            "synthetic-data validation only and is not an experimental "
            "accuracy claim. The period-based spring constant uses the damped "
            "period and therefore has a small model bias for damped signals."
        ),
        "true_parameters": {
            "frequency_hz": true_frequency,
            "period_s": true_period,
            "damping_beta_s1": true_beta,
            "spring_constant_n_m": true_spring_constant,
        },
        "estimates": to_jsonable(estimates),
        "relative_errors": relative_errors,
    }
    return result


def write_json(path: str | Path, data: dict[str, Any]) -> Path:
    """Write JSON with UTF-8 encoding and strict NaN handling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def write_peaks_csv(analysis: OscillationAnalysis, path: str | Path) -> Path:
    """Write detected peak times and values as a two-column CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = np.column_stack([analysis.peak_times_s, analysis.peak_values])
    np.savetxt(
        path,
        table,
        delimiter=",",
        header="time_s,acceleration_m_s2",
        comments="",
        fmt="%.10g",
    )
    return path


def write_summary_csv(result: dict[str, Any], path: str | Path) -> Path:
    """Write a compact, report-friendly table of estimated quantities."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[list[Any]] = []
    for key, label in (
        ("period_s", "period"),
        ("frequency_hz", "frequency"),
        ("angular_frequency_rad_s", "angular_frequency"),
        ("spectral_frequency_hz", "spectral_frequency"),
        ("damping_beta_s1", "damping_beta"),
    ):
        block = result.get("analysis", {}).get(key)
        if block is None:
            rows.append([label, "", "", "", "not estimated"])
            continue
        rows.append(
            [
                label,
                block["value"],
                "" if block["uncertainty"] is None else block["uncertainty"],
                block["unit"],
                block["method"],
            ]
        )

    spring_constant = result.get("physics", {}).get("spring_constant_n_m")
    if spring_constant is None:
        rows.append(["spring_constant", "", "", "", "not calculated"])
    else:
        rows.append(
            [
                "spring_constant",
                spring_constant["value"],
                (
                    ""
                    if spring_constant["uncertainty"] is None
                    else spring_constant["uncertainty"]
                ),
                spring_constant["unit"],
                spring_constant["method"],
            ]
        )

    fit = result.get("analysis", {}).get("sinusoid_fit")
    if fit is None:
        rows.append(["sinusoid_fit_frequency", "", "", "", "not fitted"])
        rows.append(["sinusoid_fit_damping", "", "", "", "not fitted"])
    else:
        fit_frequency = fit["frequency_hz"]
        rows.append(
            [
                "sinusoid_fit_frequency",
                fit_frequency["value"],
                (
                    ""
                    if fit_frequency["uncertainty"] is None
                    else fit_frequency["uncertainty"]
                ),
                fit_frequency["unit"],
                fit_frequency["method"],
            ]
        )
        fit_damping = fit["damping_beta_s1"]
        if fit_damping is None:
            rows.append(["sinusoid_fit_damping", "", "", "", "not significant"])
        else:
            rows.append(
                [
                    "sinusoid_fit_damping",
                    fit_damping["value"],
                    (
                        ""
                        if fit_damping["uncertainty"] is None
                        else fit_damping["uncertainty"]
                    ),
                    fit_damping["unit"],
                    fit_damping["method"],
                ]
            )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value", "uncertainty", "unit", "method"])
        writer.writerows(rows)
    return path
