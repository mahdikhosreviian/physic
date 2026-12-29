"""Matplotlib-based scientific plots (headless, Agg backend).

The figure builders return a :class:`matplotlib.figure.Figure` so that the
same plot can be saved as PNG or embedded in a PDF report.  The ``plot_*``
helpers are thin wrappers that save a PNG and close the figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # must be set before importing pyplot

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..analysis.oscillation import OscillationAnalysis, Spectrum
from ..data.schema import TimeSeries


def _source_suffix(ts: TimeSeries) -> str:
    if ts.source == "synthetic":
        return " - SYNTHETIC DATA (not a real measurement)"
    if ts.label:
        return f" - {ts.label}"
    return ""


def draw_time_series(
    ax: matplotlib.axes.Axes,
    ts: TimeSeries,
    analysis: OscillationAnalysis,
) -> None:
    """Draw the acceleration-versus-time content on an existing axes."""
    ax.plot(
        ts.time_s,
        ts.values,
        color="#1f4e79",
        linewidth=0.9,
        label="acceleration",
    )
    fit = analysis.sinusoid_fit
    if fit is not None:
        parameters = fit.details.get("parameters", {})
        time_origin = float(fit.details.get("time_origin_s", 0.0))
        try:
            offset = float(parameters["offset_m_s2"])
            amplitude = float(parameters["amplitude_m_s2"])
            beta = float(parameters["beta_s1"])
            omega = float(parameters["omega_rad_s"])
            phi = float(parameters["phase_rad"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            t_relative = np.asarray(ts.time_s, dtype=float) - time_origin
            fitted = offset + amplitude * np.exp(-beta * t_relative) * np.cos(
                omega * t_relative + phi
            )
            ax.plot(
                ts.time_s,
                fitted,
                color="#e07b00",
                linewidth=1.0,
                linestyle="--",
                label="damped-sinusoid fit",
            )
    if analysis.peak_times_s.size:
        ax.plot(
            analysis.peak_times_s,
            analysis.peak_values,
            "o",
            color="#c00000",
            markersize=3.0,
            linestyle="none",
            label="detected peaks",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ts.quantity.capitalize()} ({ts.unit})")
    ax.set_title("Acceleration vs time" + _source_suffix(ts), fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    annotation = (
        f"T = {analysis.period_s.value:.6g} s\n"
        f"f = {analysis.frequency_hz.value:.6g} Hz"
    )
    if analysis.period_s.uncertainty is not None:
        annotation += f"\nu(T) = {analysis.period_s.uncertainty:.2g} s"
    ax.text(
        0.01,
        0.98,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.85,
            "edgecolor": "#cccccc",
        },
    )


def create_time_series_figure(
    ts: TimeSeries,
    analysis: OscillationAnalysis,
    *,
    figsize: tuple[float, float] = (10.0, 4.5),
    dpi: int = 150,
) -> Figure:
    """Build the acceleration-versus-time figure with detected peaks."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    draw_time_series(ax, ts, analysis)
    fig.tight_layout()
    return fig


def draw_spectrum(
    ax: matplotlib.axes.Axes,
    spectrum: Spectrum,
    *,
    source: str = "",
) -> None:
    """Draw the one-sided amplitude spectrum on an existing axes."""
    frequencies = spectrum.frequencies_hz
    amplitudes = spectrum.amplitudes
    ax.plot(frequencies, amplitudes, color="#2e7d32", linewidth=0.9)

    peak = spectrum.peak_frequency_hz
    ax.axvline(
        peak,
        color="#c00000",
        linestyle="--",
        linewidth=1.0,
        label=f"peak = {peak:.6g} Hz",
    )
    upper = min(float(frequencies[-1]), max(5.0 * peak, 1.0))
    ax.set_xlim(0.0, upper)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (m/s^2)")
    title = "Amplitude spectrum (Hann window)"
    if source == "synthetic":
        title += " - SYNTHETIC DATA (not a real measurement)"
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)


def create_spectrum_figure(
    spectrum: Spectrum,
    *,
    source: str = "",
    figsize: tuple[float, float] = (10.0, 4.5),
    dpi: int = 150,
) -> Figure:
    """Build the one-sided amplitude spectrum figure."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    draw_spectrum(ax, spectrum, source=source)
    fig.tight_layout()
    return fig


def plot_time_series(
    ts: TimeSeries, analysis: OscillationAnalysis, path: str | Path
) -> Path:
    """Save the acceleration-versus-time plot as a PNG file."""
    path = Path(path)
    fig = create_time_series_figure(ts, analysis)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_spectrum(
    spectrum: Spectrum, path: str | Path, *, source: str = ""
) -> Path:
    """Save the amplitude spectrum as a PNG file."""
    path = Path(path)
    fig = create_spectrum_figure(spectrum, source=source)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
