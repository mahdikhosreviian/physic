"""Command-line interface for the Smart Physics Lab analysis core."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .analysis.oscillation import OscillationAnalysis
from .data.io import read_csv, write_csv
from .data.schema import DataValidationError, VALID_SOURCES
from .data.synthetic import generate_oscillator
from .pipeline import run_analysis
from .reporting.result import build_dataset_metadata, write_json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smart-physics-lab",
        description=(
            "Smart Physics Lab - oscillator analysis core. "
            "Works with labelled synthetic data and two-column CSV files."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser(
        "demo",
        help="Generate a labelled synthetic oscillator signal and analyse it.",
    )
    demo.add_argument(
        "--out", type=Path, default=Path("data/processed/demo"),
        help="output directory (default: data/processed/demo)",
    )
    demo.add_argument(
        "--frequency", type=float, default=2.0,
        help="natural frequency f0 in Hz (default: 2.0)",
    )
    demo.add_argument(
        "--amplitude", type=float, default=0.02,
        help="displacement amplitude in m (default: 0.02)",
    )
    demo.add_argument(
        "--duration", type=float, default=10.0,
        help="record duration in s (default: 10.0)",
    )
    demo.add_argument(
        "--rate", type=float, default=200.0,
        help="sampling rate in Hz (default: 200)",
    )
    demo.add_argument(
        "--beta", type=float, default=0.0,
        help="damping rate beta in 1/s (default: 0)",
    )
    demo.add_argument(
        "--noise", type=float, default=0.02,
        help="white-noise standard deviation in m/s^2 (default: 0.02)",
    )
    demo.add_argument(
        "--mass", type=float, default=0.2,
        help="mass for the spring-constant calculation in kg (default: 0.2)",
    )
    demo.add_argument(
        "--u-mass", type=float, default=0.001,
        help="standard uncertainty of the mass in kg (default: 0.001)",
    )
    demo.add_argument("--seed", type=int, default=42)

    analyze = subparsers.add_parser(
        "analyze",
        help="Analyse a two-column CSV file (time_s,acceleration_m_s2).",
    )
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument(
        "--out", type=Path, default=Path("data/processed/analysis"),
        help="output directory (default: data/processed/analysis)",
    )
    analyze.add_argument(
        "--mass", type=float, default=None,
        help="mass in kg; if supplied, the spring constant is computed",
    )
    analyze.add_argument(
        "--u-mass", type=float, default=None,
        help="standard uncertainty of the mass in kg",
    )
    analyze.add_argument(
        "--label", type=str, default="",
        help="free-text label stored with the result",
    )
    analyze.add_argument(
        "--source", choices=VALID_SOURCES, default="file",
        help="data provenance label (default: file)",
    )
    return parser


def _format_uncertainty(value: float | None) -> str:
    return f"{value:.3g}" if value is not None else "n/a"


def _print_summary(
    dataset_label: str,
    dataset_source: str,
    n_samples: int,
    duration_s: float,
    sampling_rate_hz: float,
    analysis: OscillationAnalysis,
    spring_constant_value: float | None,
    spring_constant_uncertainty: float | None,
    out_dir: Path,
) -> None:
    print(f"Smart Physics Lab {__version__}")
    print(f"Dataset  : {dataset_label or dataset_source} [{dataset_source}]")
    print(
        f"Samples  : {n_samples} | {duration_s:.6g} s | "
        f"{sampling_rate_hz:.6g} Hz"
    )
    print(
        f"Period   : {analysis.period_s.value:.6g} +/- "
        f"{_format_uncertainty(analysis.period_s.uncertainty)} s "
        f"({analysis.period_s.method})"
    )
    print(
        f"Frequency: {analysis.frequency_hz.value:.6g} +/- "
        f"{_format_uncertainty(analysis.frequency_hz.uncertainty)} Hz"
    )
    print(
        f"FFT      : {analysis.spectral_frequency_hz.value:.6g} +/- "
        f"{_format_uncertainty(analysis.spectral_frequency_hz.uncertainty)} Hz "
        f"| agreement: {'yes' if analysis.methods_agree else 'NO'}"
    )
    if analysis.sinusoid_fit is not None:
        fit = analysis.sinusoid_fit
        print(
            f"Fit      : {fit.frequency_hz.value:.6g} +/- "
            f"{_format_uncertainty(fit.frequency_hz.uncertainty)} Hz "
            f"| R^2 = {fit.r_squared:.4f}"
        )
    else:
        print("Fit      : not available")
    if analysis.damping_beta_s1 is not None:
        damping = analysis.damping_beta_s1
        print(
            f"Damping  : beta = {damping.value:.6g} +/- "
            f"{_format_uncertainty(damping.uncertainty)} 1/s "
            f"({damping.method})"
        )
    else:
        print("Damping  : not significant / not estimated")
    if spring_constant_value is not None:
        print(
            f"Spring   : k = {spring_constant_value:.6g} +/- "
            f"{_format_uncertainty(spring_constant_uncertainty)} N/m"
        )
    if analysis.warnings:
        print("Warnings:")
        for warning in analysis.warnings:
            print(f"  - {warning}")
    print(f"Outputs  : {out_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            ts = generate_oscillator(
                frequency_hz=args.frequency,
                amplitude_m=args.amplitude,
                duration_s=args.duration,
                sampling_rate_hz=args.rate,
                beta_s1=args.beta,
                noise_std_m_s2=args.noise,
                seed=args.seed,
            )
            mass = args.mass
            u_mass = args.u_mass
            out_dir = args.out
            out_dir.mkdir(parents=True, exist_ok=True)
            write_csv(ts, out_dir / "synthetic_acceleration.csv")
            write_json(
                out_dir / "dataset_metadata.json", build_dataset_metadata(ts)
            )
        elif args.command == "analyze":
            if args.u_mass is not None and args.mass is None:
                parser.error("--u-mass requires --mass")
            ts = read_csv(args.input, source=args.source, label=args.label)
            mass = args.mass
            u_mass = args.u_mass
            out_dir = args.out
        else:  # pragma: no cover - argparse enforces the subcommand
            parser.error(f"unknown command: {args.command}")
            return 2

        run = run_analysis(
            ts,
            out_dir,
            mass_kg=mass,
            u_mass_kg=u_mass,
        )
        _print_summary(
            dataset_label=ts.label,
            dataset_source=ts.source,
            n_samples=run.report.n_samples,
            duration_s=run.report.duration_s,
            sampling_rate_hz=run.report.sampling_rate_hz,
            analysis=run.analysis,
            spring_constant_value=(
                run.spring_constant.value
                if run.spring_constant is not None
                else None
            ),
            spring_constant_uncertainty=(
                run.spring_constant.uncertainty
                if run.spring_constant is not None
                else None
            ),
            out_dir=out_dir,
        )
        return 0
    except (DataValidationError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI must fail with a clear message
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
