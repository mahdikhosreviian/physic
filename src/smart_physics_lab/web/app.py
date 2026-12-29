"""Local bilingual web interface for the Smart Physics Lab analysis core.

The application is intentionally small and local-first:

* Flask is used because it is already available in the Anaconda environment;
* every analysis goes through the same :func:`run_analysis` pipeline as the CLI;
* uploaded files are stored under a unique run directory and never overwrite
  previous data;
* the interface is bilingual (Persian/English) and defaults to Persian.

It is a local tool, not a hardened public service.  Do not expose it to the
internet without authentication, HTTPS and a proper deployment review.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    abort,
    current_app,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from .. import __version__
from ..data.io import read_csv
from ..data.schema import DataValidationError
from ..data.synthetic import generate_oscillator
from ..pipeline import run_analysis

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "web"
RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
ALLOWED_OUTPUT_FILES = {
    "report.pdf",
    "analysis.json",
    "summary.csv",
    "detected_peaks.csv",
    "acceleration_vs_time.png",
    "amplitude_spectrum.png",
    "synthetic_acceleration.csv",
    "dataset_metadata.json",
    "input.csv",
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

TEXTS: dict[str, dict[str, str]] = {
    "fa": {
        "app_title": "آزمایشگاه فیزیک هوشمند",
        "tagline": "تحلیل نوسانگر جرم-فنر",
        "skip_to_content": "پرش به محتوای اصلی",
        "hero_title": "تحلیل علمی نوسانگر جرم-فنر",
        "hero_text": (
            "داده مصنوعی یا فایل CSV را تحلیل کنید و گزارش PDF، نمودار و "
            "خروجی JSON بگیرید. همه نتایج همراه با عدم‌قطعیت، روش و "
            "محدودیت‌ها گزارش می‌شوند."
        ),
        "demo_title": "دموی داده مصنوعی",
        "demo_desc": (
            "یک سیگنال با پارامترهای معلوم بسازید. این داده مصنوعی است و "
            "اندازه‌گیری واقعی نیست."
        ),
        "upload_title": "تحلیل فایل CSV",
        "upload_desc": (
            "فایل دوستونی با ستون‌های time_s و acceleration_m_s2 بارگذاری کنید."
        ),
        "frequency": "فرکانس طبیعی f0 (Hz)",
        "amplitude": "دامنه جابه‌جایی A (m)",
        "duration": "مدت ثبت (s)",
        "rate": "نرخ نمونه‌برداری (Hz)",
        "beta": "نرخ میرایی beta (1/s)",
        "noise": "انحراف معیار نویز (m/s²)",
        "mass": "جرم m (kg)",
        "u_mass": "عدم‌قطعیت جرم (kg)",
        "seed": "Seed",
        "run_demo": "ساخت و تحلیل دمو",
        "csv_file": "فایل CSV",
        "source": "منبع داده",
        "source_file": "فایل (نامشخص)",
        "source_manual": "دستی",
        "source_sensor": "سنسور",
        "source_synthetic": "مصنوعی",
        "phase_badge": "فاز ۱ — فقط داده مصنوعی و CSV دستی",
        "synthetic_badge": "داده مصنوعی",
        "file_hint": "فقط CSV، حداکثر ۲۰ مگابایت",
        "input_csv": "فایل ورودی بارگذاری‌شده",
        "dataset_label": "برچسب مجموعه داده",
        "generated_utc": "زمان تولید (UTC)",
        "software_version": "نسخه نرم‌افزار",
        "label": "برچسب",
        "optional": "اختیاری",
        "analyze": "تحلیل کن",
        "data_format": "قالب داده",
        "data_format_note": (
            "حداقل ۳۲ نمونه؛ زمان اکیداً صعودی؛ واحد SI. داده خام هرگز "
            "بازنویسی نمی‌شود."
        ),
        "error": "خطا",
        "not_found": "صفحه یا نتیجه موردنظر پیدا نشد.",
        "result_title": "نتیجه تحلیل",
        "dataset": "مجموعه داده",
        "samples": "تعداد نمونه",
        "sampling_rate": "نرخ نمونه‌برداری",
        "duration_label": "مدت",
        "estimated": "کمیت‌های برآوردشده",
        "quantity": "کمیت",
        "value": "مقدار",
        "uncertainty": "عدم‌قطعیت",
        "unit": "واحد",
        "method": "روش",
        "warnings": "هشدارها",
        "no_warnings": "هیچ هشداری ثبت نشد.",
        "plots": "نمودارها",
        "time_plot": "شتاب بر حسب زمان",
        "spectrum_plot": "طیف دامنه",
        "downloads": "دریافت خروجی‌ها",
        "pdf_report": "گزارش PDF (انگلیسی)",
        "json_result": "نتیجه JSON",
        "summary_csv": "خلاصه CSV",
        "peaks_csv": "قله‌های شناسایی‌شده CSV",
        "raw_csv": "داده مصنوعی CSV",
        "metadata_json": "فراداده مجموعه داده",
        "synthetic_validation": "اعتبارسنجی داده مصنوعی",
        "true_value": "مقدار واقعی",
        "estimate": "برآورد",
        "relative_error": "خطای نسبی",
        "synthetic_warning": "داده مصنوعی — این اندازه‌گیری واقعی نیست.",
        "synthetic_validation_note": (
            "این جدول فقط صحت نرم‌افزار را روی داده مصنوعی نشان می‌دهد، نه "
            "دقت آزمایشگاهی."
        ),
        "new_analysis": "تحلیل جدید",
        "footer": "Smart Physics Lab — نسخه ۰.۱ — فقط داده مصنوعی و CSV دستی",
        "declared_source_note": (
            "منبع داده توسط کاربر اعلام می‌شود و به‌صورت خودکار تأیید نمی‌شود."
        ),
        "mass_optional_note": "اگر جرم را وارد کنید، ثابت فنر محاسبه می‌شود.",
        "not_significant": "معنی‌دار نیست",
        "not_calculated": "محاسبه نشده",
        "not_fitted": "برازش نشده",
        "agreement_yes": "سازگار",
        "agreement_no": "ناسازگار",
        "period": "دوره تناوب",
        "frequency_label": "فرکانس",
        "angular_frequency": "فرکانس زاویه‌ای",
        "fft_frequency": "فرکانس FFT",
        "damping": "میرایی beta",
        "spring_constant": "ثابت فنر",
        "fit_frequency": "فرکانس برازش",
        "fit_damping": "میرایی برازش",
        "choose_file": "لطفاً یک فایل CSV انتخاب کنید.",
        "csv_only": "فقط فایل CSV پذیرفته می‌شود.",
        "invalid_field": "مقدار نامعتبر است",
        "source_choice_note": (
            "«سنسور» فقط برای داده واقعی سخت‌افزار است. برای داده نامشخص "
            "«فایل» را انتخاب کنید."
        ),
    },
    "en": {
        "app_title": "Smart Physics Lab",
        "tagline": "Mass-spring oscillator analysis",
        "skip_to_content": "Skip to main content",
        "hero_title": "Scientific analysis of a mass-spring oscillator",
        "hero_text": (
            "Analyse synthetic data or a CSV file and receive a PDF report, "
            "plots and JSON output. Every result includes uncertainty, method "
            "and limitations."
        ),
        "demo_title": "Synthetic demo",
        "demo_desc": (
            "Generate a signal with known parameters. This is synthetic data, "
            "not a real measurement."
        ),
        "upload_title": "Analyse a CSV file",
        "upload_desc": (
            "Upload a two-column file with time_s and acceleration_m_s2."
        ),
        "frequency": "Natural frequency f0 (Hz)",
        "amplitude": "Displacement amplitude A (m)",
        "duration": "Record duration (s)",
        "rate": "Sampling rate (Hz)",
        "beta": "Damping beta (1/s)",
        "noise": "White-noise std (m/s²)",
        "mass": "Mass m (kg)",
        "u_mass": "Mass uncertainty (kg)",
        "seed": "Seed",
        "run_demo": "Generate and analyse demo",
        "csv_file": "CSV file",
        "source": "Data source",
        "source_file": "File (unknown)",
        "source_manual": "Manual",
        "source_sensor": "Sensor",
        "source_synthetic": "Synthetic",
        "phase_badge": "Phase 1 — synthetic data and manual CSV only",
        "synthetic_badge": "Synthetic data",
        "file_hint": "CSV only, max 20 MB",
        "input_csv": "Uploaded input CSV",
        "dataset_label": "Dataset label",
        "generated_utc": "Generated (UTC)",
        "software_version": "Software version",
        "label": "Label",
        "optional": "optional",
        "analyze": "Analyse",
        "data_format": "Data format",
        "data_format_note": (
            "At least 32 samples; strictly increasing time; SI units. Raw "
            "data is never overwritten."
        ),
        "error": "Error",
        "not_found": "The requested page or result could not be found.",
        "result_title": "Analysis result",
        "dataset": "Dataset",
        "samples": "Samples",
        "sampling_rate": "Sampling rate",
        "duration_label": "Duration",
        "estimated": "Estimated quantities",
        "quantity": "Quantity",
        "value": "Value",
        "uncertainty": "Uncertainty",
        "unit": "Unit",
        "method": "Method",
        "warnings": "Warnings",
        "no_warnings": "No warnings recorded.",
        "plots": "Plots",
        "time_plot": "Acceleration vs time",
        "spectrum_plot": "Amplitude spectrum",
        "downloads": "Downloads",
        "pdf_report": "PDF report (English)",
        "json_result": "JSON result",
        "summary_csv": "Summary CSV",
        "peaks_csv": "Detected peaks CSV",
        "raw_csv": "Synthetic data CSV",
        "metadata_json": "Dataset metadata",
        "synthetic_validation": "Synthetic-data validation",
        "true_value": "Generator value",
        "estimate": "Estimate",
        "relative_error": "Relative error",
        "synthetic_warning": "SYNTHETIC DATA — not a real measurement.",
        "synthetic_validation_note": (
            "This table validates the software on synthetic data only, not "
            "experimental accuracy."
        ),
        "new_analysis": "New analysis",
        "footer": "Smart Physics Lab — v0.1 — synthetic data and manual CSV only",
        "declared_source_note": (
            "The data source is declared by the user and is not automatically "
            "verified."
        ),
        "mass_optional_note": "If mass is provided, the spring constant is computed.",
        "not_significant": "not significant",
        "not_calculated": "not calculated",
        "not_fitted": "not fitted",
        "agreement_yes": "agree",
        "agreement_no": "disagree",
        "period": "Period",
        "frequency_label": "Frequency",
        "angular_frequency": "Angular frequency",
        "fft_frequency": "FFT frequency",
        "damping": "Damping beta",
        "spring_constant": "Spring constant",
        "fit_frequency": "Fit frequency",
        "fit_damping": "Fit damping",
        "choose_file": "Please choose a CSV file.",
        "csv_only": "Only CSV files are accepted.",
        "invalid_field": "Invalid value",
        "source_choice_note": (
            "Use 'Sensor' only for real hardware data. Use 'File' when the "
            "origin is unknown."
        ),
    },
}


def _lang() -> str:
    # Query string only: reading ``request.form`` would try to parse the body,
    # which can itself raise 413 when the upload limit is exceeded.
    value = request.args.get("lang", "fa")
    return value if value in TEXTS else "fa"


def _texts(lang: str) -> dict[str, str]:
    return TEXTS[lang]


def _fmt(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}g}"


def _fmt_uncertainty(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3g}"


def _estimate_pair(block: dict[str, Any] | None) -> tuple[str, str, str]:
    if not block:
        return "—", "—", ""
    return (
        _fmt(block.get("value")),
        _fmt_uncertainty(block.get("uncertainty")),
        str(block.get("unit", "")),
    )


def _cards(result: dict[str, Any], t: dict[str, str]) -> list[dict[str, str]]:
    analysis = result.get("analysis", {})
    physics = result.get("physics", {})
    cards: list[dict[str, str]] = []

    for key, label_key, unit in (
        ("period_s", "period", "s"),
        ("frequency_hz", "frequency_label", "Hz"),
        ("spectral_frequency_hz", "fft_frequency", "Hz"),
    ):
        value, uncertainty, block_unit = _estimate_pair(analysis.get(key))
        sub = ""
        if key == "spectral_frequency_hz":
            sub = (
                t["agreement_yes"]
                if analysis.get("methods_agree")
                else t["agreement_no"]
            )
        cards.append(
            {
                "label": t[label_key],
                "value": f"{value} ± {uncertainty}" if uncertainty != "—" else value,
                "unit": block_unit or unit,
                "sub": sub,
            }
        )

    damping = analysis.get("damping_beta_s1")
    if damping:
        value, uncertainty, block_unit = _estimate_pair(damping)
        cards.append(
            {
                "label": t["damping"],
                "value": f"{value} ± {uncertainty}",
                "unit": block_unit or "1/s",
                "sub": "",
            }
        )
    else:
        cards.append(
            {
                "label": t["damping"],
                "value": t["not_significant"],
                "unit": "",
                "sub": "",
            }
        )

    spring = physics.get("spring_constant_n_m")
    if spring:
        value, uncertainty, block_unit = _estimate_pair(spring)
        cards.append(
            {
                "label": t["spring_constant"],
                "value": f"{value} ± {uncertainty}",
                "unit": block_unit or "N/m",
                "sub": "",
            }
        )
    else:
        cards.append(
            {
                "label": t["spring_constant"],
                "value": t["not_calculated"],
                "unit": "",
                "sub": "",
            }
        )

    fit = analysis.get("sinusoid_fit")
    if fit:
        value, uncertainty, block_unit = _estimate_pair(fit.get("frequency_hz"))
        cards.append(
            {
                "label": t["fit_frequency"],
                "value": f"{value} ± {uncertainty}",
                "unit": block_unit or "Hz",
                "sub": f"R² = {float(fit['r_squared']):.4f}",
            }
        )
    else:
        cards.append(
            {
                "label": t["fit_frequency"],
                "value": t["not_fitted"],
                "unit": "",
                "sub": "",
            }
        )
    return cards


def _rows(result: dict[str, Any], t: dict[str, str]) -> list[dict[str, str]]:
    analysis = result.get("analysis", {})
    physics = result.get("physics", {})
    rows: list[dict[str, str]] = []

    for block_key, label_key in (
        ("period_s", "period"),
        ("frequency_hz", "frequency_label"),
        ("angular_frequency_rad_s", "angular_frequency"),
        ("spectral_frequency_hz", "fft_frequency"),
    ):
        block = analysis.get(block_key)
        value, uncertainty, unit = _estimate_pair(block)
        rows.append(
            {
                "label": t[label_key],
                "value": value,
                "uncertainty": uncertainty,
                "unit": unit,
                "method": str(block.get("method", "")) if block else "",
            }
        )

    damping = analysis.get("damping_beta_s1")
    if damping:
        value, uncertainty, unit = _estimate_pair(damping)
        rows.append(
            {
                "label": t["damping"],
                "value": value,
                "uncertainty": uncertainty,
                "unit": unit,
                "method": str(damping.get("method", "")),
            }
        )
    else:
        rows.append(
            {
                "label": t["damping"],
                "value": t["not_significant"],
                "uncertainty": "",
                "unit": "",
                "method": "",
            }
        )

    spring = physics.get("spring_constant_n_m")
    if spring:
        value, uncertainty, unit = _estimate_pair(spring)
        rows.append(
            {
                "label": t["spring_constant"],
                "value": value,
                "uncertainty": uncertainty,
                "unit": unit,
                "method": str(spring.get("method", "")),
            }
        )
    else:
        rows.append(
            {
                "label": t["spring_constant"],
                "value": t["not_calculated"],
                "uncertainty": "",
                "unit": "",
                "method": "",
            }
        )

    fit = analysis.get("sinusoid_fit")
    if fit:
        value, uncertainty, unit = _estimate_pair(fit.get("frequency_hz"))
        rows.append(
            {
                "label": t["fit_frequency"],
                "value": value,
                "uncertainty": uncertainty,
                "unit": unit,
                "method": str(fit.get("frequency_hz", {}).get("method", "")),
            }
        )
        fit_damping = fit.get("damping_beta_s1")
        if fit_damping:
            value, uncertainty, unit = _estimate_pair(fit_damping)
            rows.append(
                {
                    "label": t["fit_damping"],
                    "value": value,
                    "uncertainty": uncertainty,
                    "unit": unit,
                    "method": str(fit_damping.get("method", "")),
                }
            )
        else:
            rows.append(
                {
                    "label": t["fit_damping"],
                    "value": t["not_significant"],
                    "uncertainty": "",
                    "unit": "",
                    "method": "",
                }
            )
    else:
        rows.append(
            {
                "label": t["fit_frequency"],
                "value": t["not_fitted"],
                "uncertainty": "",
                "unit": "",
                "method": "",
            }
        )
        rows.append(
            {
                "label": t["fit_damping"],
                "value": t["not_fitted"],
                "uncertainty": "",
                "unit": "",
                "method": "",
            }
        )
    return rows


def _validation_rows(
    validation: dict[str, Any], t: dict[str, str]
) -> list[dict[str, str]]:
    true_parameters = validation.get("true_parameters", {})
    estimates = validation.get("estimates", {})
    errors = validation.get("relative_errors", {})
    rows: list[dict[str, str]] = []
    for key, label_key, unit in (
        ("frequency_hz", "frequency_label", "Hz"),
        ("period_s", "period", "s"),
        ("damping_beta_s1", "damping", "1/s"),
        ("spring_constant_n_m", "spring_constant", "N/m"),
    ):
        error = errors.get(key)
        rows.append(
            {
                "label": t[label_key],
                "true": _fmt(true_parameters.get(key)),
                "estimate": _fmt(estimates.get(key)),
                "unit": unit,
                "error": "—" if error is None else f"{float(error):.3%}",
            }
        )
    return rows


def _float_field(
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
) -> float:
    raw = request.form.get(name, "").strip()
    if not raw:
        return default
    value = float(raw)
    if not math.isfinite(value) or not (minimum <= value <= maximum):
        raise ValueError(
            f"{name} must be a finite number between {minimum:g} and {maximum:g}"
        )
    return value


def _optional_float(
    name: str,
    *,
    minimum: float,
    maximum: float,
) -> float | None:
    raw = request.form.get(name, "").strip()
    if not raw:
        return None
    return _float_field(name, 0.0, minimum=minimum, maximum=maximum)


def _run_directory(run_id: str) -> Path:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        abort(404)
    run_dir = Path(current_app.config["SPL_OUTPUT_ROOT"]) / run_id
    if not run_dir.is_dir():
        abort(404)
    # Flask resolves relative send_from_directory paths against the app root;
    # always hand it an absolute path instead.
    return run_dir.resolve()


def create_app(output_root: str | Path | None = None) -> Flask:
    """Create the Flask application (factory used by tests and the server)."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    root = (
        Path(output_root).expanduser()
        if output_root is not None
        else DEFAULT_OUTPUT_ROOT
    ).resolve()
    root.mkdir(parents=True, exist_ok=True)
    app.config["SPL_OUTPUT_ROOT"] = root

    @app.context_processor
    def _inject_language_switch() -> dict[str, Any]:
        def switch_lang(target: str) -> str:
            endpoint = request.endpoint or "index"
            args = dict(request.view_args or {})
            args["lang"] = target
            try:
                return url_for(endpoint, **args)
            except Exception:  # pragma: no cover - defensive fallback
                return url_for("index", lang=target)

        return {"switch_lang": switch_lang}

    @app.route("/", methods=["GET"])
    def index():
        lang = _lang()
        return render_template(
            "index.html",
            lang=lang,
            t=_texts(lang),
            version=__version__,
            error=None,
        )

    @app.route("/demo", methods=["POST"])
    def demo():
        lang = _lang()
        t = _texts(lang)
        run_id = uuid.uuid4().hex
        out_dir = Path(app.config["SPL_OUTPUT_ROOT"]) / run_id
        out_dir.mkdir(parents=True, exist_ok=False)
        try:
            frequency = _float_field(
                "frequency", 2.0, minimum=0.1, maximum=20.0
            )
            amplitude = _float_field(
                "amplitude", 0.02, minimum=1e-6, maximum=10.0
            )
            duration = _float_field(
                "duration", 10.0, minimum=0.5, maximum=60.0
            )
            rate = _float_field("rate", 200.0, minimum=20.0, maximum=2000.0)
            beta = _float_field("beta", 0.0, minimum=0.0, maximum=5.0)
            noise = _float_field("noise", 0.02, minimum=0.0, maximum=5.0)
            mass = _float_field("mass", 0.2, minimum=0.001, maximum=10.0)
            u_mass = _float_field("u_mass", 0.001, minimum=0.0, maximum=1.0)
            seed_raw = request.form.get("seed", "").strip()
            seed = int(seed_raw) if seed_raw else 42
            if seed < 0 or seed > 2**32 - 1:
                raise ValueError("seed must be between 0 and 2^32-1")

            ts = generate_oscillator(
                frequency_hz=frequency,
                amplitude_m=amplitude,
                duration_s=duration,
                sampling_rate_hz=rate,
                beta_s1=beta,
                noise_std_m_s2=noise,
                seed=seed,
            )
            from ..data.io import write_csv
            from ..reporting.result import build_dataset_metadata, write_json

            write_csv(ts, out_dir / "synthetic_acceleration.csv")
            write_json(
                out_dir / "dataset_metadata.json",
                build_dataset_metadata(ts),
            )
            run_analysis(ts, out_dir, mass_kg=mass, u_mass_kg=u_mass)
        except (DataValidationError, FileNotFoundError, ValueError, OSError) as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            return (
                render_template(
                    "index.html",
                    lang=lang,
                    t=t,
                    version=__version__,
                    error=str(exc),
                ),
                400,
            )
        return redirect(url_for("result", run_id=run_id, lang=lang))

    @app.route("/analyze", methods=["POST"])
    def analyze():
        lang = _lang()
        t = _texts(lang)
        run_id = uuid.uuid4().hex
        out_dir = Path(app.config["SPL_OUTPUT_ROOT"]) / run_id
        out_dir.mkdir(parents=True, exist_ok=False)
        try:
            uploaded = request.files.get("file")
            if uploaded is None or not uploaded.filename:
                raise ValueError(t["choose_file"])
            if Path(uploaded.filename).suffix.lower() != ".csv":
                raise ValueError(t["csv_only"])
            source = request.form.get("source", "file")
            if source not in ("file", "manual", "sensor"):
                raise ValueError("invalid data source")
            label = request.form.get("label", "").strip()[:200]
            mass = _optional_float("mass", minimum=0.001, maximum=10.0)
            u_mass = _optional_float("u_mass", minimum=0.0, maximum=1.0)
            if u_mass is not None and mass is None:
                raise ValueError("mass uncertainty requires a mass value")

            input_path = out_dir / "input.csv"
            uploaded.save(input_path)
            ts = read_csv(input_path, source=source, label=label)
            run_analysis(ts, out_dir, mass_kg=mass, u_mass_kg=u_mass)
        except (DataValidationError, FileNotFoundError, ValueError, OSError) as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            return (
                render_template(
                    "index.html",
                    lang=lang,
                    t=t,
                    version=__version__,
                    error=str(exc),
                ),
                400,
            )
        return redirect(url_for("result", run_id=run_id, lang=lang))

    @app.route("/result/<run_id>", methods=["GET"])
    def result(run_id: str):
        lang = _lang()
        t = _texts(lang)
        run_dir = _run_directory(run_id)
        result_path = run_dir / "analysis.json"
        if not result_path.is_file():
            abort(404)
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        files = {
            name: (run_dir / name).is_file() for name in ALLOWED_OUTPUT_FILES
        }
        warnings = payload.get("analysis", {}).get("warnings", [])
        validation = payload.get("synthetic_validation")
        return render_template(
            "result.html",
            lang=lang,
            t=t,
            version=__version__,
            run_id=run_id,
            result=payload,
            files=files,
            cards=_cards(payload, t),
            rows=_rows(payload, t),
            warnings=warnings,
            validation=validation,
            validation_rows=(
                _validation_rows(validation, t) if validation else []
            ),
        )

    @app.route("/outputs/<run_id>/<path:filename>", methods=["GET"])
    def outputs(run_id: str, filename: str):
        run_dir = _run_directory(run_id)
        if filename not in ALLOWED_OUTPUT_FILES:
            abort(404)
        return send_from_directory(run_dir, filename)

    @app.errorhandler(413)
    def too_large(_error):
        lang = _lang()
        return (
            render_template(
                "index.html",
                lang=lang,
                t=_texts(lang),
                version=__version__,
                error=(
                    "File is too large (limit: 20 MB)."
                    if lang == "en"
                    else "فایل بیش از حد بزرگ است (حداکثر ۲۰ مگابایت)."
                ),
            ),
            413,
        )

    @app.errorhandler(404)
    def not_found(_error):
        lang = _lang()
        return (
            render_template(
                "404.html",
                lang=lang,
                t=_texts(lang),
                version=__version__,
            ),
            404,
        )

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="smart-physics-lab-web",
        description="Local bilingual web interface for Smart Physics Lab.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("SPL_HOST", "127.0.0.1"),
        help="bind address (default: 127.0.0.1; use 0.0.0.0 for LAN)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SPL_PORT", "5000")),
        help="TCP port (default: 5000)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="directory for web analysis runs (default: data/processed/web)",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    app = create_app(args.output_root)
    print(f"Smart Physics Lab web UI: http://{args.host}:{args.port}")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            "WARNING: this app has no authentication or HTTPS. Do not expose "
            "it to an untrusted network."
        )
    print("Press Ctrl+C to stop.")
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
