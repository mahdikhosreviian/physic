"""Integration tests for the local bilingual Flask interface."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

from smart_physics_lab.data.io import write_csv
from smart_physics_lab.data.synthetic import generate_oscillator
from smart_physics_lab.web.app import create_app

RUN_ID_RE = re.compile(r"/result/([0-9a-f]{32})")


@pytest.fixture()
def app(tmp_path: Path):
    return create_app(tmp_path / "web")


@pytest.fixture()
def client(app):
    return app.test_client()


def _demo_form(**overrides: str) -> dict[str, str]:
    data = {
        "frequency": "3",
        "amplitude": "0.02",
        "duration": "6",
        "rate": "200",
        "beta": "0.2",
        "noise": "0.01",
        "mass": "0.2",
        "u_mass": "0.001",
        "seed": "42",
    }
    data.update(overrides)
    return data


def _run_id(response) -> str:
    match = RUN_ID_RE.search(response.request.path)
    assert match is not None, response.request.path
    return match.group(1)


def test_index_defaults_to_persian_and_switches_to_english(client):
    persian = client.get("/")
    assert persian.status_code == 200
    persian_text = persian.get_data(as_text=True)
    assert 'dir="rtl"' in persian_text
    assert "آزمایشگاه فیزیک هوشمند" in persian_text
    assert "English" in persian_text

    english = client.get("/?lang=en")
    assert english.status_code == 200
    english_text = english.get_data(as_text=True)
    assert 'dir="ltr"' in english_text
    assert "Smart Physics Lab" in english_text
    assert "فارسی" in english_text
    assert "Generate and analyse demo" in english_text


def test_demo_run_renders_result_and_downloads(client, app):
    response = client.post(
        "/demo?lang=en",
        data=_demo_form(),
        follow_redirects=True,
    )
    assert response.status_code == 200
    text = response.get_data(as_text=True)
    assert "Analysis result" in text
    assert "SYNTHETIC DATA" in text
    assert "Synthetic-data validation" in text
    assert "report.pdf" in text
    assert "acceleration_vs_time.png" in text

    run_id = _run_id(response)
    run_dir = Path(app.config["SPL_OUTPUT_ROOT"]) / run_id
    assert run_dir.is_dir()
    assert (run_dir / "report.pdf").is_file()
    assert (run_dir / "analysis.json").is_file()
    assert (run_dir / "synthetic_acceleration.csv").is_file()
    assert (run_dir / "dataset_metadata.json").is_file()

    payload = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["is_synthetic"] is True
    assert payload["dataset"]["source"] == "synthetic"
    assert payload["synthetic_validation"]["true_parameters"][
        "frequency_hz"
    ] == pytest.approx(3.0, rel=1e-3)
    assert payload["physics"]["spring_constant_n_m"] is not None

    pdf = client.get(f"/outputs/{run_id}/report.pdf")
    assert pdf.status_code == 200
    assert pdf.mimetype == "application/pdf"
    assert pdf.data.startswith(b"%PDF")

    json_download = client.get(f"/outputs/{run_id}/analysis.json")
    assert json_download.status_code == 200
    assert json_download.mimetype == "application/json"


def test_result_page_is_bilingual_and_keeps_run_id_in_language_switch(client):
    response = client.post(
        "/demo",
        data=_demo_form(duration="4"),
        follow_redirects=True,
    )
    assert response.status_code == 200
    run_id = _run_id(response)

    persian_text = response.get_data(as_text=True)
    assert "نتیجه تحلیل" in persian_text
    assert "اعتبارسنجی داده مصنوعی" in persian_text
    assert f"/result/{run_id}?lang=en" in persian_text

    english = client.get(f"/result/{run_id}?lang=en")
    assert english.status_code == 200
    english_text = english.get_data(as_text=True)
    assert "Analysis result" in english_text
    assert "Synthetic-data validation" in english_text
    assert f"/result/{run_id}?lang=fa" in english_text


def test_csv_upload_uses_declared_source(client, app, tmp_path):
    ts = generate_oscillator(
        frequency_hz=2.5,
        amplitude_m=0.02,
        duration_s=6,
        sampling_rate_hz=250,
        beta_s1=0.2,
        noise_std_m_s2=0.01,
        seed=11,
    )
    csv_path = write_csv(ts, tmp_path / "record.csv")

    with csv_path.open("rb") as handle:
        response = client.post(
            "/analyze?lang=en",
            data={
                "file": (io.BytesIO(handle.read()), "record.csv"),
                "source": "manual",
                "label": "My test record",
                "mass": "0.2",
                "u_mass": "0.001",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

    assert response.status_code == 200
    text = response.get_data(as_text=True)
    assert "Analysis result" in text
    assert "My test record" in text
    assert "Manual" in text
    assert "Synthetic-data validation" not in text
    assert "input.csv" in text

    run_id = _run_id(response)
    run_dir = Path(app.config["SPL_OUTPUT_ROOT"]) / run_id
    payload = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["source"] == "manual"
    assert payload["dataset"]["is_synthetic"] is False
    assert payload["dataset"]["disclaimer"] is None
    assert "synthetic_validation" not in payload
    assert (run_dir / "input.csv").is_file()


def test_invalid_csv_returns_400_and_removes_run_directory(client, app):
    response = client.post(
        "/analyze?lang=en",
        data={
            "file": (
                io.BytesIO(b"time_s,acceleration_m_s2\n0.0,1.0\n0.01,2.0\n"),
                "too_short.csv",
            )
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    text = response.get_data(as_text=True)
    assert "Error" in text
    assert "too_few_samples" in text

    root = Path(app.config["SPL_OUTPUT_ROOT"])
    assert list(root.iterdir()) == []


def test_non_csv_upload_is_rejected(client, app):
    response = client.post(
        "/analyze",
        data={"file": (io.BytesIO(b"not a csv"), "record.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "فقط فایل CSV" in response.get_data(as_text=True)
    assert list(Path(app.config["SPL_OUTPUT_ROOT"]).iterdir()) == []


def test_missing_upload_is_rejected(client):
    response = client.post("/analyze", data={})
    assert response.status_code == 400
    assert "فایل CSV" in response.get_data(as_text=True)


def test_unknown_run_and_unlisted_output_return_404(client):
    missing = client.get("/result/" + "0" * 32)
    assert missing.status_code == 404
    assert "پیدا نشد" in missing.get_data(as_text=True)

    response = client.post(
        "/demo?lang=en",
        data=_demo_form(duration="4"),
        follow_redirects=True,
    )
    run_id = _run_id(response)

    assert client.get(f"/outputs/{run_id}/secret.txt").status_code == 404
    assert client.get(f"/outputs/{'0' * 32}/report.pdf").status_code == 404
    assert client.get(f"/outputs/not-a-run-id/report.pdf").status_code == 404


def test_upload_size_limit_returns_413(client, app):
    app.config["MAX_CONTENT_LENGTH"] = 100
    response = client.post(
        "/analyze?lang=en",
        data={
            "file": (
                io.BytesIO(b"time_s,acceleration_m_s2\n" + b"0,0\n" * 200),
                "large.csv",
            )
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert "too large" in response.get_data(as_text=True)


def test_invalid_demo_parameters_return_400(client, app):
    response = client.post(
        "/demo?lang=en",
        data=_demo_form(frequency="0.01"),
    )
    assert response.status_code == 400
    assert "Error" in response.get_data(as_text=True)
    assert list(Path(app.config["SPL_OUTPUT_ROOT"]).iterdir()) == []
