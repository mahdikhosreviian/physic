"""Unit tests for CSV input/output."""

from __future__ import annotations

import numpy as np
import pytest

from smart_physics_lab.data.io import read_csv, write_csv
from smart_physics_lab.data.schema import DataValidationError, TimeSeries


def make_series(n: int = 100, rate: float = 100.0) -> TimeSeries:
    time_s = np.arange(n, dtype=float) / rate
    values = np.sin(2.0 * np.pi * 2.0 * time_s)
    return TimeSeries(time_s=time_s, values=values, source="synthetic")


def test_csv_round_trip(tmp_path) -> None:
    original = make_series()
    path = write_csv(original, tmp_path / "data.csv")
    loaded = read_csv(path)
    assert loaded.source == "file"
    assert np.allclose(loaded.time_s, original.time_s)
    assert np.allclose(loaded.values, original.values)


def test_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_csv(tmp_path / "missing.csv")


def test_missing_column_raises(tmp_path) -> None:
    path = tmp_path / "wrong.csv"
    path.write_text("time_s,wrong_column\n0,1\n0.01,2\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        read_csv(path)


def test_invalid_data_raises(tmp_path) -> None:
    path = tmp_path / "short.csv"
    path.write_text("time_s,acceleration_m_s2\n0,1\n0.01,2\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        read_csv(path)
