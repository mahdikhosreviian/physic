"""CSV input/output for the canonical two-column data format."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .schema import DataValidationError, TimeSeries, validate_timeseries

CANONICAL_TIME_COLUMN = "time_s"
CANONICAL_VALUE_COLUMN = "acceleration_m_s2"


def read_csv(
    path: str | Path,
    *,
    time_column: str = CANONICAL_TIME_COLUMN,
    value_column: str = CANONICAL_VALUE_COLUMN,
    source: str = "file",
    label: str = "",
    quantity: str = "acceleration",
    unit: str = "m/s^2",
) -> TimeSeries:
    """Read a two-column CSV file into a :class:`TimeSeries`.

    The canonical format is a header row followed by numeric rows::

        time_s,acceleration_m_s2
        0.000,0.123
        ...

    Only SI units are accepted in this version.  Unit conversion is
    intentionally not implemented yet; it will be added together with the
    acquisition layer and validated against known references.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {path}")

    try:
        data = np.genfromtxt(
            path,
            delimiter=",",
            names=True,
            dtype=float,
            encoding="utf-8-sig",
            deletechars="",
        )
    except Exception as exc:  # noqa: BLE001 - turn parser errors into a clear message
        raise DataValidationError(f"could not parse CSV file {path}: {exc}") from exc

    data = np.atleast_1d(data)
    names = set(data.dtype.names or ())
    missing = [name for name in (time_column, value_column) if name not in names]
    if missing:
        raise DataValidationError(
            f"CSV file {path} is missing column(s) {missing}; found {sorted(names)}"
        )

    ts = TimeSeries(
        time_s=np.asarray(data[time_column], dtype=float),
        values=np.asarray(data[value_column], dtype=float),
        quantity=quantity,
        unit=unit,
        source=source,
        label=label,
        metadata={"input_file": str(path)},
    )
    # Fail early with a clear message instead of producing a meaningless plot.
    validate_timeseries(ts).require_valid()
    return ts


def write_csv(ts: TimeSeries, path: str | Path) -> Path:
    """Write a time series in the canonical two-column CSV format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = np.column_stack([np.asarray(ts.time_s), np.asarray(ts.values)])
    np.savetxt(
        path,
        table,
        delimiter=",",
        header=f"{CANONICAL_TIME_COLUMN},{CANONICAL_VALUE_COLUMN}",
        comments="",
        fmt="%.10g",
    )
    return path
