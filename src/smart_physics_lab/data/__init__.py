"""Data acquisition, validation and canonical I/O."""

from .schema import (
    DataValidationError,
    TimeSeries,
    UniformSeries,
    ValidationIssue,
    ValidationReport,
    ensure_uniform,
    validate_timeseries,
)
from .synthetic import generate_oscillator

__all__ = [
    "DataValidationError",
    "TimeSeries",
    "UniformSeries",
    "ValidationIssue",
    "ValidationReport",
    "ensure_uniform",
    "validate_timeseries",
    "generate_oscillator",
]
