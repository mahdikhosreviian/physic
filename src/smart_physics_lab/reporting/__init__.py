"""Result assembly and reporting."""

from .pdf import write_pdf_report
from .result import (
    add_synthetic_validation,
    build_dataset_metadata,
    build_result,
    to_jsonable,
    write_json,
    write_peaks_csv,
    write_summary_csv,
)

__all__ = [
    "add_synthetic_validation",
    "build_dataset_metadata",
    "build_result",
    "to_jsonable",
    "write_json",
    "write_peaks_csv",
    "write_pdf_report",
    "write_summary_csv",
]
