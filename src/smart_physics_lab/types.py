"""Shared result types used across analysis and physics modules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Estimate:
    """A numerical estimate with an optional uncertainty and provenance.

    Parameters
    ----------
    value:
        Estimated value expressed in ``unit``.
    uncertainty:
        Standard uncertainty (1 sigma) in ``unit``, or ``None`` when it could
        not be estimated from the available data.
    unit:
        Physical unit of ``value`` and ``uncertainty``.
    method:
        Short human-readable description of the estimation method.
    details:
        Additional method-specific diagnostics (JSON-serialisable values).
    """

    value: float
    uncertainty: float | None
    unit: str
    method: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError("Estimate.value must be finite")
        if self.uncertainty is not None:
            if not math.isfinite(self.uncertainty) or self.uncertainty < 0:
                raise ValueError(
                    "Estimate.uncertainty must be finite and non-negative"
                )
        if not self.unit:
            raise ValueError("Estimate.unit must not be empty")
        if not self.method:
            raise ValueError("Estimate.method must not be empty")
