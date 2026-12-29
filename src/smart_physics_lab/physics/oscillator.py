"""Physics calculations for the mass-spring oscillator."""

from __future__ import annotations

import math

from ..types import Estimate


def spring_constant_from_period(
    *,
    mass_kg: float,
    period_s: float,
    u_mass_kg: float | None = None,
    u_period_s: float | None = None,
) -> Estimate:
    """Compute the spring constant from the ideal period relation.

    ``k = 4 * pi^2 * m / T^2``.

    When both input uncertainties are supplied, the relative uncertainty is
    propagated with the independent, small-error approximation::

        u_k/k = sqrt((u_m/m)^2 + (2*u_T/T)^2)

    This relation assumes the ideal linear oscillator model; it does not
    include spring mass, damping or amplitude-dependent corrections.
    """
    if not math.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError("mass_kg must be a positive finite number")
    if not math.isfinite(period_s) or period_s <= 0.0:
        raise ValueError("period_s must be a positive finite number")
    if u_mass_kg is not None and (
        not math.isfinite(u_mass_kg) or u_mass_kg < 0.0
    ):
        raise ValueError("u_mass_kg must be a non-negative finite number")
    if u_period_s is not None and (
        not math.isfinite(u_period_s) or u_period_s < 0.0
    ):
        raise ValueError("u_period_s must be a non-negative finite number")

    k = 4.0 * math.pi**2 * mass_kg / period_s**2

    relative_uncertainty: float | None = None
    uncertainty: float | None = None
    if u_mass_kg is not None and u_period_s is not None:
        relative_uncertainty = math.sqrt(
            (u_mass_kg / mass_kg) ** 2 + (2.0 * u_period_s / period_s) ** 2
        )
        uncertainty = k * relative_uncertainty

    return Estimate(
        value=k,
        uncertainty=uncertainty,
        unit="N/m",
        method="k = 4*pi^2*m/T^2",
        details={
            "mass_kg": float(mass_kg),
            "period_s": float(period_s),
            "u_mass_kg": u_mass_kg,
            "u_period_s": u_period_s,
            "relative_uncertainty": relative_uncertainty,
            "model_assumption": "ideal linear oscillator without damping or spring-mass correction",
        },
    )
