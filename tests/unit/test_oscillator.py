"""Unit tests for the spring-constant calculation."""

from __future__ import annotations

import math

import pytest

from smart_physics_lab.physics.oscillator import spring_constant_from_period


def test_spring_constant_from_ideal_relation() -> None:
    estimate = spring_constant_from_period(mass_kg=0.2, period_s=0.5)
    expected = 4.0 * math.pi**2 * 0.2 / 0.5**2
    assert estimate.value == pytest.approx(expected, rel=1e-12)
    assert estimate.unit == "N/m"
    assert estimate.uncertainty is None


def test_uncertainty_propagation() -> None:
    estimate = spring_constant_from_period(
        mass_kg=0.2,
        period_s=0.5,
        u_mass_kg=0.002,
        u_period_s=0.001,
    )
    expected_relative = math.sqrt((0.002 / 0.2) ** 2 + (2.0 * 0.001 / 0.5) ** 2)
    assert estimate.uncertainty is not None
    assert estimate.uncertainty / estimate.value == pytest.approx(
        expected_relative, rel=1e-12
    )


def test_partial_uncertainty_does_not_fake_a_result() -> None:
    estimate = spring_constant_from_period(
        mass_kg=0.2, period_s=0.5, u_mass_kg=0.002
    )
    assert estimate.uncertainty is None


@pytest.mark.parametrize(
    "mass_kg, period_s",
    [(0.0, 0.5), (-0.1, 0.5), (0.2, 0.0), (0.2, -0.5)],
)
def test_invalid_inputs_raise(mass_kg: float, period_s: float) -> None:
    with pytest.raises(ValueError):
        spring_constant_from_period(mass_kg=mass_kg, period_s=period_s)
