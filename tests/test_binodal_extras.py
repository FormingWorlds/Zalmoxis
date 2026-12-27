"""Pure components and limiting pressures in the hydrogen and water model."""

from __future__ import annotations

import numpy as np
import pytest

from zalmoxis.binodal import (
    _gupta2025_critical_temperature_brentq,
    gupta2025_coexistence_compositions,
    gupta2025_critical_pressure,
    gupta2025_critical_temperature,
    gupta2025_gibbs_mixing,
)

pytestmark = pytest.mark.unit


def test_gibbs_mixing_zero_x_returns_zero():
    """x_H2 == 0 short-circuits before any thermodynamics."""
    G = gupta2025_gibbs_mixing(0.0, T=2000.0, P_GPa=10.0)
    assert G == 0.0


def test_gibbs_mixing_unity_x_returns_zero():
    """x_H2 >= 1 short-circuits."""
    G = gupta2025_gibbs_mixing(1.0, T=2000.0, P_GPa=10.0)
    assert G == 0.0


def test_gibbs_mixing_negative_x_returns_zero():
    """Sub-zero composition returns 0 without raising."""
    G = gupta2025_gibbs_mixing(-0.1, T=2000.0, P_GPa=10.0)
    assert G == 0.0


def test_gibbs_mixing_finite_for_interior_x():
    """Discriminator: finite, negative G at x=0.5 (mixing is favourable
    in the symmetric Margules form below the critical point)."""
    G_lo = gupta2025_gibbs_mixing(0.5, T=2000.0, P_GPa=1.0)
    G_hi = gupta2025_gibbs_mixing(0.5, T=2000.0, P_GPa=50.0)
    assert np.isfinite(G_lo)
    assert np.isfinite(G_hi)
    # Different P -> different G. Use a relative tolerance scaled to the
    # magnitudes of the two values (Gibbs is O(1e3-1e4) J/mol for typical
    # mantle conditions, so abs=1e-6 was many orders of magnitude below
    # any meaningful difference and made the assertion trivially true).
    assert not np.isclose(G_lo, G_hi, rtol=1e-3, atol=0.0)


def test_critical_temperature_nonpositive_pressure_returns_none():
    """P_GPa <= 0 short-circuits before any lookup."""
    assert gupta2025_critical_temperature(0.0) is None
    assert gupta2025_critical_temperature(-5.0) is None


def test_critical_temperature_inside_table_returns_finite():
    """A pressure well inside the table range returns a finite T_crit."""
    T_crit = gupta2025_critical_temperature(10.0)
    assert T_crit is not None
    assert np.isfinite(T_crit)
    assert 300.0 <= T_crit <= 6000.0


def test_critical_temperature_brentq_no_root_returns_none():
    """Pressure with no critical T inside the bounds -> None.

    A very large pressure (1e6 GPa) cannot be matched by P_c(T) in the
    [300, 6000] K range, so f_lo and f_hi share sign and brentq is skipped.
    """
    T = _gupta2025_critical_temperature_brentq(1.0e6, T_bounds=(300.0, 6000.0))
    assert T is None


def test_critical_pressure_returns_finite_for_typical_T():
    """Smoke + sanity: P_c(T) is finite for typical mantle temperatures."""
    P_c = gupta2025_critical_pressure(2000.0)
    assert np.isfinite(P_c)


@pytest.mark.physics_invariant
def test_water_critical_limit_and_negative_volume():
    """Above the zero of W_V, increasing pressure cannot split the fluid."""
    assert gupta2025_critical_pressure(7000) < 0
    assert gupta2025_coexistence_compositions(7000, 100) is None
    with pytest.raises(ValueError):
        gupta2025_coexistence_compositions(200, 1)
    assert gupta2025_coexistence_compositions(1000, 1e5) == pytest.approx((0, 1))
