"""Hydrogen phase boundaries at pure components, small abundances and high pressure."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from zalmoxis import binodal as b

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
FRACTIONS = st.floats(0, 1)
PRESSURES = st.floats(0, 1e5)
INVALID = st.one_of(
    st.floats(max_value=-1e-300), st.sampled_from([True, False, math.inf, math.nan])
)


@pytest.mark.physics_invariant
@given(FRACTIONS, PRESSURES)
def test_pressure_scaling(w, pressure):
    """The pressure term holds at 10 GPa only for Gilmore & Stixrude (2026)."""
    for law, p in [('gilmore2026', min(pressure, 10)), ('rogers2025', pressure)]:
        zero = b.h2_silicate_binodal_temperature(w, 0, law)
        actual = b.h2_silicate_binodal_temperature(w, pressure, law)
        assert 0 <= actual <= zero <= 4226
        assert actual == pytest.approx(zero * max(0, 1 - p / 35), abs=1e-10)


@pytest.mark.physics_invariant
def test_mantle_above_the_simulated_pressures():
    """The default law keeps a two-fluid region beyond 35 GPa."""
    for p in (10, 35, 1000):
        assert b.h2_silicate_binodal_temperature(0.03, p) == pytest.approx(2542, abs=1)
        assert b.h2_silicate_weight(p * 1e9, 2000, 0.03, 0.97) < 0.001
    assert b.h2_silicate_weight(35e9, 2000, 0.03, 0.97, law='rogers2025') == 1
    assert b.h2_silicate_binodal_temperature(0.00001, 0, 'rogers2025') == 0
    assert b.h2_silicate_binodal_temperature(0.00001, 0) > 0


@pytest.mark.physics_invariant
@given(FRACTIONS, PRESSURES, st.floats(1, 1e4), st.floats(0, 500))
def test_hotter_mixture_retains_at_least_as_much_hydrogen(w, p, t, width):
    """The sharp boundary and the smooth weight both increase with temperature."""
    for fn in (b.h2_silicate_weight, b.gupta2025_suppression_weight):
        cold, hot = (fn(p * 1e9, temp, w, 1 - w, width) for temp in (t, t + 100))
        assert 0 <= cold <= hot <= 1
        if width == 0:
            assert {cold, hot} <= {0, 1}


@given(INVALID)
def test_invalid_inputs(value):
    """Reject invalid inputs even when a partner has zero abundance."""
    for fn in (b.h2_silicate_weight, b.gupta2025_suppression_weight):
        for i in range(5):
            args = [1e9, 2000.0, 0.0, 1.0, 50.0]
            args[i] = value
            with pytest.raises(ValueError):
                fn(*args)
    with pytest.raises(ValueError):
        b.h2_silicate_binodal_temperature(0, value)
    with pytest.raises(ValueError):
        b.h2_silicate_binodal_temperature(value, 0)


def test_law_and_width_limits():
    """An unknown law, excessive fraction or zero temperature cannot imply miscibility."""
    with pytest.raises(ValueError, match='law'):
        b.h2_silicate_binodal_temperature(0.3, 5, 'other')
    with pytest.raises(ValueError, match='Fraction'):
        b.h2_silicate_binodal_temperature(1.01, 0)
    with pytest.raises(ValueError, match='Temperature'):
        b.h2_silicate_weight(0, 0, 0.4, 0.6)
    t = b.h2_silicate_binodal_temperature(0.01, 1)
    assert b.h2_silicate_weight(1e9, t, 0.01, 0.99, 0) == 1
    assert b.h2_silicate_weight(1e9, math.nextafter(t, 0), 0.01, 0.99, 0) == 0
    assert b.h2_silicate_weight(1e9, t, 0.01, 0.99, 50) == pytest.approx(0.5)


@pytest.mark.physics_invariant
@given(FRACTIONS, PRESSURES)
def test_water_bounds(x, p):
    """For either pure component there is no boundary. The volume zero bounds mixtures."""
    t = b.gupta2025_boundary_temperature(x, p)
    if x in (0, 1):
        assert t == 0
        assert b.gupta2025_suppression_weight(p * 1e9, 200, x, 1 - x) == 1
    else:
        assert 647 <= t <= 6132
        assert t <= b.gupta2025_boundary_temperature(x, 2 * p)


@pytest.mark.physics_invariant
@given(st.floats(1000, 5000), st.floats(1.001, 2))
def test_water_pair_at_positive_volume(t, factor):
    """Both roots reproduce Eq. A7 and exchange their transformed abundance."""
    pc = b.gupta2025_critical_pressure(t)
    p = pc * factor
    a, c = b.gupta2025_coexistence_compositions(t, p)
    assert 0 < a < c < 1
    lam = 2.62 - 0.68 * 1000 / t
    assert a / (a + lam * (1 - a)) + c / (c + lam * (1 - c)) == pytest.approx(1, abs=1e-12)
    for x in (a, c):
        assert b.gupta2025_boundary_temperature(x, p) == pytest.approx(t, abs=1e-5)
