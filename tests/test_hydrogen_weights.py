"""Hydrogen phase boundaries at pure components, small abundances and high pressure."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from zalmoxis import binodal as b

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]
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
def test_the_law_of_2025_ends_at_a_finite_abundance():
    """Its boundary falls to 0 K at an H2 mole fraction of -A / (2 (B - A)) = 0.00395."""
    x = 6260 / (2 * (786000 + 6260))
    end = x * b.MU_H2 / (x * b.MU_H2 + (1 - x) * b.MU_MGSIO3)
    assert end == pytest.approx(7.96e-5, rel=1e-3)
    below, at, above = (
        b.h2_silicate_binodal_temperature(end * f, 0, 'rogers2025')
        for f in (0.99, 1 + 1e-6, 1.2)
    )
    assert below == 0
    assert 0 <= at < 0.01
    assert above > 15


@pytest.mark.physics_invariant
@pytest.mark.parametrize('weight', [b.h2_silicate_weight, b.gupta2025_suppression_weight])
def test_only_the_ratio_to_the_partner_sets_the_weight(weight):
    """A third component, or none of the two, does not change the boundary of a pair."""
    for w, partner in [(0.02, 0.4), (0.1, 0.15)]:
        both = w + partner
        # Between the weights 0.02 and 0.98, where the weight shows the boundary
        t = next(t for t in range(300, 5000, 25) if weight(5e9, t, w, partner) > 0.02)
        assert weight(5e9, t, w, partner) < 0.98
        pair = weight(5e9, t, w / both, partner / both)
        assert weight(5e9, t, w, partner) == pytest.approx(pair, rel=1e-9)
        assert weight(5e9, t, w, 1 - w) != pytest.approx(pair, rel=0.1)
    assert weight(5e9, 1000, 0.0, 0.0) == 1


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
    with pytest.raises(ValueError, match='Fraction must be'):
        b.gupta2025_boundary_temperature(value, 5)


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
def test_water_limits():
    """Equal transformed parts give W = 2RT, the limit of the equation beside them. The boundary
    ends where the volume of mixing is zero, at 1000 K (981.78 / 26.12)^(1/2) = 6130.8 K. The two
    fluids need the 300 K of the fit."""
    assert b._water_ratio(0.0) == 2
    assert b._water_ratio(1e-5) == b._water_ratio(-1e-5) == pytest.approx(2, abs=1e-9)
    top = 1000 * math.sqrt(981.78 / 26.12)
    for p in (1e10, 1e300):
        assert b.gupta2025_boundary_temperature(0.5, p) == pytest.approx(top, abs=1e-3)
    for t in (299.999, math.nan, math.inf):
        with pytest.raises(ValueError, match='at least 300 K'):
            b.gupta2025_coexistence_compositions(t, 10)
    poor, rich = b.gupta2025_coexistence_compositions(300, 10)
    assert 0 <= poor < rich <= 1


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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('t', [1000.0, 1500.0, 3000.0])
def test_the_water_pair_opens_at_the_critical_pressure(t):
    """One rounding step above the critical pressure is still 1 fluid, and the pair opens around
    the critical composition with the square root of the distance to the critical pressure."""
    pc = b.gupta2025_critical_pressure(t)
    for p in (pc, math.nextafter(pc, math.inf)):
        assert b.gupta2025_coexistence_compositions(t, p) is None
    lam = 2.62 - 0.68 * 1000 / t
    pairs = [b.gupta2025_coexistence_compositions(t, pc * (1 + e)) for e in (1e-8, 1e-6)]
    assert all(poor < lam / (1 + lam) < rich for poor, rich in pairs)
    near, far = (rich - poor for poor, rich in pairs)
    assert far / near == pytest.approx(10, rel=1e-3)
