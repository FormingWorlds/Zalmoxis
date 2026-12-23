"""Tests of the volume that H2 dissolved in the mantle adds (src/zalmoxis/mixing.py).

Invariants and contract clauses: H2 of a ``VolatileProfile`` counts with its full mass and
with the volume of free H2 at the local temperature and at the local pressure or 2 GPa,
whichever is higher; the scalar and the batch density agree; the density lies between those
of the components and falls with the H2 fraction; the vapour and miscibility weights still act
on H2 outside a profile, on H2 set by the binodal, and on H2O; a density that is missing for
H2 fails the mixture; an H2 fraction above the simulated range gives one warning per solve,
and a fraction that is not a mass fraction raises.
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import numpy as np
import pytest

from zalmoxis import mixing, solver
from zalmoxis.binodal import rogers2025_suppression_weight
from zalmoxis.mixing import (
    LayerMixture,
    VolatileProfile,
    calculate_mixed_density,
    calculate_mixed_density_batch,
)

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

SIL, H2, H2O = 'PALEOS:MgSiO3', 'Chabrier:H', 'PALEOS:H2O'
# (P [Pa], T [K]): vapour-like H2; dense H2 below the Rogers et al. (2025) binodal; both weights 1
VAPOUR, IMMISCIBLE, DEEP = (1e8, 3000.0), (3e9, 2000.0), (6e10, 5000.0)


def _rho(eos, P, T):
    """Analytic component density [kg/m^3] with the size and slope of the real tables."""
    if eos == H2:
        return 60.0 * (P / 1e9) ** 0.6 * (3000.0 / T) ** 0.5
    if eos == H2O:
        return 900.0 * (P / 1e9) ** 0.25
    return 2600.0 * (1.0 + P / 3e10) ** 0.3


def _density(P, T, mixture, profile=None, rho=_rho, **kwargs):
    """(scalar, batch) mixture density at one point, on the analytic component densities."""

    def scalar(P, md, eos, T, *args):
        return rho(eos, P, T)

    def batch(P, T, md, eos, *args):
        return np.array([rho(eos, p, t) for p, t in zip(P, T)], dtype=float)

    args = (mixture, {}, lambda P: 1000.0, lambda P: 1500.0, {})
    with (
        patch('zalmoxis.eos.calculate_density', side_effect=scalar),
        patch('zalmoxis.eos.calculate_density_batch', side_effect=batch),
    ):
        one = calculate_mixed_density(P, T, *args, volatile_profile=profile, **kwargs)
        many = calculate_mixed_density_batch(
            np.array([P, P]), np.array([T, T]), *args, volatile_profile=profile, **kwargs
        )
    assert many[0] == many[1] or np.isnan(many).all()
    return one, float(many[0])


def _additive(P, T, w):
    """1 / sum(w_i v_i) with the H2 volume held below 2 GPa; ``w`` maps volatile to fraction."""
    v = (1.0 - sum(w.values())) / _rho(SIL, P, T)
    return 1.0 / (v + sum(f / _rho(k, max(P, 2e9) if k == H2 else P, T) for k, f in w.items()))


def _mixture(*volatiles):
    return LayerMixture(
        [SIL, *volatiles], [1 - 0.01 * len(volatiles)] + [0.01] * len(volatiles)
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('P, T', [VAPOUR, IMMISCIBLE, DEEP])
def test_dissolved_h2_adds_its_full_volume(P, T):
    """At 2 wt% the density is the additive-volume one, also where H2 is vapour-like or below
    the binodal; the weighted rule for undissolved H2 misses it there by more than 1 %."""
    want = _additive(P, T, {H2: 0.02})
    profile = VolatileProfile(w_liquid={H2: 0.02}, w_solid={H2: 0.0}, primary_component=SIL)
    for rho in _density(P, T, _mixture(H2), profile):
        assert rho == pytest.approx(want, rel=1e-12)
    weighted = _density(P, T, LayerMixture([SIL, H2], [0.98, 0.02]))[0]
    if (P, T) == DEEP:
        assert weighted == pytest.approx(want, rel=1e-6)
    else:
        assert weighted > 1.01 * want


@pytest.mark.physics_invariant
def test_the_h2_volume_is_held_below_2_gpa():
    """The H2 volume is that of 2 GPa at 0.1 GPa and follows the pressure above 2 GPa, while
    the silicate stays at the local pressure; free expansion of H2 would add 6 times more."""
    assert mixing.DISSOLVED_H2_P_FLOOR == pytest.approx(2.0e9)
    profile = VolatileProfile(w_liquid={H2: 0.03}, w_solid={}, primary_component=SIL)

    def h2_volume(P):
        rho = _density(P, 3000.0, _mixture(H2), profile)[0]
        return (1.0 / rho - 0.97 / _rho(SIL, P, 3000.0)) / 0.03

    assert h2_volume(1e8) == pytest.approx(1.0 / _rho(H2, 2e9, 3000.0), rel=1e-9)
    assert h2_volume(2e9) == pytest.approx(h2_volume(1e8), rel=1e-9)
    assert h2_volume(4e9) == pytest.approx(2.0**-0.6 * h2_volume(2e9), rel=1e-9)
    assert 1.0 / _rho(H2, 1e8, 3000.0) > 6.0 * h2_volume(1e8)
    solid = VolatileProfile(w_liquid={}, w_solid={H2: 0.03}, primary_component=SIL)
    for rho in _density(1e8, 800.0, _mixture(H2), solid):  # below the solidus, 1000 K
        assert rho == pytest.approx(_additive(1e8, 800.0, {H2: 0.03}), rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['no_profile', 'outside_the_profile', 'set_by_the_binodal'])
def test_undissolved_h2_keeps_both_weights(case):
    """H2 without a profile, H2 the profile does not hold, and H2 of a global-miscibility
    profile keep the vapour weight and the miscibility weight at the local pressure."""
    P, T = IMMISCIBLE
    mixture, profile = LayerMixture([SIL, H2], [0.98, 0.02]), None
    if case == 'outside_the_profile':
        profile = VolatileProfile(w_liquid={H2O: 0.0}, w_solid={}, primary_component=SIL)
    elif case == 'set_by_the_binodal':
        profile = VolatileProfile(
            w_liquid={H2: 0.02}, w_solid={}, primary_component=SIL, global_miscibility=True
        )
    # A profile without H2 gives the silicate 1 and H2 its 0.02, normalised to the sum 1.02.
    w = 0.02 / 1.02 if case == 'outside_the_profile' else 0.02
    rho_h2 = _rho(H2, P, T)
    sigma = 1.0 / (1.0 + np.exp(-(rho_h2 - 30.0) / 10.0))
    sigma *= rogers2025_suppression_weight(P, T, w, mixture.fractions[0], 50.0)
    want = (1 - w + w * sigma) / ((1 - w) / _rho(SIL, P, T) + w * sigma / rho_h2)
    for rho in _density(P, T, mixture, profile):
        assert rho == pytest.approx(want, rel=1e-6)
    assert want > 1.01 * _additive(P, T, {H2: w})


@pytest.mark.physics_invariant
def test_water_beside_dissolved_h2_keeps_its_vapour_weight():
    """H2 with H2O: H2 counts in full although H2 and H2O are immiscible at 1000 K, and vapour
    water still leaves the mixture through its own weight."""
    profile = VolatileProfile(w_liquid={H2: 0.01, H2O: 0.03}, w_solid={}, primary_component=SIL)
    P, T = 5e9, 1600.0
    for rho in _density(P, T, _mixture(H2, H2O), profile):
        assert rho == pytest.approx(_additive(P, T, {H2: 0.01, H2O: 0.03}), rel=1e-9)

    def vapour(eos, P, T):
        return 20.0 if eos == H2O else _rho(eos, P, T)

    v = 0.96 / _rho(SIL, P, T) + 0.01 / _rho(H2, P, T)
    s = 1.0 / (1.0 + np.exp((322.0 - 20.0) / 50.0))
    for rho in _density(P, T, _mixture(H2, H2O), profile, rho=vapour):
        assert rho == pytest.approx((0.97 + 0.03 * s) / (v + 0.03 * s / 20.0), rel=1e-9)


@pytest.mark.physics_invariant
def test_frozen_weights_act_on_water_and_not_on_dissolved_h2():
    """Weights that the batch density takes from the caller replace that of H2O; dissolved H2
    keeps the weight 1, while a frozen 0 would drop its volume."""
    profile = VolatileProfile(w_liquid={H2: 0.01, H2O: 0.03}, w_solid={}, primary_component=SIL)
    P, T = DEEP
    frozen = {H2: np.zeros(2), H2O: np.full(2, 0.5)}
    rho = _rho(SIL, P, T), _rho(H2, P, T), _rho(H2O, P, T)
    with patch(
        'zalmoxis.eos.calculate_density_batch',
        side_effect=lambda P, T, md, eos, *a: np.array([_rho(eos, p, t) for p, t in zip(P, T)]),
    ):
        got = calculate_mixed_density_batch(
            np.array([P, P]),
            np.array([T, T]),
            _mixture(H2, H2O),
            {},
            lambda P: 1000.0,
            lambda P: 1500.0,
            {},
            volatile_profile=profile,
            frozen_sigma=frozen,
        )
    want = (0.97 + 0.015) / (0.96 / rho[0] + 0.01 / rho[1] + 0.015 / rho[2])
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert abs(0.975 / (0.96 / rho[0] + 0.015 / rho[2]) / want - 1.0) > 1e-2


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    log_p=st.floats(7.0, 12.0),
    T=st.floats(300.0, 1.0e4),
    w_liq=st.floats(0.0, 0.5),
    w_sol=st.floats(0.0, 0.5),
    w_h2o=st.floats(0.0, 0.3),
)
def test_the_mixture_holds_exactly_the_h2_of_the_profile(log_p, T, w_liq, w_sol, w_h2o):
    """At every state the melt and the solid hold the H2 mass of the profile: the H2 volume
    in the mixture divided by the free volume gives back its mass fraction, scalar and batch."""
    P = 10.0**log_p
    profile = VolatileProfile(
        w_liquid={H2: w_liq, H2O: w_h2o}, w_solid={H2: w_sol}, primary_component=SIL
    )

    def dense(eos, P, T):  # water dense enough that its own weight is 1 to round-off
        return 5000.0 if eos == H2O else _rho(eos, P, T)

    phi = min(max((T - 1000.0) / 500.0, 0.0), 1.0)
    w = phi * w_liq + (1.0 - phi) * w_sol
    v_h2, w_w = 1.0 / _rho(H2, max(P, 2e9), T), phi * w_h2o
    one, many = _density(P, T, _mixture(H2, H2O), profile, rho=dense)
    assert many == pytest.approx(one, rel=1e-12)
    held = (1.0 / one - (1.0 - w - w_w) / _rho(SIL, P, T) - w_w / 5000.0) / v_h2
    assert held == pytest.approx(w, abs=1e-9)
    parts = [_rho(SIL, P, T), 1.0 / v_h2, 5000.0]
    assert min(parts) * (1 - 1e-12) <= one <= max(parts) * (1 + 1e-12)


def test_a_missing_h2_density_fails_the_mixture():
    """A table gap of dissolved H2 gives None and NaN, not a dry mantle; at H2 fraction 0 the
    H2 table is not needed and the density is that of the silicate."""

    def gap(eos, P, T):
        return np.nan if eos == H2 else _rho(eos, P, T)

    wet = VolatileProfile(w_liquid={H2: 0.02}, w_solid={}, primary_component=SIL)
    one, many = _density(*DEEP, _mixture(H2), wet, rho=gap)
    assert one is None and np.isnan(many)
    dry = VolatileProfile(w_liquid={H2: 0.0}, w_solid={H2: 0.0}, primary_component=SIL)
    for rho in _density(*DEEP, _mixture(H2), dry, rho=gap):
        assert rho == pytest.approx(_rho(SIL, *DEEP), rel=1e-12)


@pytest.mark.parametrize('w, warned', [(0.17, False), (0.171, True), (1.0, True)])
def test_h2_above_the_simulated_range_warns_once_per_solve(w, warned, caplog, monkeypatch):
    """``main`` warns once above 17 wt% H2 in the melt or the solid, before the first pass, and
    is silent at 17 wt% and for the same amount of water."""

    def stop(*args, **kwargs):
        raise RuntimeError('first pass')

    monkeypatch.setattr(solver, '_solve', stop)
    config = {
        'planet_mass': 5.972e24,
        'layer_eos_config': {'core': 'PALEOS:iron', 'mantle': SIL},
        'temperature_mode': 'isothermal',
    }
    for profile, expected in (
        (VolatileProfile(w_liquid={H2: w}, primary_component=SIL), warned),
        (VolatileProfile(w_solid={H2: w}, primary_component=SIL), warned),
        (VolatileProfile(w_liquid={H2O: w}, primary_component=SIL), False),
        (None, False),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match='first pass'):
            solver.main(config, {}, None, '', volatile_profile=profile)
        hits = [r for r in caplog.records if '17 wt%' in r.getMessage()]
        assert len(hits) == int(expected)


@settings(max_examples=60, deadline=None)
@given(w=st.one_of(st.floats(), st.booleans(), st.none(), st.just('0.02')))
def test_an_h2_fraction_that_is_no_mass_fraction_raises(w):
    """Every value outside [0, 1], NaN, infinity and a value that is not a number raise, also
    in the solid; a value inside passes and the profile is not changed."""
    number = isinstance(w, float) and 0.0 <= w <= 1.0
    for key in ('w_liquid', 'w_solid'):
        profile = VolatileProfile(primary_component=SIL, **{key: {H2: w}})
        if number:
            mixing.check_dissolved_h2(profile)
        else:
            with pytest.raises(ValueError, match='H2 mass fraction'):
                mixing.check_dissolved_h2(profile)
        assert getattr(profile, key) == {H2: w} or w != w
