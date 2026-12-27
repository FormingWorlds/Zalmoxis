"""Tests of the volume that H2 dissolved in the mantle adds (src/zalmoxis/mixing.py).

Invariants and contract clauses: H2 of a ``VolatileProfile`` counts with its full mass and
with the volume of free H2 at the local temperature and at the local pressure or 2 GPa,
whichever is higher; its mass fraction does not depend on the weight of the water beside it;
the scalar and the batch density agree; the density lies between those of the components; the
vapour and miscibility weights still act on H2 outside a profile, on H2 set by the binodal, and
on H2O; a density that is missing for H2 fails the mixture where it holds H2; an H2 fraction
above the simulated range gives one warning per solve, and fractions that are no mass fractions
raise.
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import numpy as np
import pytest

from zalmoxis import mixing, solver
from zalmoxis.binodal import gupta2025_suppression_weight, h2_silicate_weight
from zalmoxis.mixing import (
    LayerMixture,
    VolatileProfile,
    calculate_mixed_density,
    calculate_mixed_density_batch,
)

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

SIL, H2, H2O = 'PALEOS:MgSiO3', 'Chabrier:H', 'PALEOS:H2O'
# (P [Pa], T [K]): vapour-like H2; dense H2 below the Rogers et al. (2025) binodal; both weights 1;
# thin H2 (vapour weight 0.35) above the binodal
VAPOUR, IMMISCIBLE, DEEP = (1e8, 3000.0), (3e9, 2000.0), (6e10, 5000.0)
THIN = (3e8, 4500.0)


def _rho(eos, P, T):
    """Analytic component density [kg/m^3] with the size and slope of the real tables."""
    if eos == H2:
        return 60.0 * (P / 1e9) ** 0.6 * (3000.0 / T) ** 0.5
    if eos == H2O:
        return 900.0 * (P / 1e9) ** 0.25
    return 2600.0 * (1.0 + P / 3e10) ** 0.3


def _args(mixture):
    """Arguments of both density functions after P and T: solidus 1000 K, liquidus 1500 K."""
    return mixture, {}, lambda P: 1000.0, lambda P: 1500.0, {}


def _batch(P, T, mixture, profile=None, rho=_rho, **kwargs):
    """Batch mixture density at the states (P, T), on the analytic component densities."""

    def batch(P, T, md, eos, *args):
        return np.array([rho(eos, p, t) for p, t in zip(P, T)], dtype=float)

    states = np.asarray(P, dtype=float), np.asarray(T, dtype=float)
    with patch('zalmoxis.eos.calculate_density_batch', side_effect=batch):
        return calculate_mixed_density_batch(
            *states, *_args(mixture), volatile_profile=profile, **kwargs
        )


def _density(P, T, mixture, profile=None, rho=_rho, **kwargs):
    """(scalar, batch) mixture density at one point, on the analytic component densities."""

    def scalar(P, md, eos, T, *args):
        return rho(eos, P, T)

    with patch('zalmoxis.eos.calculate_density', side_effect=scalar):
        one = calculate_mixed_density(P, T, *_args(mixture), volatile_profile=profile, **kwargs)
    return one, float(_batch([P], [T], mixture, profile, rho, **kwargs)[0])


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
@pytest.mark.parametrize('P, T', [IMMISCIBLE, THIN], ids=['miscibility', 'vapour'])
@pytest.mark.parametrize('case', ['no_profile', 'outside_the_profile', 'set_by_the_binodal'])
def test_undissolved_h2_keeps_both_weights(case, P, T):
    """H2 without a profile, H2 the profile does not hold, and H2 of a global-miscibility
    profile keep the vapour weight and the miscibility weight at the local pressure; one state
    has a miscibility weight near 0, the other a miscibility weight near 1."""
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
    vapour = 1.0 / (1.0 + np.exp(-(rho_h2 - 30.0) / 10.0))
    miscible = h2_silicate_weight(P, T, w, mixture.fractions[0], 50.0)
    assert miscible < 1e-3 if (P, T) == IMMISCIBLE else (miscible > 0.99 and vapour < 0.5)
    sigma = vapour * miscible
    want = (1 - w + w * sigma) / ((1 - w) / _rho(SIL, P, T) + w * sigma / rho_h2)
    for rho in _density(P, T, mixture, profile):
        assert rho == pytest.approx(want, rel=1e-6)
    assert abs(want / _additive(P, T, {H2: w}) - 1.0) > 1e-2


@pytest.mark.physics_invariant
def test_water_beside_dissolved_h2_keeps_its_vapour_weight():
    """H2 with H2O: H2 counts in full although H2 and H2O are immiscible at 1000 K. Vapour
    water leaves the rest of the mixture through its own weight; the H2 fraction stays 1 wt%,
    where a sum over all weights would raise it by 3 % of its value."""
    profile = VolatileProfile(w_liquid={H2: 0.01, H2O: 0.03}, w_solid={}, primary_component=SIL)
    P, T = 5e9, 1600.0
    for rho in _density(P, T, _mixture(H2, H2O), profile):
        assert rho == pytest.approx(_additive(P, T, {H2: 0.01, H2O: 0.03}), rel=1e-9)

    def vapour(eos, P, T):
        return 20.0 if eos == H2O else _rho(eos, P, T)

    s = 1.0 / (1.0 + np.exp((322.0 - 20.0) / 50.0))
    rest = (0.96 / _rho(SIL, P, T) + 0.03 * s / 20.0) / (0.96 + 0.03 * s)
    want = 1.0 / (0.01 / _rho(H2, P, T) + 0.99 * rest)
    summed = (0.97 + 0.03 * s) / (0.01 / _rho(H2, P, T) + (0.96 + 0.03 * s) * rest)
    for rho in _density(P, T, _mixture(H2, H2O), profile, rho=vapour):
        assert rho == pytest.approx(want, rel=1e-9)
        assert abs(summed / want - 1.0) > 3e-3


@pytest.mark.physics_invariant
def test_a_phase_of_pure_h2_has_the_density_of_h2():
    """The limit w = 1: no silicate is left, and the density is that of free H2. At w = 0.9 the
    other 10 % still raise it by more than 5 %."""
    P, T = DEEP
    pure, most = (
        _density(P, T, _mixture(H2), VolatileProfile(w_liquid={H2: w}, primary_component=SIL))
        for w in (1.0, 0.9)
    )
    assert pure == pytest.approx((_rho(H2, P, T),) * 2, rel=1e-12)
    assert min(most) > 1.05 * max(pure)


@pytest.mark.physics_invariant
def test_the_sums_without_h2_are_unchanged():
    """Without H2 both sums return bit for bit, so a dry shell or a shell with water alone keeps
    its density; the shell with H2 beside it gets the scaled sums."""
    rest, volume = np.array([0.7, 0.7]), np.array([3.1e-4, 3.1e-4])
    assert mixing.add_dissolved_h2(0.0, 0.0, 0.7, 3.1e-4) == (0.7, 3.1e-4)
    w_sum, v_sum = mixing.add_dissolved_h2(
        np.array([0.0, 0.1]), np.array([0.0, 2.0e-3]), rest, volume
    )
    assert (w_sum[0], v_sum[0]) == (0.7, 3.1e-4)
    assert w_sum[1] == pytest.approx(1.0, rel=1e-12)
    assert v_sum[1] == pytest.approx(2.0e-3 + 0.9 / 0.7 * 3.1e-4, rel=1e-12)


@pytest.mark.physics_invariant
def test_frozen_weights_act_on_water_and_not_on_dissolved_h2():
    """Weights that the batch density takes from the caller replace that of H2O; dissolved H2
    keeps the weight 1, while a frozen 0 would drop its volume."""
    profile = VolatileProfile(w_liquid={H2: 0.01, H2O: 0.03}, w_solid={}, primary_component=SIL)
    P, T = DEEP
    frozen = {H2: np.zeros(2), H2O: np.full(2, 0.5)}
    got = _batch([P, P], [T, T], _mixture(H2, H2O), profile, frozen_sigma=frozen)
    v = [1.0 / _rho(eos, P, T) for eos in (SIL, H2, H2O)]
    want = 1.0 / (0.01 * v[1] + 0.99 * (0.96 * v[0] + 0.015 * v[2]) / 0.975)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert abs(0.975 / (0.96 * v[0] + 0.015 * v[2]) / want - 1.0) > 1e-2


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    log_p=st.floats(7.0, 12.0),
    T=st.floats(300.0, 1.0e4),
    w_liq=st.floats(0.0, 0.5),
    w_sol=st.floats(0.0, 0.5),
    w_h2o=st.floats(0.0, 0.3),
    rho_h2o=st.floats(1.0, 5000.0),
)
def test_the_mixture_holds_exactly_the_h2_of_the_profile(
    log_p, T, w_liq, w_sol, w_h2o, rho_h2o
):
    """At every state and for water from vapour to dense, the melt and the solid hold the H2
    mass of the profile: the H2 volume in the mixture divided by the free volume gives back its
    mass fraction, scalar and batch."""
    P = 10.0**log_p
    profile = VolatileProfile(
        w_liquid={H2: w_liq, H2O: w_h2o}, w_solid={H2: w_sol}, primary_component=SIL
    )

    def rho(eos, P, T):
        return rho_h2o if eos == H2O else _rho(eos, P, T)

    phi = min(max((T - 1000.0) / 500.0, 0.0), 1.0)
    w = phi * w_liq + (1.0 - phi) * w_sol
    w_w = phi * w_h2o / (1.0 + np.exp((322.0 - rho_h2o) / 50.0))
    w_s = 1.0 - w - phi * w_h2o
    rest = (w_s / _rho(SIL, P, T) + w_w / rho_h2o) / (w_s + w_w)
    one, many = _density(P, T, _mixture(H2, H2O), profile, rho=rho)
    assert many == pytest.approx(one, rel=1e-12)
    v_h2 = 1.0 / _rho(H2, max(P, 2e9), T)
    assert (1.0 / one - rest) / (v_h2 - rest) == pytest.approx(w, abs=1e-9)
    parts = [_rho(SIL, P, T), 1.0 / v_h2, rho_h2o]
    assert min(parts) * (1 - 1e-12) <= one <= max(parts) * (1 + 1e-12)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    w=st.floats(0.0, 0.5),
    w_h2o=st.floats(0.0, 0.4),
    other=st.floats(0.0, 0.8),
    listed=st.floats(0.0, 1.0),
    phi=st.floats(0.0, 1.0),
)
@example(w=0.02, w_h2o=0.0, other=0.0, listed=0.98, phi=1.0)
def test_the_h2_fraction_does_not_depend_on_the_other_components(w, w_h2o, other, listed, phi):
    """Iron outside the profile and water change the shares of the others only: the melt and the
    solid keep their H2 fraction. A weight of the silicate itself in the profile, up to the whole
    rest of the phase, changes nothing, also where the binodal sets the H2 to 3 wt%."""
    mix = LayerMixture([SIL, H2, H2O, 'PALEOS:iron'], [0.9 - other, 0.05, 0.05, other])
    profile = VolatileProfile(
        w_liquid={H2: w, H2O: w_h2o, SIL: listed}, w_solid={H2: 0.5 * w}, primary_component=SIL
    )
    fractions = profile.apply_to_mixture(mix, phi)
    miscible = VolatileProfile(
        w_liquid={H2: w, SIL: listed},
        primary_component=SIL,
        global_miscibility=True,
        x_interior={H2: 0.03},
    )
    above = miscible.apply_to_mixture_with_binodal(_mixture(H2), phi, *DEEP)
    assert above == pytest.approx([0.97, 0.03], abs=1e-15)
    assert fractions[1] == pytest.approx(w * (0.5 + 0.5 * phi), abs=1e-12)
    assert sum(fractions) == pytest.approx(1.0, abs=1e-12) and min(fractions) >= 0.0
    del profile.w_liquid[SIL]
    np.testing.assert_allclose(fractions, profile.apply_to_mixture(mix, phi), rtol=1e-15)
    dry = VolatileProfile(w_liquid={H2O: w_h2o}, w_solid={}, primary_component=SIL)
    share = np.array([1.0 - phi * w_h2o, 0.05, phi * w_h2o, other])  # H2 is outside this one
    want = share / share.sum()
    np.testing.assert_allclose(dry.apply_to_mixture(mix, phi), want, rtol=1e-12, atol=1e-15)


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


@pytest.mark.physics_invariant
def test_a_shell_without_h2_ignores_a_gap_in_the_h2_table():
    """A batch with a solid shell that holds no H2 beside a molten one that does: a gap of the
    H2 table at the cold shell leaves its density that of the silicate, as at one point."""

    def gap(eos, P, T):
        return np.nan if eos == H2 and T < 1000.0 else _rho(eos, P, T)

    profile = VolatileProfile(w_liquid={H2: 0.02}, w_solid={H2: 0.0}, primary_component=SIL)
    P, T = [5e9, 5e9, 5e9], [900.0, 4000.0, 900.0]
    got = _batch(P, T, _mixture(H2), profile, rho=gap)
    want = [_density(p, t, _mixture(H2), profile, rho=gap)[0] for p, t in zip(P, T)]
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert got[0] == pytest.approx(_rho(SIL, 5e9, 900.0), rel=1e-12) and got[1] < got[0]


@pytest.mark.parametrize('w, warned', [(0.17, False), (0.171, True), (1.0, True)])
def test_h2_above_the_simulated_range_warns_once_per_solve(w, warned, caplog, monkeypatch):
    """``main`` warns once above 17 wt% H2 in the melt or the solid, before the first pass, and
    is silent at 17 wt% and for the same amount of water."""

    def stop(*args, **kwargs):
        raise RuntimeError('first pass')

    monkeypatch.setattr(solver, '_solve', stop)
    config = {
        'planet_mass': 5.972e24,
        'layer_eos_config': {
            'core': 'PALEOS:iron',
            'mantle': f'{SIL}:0.9+{H2}:0.05+{H2O}:0.05',
        },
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


@pytest.mark.parametrize('use_jax', [False, True])
@pytest.mark.parametrize('phase', ['w_liquid', 'w_solid'])
def test_a_mantle_that_does_not_fit_the_profile_raises(phase, use_jax, monkeypatch):
    """``main`` stops before the first pass when the mantle mixture lacks a volatile or the
    silicate of the profile, whose mass the solve would lose, and when it names a component
    twice, which would count twice; also for a profile that follows the binodal. A volatile with
    weight 0 can be absent, and a listed silicate does not add to the mass of the phase."""

    def stop(*args, **kwargs):
        raise RuntimeError('first pass')

    monkeypatch.setattr(solver, '_solve', stop)

    def solve(weights, mantle, mixes=None, **options):
        config = {
            'planet_mass': 5.972e24,
            'layer_eos_config': {'core': 'PALEOS:iron', 'mantle': mantle},
            'temperature_mode': 'isothermal',
            'use_jax': use_jax,
        }
        profile = VolatileProfile(primary_component=SIL, **{phase: weights}, **options)
        solver.main(config, {}, None, '', volatile_profile=profile, layer_mixtures=mixes)

    with_h2, with_h2o = f'{SIL}:0.98+{H2}:0.02', f'{SIL}:0.98+{H2O}:0.02'
    for weights, mantle, lost in (
        ({H2: 0.02}, SIL, H2),
        ({H2O: 0.1}, SIL, H2O),
        ({H2: 0.0, H2O: 0.1}, with_h2, H2O),
        ({H2: 0.02, H2O: 0.1}, with_h2o, H2),
        ({H2: 0.02, H2O: 0.1}, with_h2, H2O),
        ({H2O: 0.1}, f'PALEOS-2phase:MgSiO3:0.98+{H2O}:0.02', SIL),
    ):
        for options in ({}, {'global_miscibility': True}):
            with pytest.raises(ValueError, match=f'{lost}.*not in the mantle mixture'):
                solve(weights, mantle, **options)
    parsed = {'core': LayerMixture(['PALEOS:iron'], [1.0]), 'mantle': _mixture(H2)}
    for weights, twice in (
        ({H2: 0.02, H2O: 0.0}, [SIL, H2, H2]),
        ({H2: 0.02, H2O: 0.0}, [SIL, H2O, H2, H2O]),
        ({H2O: 0.1}, [SIL, H2O, H2O]),
        ({H2O: 0.1}, [SIL, SIL, H2O]),
    ):
        mixes = {**parsed, 'mantle': LayerMixture(twice, [1.0 / len(twice)] * len(twice))}
        with pytest.raises(ValueError, match='more than once'):
            solve(weights, with_h2, mixes)
    for weights, mantle, mixes in (
        ({H2: 0.02, H2O: 0.0}, with_h2, None),
        ({H2: 0.02}, SIL, parsed),
        ({H2: 0.0, H2O: 0.0}, SIL, None),
        ({H2O: 0.1}, with_h2o, None),
        ({SIL: 0.98, H2: 0.02, H2O: 0.03}, f'{with_h2}+{H2O}:0.03', None),
        ({SIL: 1.0, H2O: 0.1}, with_h2o, None),
    ):
        with pytest.raises(RuntimeError, match='first pass'):
            solve(weights, mantle, mixes)


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    w=st.dictionaries(st.sampled_from([SIL, H2, H2O]), st.sampled_from([0.0, 0.03, 0.6])),
    mantle=st.lists(st.sampled_from([SIL, H2, H2O]), min_size=1, max_size=4),
    solid=st.booleans(),
)
@example(w={H2O: 0.03}, mantle=[SIL], solid=False)
@example(w={H2O: 0.03}, mantle=[SIL, H2O, H2O], solid=False)
@example(w={SIL: 0.6, H2: 0.03, H2O: 0.6}, mantle=[SIL, H2, H2O], solid=True)
def test_a_profile_that_passes_keeps_each_mass(w, mantle, solid):
    """For each profile and mantle mixture of silicate, H2 and water: the check raises, or the
    fractions of the shell are those of the profile with the silicate as the remainder. The
    profile lists each volatile of the mixture, at 0 where it holds none."""
    w = {**{eos: 0.0 for eos in mantle if eos != SIL}, **w}
    profile = VolatileProfile(primary_component=SIL, **{'w_solid' if solid else 'w_liquid': w})
    held = {eos: f for eos, f in w.items() if eos != SIL and f > 0}
    mixture = LayerMixture(mantle, [1.0 / len(mantle)] * len(mantle))
    fits = {SIL, *held} <= set(mantle) and len(set(mantle)) == len(mantle)
    if not fits or sum(held.values()) > 1.0:
        with pytest.raises(ValueError, match='mantle mixture|more than once|sum to more'):
            mixing.check_volatile_profile(profile, mixture)
        return
    mixing.check_volatile_profile(profile, mixture)
    want = {SIL: 1.0 - sum(held.values()), **held}
    got = dict(zip(mantle, profile.apply_to_mixture(mixture, 0.0 if solid else 1.0)))
    assert got == pytest.approx({eos: want.get(eos, 0.0) for eos in mantle}, abs=1e-15)


@settings(max_examples=60, deadline=None)
@given(
    eos=st.sampled_from([H2, H2O]),
    w=st.one_of(st.floats(), st.booleans(), st.none(), st.just('0.02')),
)
@example(eos=H2O, w=float('nan'))
def test_a_volatile_fraction_that_is_no_mass_fraction_raises(eos, w):
    """Every value outside [0, 1], NaN, infinity and a value that is not a number raise, also
    in the solid; a value inside passes and the profile is not changed."""
    number = isinstance(w, float) and 0.0 <= w <= 1.0
    for key in ('w_liquid', 'w_solid'):
        profile = VolatileProfile(primary_component=SIL, **{key: {eos: w}})
        if number:
            mixing.check_volatile_profile(profile)
        else:
            with pytest.raises(ValueError, match=f'{eos} mass fraction'):
                mixing.check_volatile_profile(profile)
        assert getattr(profile, key) == {eos: w} or w != w


@pytest.mark.parametrize(
    'w',
    [{H2: 0.4, H2O: 0.61}, {H2: 1.0, H2O: 0.01}, {H2O: 0.6, 'Seager2007:H2O': 0.6}],
    ids=['h2_and_h2o', 'pure_h2', 'h2o_alone'],
)
def test_volatiles_above_the_mass_of_the_phase_raise(w):
    """The volatiles of one phase cannot exceed its mass, with H2 or without it; a sum of 1
    passes, also beside a listed silicate, which is the remainder."""
    for key in ('w_liquid', 'w_solid'):
        with pytest.raises(ValueError, match='sum to'):
            mixing.check_volatile_profile(VolatileProfile(primary_component=SIL, **{key: w}))
    for passes in ({H2: 0.4, H2O: 0.6}, {H2: 0.4, H2O: 0.6, SIL: 0.5}):
        profile = VolatileProfile(w_liquid=passes, primary_component=SIL)
        assert mixing.check_volatile_profile(profile) is None


@pytest.mark.parametrize(
    'mantle, message',
    [
        (f'{SIL}:0.98+{H2}:nan', 'finite'),
        (f'{SIL}:0.98+{H2}:inf', 'finite'),
        (f'{SIL}:1.02+{H2}:-0.02', 'Negative'),
        (f'{SIL}:0.98+{H2}:0.01+{H2}:0.01', 'more than once'),
    ],
)
def test_a_mantle_string_without_valid_fractions_raises(mantle, message):
    """NaN and infinity would drop the H2, and a component listed twice would count twice."""
    with pytest.raises(ValueError, match=message):
        mixing.parse_layer_components(mantle)
    merged = mixing.parse_layer_components(f'{SIL}:0.98+{H2}:0.02')
    assert merged.components == [SIL, H2] and sum(merged.fractions) == pytest.approx(1.0)


@pytest.mark.parametrize('bulk, warned', [(0.10, False), (0.18, True)])
def test_the_strong_rule_warns_once_for_its_last_profile(bulk, warned, caplog, monkeypatch):
    """The strong rule solves several times with a melt fraction that it adjusts: the range
    warning belongs to the profile of the returned structure, not to each trial."""

    def solved(*args, **kwargs):
        return dict(converged=True, cmb_mass=2e24, core_mantle_mass=6e24)

    monkeypatch.setattr(solver, '_solve', solved)
    monkeypatch.setattr(solver, '_check_accepted', lambda result, *args: result)
    monkeypatch.setattr(solver, '_report_table_bands', lambda result, *args: result)
    monkeypatch.setattr(solver, '_mantle_mass_weighted_phi', lambda *args: (1.0, 4e24))
    config = {
        'planet_mass': 5.972e24,
        'layer_eos_config': {'core': 'PALEOS:iron', 'mantle': SIL},
        'temperature_mode': 'isothermal',
    }
    mixes = {
        'core': LayerMixture(['PALEOS:iron'], [1.0]),
        'mantle': LayerMixture([SIL, H2], [1.0 - bulk, bulk]),
    }
    curves = (lambda P: 1000.0, lambda P: 1500.0)
    with caplog.at_level(logging.WARNING):
        out = solver.solve_strong_partition(
            config, {}, curves, '', layer_mixtures=mixes, initial_phi_avg=0.5, relaxation=1.0
        )
    assert out['strong_partition_converged'] and out['strong_partition_iterations'] == 2
    assert sum('17 wt%' in r.getMessage() for r in caplog.records) == int(warned)


SHARE = st.floats(0.0, 0.3)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@example(P=1e11, T=3000.0, phi=0.0, water=0.15, melt=0.0, solid=0.0, h2=0.05, miscible=False)
@example(P=1e11, T=3000.0, phi=1.0, water=0.0, melt=0.15, solid=0.0, h2=0.05, miscible=True)
@given(
    P=st.floats(1e9, 2e11),
    T=st.floats(1500.0, 6000.0),
    phi=st.floats(0.0, 1.0),
    water=SHARE,
    melt=SHARE,
    solid=SHARE,
    h2=st.floats(1e-3, 0.1),
    miscible=st.booleans(),
)
def test_hydrogen_separates_at_the_composition_of_its_shell(
    P, T, phi, water, melt, solid, h2, miscible
):
    """A shell with a profile has the density of a uniform mixture with the fractions of the shell,
    also where the bulk mixture holds water that the shell does not, and the reverse. H2 stands
    outside the profile, or in a ``global_miscibility`` profile, so the boundaries act on it."""
    parts = [SIL, H2O, H2]
    mixture = LayerMixture(parts, [1.0 - water - h2, water, h2])
    held = {H2: h2} if miscible else {}
    profile = VolatileProfile(
        w_liquid={H2O: melt} | held, w_solid={H2O: solid} | held, global_miscibility=miscible
    )
    shell = LayerMixture(parts, profile.apply_to_mixture(mixture, phi))
    with patch.object(mixing, 'compute_melt_fraction', return_value=phi):
        got = _density(P, T, mixture, profile)
    assert got == pytest.approx(_density(P, T, shell), rel=1e-12)


@pytest.mark.physics_invariant
def test_each_shell_of_a_mantle_has_its_own_boundary():
    """Shells from 1800 to 4000 K whose melt fraction rises from 0 to 1, with other water and
    hydrogen fractions in each. All shells in 1 call have the density of each shell alone, and of
    a mean in which hydrogen has the smaller weight of its pairs with silicate and with water."""
    T, P = np.linspace(1800.0, 4000.0, 23), 5e9
    phi = (T - 1800.0) / 2200.0
    mixture = LayerMixture([SIL, H2O, H2], [0.8, 0.1, 0.1])
    profile = VolatileProfile(
        w_liquid={H2O: 0.2, H2: 0.06}, w_solid={H2O: 0.01, H2: 0.004}, global_miscibility=True
    )
    with patch.object(
        mixing, 'compute_melt_fraction', side_effect=lambda P, T, *_: (T - 1800.0) / 2200.0
    ):
        together = _batch(np.full_like(T, P), T, mixture, profile)
        alone = [_density(P, t, mixture, profile)[0] for t in T]
    assert together == pytest.approx(alone, rel=1e-12)

    water, hydrogen = 0.01 + 0.19 * phi, 0.004 + 0.056 * phi
    silicate = 1.0 - water - hydrogen
    rho = np.array([[_rho(eos, P, t) for t in T] for eos in (SIL, H2O, H2)])
    limits = np.array([[322.0, 50.0], [322.0, 50.0], [30.0, 10.0]])
    kept = 1.0 / (1.0 + np.exp(-(rho - limits[:, :1]) / limits[:, 1:]))
    pairs = np.array(
        [
            [h2_silicate_weight(P, t, h, s), gupta2025_suppression_weight(P, t, h, w)]
            for t, h, s, w in zip(T, hydrogen, silicate, water)
        ]
    )
    kept[2] *= pairs.min(axis=1)
    parts = np.array([silicate, water, hydrogen]) * kept
    assert together == pytest.approx(parts.sum(axis=0) / (parts / rho).sum(axis=0), rel=1e-9)
    assert pairs[:, 0].min() < 0.01 and pairs[:, 0].max() > 0.99
    assert np.any((pairs[:, 0] > 0.02) & (pairs[:, 0] < 0.98))
