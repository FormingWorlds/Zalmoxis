"""Tests of H2 and H2O dissolved together in the mantle on the JAX path (src/zalmoxis/jax_eos).

Invariants and contract clauses: the JAX and the numpy structure integration agree with H2, with
H2 and H2O, and with H2O alone, on fabricated tables that need no EOS files; each volatile
changes the mass by much more than the tolerance, so a dropped one fails; the melting curves
hold down to 1 bar; the layouts and profiles outside the JAX range raise ValueError, on which
``solve_structure`` turns to numpy.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._dissolved_planet import shell_density_pair
from tests.test_jax_parity_synthetic import _synthetic_unified_cache, _synthetic_world
from zalmoxis.eos import calculate_density
from zalmoxis.mixing import (
    LayerMixture,
    VolatileProfile,
    calculate_mixed_density,
    compute_melt_fraction,
)
from zalmoxis.structure_model import solve_structure

pytest.importorskip('jax')
from zalmoxis.jax_eos.rhs import _melt_fraction_jax, _wet_density_jax  # noqa: E402
from zalmoxis.jax_eos.wrapper import (  # noqa: E402
    _melting_curve_nodes,
    _vapour_weight,
    _volatile_args,
    solve_structure_via_jax,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

FE, SIL, H2, H2O = 'PALEOS:iron', 'PALEOS:MgSiO3', 'Chabrier:H', 'PALEOS:H2O'


def _world(rho_h2=200.0):
    """The synthetic 2-layer world of ``test_jax_parity_synthetic`` with an H2 table that holds
    1 phase and no liquidus, as that of Chabrier et al. (2019). ``rho_h2`` is its density
    [kg/m^3] at 1 GPa and 1000 K."""
    world = _synthetic_world()
    table = _synthetic_unified_cache(rho_h2, 250.0, -150.0, 1500.0, 4000.0)
    table.update(liquidus_log_p=np.array([]), liquidus_log_t=np.array([]))
    world['interp_cache']['/synthetic/h2.dat'] = table
    world['mats'][H2] = {'eos_file': '/synthetic/h2.dat', 'format': 'paleos_unified'}
    return world


def _solve(path, w_liquid, w_solid=None, components=None, ice=False, curves=True, **profile):
    """(mass, gravity, pressure) of one integration from a fixed centre through a wet mantle,
    with ``ice`` under a layer of pure H2O from 2.5e24 kg on, without ``curves`` with no melting
    curves."""
    world = _world()
    names = [SIL, *(components if components is not None else w_liquid)]
    fractions = [1.0 - 0.01 * (len(names) - 1)] + [0.01] * (len(names) - 1)
    wet = VolatileProfile(
        w_liquid=w_liquid, w_solid=w_solid or {}, primary_component=SIL, **profile
    )

    def temperature(r, P):
        return float(np.interp(np.log10(max(P, 1.0)), world['T_grid'], world['T_vals']))

    temperature.axis = 'pressure'
    layers = {'core': LayerMixture([FE], [1.0]), 'mantle': LayerMixture(names, fractions)}
    if ice:
        layers['ice_layer'] = LayerMixture([H2O], [1.0])
    return path(
        layer_mixtures=layers,
        cmb_mass=world['cmb_mass'],
        core_mantle_mass=world['cmb_mass'] + (0.5e24 if ice else 4.0e24),
        radii=np.linspace(100.0, 5.6e6, 60),
        adaptive_radial_fraction=0.98,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-10,
        maximum_step=1e5,
        material_dictionaries=world['mats'],
        interpolation_cache=world['interp_cache'],
        y0=np.array([0.0, 0.0, 4.0e11]),
        solidus_func=world['sol_func'] if curves else None,
        liquidus_func=world['liq_func'] if curves else None,
        temperature_function=temperature,
        mushy_zone_factors=world['mushy_zone_factors'],
        volatile_profile=wet,
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'w_liquid, w_solid',
    [({H2: 0.02}, {}), ({H2: 0.02, H2O: 0.05}, {H2O: 0.01}), ({H2O: 0.05}, {H2O: 0.01})],
    ids=['h2', 'h2_and_h2o', 'h2o'],
)
def test_the_jax_integration_agrees_with_numpy(w_liquid, w_solid):
    """Cross-implementation check: mass, gravity and pressure agree to 1e-6 at every node with
    P above 1 % of the central value; without one of the volatiles the outer mass changes by
    more than 1e-3."""
    want = _solve(solve_structure, w_liquid, w_solid)
    got = _solve(solve_structure_via_jax, w_liquid, w_solid)
    inside = want[2] > 4.0e9
    assert inside.sum() > 40 and want[0][inside][-1] > 2.5e24  # well into the mantle
    for a, b in zip(got, want):
        np.testing.assert_allclose(a[inside][1:], b[inside][1:], rtol=1e-6)
    for dropped in w_liquid:
        rest = {k: (0.0 if k == dropped else w) for k, w in w_liquid.items()}
        solid = {k: w for k, w in w_solid.items() if k != dropped}
        other = _solve(solve_structure, rest, solid)
        assert abs(other[0][inside][-1] / want[0][inside][-1] - 1.0) > 1e-3


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_unified_mantle_without_melting_curves_agrees_with_numpy():
    """Cross-implementation check to 1e-6 without melting curves: both paths take a melt fraction
    of 0.5, so 4 wt% H2 in the melt is the planet with 2 wt% in the melt and in the solid."""
    want = _solve(solve_structure, {H2: 0.04}, curves=False)
    got = _solve(solve_structure_via_jax, {H2: 0.04}, curves=False)
    even = _solve(solve_structure, {H2: 0.02}, {H2: 0.02})
    inside = want[2] > 4.0e9
    for a, b, c in zip(got, want, even):
        np.testing.assert_allclose(a[inside][1:], b[inside][1:], rtol=1e-6)
        np.testing.assert_allclose(c[inside][1:], b[inside][1:], rtol=1e-6)
    full = _solve(solve_structure, {H2: 0.04}, {H2: 0.04})
    assert abs(full[0][inside][-1] / want[0][inside][-1] - 1.0) > 1e-3


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('path', [solve_structure, solve_structure_via_jax])
def test_a_listed_silicate_does_not_change_the_integration(path):
    """Cross-implementation check: a profile that lists its 98 wt% silicate beside 2 wt% H2 gives
    the profiles of the numpy path without that entry, to 1e-6 on either path."""
    want = _solve(solve_structure, {H2: 0.02})
    got = _solve(path, {SIL: 0.98, H2: 0.02}, components=[H2])
    inside = want[2] > 4.0e9
    for a, b in zip(got, want):
        np.testing.assert_allclose(a[inside][1:], b[inside][1:], rtol=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'T_sol, T_liq, want',
    [
        (2000.0, 3000.0, (0.0, 0.0, 0.25, 1.0, 1.0)),
        (2250.0, 2250.0, (0.0, 0.0, 0.0, 1.0, 1.0)),
        (2100.0, 2000.0, (0.0, 0.0, 1.0, 1.0, 1.0)),
        (np.nan, 3000.0, (0.5,) * 5),
        (2000.0, np.inf, (0.5,) * 5),
    ],
    ids=['lever_rule', 'one_temperature', 'crossed_curves', 'no_solidus', 'no_liquidus'],
)
def test_the_melt_fraction_agrees_with_numpy(T_sol, T_liq, want):
    """Cross-implementation check at 5 temperatures: the lever rule between the curves, a step at
    the solidus where the liquidus is not above it, and 0.5 without a valid curve."""
    for T, phi in zip((1000.0, 2000.0, 2250.0, 3000.0, 9000.0), want):
        numpy_phi = compute_melt_fraction(1e10, T, lambda P: T_sol, lambda P: T_liq)
        assert numpy_phi == pytest.approx(phi, abs=1e-15)
        assert float(_melt_fraction_jax(T, T_sol, T_liq)) == pytest.approx(phi, abs=1e-15)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('P', [1.1e9, 1.9e9, 2.1e9, 5.0e10])
@pytest.mark.parametrize('phi', [0.0, 0.3, 1.0])
def test_the_density_agrees_with_numpy_around_2_gpa(P, phi):
    """Cross-implementation check to 1e-10 with H2 and H2O in the melt and the solid, at the same
    melt fraction on both paths; the table of the melting curves adds up to 2e-6. Near 2 GPa
    a vapour weight on H2 misses the density by 1e-3, and below it the local H2 volume does."""
    world, T = _world(60.0), 2500.0  # H2 thin enough for a vapour weight below 1
    w_liquid, w_solid = {H2: 0.05, H2O: 0.03}, {H2: 0.02, H2O: 0.01}
    profile = VolatileProfile(w_liquid=w_liquid, w_solid=w_solid, primary_component=SIL)
    tables = world['mats'], world['interp_cache']
    curves = (lambda P: T - 100.0 * phi, lambda P: T + 100.0 * (1.0 - phi))
    want = calculate_mixed_density(
        P,
        T,
        LayerMixture([SIL, H2, H2O], [0.92, 0.05, 0.03]),
        tables[0],
        *curves,
        tables[1],
        volatile_profile=profile,
    )
    active = {eos: (w_liquid[eos], w_solid[eos]) for eos in w_liquid}
    volatiles = _volatile_args(active, profile, *tables)
    silicate = calculate_density(P, tables[0], SIL, T, *curves, tables[1], 1.0)

    def density(volatiles):
        return float(_wet_density_jax(silicate, P, T, phi, volatiles, 322.0, 50.0))

    assert density(volatiles) == pytest.approx(want, rel=1e-10)
    weighted = density(tuple({**v, 'dissolved': False} for v in volatiles))
    assert (abs(weighted / want - 1.0) > 1e-3) == (P < 3.0e9)
    local = density(tuple({**v, 'p_floor': 0.0} for v in volatiles))
    assert (abs(local / want - 1.0) > 1e-3) == (P < 2.0e9)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_thin_silicate_keeps_its_vapour_weight():
    """Cross-implementation check to 1e-10 with silicate of 400 kg/m^3, near its critical
    density, and H2O: the silicate counts with a weight of 0.83 against the H2O. A full weight
    misses by more than 1e-3."""
    world, P, T = _world(), 5.0e9, 2500.0
    mats, cache = world['mats'], world['interp_cache']
    cache[mats[SIL]['eos_file']] = _synthetic_unified_cache(400.0, 0.0, 0.0, 1500.0, 4000.0)
    curves = (lambda P: 1000.0, lambda P: 1500.0)  # molten
    w = {H2: 0.05, H2O: 0.1}
    profile = VolatileProfile(w_liquid=w, w_solid={}, primary_component=SIL)
    mixture = LayerMixture([SIL, H2, H2O], [0.85, 0.05, 0.1])
    want = calculate_mixed_density(
        P, T, mixture, mats, *curves, cache, volatile_profile=profile
    )
    volatiles = _volatile_args({k: (v, 0.0) for k, v in w.items()}, profile, mats, cache)
    got = float(_wet_density_jax(400.0, P, T, 1.0, volatiles, 322.0, 50.0))
    assert got == pytest.approx(want, rel=1e-10)
    full = float(_wet_density_jax(400.0, P, T, 1.0, volatiles, -1e6, 50.0))
    assert abs(full / want - 1.0) > 1e-3


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('centre, width', [(322.0, 50.0), (250.0, 30.0)])
def test_thin_water_does_not_change_the_h2_fraction(centre, width):
    """Cross-implementation check to 1e-10 with H2O of 300 kg/m^3 (weight 0.3 or 0.4) beside 5 wt% H2,
    whose fraction stays 5 wt%: the density follows from it and the other 95 %. The centre of
    the vapour weight in the config acts on the silicate; H2O and H2 have their own."""
    world, P, T = _world(), 5.0e9, 2500.0
    mats, cache = world['mats'], world['interp_cache']
    cache[mats[H2O]['eos_file']] = _synthetic_unified_cache(300.0, 0.0, 0.0, 1500.0, 4000.0)
    curves = (lambda P: 1000.0, lambda P: 1500.0)  # molten
    w, config = {H2: 0.05, H2O: 0.1}, dict(condensed_rho_min=centre, condensed_rho_scale=width)
    profile = VolatileProfile(w_liquid=w, w_solid={}, primary_component=SIL)
    silicate, h2 = (calculate_density(P, mats, k, T, *curves, cache, 1.0) for k in (SIL, H2))
    want = calculate_mixed_density(
        P,
        T,
        LayerMixture([SIL, H2, H2O], [0.85, 0.05, 0.1]),
        mats,
        *curves,
        cache,
        volatile_profile=profile,
        **config,
    )
    volatiles = _volatile_args(
        {k: (v, 0.0) for k, v in w.items()}, profile, mats, cache, **config
    )
    got = float(_wet_density_jax(silicate, P, T, 1.0, volatiles, centre, width))
    assert got == pytest.approx(want, rel=1e-10)
    water = 0.1 / (1.0 + np.exp((322.0 - 300.0) / width))
    assert _vapour_weight(H2, **config) == (30.0, 10.0)
    rest = (0.85 / silicate + water / 300.0) / (0.85 + water)
    assert (1.0 / got - rest) / (1.0 / h2 - rest) == pytest.approx(0.05, rel=1e-9)


def _wet_shell_densities(monkeypatch, curves):
    """Density functions of ``shell_density_pair`` for the synthetic mantle with 5 wt% H2 and
    3 wt% H2O in the melt, between the melting ``curves``."""
    world, w = _world(), {H2: 0.05, H2O: 0.03}
    layers = {
        'core': LayerMixture([FE], [1.0]),
        'mantle': LayerMixture([SIL, H2, H2O], [0.92, 0.05, 0.03]),
    }
    profile = VolatileProfile(w_liquid=w, w_solid={}, primary_component=SIL)
    tables = world['mats'], world['interp_cache']
    return shell_density_pair(
        monkeypatch, layers, profile, *tables, curves, world['mushy_zone_factors']
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('P', [1.0e5, 1.0e7, 9.0e7, 3.0e9])
def test_a_partly_molten_shell_agrees_with_numpy_from_1_bar(P, monkeypatch):
    """Cross-implementation check of the density in the full right-hand side to 1e-6 with the
    curves of Monteux et al. (2016) at melt fractions 0.2 and 0.8. They are flat below 0.1 GPa:
    their power law at 0.1 GPa, continued to 1 bar, misses the liquidus by more than 30 K."""
    from zalmoxis.melting_curves import _liquidus_low, _solidus_low

    curves = _solidus_low, _liquidus_low
    numpy_density, jax_density = _wet_shell_densities(monkeypatch, curves)
    for phi in (0.2, 0.8):
        T = curves[0](P) + phi * (curves[1](P) - curves[0](P))
        assert jax_density(P, T) == pytest.approx(numpy_density(P, T), rel=1e-6)
    slope = np.log(curves[1](1.0e8) / curves[1](0.9e8)) / np.log(1.0e8 / 0.9e8)
    assert curves[1](1.0e8) * 1.0e-3**slope < curves[1](1.0e5) - 30.0


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'melting, join', [('PALEOS', 2.551686137257537e9), ('Monteux16', 2e10)]
)
def test_a_partly_molten_shell_agrees_with_numpy_around_the_join_of_a_curve(
    melting, join, monkeypatch
):
    """Cross-implementation check to 1e-6 where a melting curve goes from one fit to the next:
    the PALEOS liquidus has a kink there, the curves of Monteux et al. (2016) have a jump. At the
    jump, the curves of the wrong side change the density by more than 1e-3."""
    from zalmoxis.melting_curves import get_solidus_liquidus_functions, paleos_liquidus

    curves = (lambda P: 0.8 * paleos_liquidus(P), paleos_liquidus)
    if melting == 'Monteux16':
        names = 'Monteux16-solidus', 'Monteux16-liquidus-A-chondritic'
        curves = get_solidus_liquidus_functions(*names)
    numpy_density, jax_density = _wet_shell_densities(monkeypatch, curves)
    for step in (-0.01, -3e-3, -1e-4, -1e-9, 1e-9, 1e-4, 3e-3, 0.01):
        P = join * (1.0 + step)
        for phi in (0.0, 0.1, 0.5, 0.9, 1.0):
            T = curves[0](P) + phi * (curves[1](P) - curves[0](P))
            assert jax_density(P, T) == pytest.approx(numpy_density(P, T), rel=1e-6), (P, phi)
    below, above = join * (1.0 - 1e-9), join * (1.0 + 1e-9)
    T = 0.5 * (curves[0](below) + curves[1](below))
    change = abs(numpy_density(above, T) / numpy_density(below, T) - 1.0)
    assert change > 1e-3 if melting == 'Monteux16' else change < 1e-6


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_sharp_melting_curve_is_right_to_1_mk(monkeypatch):
    """Cross-implementation check to 1e-6 without a melting interval (solidus = liquidus): JAX
    takes the solid 1 mK below the PALEOS liquidus and the melt 1 mK above it, as numpy does, at
    61 pressures. The melt holds the volatiles, so the other phase misses by more than 5 %."""
    from zalmoxis.melting_curves import paleos_liquidus

    numpy_density, jax_density = _wet_shell_densities(monkeypatch, (paleos_liquidus,) * 2)
    for P in np.logspace(5.0, np.log10(3.0e11), 61):
        T = float(paleos_liquidus(P))
        solid, melt = (numpy_density(P, T + step) for step in (-1e-3, 1e-3))
        assert jax_density(P, T - 1e-3) == pytest.approx(solid, rel=1e-6), P
        assert jax_density(P, T + 1e-3) == pytest.approx(melt, rel=1e-6), P
        assert abs(melt / solid - 1.0) > 0.05


def test_the_nodes_follow_a_kink_and_a_jump_of_a_melting_curve():
    """Linear interpolation between the nodes meets both curves to 4e-7 in log10 T on both sides
    of a kink (2.55 GPa) and a jump (20 GPa), and misses them by more than 1e-5 on equal cells of
    the same number. A power law keeps the 401 nodes of the start, as does a curve without a value."""
    from zalmoxis.melting_curves import monteux16_solidus, paleos_liquidus

    curves = monteux16_solidus, paleos_liquidus
    log_p, *tables = _melting_curve_nodes(*curves)
    assert np.all(np.diff(log_p) > 0) and 401 < log_p.size < 3000
    assert log_p[0] == pytest.approx(5.0) and 10.0 ** log_p[-1] == pytest.approx(5.0e12)
    rng = np.random.default_rng(2551)
    joins = np.log10([2.551686137257537e9, 2.0e10])
    x = np.concatenate(
        [rng.uniform(5.0, 12.69, 2000), *(rng.normal(j, 1e-3, 500) for j in joins)]
    )
    equal = np.linspace(log_p[0], log_p[-1], log_p.size)
    for curve, table in zip(curves, tables):
        want = np.log10(curve(10.0**x))
        np.testing.assert_allclose(np.interp(x, log_p, table), want, rtol=0, atol=4e-7)
        coarse = np.interp(x, equal, np.log10(curve(10.0**equal)))
        assert np.abs(coarse - want).max() > 1e-5
    for other in (lambda P: 2000.0 * (P / 1e10) ** 0.2, lambda P: np.nan):
        assert _melting_curve_nodes(other, other)[0].size == 401


def test_the_nodes_reach_the_end_of_a_tabulated_melting_curve():
    """A curve without a value above 300 GPa (NaN) keeps its values to a relative 1e-12 of that
    pressure and has none above it; the other curve is resolved on both sides."""
    from zalmoxis.melting_curves import monteux16_solidus

    def ends(P):
        return 3000.0 if P <= 3.0e11 else np.nan

    log_p, sol, liq = _melting_curve_nodes(monteux16_solidus, ends)
    with_value = log_p[np.isfinite(liq)]
    assert with_value[-1] == pytest.approx(np.log10(3.0e11), abs=4e-13)
    assert log_p[with_value.size] - with_value[-1] < 4e-13 and np.isnan(liq[-1])
    x = np.linspace(5.0, 12.69, 3000)
    want = np.log10(monteux16_solidus(10.0**x))
    np.testing.assert_allclose(np.interp(x, log_p, sol), want, rtol=0, atol=4e-7)


@pytest.mark.parametrize('gap', [np.nan, -5.0], ids=['no_value', 'negative'])
def test_an_invalid_density_of_a_held_volatile_fails_the_mixture(gap):
    """An invalid density of either volatile gives NaN, as numpy gives None, and not a drier
    mantle. At melt fraction 0 the solid holds no H2O, whose table is then not needed."""
    world = _world()
    profile = VolatileProfile(
        w_liquid={H2: 0.05, H2O: 0.03}, w_solid={H2: 0.02}, primary_component=SIL
    )
    active = {H2: (0.05, 0.02), H2O: (0.03, 0.0)}
    volatiles = _volatile_args(active, profile, world['mats'], world['interp_cache'])

    def density(phi, broken):
        args = []
        for v, eos in zip(volatiles, active):
            grid = np.full_like(v['table']['density_grid'], gap)
            table = {**v['table'], 'density_grid': grid} if eos == broken else v['table']
            args.append({**v, 'table': table})
        return float(_wet_density_jax(4000.0, 5e10, 3000.0, phi, tuple(args), 322.0, 50.0))

    assert np.isnan([density(1.0, H2), density(1.0, H2O), density(0.0, H2)]).all()
    assert density(0.0, H2O) == pytest.approx(density(0.0, None), rel=1e-15)
    assert 2000.0 < density(0.0, None) < 4000.0


@pytest.mark.parametrize(
    'case, message',
    [
        ('binodal', 'global_miscibility'),
        ('x_interior', 'x_interior'),
        ('no_volatile', 'no active volatile'),
        ('unmanaged', 'outside the volatile profile'),
        ('no_material', 'no material entry'),
        ('not_in_the_mixture', 'not in the mantle mixture'),
        ('ice_layer', 'ice_layer'),
    ],
)
def test_profiles_outside_the_jax_range_raise(case, message):
    """The numpy fallback depends on a ValueError from the wrapper, not on a silent dry solve."""
    wet, options = {H2: 0.02}, {}
    if case == 'binodal':
        options['global_miscibility'] = True
    elif case == 'x_interior':
        options['x_interior'] = {H2: 0.02}
    elif case == 'no_volatile':
        wet = {H2: 0.0}
    elif case == 'unmanaged':
        options['components'] = [H2, H2O]
    elif case == 'not_in_the_mixture':
        wet, options['components'] = {H2: 0.02, H2O: 0.1}, [H2]
    elif case == 'ice_layer':
        options['ice'] = True
    else:
        wet = {H2: 0.02, 'Seager2007:H2O': 0.02}
    with pytest.raises(ValueError, match=message):
        _solve(solve_structure_via_jax, wet, **options)


@pytest.mark.physics_invariant
def test_a_planet_with_an_ice_layer_solves_on_numpy():
    """``solve_structure`` with ``use_jax`` gives the numpy profile of a 3-layer planet with
    dissolved H2; without the ice layer the surface comes out at another radius."""

    def path(use_jax):
        return lambda **kwargs: solve_structure(use_jax=use_jax, **kwargs)

    want = _solve(path(False), {H2: 0.02}, ice=True)
    got = _solve(path(True), {H2: 0.02}, ice=True)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)
    bare = _solve(path(False), {H2: 0.02})
    assert np.sum(bare[2] > 0.0) < np.sum(want[2] > 0.0)
