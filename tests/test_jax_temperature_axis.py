"""The JAX structure solve reads T on the axis that its temperature function states.

``solve_structure`` runs once per path at a fixed central pressure on the synthetic unified
tables of ``test_jax_parity_synthetic``, so no EOS file is needed. The numpy path calls the
temperature function at every step and is the reference.
"""

from __future__ import annotations

import os
from itertools import groupby

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import zalmoxis.solver as zs
import zalmoxis.structure_model as sm
from tests.test_accepted_on import WALL, _analytic_ramp, _canned_structure
from tests.test_failed_structure_solve import ROOT, _cfg, _synthetic_jax_world
from tests.test_jax_parity_synthetic import _synthetic_world
from zalmoxis.mixing import parse_all_layer_mixtures
from zalmoxis.structure_model import is_core, solve_structure, temperature_from_arrays

pytest.importorskip('jax')

import zalmoxis.jax_eos.wrapper as jw  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

_R = 5.0e6  # m, about 400 km below the surface at _P_C, so no profile is padded
_P_C = 5.0e11  # Pa
_X = np.linspace(0.0, 1.0, 40)


def _on(axis, f):
    """``f`` with the statement that it depends on ``axis`` alone."""
    f.axis = axis
    return f


_linear = _on('radius', lambda r, P: 1500.0 + 4500.0 * (1.0 - r / _R))
_prescribed = temperature_from_arrays((_X * _R, 6000.0 - 4500.0 * _X**3))
_isothermal = _on('radius', lambda r, P: 2500.0)
_adiabat = _on('pressure', lambda r, P: 1500.0 * (max(P, 1e5) / 1e9) ** 0.2)


def _peak(x):
    """1 at 0 and 0 beyond 0.4 of a radial interval: no node of ``_X`` is near its top."""
    return max(0.0, 1.0 - 39.0 * abs(x) / 0.4)


def _layered(mantle, core):
    """A temperature function whose core part gives the T of ``core`` plus 300 K."""
    f = _on(mantle.axis, lambda r, P: mantle(r, P))
    f.core = lambda r, P: core(r, P) + 300.0
    if hasattr(core, 'axis'):
        f.core.axis = core.axis
    return f


def _solve(f, use_jax, cache=None, radii=_X * _R, p_c=_P_C, ice_from=None, arrays=None):
    """Mass [kg], gravity [m/s2] and pressure [Pa] at ``radii`` [m] of 1 solve from the central
    pressure ``p_c`` [Pa], and its interpolation cache. A JAX solve that did not fall back has
    run the JAX integration once. ``ice_from`` is the mass [kg] below an ice layer, if any."""
    world = _synthetic_world()
    core, mantle, ice = world['eos']
    layers = {'core': core, 'mantle': mantle} | ({'ice_layer': ice} if ice_from else {})
    cache = world['interp_cache'] if cache is None else cache
    calls = jw._CALL_COUNT
    out = solve_structure(
        layer_mixtures=parse_all_layer_mixtures(layers),
        cmb_mass=world['cmb_mass'],
        core_mantle_mass=ice_from or 6e24,
        radii=radii,
        adaptive_radial_fraction=0.98,
        relative_tolerance=1e-7,
        absolute_tolerance=1e-8,
        maximum_step=2.5e5,
        material_dictionaries=world['mats'],
        interpolation_cache=cache,
        y0=[0.0, 0.0, p_c],
        solidus_func=world['sol_func'],
        liquidus_func=world['liq_func'],
        temperature_function=f,
        temperature_arrays=arrays,
        mushy_zone_factors=world['mushy_zone_factors'],
        use_jax=use_jax,
    )
    assert jw._CALL_COUNT - calls == (use_jax and '_jax_fell_back' not in cache)
    return np.array(out), cache


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'temperature_function',
    [
        _linear,
        _prescribed,
        _isothermal,
        _adiabat,
        _layered(_adiabat, _adiabat),
        _layered(_linear, _adiabat),
    ],
    ids=['linear', 'prescribed', 'isothermal', 'adiabat', 'layered', 'layered-linear-mantle'],
)
def test_jax_and_numpy_integrate_the_same_temperature(temperature_function):
    """Mass, gravity and pressure of the 2 paths agree to 1e-4 at every node, without a
    fallback; a T held at its mid-radius value moves the linear and prescribed pressure at the
    outer node by more than 1e-2, so that error cannot pass."""
    jax, cache = _solve(temperature_function, use_jax=True)
    ref, _ = _solve(temperature_function, use_jax=False)
    assert '_jax_fell_back' not in cache
    # the profile crosses the CMB, not the surface
    assert ref[2, -1] > 3e10 and ref[0, -1] > 2e24
    np.testing.assert_allclose(jax[:, 1:], ref[:, 1:], rtol=1e-4)
    if temperature_function in (_linear, _prescribed):
        t_mid = temperature_function(0.5 * _R, 1e11)
        flat, _ = _solve(lambda r, P: t_mid, use_jax=False)
        assert abs(flat[2, -1] / ref[2, -1] - 1) > 1e-2


@pytest.mark.parametrize(
    'temperature_function, p_c, message',
    [
        (lambda r, P: 2000.0 + 5000.0 * _peak(r / _R - 0.5), _P_C, 'state'),
        (lambda r, P: _linear(r, P) + 5000.0 * _peak(np.log10(P / 3e11)), _P_C, 'state'),
        (_on('r', lambda r, P: 2000.0), _P_C, 'state'),
        (_on(True, lambda r, P: 2000.0), _P_C, 'state'),
        (_layered(_adiabat, lambda r, P: 4000.0), _P_C, 'state'),
        (_layered(_adiabat, _linear), _P_C, 'core'),
        (_adiabat, 1.01e14, '1e14 Pa'),
        (_layered(_linear, _adiabat), 1.01e14, '1e14 Pa'),
    ],
    ids=[
        'peak-of-r-between-nodes',
        'both-variables',
        'unknown-axis',
        'boolean-axis',
        'core-without-axis',
        'core-of-r',
        'pressure-above-the-table',
        'core-pressure-above-the-table',
    ],
)
def test_a_temperature_the_tables_cannot_carry_runs_on_numpy(
    temperature_function, p_c, message, caplog
):
    """A function that does not state its axis, a core part of r and a central pressure above
    the table have no JAX table: the first solve warns once, and it and the next one return the
    numpy profile, bit for bit."""
    with caplog.at_level('WARNING', logger='fwl.zalmoxis.structure_model'):
        jax, cache = _solve(temperature_function, use_jax=True, p_c=p_c)
        again, _ = _solve(temperature_function, use_jax=True, p_c=p_c, cache=cache)
    ref, _ = _solve(temperature_function, use_jax=False, p_c=p_c)
    warned = [m for m in caplog.messages if 'fell back to numpy' in m]
    assert len(warned) == 1 and message in warned[0]
    np.testing.assert_array_equal(jax, ref)
    np.testing.assert_array_equal(again, ref)


@pytest.mark.physics_invariant
def test_a_planet_with_an_ice_layer_runs_on_numpy(caplog):
    """The JAX integration has a core and a mantle only. With an ice layer the solve warns once
    and returns the numpy profile, bit for bit, whose light outer shells hold less mass than
    the mantle does in their place; an ice layer above the last node changes no value."""
    with caplog.at_level('WARNING', logger='fwl.zalmoxis.structure_model'):
        jax, cache = _solve(_adiabat, use_jax=True, ice_from=3e24)
        again, _ = _solve(_adiabat, use_jax=True, ice_from=3e24, cache=cache)
    warned = [m for m in caplog.messages if 'fell back to numpy' in m]
    assert len(warned) == 1 and 'ice_layer' in warned[0]
    ref, _ = _solve(_adiabat, use_jax=False, ice_from=3e24)
    np.testing.assert_array_equal(jax, ref)
    np.testing.assert_array_equal(again, ref)
    bare, _ = _solve(_adiabat, use_jax=False)
    inside = bare[0] < 2.9e24
    np.testing.assert_allclose(ref[:, inside], bare[:, inside], rtol=1e-4)
    assert ref[0, -1] < 0.97 * bare[0, -1]
    empty, _ = _solve(_adiabat, use_jax=True, ice_from=6e24)
    np.testing.assert_array_equal(empty, bare)


@pytest.mark.parametrize('p_c', [1.01e13, 5.1e13, 1e14])
def test_a_central_pressure_inside_the_table_stays_on_jax(p_c):
    """The pressure search of a planet of 10 Earth masses tries central pressures up to about
    50 TPa; the JAX integration runs up to the top of the table at 100 TPa and matches numpy.
    T stays below the 10000 K where the EOS tables end, so each part of the T table counts."""
    warm = _on('pressure', lambda r, P: 1000.0 * (max(P, 1e5) / 1e5) ** 0.1)
    jax, cache = _solve(warm, use_jax=True, p_c=p_c)
    assert '_jax_fell_back' not in cache
    ref, _ = _solve(warm, use_jax=False, p_c=p_c)
    np.testing.assert_allclose(jax[:, 1:], ref[:, 1:], rtol=1e-4)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, 0.0, -300.0])
@pytest.mark.parametrize('axis', ['radius', 'pressure'])
def test_an_invalid_temperature_raises_before_the_solve(axis, bad):
    """1 invalid value of T [K] in the whole table raises, and T just above 0 does not."""
    radii = _X * _R
    bad_at = {'radius': radii[20], 'pressure': 1e14}[axis]

    def table(value):
        f = _on(axis, lambda r, P: value if bad_at in (r, P) else 2000.0)
        return jw._tabulate_temperature(radii, f)

    assert np.sum(table(1e-3)[1] == 1e-3) == 1
    with pytest.raises(ValueError, match='finite and above 0 K'):
        table(bad)


_FLAT = np.full(3, 3000.0)


@pytest.mark.parametrize(
    'arrays',
    [
        ([], []),
        ([0.0, 3e6, 7e6], _FLAT[:2]),
        ([[0.0, 7e6]], [[3000.0, 3000.0]]),
        ([0.0, 7e6, 3e6], _FLAT),
        ([0.0, np.nan, 7e6], _FLAT),
        ([0.0, 3e6, np.inf], _FLAT),
        3000.0,
        ([0.0, 7e6],),
        ([0.0, 7e6], [True, True]),
        *(([0.0, 3e6, 7e6], [3000.0, bad, 3000.0]) for bad in (np.nan, np.inf, 0.0, -300.0)),
    ],
)
def test_invalid_temperature_arrays_raise_before_any_solve(arrays, monkeypatch):
    """``main`` and ``solve_structure`` raise for arrays that are empty, of 2 lengths or of 2
    dimensions, for another form or type, for radii that fall or are not finite, and for a T that
    is not finite and above 0 K; no integration starts, on JAX or on numpy."""
    run, calls = _main_runner(monkeypatch, True), jw._CALL_COUNT
    monkeypatch.setattr(sm, 'solve_ivp', lambda *a, **k: pytest.fail('numpy integration'))
    with pytest.raises(ValueError, match='temperature_arrays'):
        run(temperature_arrays=arrays)
    cache = {}
    with pytest.raises(ValueError, match='temperature_arrays'):
        _solve(None, use_jax=True, arrays=arrays, cache=cache)
    assert jw._CALL_COUNT == calls and cache == {}  # the next solve can still use JAX


@pytest.mark.parametrize(
    ('use_jax', 'function', 'expected'),
    [
        (True, None, 3000.0),
        (True, 2000.0, 3000.0),
        (False, 2000.0, 2000.0),
        (False, None, 3500.0),
    ],
)
def test_the_arrays_give_the_temperature_on_jax_only(use_jax, function, expected, monkeypatch):
    """With ``use_jax`` the arrays (3000 K) win over the function (2000 K). The numpy path ignores
    the arrays: it takes the function, or without one the isothermal profile of ``main`` at 3500 K."""
    run = _main_runner(monkeypatch, use_jax, surface_temperature=3500.0)
    seen = []

    def first_solve(*args, **kwargs):
        seen.append(args[13](3e6, 1e11))
        raise InterruptedError

    monkeypatch.setattr(zs, 'solve_structure', first_solve)
    f = None if function is None else lambda r, P: function
    with pytest.raises(InterruptedError):
        run(f, temperature_arrays=([0.0, 9e6], [3000.0, 3000.0]))
    assert seen == [pytest.approx(expected, rel=1e-12)]


def test_a_numpy_solve_ignores_the_arrays():
    """``solve_structure`` without ``use_jax`` integrates its function, whatever the arrays say."""
    cold = ([0.0, 9e6], [300.0, 300.0])
    np.testing.assert_array_equal(
        _solve(_linear, use_jax=False, arrays=cold)[0], _solve(_linear, use_jax=False)[0]
    )


def test_a_core_part_of_none_counts_as_absent():
    """A caller that sets ``core = None`` gives its one temperature to the core as well."""
    f = _on('radius', lambda r, P: 3000.0)
    f.core = None
    assert not hasattr(sm.temperature_of_caller(f), 'core')


def test_a_function_can_be_its_own_core_part():
    """``f.core = f`` gives the same temperature on both sides of the CMB."""
    f = _on('pressure', lambda r, P: 2000.0 + P / 1e9)
    f.core = f
    got = sm.temperature_of_caller(f)
    assert got.axis == got.core.axis == 'pressure'
    # above the round-off of about 1e-16, far below any temperature step of these tests
    assert [got(3e6, 1e11), got.core(3e6, 1e11)] == pytest.approx([2100.0, 2100.0], rel=1e-12)


def test_the_arrays_can_be_the_rows_of_one_array():
    """A 2-row array gives the profile of its rows; one with 2 columns and 3 rows is refused."""
    rows = np.array([[0.0, 3e6, 7e6], [6000.0, 5000.0, 3000.0]])
    assert temperature_from_arrays(rows)(5e6, 1e11) == pytest.approx(4000.0, rel=1e-12)
    with pytest.raises(ValueError, match='temperature_arrays'):
        temperature_from_arrays(rows.T)


def test_a_repeated_radius_is_a_step_in_the_profile():
    """Radii that repeat are valid: T is 5000 K just below the step at 3e6 m and 4000 K just
    above it, and each side is linear."""
    radii = [0.0, 3e6, 3e6, 7e6]
    f = temperature_from_arrays((radii, [6000.0, 5000.0, 4000.0, 3000.0]))
    got = [f(r, 1e11) for r in (1.5e6, 3e6 - 1.0, 3e6 + 1.0, 5e6)]
    np.testing.assert_allclose(got, [5500.0, 5000.0, 4000.0, 3500.0], rtol=1e-6)


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(1.0, 1e6), min_size=2, max_size=30), st.integers(0, 2**32 - 1))
def test_the_radius_table_holds_every_node(steps, seed):
    """On any increasing grid the table rises in r, holds each node and its T exactly, and has
    9 points inside each interval."""
    radii = np.concatenate([[0.0], np.cumsum(steps)])
    temperature = np.random.default_rng(seed).uniform(300.0, 9000.0, radii.size)
    f = temperature_from_arrays((radii, temperature))
    grid, values, on_radius = jw._tabulate_temperature(radii, f)
    assert on_radius and np.all(np.diff(grid) > 0)
    np.testing.assert_array_equal(grid[::10], radii)
    np.testing.assert_array_equal(values[::10], temperature)
    assert grid.size == 10 * (radii.size - 1) + 1


def test_a_core_on_the_radius_is_refused_before_any_table(monkeypatch):
    """The JAX path makes and stores no table when it refuses a core part on the radius."""
    monkeypatch.setattr(jw, '_tabulate_temperature', lambda *a: pytest.fail('a table is made'))
    _, cache = _solve(_layered(_adiabat, _linear), use_jax=True)
    assert cache['_jax_fell_back'] and cache.get('_jax_adiabat_cache', {}) == {}


@pytest.mark.parametrize('temperature_function', [_linear, _adiabat], ids=['r', 'P'])
def test_the_table_of_a_function_is_built_once(temperature_function):
    """A second solve with the same function and cache reads the stored table: it calls the
    function no more and returns the same profile."""
    calls = []

    def counted(r, P):
        calls.append(r)
        return temperature_function(r, P)

    counted.axis = temperature_function.axis
    first, cache = _solve(counted, use_jax=True)
    n = len(calls)
    second, _ = _solve(counted, use_jax=True, cache=cache)
    assert n > 40 and len(calls) == n
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    'radii',
    [0.7 * _X * _R, np.linspace(0.0, _R, 41), np.append(_X[:-1] ** 1.5, 1.0) * _R],
    ids=['outer-radius', 'node-count', 'inner-nodes'],
)
def test_another_grid_gets_its_own_table(radii):
    """A solve on another grid with the same function and cache samples T(r) again and returns
    the profile of an empty cache."""
    wavy = _on('radius', lambda r, P: 4000.0 + 2500.0 * np.sin(80.0 * r / _R))
    _, cache = _solve(wavy, use_jax=True, radii=radii)
    again, _ = _solve(wavy, use_jax=True, cache=cache)
    fresh, _ = _solve(wavy, use_jax=True)
    np.testing.assert_array_equal(again, fresh)
    assert len(cache['_jax_adiabat_cache']) == 2


def _main_runner(monkeypatch, use_jax, **settings):
    """``main`` with 1 outer and 1 inner pass on the synthetic tables, as a function of T(r, P)."""
    world = _synthetic_jax_world(monkeypatch, True)
    cfg = _cfg(
        outer_solver='picard',
        use_jax=use_jax,
        max_iterations_outer=1,
        max_iterations_inner=1,
        _initial_radius_guess=6.4e6,
        layer_eos_config={'core': 'PALEOS:iron', 'mantle': 'PALEOS:MgSiO3'},
        **settings,
    )

    def run(f=None, **kwargs):
        calls = jw._CALL_COUNT
        args = cfg, world['mats'], None, os.path.join(ROOT, 'input')
        res = zs.main(*args, temperature_function=f, **kwargs)
        assert (jw._CALL_COUNT > calls) == use_jax
        return res

    return run


@pytest.mark.physics_invariant
@pytest.mark.parametrize('use_jax', [False, True], ids=['numpy', 'jax'])
def test_main_keeps_the_core_part_of_a_layered_temperature(use_jax, monkeypatch):
    """``main`` integrates and returns the core temperature of the caller in the core and its
    mantle temperature above: the hot core holds less mass than one T throughout does."""
    run = _main_runner(monkeypatch, use_jax, relative_tolerance=1e-6)
    mantle = _on('pressure', lambda r, P: 2300.0)
    res = run(_layered(mantle, _on('pressure', lambda r, P: 5700.0)))
    core = is_core(res['mass_enclosed'], res['cmb_mass'])
    assert 5 < core.sum() < 45
    expected = np.where(core, 6000.0, 2300.0)
    np.testing.assert_allclose(res['temperature'], expected, rtol=1e-12)
    assert res['mass_enclosed'][-1] < (1 - 3e-4) * run(mantle)['mass_enclosed'][-1]


def test_main_reads_the_present_state_of_a_temperature_function(monkeypatch):
    """A second solve with the same function objects, which now give other temperatures, equals
    a solve with new objects; attributes with the names of solver flags change nothing."""
    run = _main_runner(monkeypatch, True)

    def function(state):
        f = _on('pressure', lambda r, P: state['mantle'])
        f.core = _on('pressure', lambda r, P: state['core'])
        return f

    def mass(f):
        return run(f)['mass_enclosed'][-1]

    state = {'mantle': 2300.0, 'core': 5700.0}
    f = function(state)
    first = mass(f)
    state.update(core=4000.0)
    second = mass(f)
    assert second == mass(function(state)) > (1 + 1e-5) * first
    state.update(mantle=2600.0)
    f.full, f.liquid = False, 'not a solver flag'
    assert mass(f) == mass(function(state)) < (1 - 1e-5) * second


def test_main_asks_a_temperature_only_where_the_pressure_is_positive(monkeypatch):
    """A JAX solve reads T(P) at P > 0 only: it makes no call before the first pressures exist."""
    asked = []
    f = _on('pressure', lambda r, P: asked.append(P) or 2300.0)
    f.core = _on('pressure', lambda r, P: asked.append(P) or 5700.0)
    assert not _main_runner(monkeypatch, True)(f)['padded']
    assert asked and min(asked) > 0


def _depends_on(f):
    """Whether T(r, P) moves with r and with P between 2 mantle states."""
    a = f(4e6, 5e10)
    return f(5e6, 5e10) != a, f(4e6, 6e10) != a


def test_the_passes_that_blend_the_adiabat_run_on_numpy():
    """An adiabatic solve on the JAX path starts on T(r) and ends on T(P), both on JAX; the
    passes between them, at an adiabat blend of 0.25 to 0.75, blend the 2 and run on numpy.
    On JAX the function states its variable, and that of the core states the pressure."""
    seen, blended = [], set()

    def structure(*args, **kwargs):
        f = args[13]
        seen.append((*_depends_on(f), kwargs['use_jax']))
        if kwargs['use_jax']:
            on_radius = seen[-1][0]
            assert getattr(f, 'axis', None) == ('radius' if on_radius else 'pressure')
            if not on_radius:
                assert f.core.axis == 'pressure' and _depends_on(f.core) == (False, True)
        else:
            assert not hasattr(f, 'axis')
            blended.add(f)
        return _canned_structure(*args, **kwargs)

    r, _ = _analytic_ramp(
        linear=1.0,
        factor=1.0,
        tolerance_outer=1e-3,
        wall_timeout=WALL,
        structure=structure,
        use_jax=True,
    )
    assert r['converged'] and r['adiabat_blend'] == pytest.approx(1.0)
    radial_jax, blend_numpy, adiabat_jax = (
        (True, False, True),
        (True, True, False),
        (False, True, True),
    )
    assert [state for state, _ in groupby(seen)] == [radial_jax, blend_numpy, adiabat_jax]
    assert len(blended) == 3
