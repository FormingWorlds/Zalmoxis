"""The JAX structure solve reads T on the axis its temperature function depends on.

``solve_structure`` runs once per path at a fixed central pressure on the synthetic unified
tables of ``test_jax_parity_synthetic``, so no EOS file is needed. The numpy path calls the
temperature function at every step and is the reference.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_accepted_on import WALL, _analytic_ramp, _canned_structure
from tests.test_jax_parity_synthetic import _synthetic_world
from zalmoxis.mixing import LayerMixture
from zalmoxis.structure_model import solve_structure

pytest.importorskip('jax')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

_R = 5.0e6  # m, about 400 km below the surface at _P_C, so no profile is padded
_P_C = 5.0e11  # Pa
_X = np.linspace(0.0, 1.0, 40)


def _linear(r, P):
    return 1500.0 + 4500.0 * (1.0 - r / _R)


def _prescribed(r, P):
    return float(np.interp(r, _X * _R, 6000.0 - 4500.0 * _X**3))


def _isothermal(r, P):
    return 2500.0


def _adiabat(r, P):
    return 1500.0 * (max(P, 1e5) / 1e9) ** 0.2


def _both(r, P):
    return 0.5 * (_linear(r, P) + _adiabat(r, P))


def _layered(mantle, core):
    """A temperature function with a core part, as the solver builds it for a full adiabat."""

    def f(r, P):
        return mantle(r, P)

    f.core = lambda r, P: core(r, P) + 300.0
    return f


def _solve(temperature_function, use_jax, cache=None, r_out=_R):
    """Mass [kg], gravity [m/s2] and pressure [Pa] of 1 solve out to ``r_out`` [m], and its
    interpolation cache."""
    world = _synthetic_world()
    core, mantle, _ = world['eos']
    cache = world['interp_cache'] if cache is None else cache
    out = solve_structure(
        layer_mixtures={
            'core': LayerMixture([core], [1.0]),
            'mantle': LayerMixture([mantle], [1.0]),
        },
        cmb_mass=world['cmb_mass'],
        core_mantle_mass=6e24,
        radii=np.linspace(0.0, r_out, 40),
        adaptive_radial_fraction=0.98,
        relative_tolerance=1e-7,
        absolute_tolerance=1e-8,
        maximum_step=2.5e5,
        material_dictionaries=world['mats'],
        interpolation_cache=cache,
        y0=[0.0, 0.0, _P_C],
        solidus_func=world['sol_func'],
        liquidus_func=world['liq_func'],
        temperature_function=temperature_function,
        mushy_zone_factors=world['mushy_zone_factors'],
        use_jax=use_jax,
    )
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
    assert (
        ref[2, -1] > 3e10 and ref[0, -1] > 2e24
    )  # the profile crosses the CMB, not the surface
    np.testing.assert_allclose(jax[:, 1:], ref[:, 1:], rtol=1e-4)
    if temperature_function in (_linear, _prescribed):
        t_mid = temperature_function(0.5 * _R, 1e11)
        flat, _ = _solve(lambda r, P: t_mid, use_jax=False)
        assert abs(flat[2, -1] / ref[2, -1] - 1) > 1e-2


@pytest.mark.parametrize(
    'temperature_function',
    [_both, _layered(_adiabat, _linear), _layered(_adiabat, _both)],
    ids=['mantle', 'core-of-r', 'core-of-both'],
)
def test_a_temperature_the_tables_cannot_carry_runs_on_numpy(temperature_function, caplog):
    """T of both r and P, or a core part that depends on r, has no JAX table: the solve warns
    and returns the numpy profile, bit for bit."""
    with caplog.at_level('WARNING', logger='fwl.zalmoxis.structure_model'):
        jax, cache = _solve(temperature_function, use_jax=True)
    ref, _ = _solve(temperature_function, use_jax=False)
    assert cache.get('_jax_fell_back') is True
    assert any('radius' in m and 'numpy' in m for m in caplog.messages)
    np.testing.assert_array_equal(jax, ref)


@pytest.mark.parametrize('temperature_function', [_linear, _adiabat], ids=['r', 'P'])
def test_the_table_of_a_function_is_built_once(temperature_function):
    """A second solve with the same function and cache reads the stored table: it calls the
    function no more and returns the same profile."""
    calls = []

    def counted(r, P):
        calls.append(r)
        return temperature_function(r, P)

    first, cache = _solve(counted, use_jax=True)
    n = len(calls)
    second, _ = _solve(counted, use_jax=True, cache=cache)
    assert n > 40 and len(calls) == n
    np.testing.assert_array_equal(first, second)


def test_a_larger_grid_gets_its_own_table():
    """The table of T(r) ends at the outer node, so a solve to a larger radius with the same
    function and cache samples it again and returns the profile of an empty cache."""
    _, cache = _solve(_linear, use_jax=True, r_out=0.7 * _R)
    again, _ = _solve(_linear, use_jax=True, cache=cache)
    fresh, _ = _solve(_linear, use_jax=True)
    held, _ = _solve(lambda r, P: _linear(min(r, 0.7 * _R), P), use_jax=True)
    np.testing.assert_array_equal(again, fresh)
    assert abs(held[2, -1] / fresh[2, -1] - 1) > 1e-3


def _depends_on(f):
    """Whether T(r, P) moves with r and with P between 2 mantle states."""
    a = f(4e6, 5e10)
    return f(5e6, 5e10) != a, f(4e6, 6e10) != a


def test_the_passes_that_blend_the_adiabat_run_on_numpy():
    """An adiabatic solve on the JAX path starts on T(r) and ends on T(P), both on JAX; the
    passes between them, at an adiabat blend of 0.25 to 0.75, blend the 2 and run on numpy."""
    seen = []

    def structure(*args, **kwargs):
        seen.append((*_depends_on(args[13]), kwargs['use_jax']))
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
    assert set(seen) == {(True, False, True), (True, True, False), (False, True, True)}
    assert seen[0] == (True, False, True) and seen[-1] == (False, True, True)
