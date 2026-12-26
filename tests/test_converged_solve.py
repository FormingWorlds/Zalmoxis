"""``solve_converged``, the solve of the tests that check the accuracy of a finished structure."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests._converged_solve import assert_finished, assert_layer_densities, solve_converged

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _fake_main(monkeypatch, converged=True, accepted_on='strict', wall=False):
    """Replace ``main`` by a function that records its arguments and returns these flags."""
    calls, res = [], dict(converged=converged, accepted_on=accepted_on)
    res['stopped_on_wall_clock'] = wall
    monkeypatch.setattr('zalmoxis.solver.main', lambda *a, **k: calls.append((a, k)) or res)
    return calls, res


@pytest.mark.parametrize('label', ['strict', 'mass_only', 'newton_tol'])
@pytest.mark.parametrize('clock', [{}, {'wall_timeout': 300.0}])
def test_a_converged_solve_runs_without_a_wall_clock(monkeypatch, label, clock):
    """The solve gets no time limit, whatever the config holds, and the other arguments as they
    are; the result comes back unchanged and the config of the caller keeps its clock."""
    calls, res = _fake_main(monkeypatch, accepted_on=label)
    cfg = {'planet_mass': 6.0e24, **clock}
    assert solve_converged(cfg, 'materials', input_dir='input') is res
    assert calls == [
        (
            ({'planet_mass': 6.0e24, 'wall_timeout': math.inf}, 'materials'),
            {'input_dir': 'input'},
        )
    ]
    assert cfg == {'planet_mass': 6.0e24, **clock}


@pytest.mark.parametrize(
    'flags',
    [
        dict(accepted_on='timeout', wall=True),
        dict(accepted_on='timeout'),
        dict(wall=True),
        dict(accepted_on='max_iter'),
        dict(accepted_on='oscillation'),
        dict(accepted_on='retry_skip'),
        dict(accepted_on='brentq_best'),
        dict(accepted_on=None),
        dict(converged=False),
        dict(converged=None),
        dict(wall=None),
        dict(converged=False, accepted_on=None),
    ],
)
def test_an_unfinished_solve_fails_the_test(monkeypatch, flags):
    """A structure accepted on another test than the convergence of the solve (the wall clock, the
    iteration limit, an oscillation, the 7 % of the retry skip, an early end of brentq), or not
    accepted at all, does not reach the checks of the test."""
    _fake_main(monkeypatch, **flags)
    with pytest.raises(AssertionError, match='unfinished solve'):
        solve_converged({})


@pytest.mark.parametrize('key', ['converged', 'accepted_on', 'stopped_on_wall_clock'])
def test_a_result_without_one_of_the_flags_is_unfinished(key):
    """A result that lacks a flag of its end is refused like an unfinished solve."""
    res = {'converged': True, 'accepted_on': 'strict', 'stopped_on_wall_clock': False}
    assert_finished(res)
    del res[key]
    with pytest.raises(AssertionError, match='unfinished solve'):
        assert_finished(res)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mantle_max', [12000, 15000])
def test_density_limits_include_the_centre_and_the_mantle_side_of_the_cmb(mantle_max):
    """At the core mass the density belongs to MgSiO3. All limits are inclusive."""
    result = {
        'converged': True,
        'accepted_on': 'strict',
        'stopped_on_wall_clock': False,
        'radii': np.arange(4) * 2e6,
        'mass_enclosed': np.array([0, 1, 2, 6]) * 1e24,
        'cmb_mass': 2e24,
        'density': np.array([50000, 8000, mantle_max, 2000]),
    }
    rows = [(1, True, result)]
    assert_layer_densities(1, rows, mantle_max=mantle_max)
    for index, value in enumerate((50001, 7999, mantle_max + 1, 1999)):
        damaged = result['density'].copy()
        damaged[index] = value
        with pytest.raises(AssertionError, match='density'):
            assert_layer_densities(
                1, [(1, True, dict(result, density=damaged))], mantle_max=mantle_max
            )
    for missing in ([], rows * 2):
        with pytest.raises(AssertionError, match='one structure'):
            assert_layer_densities(1, missing, mantle_max=mantle_max)
    with pytest.raises(AssertionError, match='5 M_earth'):
        assert_layer_densities(5, rows, mantle_max=mantle_max)


@pytest.mark.parametrize(
    'change, reason',
    [
        ({'cmb_mass': 0}, 'no core density nodes'),
        ({'cmb_mass': 7e24, 'density': [12000, 10000, 9500, 9000]}, 'no mantle density nodes'),
        ({'mass_enclosed': [0, 3e24, 2e24, 6e24]}, 'enclosed mass'),
        ({'mass_enclosed': [0, np.nan, 2e24, 6e24]}, 'enclosed mass'),
        ({'radii': [0, 2e6, 2e6, 6e6]}, 'radii'),
        ({'radii': [0, 2e6, 4e6, np.inf]}, 'radii'),
    ],
)
def test_density_requires_both_layers_on_an_ordered_grid(change, reason):
    """The core boundary must leave nodes on both sides of a finite radial grid."""
    result = {
        'converged': True,
        'accepted_on': 'strict',
        'stopped_on_wall_clock': False,
        'radii': [0, 2e6, 4e6, 6e6],
        'mass_enclosed': [0, 1e24, 2e24 * (1 - 1e-13), 6e24],
        'cmb_mass': 2e24,
        'density': [12000, 10000, 5000, 3500],
    }
    # The third node lies within the mass tolerance on the mantle side of the CMB.
    assert_layer_densities(1, [(1, True, result)], mantle_max=12000)
    with pytest.raises(AssertionError, match=reason):
        assert_layer_densities(1, [(1, True, result | change)], mantle_max=12000)
