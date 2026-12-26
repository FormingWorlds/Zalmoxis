from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tests._converged_solve import assert_finished
from tools.plots import plot_ternary
from tools.plots.plot_ternary import generate_composition_grid, solve_ternary, ternary_config
from zalmoxis.constants import earth_mass
from zalmoxis.solver import _default_solver_params


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('n', [1, 5, 20, 91])
def test_the_grid_holds_each_composition_with_a_core_once(n):
    """Every (core, mantle, water) triple of whole steps with a core and a sum of 1, no other."""
    expected = [(c, m, n - c - m) for c in range(1, n + 1) for m in range(n) if c + m <= n]
    grid = sorted(generate_composition_grid(1 / n))
    assert len(grid) == len(expected)
    np.testing.assert_allclose(grid, np.array(sorted(expected)) / n, rtol=0, atol=1e-15)


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.parametrize('step', [0.3, 0.4, 3.0, -0.2, math.inf, math.nan])
def test_a_step_that_does_not_divide_1_is_refused(step):
    """A grid of another step, or an empty one, would show other planets than requested."""
    with pytest.raises(ValueError):
        generate_composition_grid(step)


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass, step', [(1, 0.2), (10, 0.05)])
def test_each_composition_gets_the_layers_that_have_mass(mass, step):
    """The layers hold the requested mass of each material on a 300 K isotherm. A material
    without mass has no layer: the outermost one takes the mass by which a solve ends too heavy."""
    for core, mantle, water in generate_composition_grid(step):
        config = ternary_config(mass, core, mantle, water)
        layers = config['layer_eos_config']
        held = {layers['core']: config['core_mass_fraction']}
        if 'ice_layer' in layers:
            held[layers['mantle']] = config['mantle_mass_fraction']
        else:
            assert config['mantle_mass_fraction'] == 0.0
        outermost = layers.get('ice_layer', layers['mantle'])
        held[outermost] = held.get(outermost, 0.0) + 1.0 - sum(held.values())
        wanted = {'iron': core, 'MgSiO3': mantle, 'H2O': water}
        wanted = {f'Seager2007:{m}': x for m, x in wanted.items() if x > 0}
        assert held == pytest.approx(wanted, rel=0, abs=1e-12)
        assert config['planet_mass'] == pytest.approx(mass * earth_mass, rel=1e-12)
        assert (config['temperature_mode'], config['surface_temperature']) == (
            'isothermal',
            300,
        )
        assert config['wall_timeout'] == math.inf


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    'fractions',
    [
        (0.2, 0.3, 0.1),
        (0.2, 0.3, 0.9),
        (0.2, 0.3, 0.499),
        (0.2, 0.3, 0.501),
        (0.2, -0.1, 0.9),
        (0.2, 1.0, -0.2),
        (0.0, 0.5, 0.5),
        (0.2, math.nan, 0.8),
    ],
)
def test_fractions_that_are_no_composition_are_refused(fractions):
    """Fractions with another sum than 1, below 0 or without a core have no planet."""
    with pytest.raises(ValueError, match='mass fractions'):
        ternary_config(1, *fractions)


def _result(**changed):
    return {
        'converged': True,
        'accepted_on': 'strict',
        'radii': [0.0, 6.0e6],
        'total_time': 1.0,
    } | changed


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    'changed, logged',
    [
        ({}, 1),
        ({'converged': False}, 0),
        *[
            ({'accepted_on': label}, 0)
            for label in ('mass_only', 'max_iter', 'retry_skip', 'timeout')
        ],
    ],
)
def test_only_a_finished_planet_gives_a_radius_to_the_figure(
    monkeypatch, tmp_path, changed, logged
):
    """'mass_only' accepts a wrong surface pressure, the last 3 a wrong mass."""
    (tmp_path / 'output').mkdir()
    monkeypatch.setattr(plot_ternary, 'get_zalmoxis_root', lambda: str(tmp_path))
    monkeypatch.setattr(plot_ternary, 'solve_ternary', lambda *args: _result(**changed))
    *_, converged = plot_ternary.run_zalmoxis_for_ternary((1, 0.2, 0.3, 0.5))
    log = tmp_path / 'output' / 'composition_radius_log1.txt'
    assert bool(converged) is bool(logged) and log.exists() is bool(logged)
    if logged:
        assert plot_ternary.read_results(1) == [(0.2, 0.3, 0.5, 6.0e6, 1.0)]


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_the_grid_of_a_mass_solves_each_composition_once(monkeypatch, tmp_path):
    """The run over a grid solves each composition at the planet mass, and logs the radius of each
    one that converged."""
    (tmp_path / 'output').mkdir()
    asked, failed = [], (0.25, 0.5, 0.25)

    def radius(core, mantle, water):
        return (1 + mantle + 2 * water) * 1e6

    monkeypatch.setattr(plot_ternary, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.setattr(plot_ternary, 'get_zalmoxis_root', lambda: str(tmp_path))
    monkeypatch.setattr(
        plot_ternary,
        'solve_ternary',
        lambda *args: (
            asked.append(args)
            or _result(converged=args[1:] != failed, radii=[0.0, radius(*args[1:])])
        ),
    )
    results = plot_ternary.run_ternary_grid_for_mass(5, step=0.25)
    grid = [(c / 4, m / 4, (4 - c - m) / 4) for c in range(1, 5) for m in range(5 - c)]
    assert sorted(asked) == [(5, *fractions) for fractions in grid]
    assert sorted(results) == [(*fractions, fractions != failed) for fractions in grid]
    logged = [
        (*fractions, radius(*fractions), 1.0) for fractions in grid if fractions != failed
    ]
    assert sorted(plot_ternary.read_results(5)) == logged


@pytest.mark.slow
@pytest.mark.timeout(3000)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [1, 10])  # Earth masses
@pytest.mark.parametrize('core, mantle, water', generate_composition_grid(0.2))
def test_each_composition_converges(mass, core, mantle, water):
    """The solve of each composition meets its limits on mass, density and pressure."""
    result = solve_ternary(mass, core, mantle, water)
    assert_finished(result)
    assert result['accepted_on'] == 'strict'
    config = _default_solver_params(mass * earth_mass) | ternary_config(
        mass, core, mantle, water
    )
    tolerance = config['tolerance_outer']
    assert result['mass_enclosed'][-1] == pytest.approx(mass * earth_mass, rel=tolerance)
    assert np.all(np.isfinite(result['density']))
