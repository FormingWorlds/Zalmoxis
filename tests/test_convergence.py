from __future__ import annotations

import numpy as np
import pytest

from tests._converged_solve import assert_finished
from tools.plots.plot_ternary import generate_composition_grid, solve_ternary, ternary_config


@pytest.mark.unit
@pytest.mark.parametrize('n', [5, 20, 91])
def test_the_grid_holds_each_composition_with_a_core_once(n):
    """Every (core, mantle, water) triple of whole steps with a core and a sum of 1, no other."""
    grid = generate_composition_grid(1 / n)
    steps = [tuple(round(n * fraction) for fraction in point) for point in grid]
    pairs = {(c, m, n - c - m) for c in range(1, n + 1) for m in range(n) if c + m <= n}
    assert len(steps) == n * (n + 1) // 2 and set(steps) == pairs
    assert np.min(grid) == 0.0
    np.testing.assert_allclose(np.sum(grid, axis=1), 1.0, rtol=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize('step', [0.2, 0.05])
def test_each_composition_gets_the_layers_that_have_mass(step):
    """validate_config accepts the configuration of each composition, and water or MgSiO3
    without mass has no layer."""
    for core, mantle, water in generate_composition_grid(step):
        layers = ternary_config(1, core, mantle, water)['layer_eos_config']
        outside = {name.split(':')[1] for part, name in layers.items() if part != 'core'}
        assert layers['core'] == 'Seager2007:iron'
        if core < 1:
            expected = {m for m, mass in (('MgSiO3', mantle), ('H2O', water)) if mass > 0}
            assert outside == expected, (core, mantle, water)


@pytest.mark.slow
@pytest.mark.timeout(3000)
@pytest.mark.parametrize('mass', [1, 10])  # Earth masses
@pytest.mark.parametrize('core, mantle, water', generate_composition_grid(0.2))
def test_each_composition_converges(mass, core, mantle, water):
    """The solve of each composition ends on its convergence test, without a wall clock."""
    result = solve_ternary(mass, core, mantle, water, wall_timeout=np.inf)
    assert_finished(result)
    assert np.all(np.isfinite(result['density']))
