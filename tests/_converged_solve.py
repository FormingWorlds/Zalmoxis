"""Structure solves for tests that check the accuracy of a finished structure."""

from __future__ import annotations

import math

import numpy as np

from zalmoxis import solver
from zalmoxis.structure_model import is_core

CONVERGED = ('strict', 'mass_only', 'newton_tol')  # ended on the convergence test


def assert_finished(res):
    """Raise an AssertionError unless the solve with the result ``res`` converged.

    ``main`` also accepts a structure up to 3 % off the planet mass at the iteration limit
    ('max_iter') and up to 7 % off without a retry ('retry_skip'). When the wall clock ended
    the solve, the label is 'timeout' in both cases. A result without one of the 3 flags is
    unfinished too.
    """
    keys = ('converged', 'accepted_on', 'stopped_on_wall_clock')
    ended = tuple(res.get(key, 'missing') for key in keys)
    if (ended[0], ended[2]) != (True, False) or ended[1] not in CONVERGED:
        raise AssertionError(f'unfinished solve: ({", ".join(keys)}) = {ended}')


def solve_converged(config_params, *args, **kwargs):
    """``solver.main`` without a wall clock, so that the result does not depend on the speed of
    the machine; an unfinished solve raises an AssertionError."""
    res = solver.main({**config_params, 'wall_timeout': math.inf}, *args, **kwargs)
    assert_finished(res)
    return res


def assert_layer_densities(mass, results, *, mantle_max):
    """Check one iron and MgSiO3 profile, including the centre and surface.

    Parameters
    ----------
    mass : float
        Requested planet mass in Earth masses.
    results : list
        Mass, convergence flag and structure from the EOS test.
    mantle_max : float
        Upper mantle density limit for the selected EOS in kg/m³.

    Notes
    -----
    The TdepEOS and RTPress100TPa convergence cases define the regression
    limits for these planets. Iron spans 8000 to 50000 kg/m³ and MgSiO3
    starts at 2000 kg/m³. The lower iron bound catches mantle material in the core.
    """
    assert len(results) == 1, f'expected one structure for {mass} M_earth'
    id_mass, converged, model = results[0]
    assert_finished(model)
    assert converged and id_mass == mass, f'expected a converged solve at {mass} M_earth'

    density = np.asarray(model['density'])
    enclosed = np.asarray(model['mass_enclosed'])
    radii = np.asarray(model['radii'])
    assert density.ndim == 1 and density.shape == enclosed.shape == radii.shape, (
        'density and enclosed mass must cover the radial grid'
    )
    assert np.all(np.isfinite(enclosed)) and np.all(np.diff(enclosed) >= 0)
    assert radii.size and radii[0] == 0 and np.all(np.diff(radii) > 0)
    core = is_core(enclosed, model['cmb_mass'])
    for layer, values, lower, upper in (
        ('core', density[core], 8000, 50000),
        ('mantle', density[~core], 2000, mantle_max),
    ):
        assert values.size, f'no {layer} density nodes at {mass} M_earth'
        valid = (values >= lower) & (values <= upper)
        invalid = values[~valid]
        assert not invalid.size, (
            f'{layer} density at {mass} M_earth outside [{lower}, {upper}] kg/m³: {invalid}'
        )
