"""Structure solves for tests that check the accuracy of a finished structure."""

from __future__ import annotations

import math

from zalmoxis import solver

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
    if ended[0] == 'missing' or not ended[0] or ended[1] not in CONVERGED or ended[2]:
        raise AssertionError(f'unfinished solve: ({", ".join(keys)}) = {ended}')


def solve_converged(config_params, *args, **kwargs):
    """``solver.main`` without a wall clock, so that the result does not depend on the speed of
    the machine; an unfinished solve raises an AssertionError."""
    res = solver.main({**config_params, 'wall_timeout': math.inf}, *args, **kwargs)
    assert_finished(res)
    return res
