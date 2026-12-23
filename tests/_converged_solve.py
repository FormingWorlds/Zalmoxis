"""Structure solves for tests that check the accuracy of a finished structure."""

from __future__ import annotations

import math

from zalmoxis import solver


def assert_finished(res):
    """Assert that the solve with the result ``res`` converged.

    ``main`` also accepts a structure up to 3 % off the planet mass at the wall clock
    ('timeout') and at the iteration limit ('max_iter').
    """
    ended = res['converged'], res['accepted_on'], res['stopped_on_wall_clock']
    assert ended[0] and ended[1] not in ('timeout', 'max_iter') and not ended[2], (
        f'unfinished solve: (converged, accepted_on, stopped_on_wall_clock) = {ended}'
    )


def solve_converged(config_params, *args, **kwargs):
    """``solver.main`` without a wall clock, so that the result does not depend on the speed of
    the machine; an unfinished solve raises an AssertionError."""
    res = solver.main({**config_params, 'wall_timeout': math.inf}, *args, **kwargs)
    assert_finished(res)
    return res
