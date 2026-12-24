"""``solve_converged``, the solve of the tests that check the accuracy of a finished structure."""

from __future__ import annotations

import math

import pytest

from tests._converged_solve import assert_finished, solve_converged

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
