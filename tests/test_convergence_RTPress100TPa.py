"""Tests for the RTPress100TPa:MgSiO3 T-dependent EOS.

The RTPress100TPa melt table extends to 100 TPa (P: 1e3–1e14 Pa, T: 400–50000 K),
enabling modeling of much more massive rocky planets than WolfBower2018 (limited
to 7 M_earth). The solid table is still WolfBower2018 (1 TPa, clamped at boundary).

The convergence cases are marked ``slow`` rather than ``integration`` because
the irregular-grid melt table forces ``LinearNDInterpolator`` queries that
make the adiabat-blend phase ~5x slower than the regular-grid PALEOS path,
and RTPress100TPa is not on the production PROTEUS code path. The mass-limit
guard is still ``unit`` so it runs in the default CI suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._converged_solve import assert_layer_densities
from tools.setup.setup_tests import run_zalmoxis_RTPress100TPa
from zalmoxis.solver import StructureSolveError


@pytest.mark.unit
def test_RTPress100TPa_mass_limit_raises():
    """Requesting > 50 M_earth with RTPress100TPa must raise ValueError."""
    with pytest.raises(ValueError, match='RTPress100TPa'):
        run_zalmoxis_RTPress100TPa(51)


@pytest.mark.slow
@pytest.mark.timeout(3000)
@pytest.mark.parametrize(
    'mass',
    [
        1,
        pytest.param(
            5,
            marks=pytest.mark.xfail(
                raises=pytest.RaisesExc(
                    StructureSolveError,
                    match=r'solve at P_c = 1\.(39|40)\de\+13 Pa not finite; '
                    r'stop between r = 3\.[89]\d*e\+06 ',
                ),
                strict=True,
                reason='a trial central pressure 7 times the true one leaves the solid table',
            ),
        ),
    ],
)
def test_RTPress100TPa_converges(mass):
    """Test that the RTPress100TPa:MgSiO3 EOS model converges.

    Verifies convergence and checks that the resulting density profiles are
    physically consistent: iron core densities >= 8000 kg/m3, mantle densities
    in the expected range for T-dependent MgSiO3.

    At 5 M_earth the upper end of the first pressure bracket is 1.40e13 Pa, where the mantle
    is hotter than the solid table (16500 K), and one failed trial ends the solve
    (docs/Explanations/process_flow.md). The planet itself lies inside the table: 2.0e12 Pa
    at the centre, 7863 K and 6.45e11 Pa at the base of the mantle.
    """
    # The RTPress cases allow compressed MgSiO3 up to 15000 kg/m³.
    results = run_zalmoxis_RTPress100TPa(mass)
    assert_layer_densities(mass, results, mantle_max=15000)


@pytest.mark.unit
def test_only_the_failed_upper_pressure_trial_is_an_expected_failure():
    """Only the trial at 1.40e13 Pa that stops at the base of the mantle is expected."""
    sweep = next(m for m in test_RTPress100TPa_converges.pytestmark if m.name == 'parametrize')
    (mark,) = sweep.args[1][1].marks
    expected = mark.kwargs['raises']
    assert mark.kwargs['strict'] is True
    assert isinstance(expected, pytest.RaisesExc)
    text = 'Structure solve failed at R = 1.0e+07 m (outer iteration 5, inner 0): '
    stop = 'stop between r = 3.8719e+06 and 3.9398e+06 m.'
    trial = text + 'solve at P_c = {} Pa not finite; ' + stop
    assert expected.matches(StructureSolveError(trial.format('1.401e+13')))
    assert not expected.matches(RuntimeError(trial.format('1.401e+13')))
    for other in (
        trial.format('1.401e+11'),
        trial.format('1.301e+13'),
        trial.format('1.499e+13'),
        text + 'solve at P_c = 1.401e+13 Pa not finite; stop at r = 0.',
        trial.format('2.003e+12'),
        text + 'solve at the Brent root P_c = 1.401e+13 Pa not finite; stop at r = 0.',
        text + 'density not finite at r = 1.0e+06 m, P = 1.401e+13 Pa.',
        'outer iteration 3: radius guess nan m is not a finite positive radius',
    ):
        assert not expected.matches(StructureSolveError(other)), other


@pytest.mark.unit
@pytest.mark.parametrize('converged, label', [(False, 'strict'), (True, 'max_iter')])
def test_an_unfinished_RTPress100TPa_solve_is_named_as_such(monkeypatch, converged, label):
    """A result refused after its convergence (the check of the table band keeps the label
    'strict') and one taken at the iteration limit fail as an unfinished solve."""
    res = {'converged': converged, 'accepted_on': label, 'stopped_on_wall_clock': False}
    monkeypatch.setitem(
        globals(), 'run_zalmoxis_RTPress100TPa', lambda mass: [(mass, converged, res)]
    )
    with pytest.raises(AssertionError, match='unfinished solve'):
        test_RTPress100TPa_converges(1)


@pytest.mark.unit
def test_RTPress100TPa_rejects_a_mantle_of_zero_density(monkeypatch):
    """Both mantle nodes have mass but neither has a positive density."""
    result = {
        'converged': True,
        'accepted_on': 'strict',
        'stopped_on_wall_clock': False,
        'radii': np.arange(4) * 2e6,
        'mass_enclosed': np.array([0, 1, 3, 6]) * 1e24,
        'cmb_mass': 1.95e24,
        'density': np.array([12000, 10000, 0, 0]),
    }
    monkeypatch.setitem(
        globals(), 'run_zalmoxis_RTPress100TPa', lambda mass: [(mass, True, result)]
    )
    with pytest.raises(AssertionError, match='mantle density'):
        test_RTPress100TPa_converges(1)
