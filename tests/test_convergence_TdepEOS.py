"""Tests for the convergence of the default T-dependent EOS.

The solves take the layers of ``input/default.toml``: PALEOS:iron in the core
and PALEOS:MgSiO3 in the mantle, on an adiabat. The 1 M_earth case has the
``smoke`` mark; the 5 and 7 M_earth cases have the ``slow`` mark and run in
the nightly job ``slow``. The solves on the WolfBower2018 tables have the
``wolfbower`` mark.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._converged_solve import assert_layer_densities
from tools.setup.setup_tests import run_zalmoxis_TdepEOS


def _check_TdepEOS_results(mass, results):
    """The PALEOS MgSiO3 regression range is 2000 to 12000 kg/m³."""
    assert_layer_densities(mass, results, mantle_max=12000)


@pytest.mark.unit
@pytest.mark.parametrize('converged, label', [(False, 'strict'), (True, 'max_iter')])
def test_an_unfinished_TdepEOS_solve_is_named_as_such(converged, label):
    """A result refused after its convergence (the check of the table band keeps the label
    'strict') and one taken at the iteration limit fail as an unfinished solve."""
    res = {'converged': converged, 'accepted_on': label, 'stopped_on_wall_clock': False}
    with pytest.raises(AssertionError, match='unfinished solve'):
        _check_TdepEOS_results(1, [(1, converged, res)])


@pytest.mark.smoke
@pytest.mark.timeout(3000)
def test_TdepEOS_converges_1Mearth():
    """Default-CI regression check: T-dependent EOS converges at 1 M_earth.

    Catches core/mantle density-routing regressions cheaply.
    """
    results = run_zalmoxis_TdepEOS(1)
    _check_TdepEOS_results(1, results)


@pytest.mark.slow
@pytest.mark.timeout(3000)
@pytest.mark.parametrize('mass', [5, 7])
def test_TdepEOS_converges_high_mass(mass):
    """High-mass T-dependent EOS convergence (5 and 7 M_earth), minutes per solve."""
    results = run_zalmoxis_TdepEOS(mass)
    _check_TdepEOS_results(mass, results)


@pytest.mark.unit
@pytest.mark.parametrize(
    'density',
    [
        [0, 10000, 5000, 3500],
        [12000, 0, 5000, 3500],
        [12000, 10000, 0, 0],
        [12000, 10000, np.nan, 3500],
        [12000, 10000, 5000, -1],
        [12000, 10000, 5000],
    ],
)
def test_TdepEOS_rejects_missing_or_invalid_densities(density):
    """The centre, the first mantle node and the surface all need a density in kg/m³."""
    result = {
        'converged': True,
        'accepted_on': 'strict',
        'stopped_on_wall_clock': False,
        'radii': np.arange(4) * 2e6,
        'mass_enclosed': np.array([0, 1, 3, 6]) * 1e24,
        'cmb_mass': 1.95e24,
        'density': np.asarray(density),
    }
    with pytest.raises(AssertionError, match='density'):
        _check_TdepEOS_results(1, [(1, True, result)])
