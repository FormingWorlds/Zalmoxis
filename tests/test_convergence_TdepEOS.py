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

from tests._converged_solve import assert_finished
from tools.setup.setup_tests import run_zalmoxis_TdepEOS


def _check_TdepEOS_results(mass, results):
    """Shared physical-correctness assertions for a TdepEOS solver result.

    Verifies convergence and checks that the resulting density profiles are
    physically consistent: iron core densities >= 8000 kg/m^3 (catches the
    old bug where MgSiO3 density was used for the core), mantle densities
    in the expected range for T-dependent MgSiO3.
    """
    for id_mass, converged, model_results in results:
        assert_finished(model_results)
        assert converged, f'mass={id_mass:.2f} of {mass} did not converge'

        density = model_results['density']
        mass_enclosed = model_results['mass_enclosed']
        cmb_mass = model_results['cmb_mass']

        # Find core-mantle boundary index
        cmb_index = np.argmax(mass_enclosed >= cmb_mass)
        if cmb_index == 0:
            cmb_index = 1  # Ensure at least one core point

        # Iron core density check (8000-50000 kg/m^3). Lower bound catches
        # MgSiO3 density (~5000 kg/m^3) accidentally being used for the core.
        # Upper bound covers compressed iron at ~10 TPa.
        core_densities = density[1:cmb_index]
        if len(core_densities) > 0:
            max_core_rho = np.max(core_densities)
            min_core_rho = np.min(core_densities[core_densities > 0])
            assert min_core_rho >= 8000, (
                f'Core density {min_core_rho:.0f} kg/m3 below iron minimum (8000) '
                f'for {id_mass} M_earth'
            )
            assert max_core_rho <= 50000, (
                f'Core density {max_core_rho:.0f} kg/m3 above iron maximum (50000) '
                f'for {id_mass} M_earth'
            )

        # MgSiO3 mantle density check (2000-12000 kg/m^3): melt near the
        # surface at low P, compressed MgSiO3 near the CMB at 5-7 M_earth.
        mantle_densities = density[cmb_index:]
        if len(mantle_densities) > 0:
            mantle_nonzero = mantle_densities[mantle_densities > 0]
            if len(mantle_nonzero) > 0:
                max_mantle_rho = np.max(mantle_nonzero)
                min_mantle_rho = np.min(mantle_nonzero)
                assert min_mantle_rho >= 2000, (
                    f'Mantle density {min_mantle_rho:.0f} kg/m3 below MgSiO3 minimum (2000) '
                    f'for {id_mass} M_earth'
                )
                assert max_mantle_rho <= 12000, (
                    f'Mantle density {max_mantle_rho:.0f} kg/m3 above MgSiO3 maximum (12000) '
                    f'for {id_mass} M_earth'
                )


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
