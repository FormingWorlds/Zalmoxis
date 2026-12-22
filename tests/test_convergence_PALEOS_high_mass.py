"""Smoke tests for high-mass adiabatic PALEOS-2phase:MgSiO3 convergence.

Covers only the 5 M_earth adiabatic case at smoke tier. The integration
tier (PALEOS rocky linear 1+5 M_earth) handles the published-reference
comparison; this file is the regression guard on the T(P)
parameterisation at high mass without paying the 10 M_earth wall-time,
and on the mass that the returned density holds.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._paleos_helpers import (
    WALL_TIMEOUT,
    _assert_full_adiabat,
    _paleos_data_available,
    _run_paleos,
)
from zalmoxis.constants import earth_mass, earth_radius
from zalmoxis.structure_model import is_core

# Relative miss of a layer mass; at 150 nodes these solves miss by at most 2e-4.
PROFILE_MASS_TOL = 2e-3


@pytest.mark.smoke
@pytest.mark.paleos_adiabat
def test_PALEOS_adiabatic_5Mearth_converges():
    """PALEOS adiabatic mode should converge for a 5 M_earth super-Earth."""
    mass = 5
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    results = _run_paleos(float(mass), temperature_mode='adiabatic', wall_timeout=WALL_TIMEOUT)

    assert results['converged'], f'PALEOS adiabatic did not converge for {mass} M_earth'
    _assert_full_adiabat(results, mass)
    # a bail must end 10x below the bail threshold max(100 tol_inner, 0.1) = 0.1
    bails = results['inner_bail_diffs']
    assert results['inner_converged'] > 0, 'the inner exit recorder saw no solver record'
    assert not results['stopped_on_wall_clock'], f'{mass} M_earth stopped on the wall clock'
    assert max(bails, default=0.0) < 0.01, f'{mass} M_earth inner bails at best diff {bails}'

    R = results['radii'][-1] / earth_radius
    T = results['temperature']
    M_calc = results['mass_enclosed'][-1]
    mass_error = abs(M_calc - mass * earth_mass) / (mass * earth_mass)

    # Mass error should be < 1% (the tolerance_outer is 0.3%)
    assert mass_error < 0.01, f'{mass} M_earth mass error {mass_error * 100:.2f}% exceeds 1%'

    # Physical checks
    assert np.all(np.isfinite(T)), f'{mass} M_earth has non-finite T values'
    assert T[0] > T[-1], f'{mass} M_earth center T should exceed surface T'

    # Radius should be in a reasonable range
    assert 0.5 < R < 3.0, f'{mass} M_earth radius {R:.3f} R_earth out of range'


@pytest.mark.smoke
@pytest.mark.paleos_adiabat
def test_PALEOS_adiabatic_radius_increases_with_mass():
    """Planet radius should increase with mass for Earth-like composition.

    Compares 1 vs 5 M_earth; 10 M_earth lives in the integration tier.
    """
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    radii = []
    for mass in [1.0, 5.0]:
        results = _run_paleos(mass, temperature_mode='adiabatic', wall_timeout=WALL_TIMEOUT)
        assert results['converged'], f'{mass} M_earth did not converge'
        _assert_full_adiabat(results, mass)
        radii.append(results['radii'][-1])

    assert radii[1] > radii[0], (
        f'Radius did not increase: R(1)={radii[0] / earth_radius:.3f} '
        f'>= R(5)={radii[1] / earth_radius:.3f}'
    )


@pytest.mark.smoke
@pytest.mark.paleos_adiabat
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [1.0, 5.0])
def test_PALEOS_adiabatic_density_holds_the_enclosed_mass(mass):
    """The integral of 4 pi r^2 rho over the returned nodes is the enclosed mass, in the core
    and in the mantle.

    An interior solver that takes the returned density as its mesh evolves this integral, not
    ``mass_enclosed``. The layers are integrated apart: one trapezoid cell across the density
    jump at the core boundary would miss by more than the tolerance.
    """
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    results = _run_paleos(mass, temperature_mode='adiabatic', wall_timeout=WALL_TIMEOUT)
    _assert_full_adiabat(results, mass)
    r, rho, m = (np.asarray(results[k]) for k in ('radii', 'density', 'mass_enclosed'))
    core = is_core(m, results['cmb_mass'])
    for layer, nodes in (('core', core), ('mantle', ~core)):
        integral = np.trapezoid(4.0 * np.pi * r[nodes] ** 2 * rho[nodes], r[nodes])
        miss = integral / np.ptp(m[nodes]) - 1.0
        assert abs(miss) < PROFILE_MASS_TOL, (
            f'{mass} M_earth {layer}: density mass off by {miss:.2e}'
        )
    assert m[-1] == pytest.approx(mass * earth_mass, rel=0.01)
