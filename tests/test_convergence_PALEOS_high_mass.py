"""Smoke tests for high-mass adiabatic PALEOS-2phase:MgSiO3 convergence.

Solves the adiabatic case at 1 and 5 M_earth at smoke tier. The integration
tier (PALEOS rocky linear 1+5 M_earth) handles the published-reference
comparison; this file is the regression guard on the T(P)
parameterisation at high mass without paying the 10 M_earth wall-time,
and on the mass that the returned density holds at both masses.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from tests._paleos_helpers import (
    WALL_TIMEOUT,
    _assert_full_adiabat,
    _paleos_data_available,
    _run_paleos,
)
from zalmoxis.constants import earth_mass, earth_radius
from zalmoxis.structure_model import is_core

# A test can run 2 solves; the limit lies above the wall clock of 1 solve (WALL_TIMEOUT).
pytestmark = [pytest.mark.smoke, pytest.mark.paleos_adiabat, pytest.mark.timeout(3000)]

# Limit on the miss over the layer mass. At 150 nodes the core misses by at most 6.5e-5, the
# mantle by 2.7e-4 at 1 M_earth and by 2.5e-4 at 5 M_earth.
PROFILE_MASS_TOL = 2e-3


def _layer_mass_misses(r, rho, m, cmb_mass):
    """Largest |integral of 4 pi r^2 rho - enclosed mass| at a node, over the layer mass.

    The core radius lies in the cell from the last core node to the first mantle node, at the
    distance that ``cmb_mass`` needs at the core density. The mantle integral starts there, so
    it holds the mantle part of that cell. The last node is the padded surface node (P = 0): it
    has the mass of the stop inside the last cell, which raises the integral there by 3e-4 to
    5e-4 of the mantle mass.

    Parameters
    ----------
    r, rho, m : numpy.ndarray
        Radius [m], density [kg/m^3] and enclosed mass [kg] of the nodes.
    cmb_mass : float
        Core mass [kg].

    Returns
    -------
    dict
        Miss [-] of the ``'core'`` and of the ``'mantle'``.
    """
    k = np.count_nonzero(is_core(m, cmb_mass))  # first mantle node
    r_cmb = np.cbrt(r[k - 1] ** 3 + 3 * (cmb_mass - m[k - 1]) / (4 * np.pi * rho[k - 1]))

    def miss(r, rho, m, layer_mass):
        integral = cumulative_trapezoid(4 * np.pi * r**2 * rho, r, initial=0)
        return np.max(np.abs(integral - m)) / layer_mass

    return {
        'core': miss(r[:k], rho[:k], m[:k], cmb_mass),
        'mantle': miss(
            np.r_[r_cmb, r[k:]],
            np.r_[rho[k], rho[k:]],
            np.r_[cmb_mass, m[k:]] - cmb_mass,
            m[-1] - cmb_mass,
        ),
    }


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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [1.0, 5.0])
def test_PALEOS_adiabatic_density_holds_the_enclosed_mass(mass):
    """The integral of 4 pi r^2 rho up to each node is the enclosed mass of that node, in the
    core and in the mantle.

    An interior solver that takes the returned density as its mesh evolves this integral, not
    ``mass_enclosed``. The layers are integrated apart: one trapezoid cell across the density
    jump at the core boundary adds 0.1 to 0.3% of the planet mass, as large as the tolerance.
    """
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    results = _run_paleos(mass, temperature_mode='adiabatic', wall_timeout=WALL_TIMEOUT)
    _assert_full_adiabat(results, mass)
    r, rho, m = (np.asarray(results[key]) for key in ('radii', 'density', 'mass_enclosed'))
    cmb_mass = results['cmb_mass']
    misses = _layer_mass_misses(r, rho, m, cmb_mass)
    assert max(misses.values()) < PROFILE_MASS_TOL, f'{mass} M_earth density mass off: {misses}'

    # A density 0.5% too low misses by 0.5% in both layers.
    low = _layer_mass_misses(r, 0.995 * rho, m, cmb_mass)
    assert low == pytest.approx({'core': 5e-3, 'mantle': 5e-3}, abs=5e-4)

    # Two wrong mantle masses must fail: no mantle part in the core-boundary cell, and shells
    # of one density between the correct ends of the layer.
    mantle = ~is_core(m, cmb_mass)
    m0, r3 = m[mantle][0], r[mantle] ** 3
    uniform = m0 + (m[-1] - m0) * (r3 - r3[0]) / (r3[-1] - r3[0])
    for wrong_mantle in (m[mantle] - (m0 - cmb_mass), uniform):
        wrong = np.r_[m[~mantle], wrong_mantle]
        assert _layer_mass_misses(r, rho, wrong, cmb_mass)['mantle'] > PROFILE_MASS_TOL
