"""Smoke tests for high-mass adiabatic PALEOS-2phase:MgSiO3 convergence.

Solves the adiabatic case at 1 and 5 M_earth at smoke tier. The integration
tier (PALEOS rocky linear 1+5 M_earth) handles the published-reference
comparison; this file is the regression guard on the T(P)
parameterisation at high mass without paying the 10 M_earth wall-time,
and on the mass that the returned density holds at both masses. A unit test
checks that mass comparison on a sphere with exact masses.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from tests._paleos_helpers import (
    _assert_full_adiabat,
    _paleos_data_available,
    _run_paleos,
)
from zalmoxis.constants import earth_mass, earth_radius
from zalmoxis.structure_model import is_core

# Limit on the miss over the layer mass. At 150 nodes the core misses by at most 6.5e-5, the
# mantle by 2.6e-4 at 1 M_earth and by 2.5e-4 at 5 M_earth.
PROFILE_MASS_TOL = 2e-3


def _layer_mass_misses(r, rho, m, cmb_mass):
    """Largest |integral of 4 pi r^2 rho - enclosed mass| at a node, over the layer mass.

    The core radius lies in the cell from node k - 1 (core) to node k (mantle), where the core
    density fills the core mass: ``cmb_mass - M(k-1) = 4/3 pi rho[k-1] (r_cmb^3 - r[k-1]^3)``
    with the integral M(k-1) up to node k - 1. The mantle integral starts at ``r_cmb``.

    When the solve reaches the surface pressure inside the last cell, the last node is padded
    (P = 0) and has the mass of that stop. In the solves at 1 and 5 M_earth this raises the
    integral at the last node by 4.5e-4 and 3.3e-4 of the mantle mass.

    Parameters
    ----------
    r, rho, m : numpy.ndarray
        Radius [m], density [kg/m^3] and enclosed mass [kg] of the nodes.
    cmb_mass : float
        Core mass [kg].

    Returns
    -------
    dict
        Miss [-] of the ``'core'`` and of the ``'mantle'``, never negative. Both are infinite
        when the mass of one layer is not positive and finite.
    """
    if not 0 < cmb_mass < m[-1] < np.inf:
        return {'core': np.inf, 'mantle': np.inf}

    def integral(r, rho):
        return cumulative_trapezoid(4 * np.pi * r**2 * rho, r, initial=0)

    k = np.count_nonzero(is_core(m, cmb_mass))  # first mantle node
    core = integral(r[:k], rho[:k])
    r_cmb = np.cbrt(r[k - 1] ** 3 + 3 * (cmb_mass - core[-1]) / (4 * np.pi * rho[k - 1]))
    mantle = cmb_mass + integral(np.r_[r_cmb, r[k:]], np.r_[rho[k], rho[k:]])[1:]
    return {
        'core': np.max(np.abs(core - m[:k])) / cmb_mass,
        'mantle': np.max(np.abs(mantle - m[k:])) / (m[-1] - cmb_mass),
    }


def _all_below(misses, limit):
    """True when the miss of each layer is below ``limit``, which a NaN is not."""
    return all(miss < limit for miss in misses.values())


@pytest.mark.smoke
@pytest.mark.timeout(3000)
@pytest.mark.paleos_adiabat
def test_PALEOS_adiabatic_5Mearth_converges():
    """PALEOS adiabatic mode should converge for a 5 M_earth super-Earth."""
    mass = 5
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    results = _run_paleos(float(mass), temperature_mode='adiabatic')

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
@pytest.mark.timeout(3000)
@pytest.mark.paleos_adiabat
def test_PALEOS_adiabatic_radius_increases_with_mass():
    """Planet radius should increase with mass for Earth-like composition.

    Compares 1 vs 5 M_earth; 10 M_earth lives in the integration tier.
    """
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    radii = []
    for mass in [1.0, 5.0]:
        results = _run_paleos(mass, temperature_mode='adiabatic')
        assert results['converged'], f'{mass} M_earth did not converge'
        _assert_full_adiabat(results, mass)
        radii.append(results['radii'][-1])

    assert radii[1] > radii[0], (
        f'Radius did not increase: R(1)={radii[0] / earth_radius:.3f} '
        f'>= R(5)={radii[1] / earth_radius:.3f}'
    )


@pytest.mark.smoke
@pytest.mark.timeout(3000)
@pytest.mark.paleos_adiabat
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [1.0, 5.0])
def test_PALEOS_adiabatic_density_holds_the_enclosed_mass(mass):
    """The integral of 4 pi r^2 rho up to each node is the enclosed mass of that node, to 0.2%
    of the mass of its layer.

    An interior solver that takes the returned density as its mesh evolves this integral, not
    ``mass_enclosed``. One trapezoid cell across the density jump at the core boundary is off
    by 0.1 to 0.3% of the planet mass, so the check splits that cell at the core radius.
    """
    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')

    results = _run_paleos(mass, temperature_mode='adiabatic')
    _assert_full_adiabat(results, mass)
    misses = _layer_mass_misses(
        *(results[key] for key in ('radii', 'density', 'mass_enclosed', 'cmb_mass'))
    )
    assert _all_below(misses, PROFILE_MASS_TOL), f'{mass} M_earth density mass off: {misses}'


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
def test_layer_mass_misses_find_each_wrong_profile():
    """A sphere with a uniform core and a mantle density proportional to 1/r has exact masses:
    the misses are small, and no wrong density or mass profile passes the limit.
    """
    r_cmb = 3.5e6  # [m], inside a cell of the grid
    r = np.linspace(0.0, 6.4e6, 150)
    core = r < r_cmb
    rho = np.where(core, 12000.0, 6000.0 * r_cmb / np.maximum(r, r_cmb))
    cmb_mass = 4 / 3 * np.pi * 12000.0 * r_cmb**3
    m = np.where(
        core,
        4 / 3 * np.pi * 12000.0 * r**3,
        cmb_mass + 2 * np.pi * 6000.0 * r_cmb * (r**2 - r_cmb**2),
    )
    assert _all_below(_layer_mass_misses(r, rho, m, cmb_mass), 0.1 * PROFILE_MASS_TOL)

    low_core = _layer_mass_misses(r, np.where(core, 0.995, 1.0) * rho, m, cmb_mass)
    low_mantle = _layer_mass_misses(r, np.where(core, 1.0, 0.995) * rho, m, cmb_mass)
    assert low_core['core'] == pytest.approx(5e-3, rel=0.05)
    assert low_mantle['mantle'] == pytest.approx(5e-3, rel=0.05)

    m0 = m[~core][0]
    shells = (r**3 - r[~core][0] ** 3) / (r[-1] ** 3 - r[~core][0] ** 3)
    node = np.arange(len(r))
    nan_mantle = _layer_mass_misses(r, np.where(node == 120, np.nan, rho), m, cmb_mass)
    assert not _all_below(nan_mantle, PROFILE_MASS_TOL)
    for empty_layer_cmb_mass in (0.0, m[-1]):  # no core, no mantle
        misses = _layer_mass_misses(r, rho, m, empty_layer_cmb_mass)
        assert misses == {'core': np.inf, 'mantle': np.inf}

    for layer, wrong_m in (
        ('core', np.where(node == 40, 0.0, m)),
        ('mantle', np.where(node == 120, m[119], m)),
        ('mantle', np.where(core, m, m - (m0 - cmb_mass))),  # no mantle in the boundary cell
        ('mantle', np.where(core, m, m0 + shells * (m[-1] - m0))),  # shells of one density
        # a last node 1 % too heavy, and a mantle mass that is negative, zero or not finite
        *(
            ('mantle', np.where(node == 149, end, m))
            for end in (1.01 * m[-1], 0.0, cmb_mass, np.inf, np.nan)
        ),
    ):
        assert _layer_mass_misses(r, rho, wrong_m, cmb_mass)[layer] > 2 * PROFILE_MASS_TOL
