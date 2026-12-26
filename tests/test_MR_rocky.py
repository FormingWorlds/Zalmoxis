"""Smoke test for the rocky-planet code path at 1 M_earth.

One test, one solve: cross-verifies both the mass-radius relation
against Zeng+2019 and the density profile against Seager+2007 from
a single 1-M_earth rocky Seager solve. The Zeng and Seager checks
share identical solver state so they live in one test to avoid
re-paying the solve cost.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import interp1d

from tools.setup.setup_tests import (
    load_model_output,
    load_profile_output,
    load_Seager_data,
    load_zeng_curve,
)


@pytest.mark.smoke
@pytest.mark.timeout(3000)
def test_rocky_1Mearth_vs_zeng_and_seager(cached_solver):
    """Rocky 1 M_earth Seager: R(M) within 3 % of Zeng+2019 AND rho(r) within 10 % of Seager+2007."""
    mass = 1
    # cmf=0.325, immf=0 matches the rocky-branch hardcoded composition in
    # ``run_zalmoxis_rocky_water`` and the cache key used by
    # ``test_analytic_MR``; one cached solve serves both files.
    output_file, profile_output_file = cached_solver(mass, 'rocky', cmf=0.325, immf=0)

    model_mass, model_radius = load_model_output(output_file)
    zeng_masses, zeng_radii = load_zeng_curve('massradiusEarthlikeRocky.txt')
    zeng_radius_interp = 10 ** np.interp(
        np.log10(model_mass), np.log10(zeng_masses), np.log10(zeng_radii)
    )
    assert np.isclose(model_radius, zeng_radius_interp, rtol=0.03), (
        f'rocky planet mass {model_mass} Earth masses: '
        f'model radius = {model_radius}, '
        f'Zeng radius = {zeng_radius_interp} (within 3 %)'
    )

    data_by_mass = load_Seager_data('radiusdensitySeagerEarthbymass.txt')
    seager_radii = np.array(data_by_mass[mass]['radius'])
    seager_densities = np.array(data_by_mass[mass]['density'])
    sorted_indices = np.argsort(seager_radii)
    seager_radii = seager_radii[sorted_indices]
    seager_densities = seager_densities[sorted_indices]

    model_radii, model_densities = load_profile_output(profile_output_file)
    model_radii = np.array(model_radii) / 1e3  # m -> km
    model_densities = np.array(model_densities)

    interp_func = interp1d(
        seager_radii, seager_densities, bounds_error=False, fill_value='extrapolate'
    )
    seager_density_interp = interp_func(model_radii)

    assert model_densities.shape == model_radii.shape
    assert np.all(np.isfinite(model_densities) & (model_densities > 100.0)), (
        'invalid rocky density in kg/m³'
    )
    # Exclude three nodes either side of the jump index to avoid interpolation across the CMB.
    jumps = np.flatnonzero(np.abs(np.diff(model_densities)) > 2000)
    assert jumps.size == 1, 'expected one core-mantle density jump'
    mask = np.abs(np.arange(model_densities.size) - jumps[0]) > 3
    assert np.count_nonzero(~mask) == 7
    assert mask[: jumps[0]].any() and mask[jumps[0] + 1 :].any(), 'missing side of the CMB'

    assert np.allclose(
        model_densities[mask], seager_density_interp[mask], rtol=0.10, atol=300
    ), (
        f'Density profile for rocky config at {mass} M_earth deviates too much '
        f'from Seager+2007 reference (ignoring CMB discontinuity).'
    )
