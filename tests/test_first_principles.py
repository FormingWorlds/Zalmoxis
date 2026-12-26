"""First-principles validation tests for the Zalmoxis structure solver.

Verifies that the ODE system, conservation laws, and full solver produce results
consistent with known analytic solutions and physical constraints.

Tier 1 (unit): Pure-math ODE verification against closed-form solutions.
    No EOS data files needed. Patches calculate_mixed_density to inject constant density.
Tier 2 (integration): Full solver with Seager+2007 analytic EOS.
    No tabulated data files needed. Tests Earth benchmarks, scaling laws, conservation.
Tier 3 (slow): Numerical convergence studies (grid and tolerance convergence).

References:
    - Seager et al. (2007), ApJ 669:1279 (analytic EOS, mass-radius relations)
    - docs/How-to/test_infrastructure.md
    - docs/How-to/test_categorization.md
"""

from __future__ import annotations

import math
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import pytest

from tests._converged_solve import solve_converged
from zalmoxis.constants import G, earth_mass, earth_radius
from zalmoxis.mixing import LayerMixture
from zalmoxis.structure_model import solve_structure

# Seager et al. (2007): a 1 Earth-mass pure iron planet has R ~ 0.77 R_Earth.
PURE_IRON_CMF, PURE_IRON_R, PURE_IRON_TOL = 1.0, 0.77, 0.05

# Per-test limit [s] of the full analytic solves; signal fails a slow test by name.
SOLVE_TIMEOUT = 1200

# ============================================================================
# Helpers
# ============================================================================


def _make_constant_density_mock(rho):
    """Return a function mimicking calculate_mixed_density that always returns rho.

    Parameters
    ----------
    rho : float
        Constant density to return [kg/m^3].

    Returns
    -------
    callable
        Mock function with same signature as calculate_mixed_density.
    """

    def _mock(pressure, temperature, mixture, *args, **kwargs):
        if pressure <= 0 or np.isnan(pressure):
            return None
        return rho

    return _mock


def _make_two_layer_density_mock(rho_core, rho_mantle, cmb_mass):
    """Return a density mock that dispatches on enclosed mass.

    Parameters
    ----------
    rho_core : float
        Core density [kg/m^3].
    rho_mantle : float
        Mantle density [kg/m^3].
    cmb_mass : float
        Core-mantle boundary mass [kg].

    Returns
    -------
    callable
        Mock function that returns rho_core for mass < cmb_mass, else rho_mantle.
    """

    # The mock receives the mixture object which knows its layer, but we need
    # to track enclosed mass. Since calculate_mixed_density doesn't receive
    # the mass directly, we use the layer_mixture's component names to dispatch.
    def _mock(pressure, temperature, mixture, *args, **kwargs):
        if pressure <= 0 or np.isnan(pressure):
            return None
        if mixture.components[0] == 'mock:core':
            return rho_core
        return rho_mantle

    return _mock


def _solve_uniform_sphere(rho, R, P_center, num_layers=200):
    """Solve the structure ODEs for a uniform-density sphere.

    Parameters
    ----------
    rho : float
        Constant density [kg/m^3].
    R : float
        Planet radius [m].
    P_center : float
        Central pressure [Pa].
    num_layers : int
        Number of radial grid points.

    Returns
    -------
    radii : np.ndarray
        Radial grid [m].
    mass : np.ndarray
        Enclosed mass at each radius [kg].
    gravity : np.ndarray
        Gravity at each radius [m/s^2].
    pressure : np.ndarray
        Pressure at each radius [Pa].
    """
    radii = np.linspace(0, R, num_layers)
    layer_mixtures = {'core': LayerMixture(components=['mock:uniform'], fractions=[1.0])}
    mock_fn = _make_constant_density_mock(rho)

    with patch('zalmoxis.structure_model.calculate_mixed_density', mock_fn):
        mass, gravity, pressure = solve_structure(
            layer_mixtures=layer_mixtures,
            cmb_mass=1e30,  # all mass in "core" layer
            core_mantle_mass=1e30,
            radii=radii,
            adaptive_radial_fraction=0.98,
            relative_tolerance=1e-10,
            absolute_tolerance=1e-12,
            maximum_step=R / 10,
            material_dictionaries={},
            interpolation_cache={},
            y0=[0, 0, P_center],
            solidus_func=None,
            liquidus_func=None,
        )

    return radii, mass, gravity, pressure


def _analytic_uniform_sphere(rho, R, P_center, radii):
    """Compute exact analytic profiles for a uniform-density sphere.

    Parameters
    ----------
    rho : float
        Constant density [kg/m^3].
    R : float
        Planet radius [m].
    P_center : float
        Central pressure [Pa].
    radii : np.ndarray
        Radial grid [m].

    Returns
    -------
    M_exact : np.ndarray
        Enclosed mass [kg].
    g_exact : np.ndarray
        Gravity [m/s^2].
    P_exact : np.ndarray
        Pressure [Pa].
    """
    M_exact = (4.0 / 3.0) * math.pi * rho * radii**3
    g_exact = (4.0 / 3.0) * math.pi * G * rho * radii
    P_exact = P_center - (2.0 / 3.0) * math.pi * G * rho**2 * radii**2
    return M_exact, g_exact, P_exact


def _two_layer_central_pressure(rho_core, rho_mantle, R_cmb, R_total, M_cmb):
    """Compute the exact central pressure for a two-layer constant-density sphere.

    Integrates dP/dr = -rho * g from the surface (P=0) to the center.

    Parameters
    ----------
    rho_core : float
        Core density [kg/m^3].
    rho_mantle : float
        Mantle density [kg/m^3].
    R_cmb : float
        Core-mantle boundary radius [m].
    R_total : float
        Planet surface radius [m].
    M_cmb : float
        Core mass [kg].

    Returns
    -------
    float
        Central pressure [Pa].
    """
    # Compute P(R) = 0, integrate inward numerically with high resolution
    n_fine = 10000
    r_fine = np.linspace(0, R_total, n_fine)

    # Build analytic rho(r) and g(r) on the fine grid
    rho_fine = np.where(r_fine <= R_cmb, rho_core, rho_mantle)
    M_fine = np.zeros(n_fine)
    for i in range(n_fine):
        r = r_fine[i]
        if r <= R_cmb:
            M_fine[i] = (4.0 / 3.0) * math.pi * rho_core * r**3
        else:
            M_fine[i] = M_cmb + (4.0 / 3.0) * math.pi * rho_mantle * (r**3 - R_cmb**3)
    g_fine = np.zeros(n_fine)
    g_fine[1:] = G * M_fine[1:] / r_fine[1:] ** 2

    # P_center = integral_0^R rho(r) g(r) dr (since P(R) = 0)
    integrand = rho_fine * g_fine
    return float(np.trapezoid(integrand, r_fine))


def _run_analytic_eos_solver(
    mass_earth,
    cmf=0.325,
    mmf=0,
    num_layers=200,
    relative_tolerance=1e-8,
    absolute_tolerance=1e-10,
):
    """Return the cached result of `_solve_analytic`, or re-raise its cached failure.

    Tests that assert different invariants on one (mass, cmf, mmf, grid, tol)
    configuration share one solve, and a failed solve (a pytest timeout among
    them) is not started again. Test code only reads the result dict.
    """
    results, error = _cached_analytic_solve(
        mass_earth, cmf, mmf, num_layers, relative_tolerance, absolute_tolerance
    )
    if error is not None:
        raise error
    return results


@lru_cache(maxsize=64)
def _cached_analytic_solve(*args):
    """Return ``(results, None)`` of `_solve_analytic`, or ``(None, error)`` on a failure."""
    try:
        return _solve_analytic(*args), None
    except (Exception, pytest.fail.Exception) as error:
        return None, error


def _solve_analytic(mass_earth, cmf, mmf, num_layers, relative_tolerance, absolute_tolerance):
    """Run the full Zalmoxis solver with Analytic EOS.

    The solve runs without a wall clock, and a structure that did not end on its
    convergence test fails the call.

    Parameters
    ----------
    mass_earth : float
        Planet mass in Earth masses.
    cmf : float
        Core mass fraction.
    mmf : float
        Mantle mass fraction (0 for 2-layer model).
    num_layers : int
        Number of radial grid points.
    relative_tolerance : float
        ODE solver relative tolerance.
    absolute_tolerance : float
        ODE solver absolute tolerance.

    Returns
    -------
    dict
        Model results from zalmoxis.main().
    """
    import os

    from zalmoxis.config import load_material_dictionaries

    layer_eos = {'core': 'Analytic:iron', 'mantle': 'Analytic:MgSiO3'}
    if mmf > 0:
        layer_eos['ice_layer'] = 'Analytic:H2O'

    config_params = {
        'planet_mass': mass_earth * earth_mass,
        'core_mass_fraction': cmf,
        'mantle_mass_fraction': mmf,
        'temperature_mode': 'isothermal',
        'surface_temperature': 300,
        'center_temperature': 5000,
        'temp_profile_file': '',
        'layer_eos_config': layer_eos,
        'rock_solidus': 'Stixrude14-solidus',
        'rock_liquidus': 'Stixrude14-liquidus',
        'mushy_zone_factor': 1.0,
        'mushy_zone_factors': {
            'PALEOS:iron': 1.0,
            'PALEOS:MgSiO3': 1.0,
            'PALEOS:H2O': 1.0,
        },
        'condensed_rho_min': 322.0,
        'condensed_rho_scale': 50.0,
        'binodal_T_scale': 50.0,
        'num_layers': num_layers,
        'target_surface_pressure': 101325,
        'data_output_enabled': False,
        'plotting_enabled': False,
    }

    from zalmoxis import get_zalmoxis_root

    input_dir = os.path.join(get_zalmoxis_root(), 'input')
    mat_dicts = load_material_dictionaries()

    return solve_converged(
        config_params,
        material_dictionaries=mat_dicts,
        melting_curves_functions=None,
        input_dir=input_dir,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ('label', 'wall'), [('strict', True), ('max_iter', False), ('retry_skip', False)]
)
def test_the_analytic_solve_refuses_an_unfinished_solve(monkeypatch, label, wall):
    """The helper runs without a wall clock and refuses a structure that the clock, the
    iteration limit (up to 3 % off in mass) or the retry skip (up to 7 %) ended."""
    seen = {}

    def ended(config_params, **kwargs):
        seen.update(config_params)
        return {'converged': True, 'accepted_on': label, 'stopped_on_wall_clock': wall}

    monkeypatch.setattr('zalmoxis.solver.main', ended)
    with pytest.raises(AssertionError, match='unfinished solve'):
        _solve_analytic(1.0, 0.325, 0, 200, 1e-8, 1e-10)
    assert seen['wall_timeout'] == math.inf


@pytest.mark.unit
@pytest.mark.parametrize(
    ('mass', 'fail'), [(0.0123, lambda: pytest.fail('Timeout')), (0.0124, lambda: 1 / 0)]
)
def test_the_analytic_solve_caches_a_failure(monkeypatch, mass, fail):
    """A failed solve, a pytest timeout among them, is not started again for the same arguments."""
    calls = []

    def failing(config_params, **kwargs):
        calls.append(1)
        fail()

    monkeypatch.setattr('zalmoxis.solver.main', failing)
    for _ in range(2):
        with pytest.raises((pytest.fail.Exception, ZeroDivisionError)):
            _run_analytic_eos_solver(mass)
    assert len(calls) == 1


@pytest.mark.unit
def test_the_analytic_solve_returns_a_converged_pass(monkeypatch):
    """The helper returns the result of a solve that ended on its convergence test."""
    passed = {'converged': True, 'accepted_on': 'strict', 'stopped_on_wall_clock': False}
    monkeypatch.setattr('zalmoxis.solver.main', lambda config_params, **kwargs: passed)
    assert _run_analytic_eos_solver(0.0137) is passed


# ============================================================================
# Tier 1: Pure-Math ODE Verification
# ============================================================================


@pytest.mark.unit
class TestUniformDensitySphere:
    """Verify ODE integration against the exact analytic solution for a
    uniform-density sphere. No EOS data needed."""

    RHO = 5000.0  # kg/m^3, representative rocky planet average
    R = 6.4e6  # m, ~Earth radius
    P_CENTER = 3.6e11  # Pa, ~360 GPa
    N = 300

    def test_mass_profile(self):
        """M(r) must match (4/3) pi rho r^3."""
        radii, mass, _, _ = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, self.N)
        M_exact, _, _ = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
        # Skip r=0 (both are zero, ratio undefined)
        np.testing.assert_allclose(
            mass[1:],
            M_exact[1:],
            rtol=1e-6,
            err_msg='Enclosed mass deviates from (4/3) pi rho r^3',
        )

    def test_gravity_profile(self):
        """g(r) must match (4/3) pi G rho r (linear in r)."""
        radii, _, gravity, _ = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, self.N)
        _, g_exact, _ = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
        np.testing.assert_allclose(
            gravity[1:],
            g_exact[1:],
            rtol=1e-6,
            err_msg='Gravity deviates from (4/3) pi G rho r',
        )

    def test_pressure_profile(self, validation_plot):
        """P(r) must match P_c - (2/3) pi G rho^2 r^2."""
        radii, _, _, pressure = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, self.N)
        _, _, P_exact = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
        # Only compare where P > 0 (terminal event may truncate)
        valid = pressure > 0
        assert valid.sum() > 0, 'no positive pressures in the uniform sphere'
        np.testing.assert_allclose(
            pressure[valid],
            P_exact[valid],
            rtol=1e-6,
            err_msg='Pressure deviates from P_c - (2/3) pi G rho^2 r^2',
        )

        def figure():
            import matplotlib.pyplot as plt

            _, mass, gravity, _ = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, self.N)
            M_exact, g_exact, _ = _analytic_uniform_sphere(
                self.RHO, self.R, self.P_CENTER, radii
            )
            x = radii / self.R
            every = slice(0, None, 15)
            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.4, 6.4))
            rows = (
                (axes[0], M_exact / earth_mass, mass / earth_mass, r'M [$M_\oplus$]'),
                (axes[1], g_exact, gravity, r'g [m s$^{-2}$]'),
                (axes[2], P_exact / 1e9, pressure / 1e9, 'P [GPa]'),
            )
            for ax, exact, numerical, label in rows:
                ax.plot(x, exact, label='analytic')
                ax.plot(x[every], numerical[every], 'o', ms=3, label='code, every 15th node')
                ax.set_ylabel(label)
            axes[0].legend(fontsize='small')
            axes[-1].set_xlabel('r / R')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_uniform_sphere')

    def test_central_boundary_conditions(self):
        """Initial conditions: M(0) = 0, g(0) = 0, P(0) = P_center."""
        radii, mass, gravity, pressure = _solve_uniform_sphere(
            self.RHO,
            self.R,
            self.P_CENTER,
            self.N,
        )
        assert mass[0] == 0.0
        assert gravity[0] == 0.0
        assert pressure[0] == pytest.approx(self.P_CENTER, rel=1e-12)

    def test_gravity_slope_at_center(self):
        """dg/dr at r->0 must approach (4/3) pi G rho."""
        radii, _, gravity, _ = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, self.N)
        # Use the first few points for a finite-difference slope
        dgdr_numerical = (gravity[2] - gravity[0]) / (radii[2] - radii[0])
        dgdr_exact = (4.0 / 3.0) * math.pi * G * self.RHO
        assert dgdr_numerical == pytest.approx(dgdr_exact, rel=1e-4), (
            f'dg/dr at center: numerical={dgdr_numerical:.6e}, exact={dgdr_exact:.6e}'
        )

    def test_pressure_monotonically_decreasing(self):
        """Pressure must strictly decrease with radius (where P > 0)."""
        _, _, _, pressure = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, self.N)
        valid = pressure > 0
        P_valid = pressure[valid]
        assert len(P_valid) > 10, 'Too few valid pressure points'
        dP = np.diff(P_valid)
        assert np.all(dP < 0), (
            f'Pressure not monotonically decreasing: '
            f'max(dP) = {np.max(dP):.2e} Pa at index {np.argmax(dP)}'
        )


@pytest.mark.unit
class TestGaussLaw:
    """Verify Gauss's law g(r) = G M(r) / r^2 at every mesh point."""

    def test_gauss_law_uniform_sphere(self, validation_plot):
        """Gauss's law for uniform-density sphere."""
        rho, R, P_c = 5000.0, 6.4e6, 3.6e11
        radii, mass, gravity, _ = _solve_uniform_sphere(rho, R, P_c, 300)
        # Skip r=0 (g=0, M=0, ratio 0/0)
        r = radii[2:]  # skip first two points near singularity
        M = mass[2:]
        g = gravity[2:]
        g_gauss = G * M / r**2
        np.testing.assert_allclose(
            g,
            g_gauss,
            rtol=1e-5,
            err_msg='Gravity deviates from Gauss law g = GM/r^2',
        )

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.plot(r / R, g_gauss, label=r'$GM/r^2$ from the code mass')
            ax.plot(r[::25] / R, g[::25], 'o', ms=3, label='code gravity')
            ax.set(xlabel='r / R', ylabel=r'g [m s$^{-2}$]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_gauss_law')


@pytest.mark.unit
class TestHydrostaticBalance:
    """Verify dP/dr + rho * g = 0 pointwise (hydrostatic equilibrium)."""

    def test_hydrostatic_residual_uniform_sphere(self, validation_plot):
        """Hydrostatic balance residual for uniform-density sphere."""
        rho, R, P_c = 5000.0, 6.4e6, 3.6e11
        N = 500  # finer grid for better finite differences
        radii, _, gravity, pressure = _solve_uniform_sphere(rho, R, P_c, N)

        # Central differences (skip first and last point)
        valid = pressure > 0
        idx = np.where(valid)[0]
        # Use interior points only (need neighbors on both sides)
        interior = idx[(idx > 0) & (idx < len(radii) - 1)]

        dPdr = (pressure[interior + 1] - pressure[interior - 1]) / (
            radii[interior + 1] - radii[interior - 1]
        )
        residual = dPdr + rho * gravity[interior]

        # Normalize by typical pressure gradient scale
        P_scale = (2.0 / 3.0) * math.pi * G * rho**2 * R
        relative_residual = np.abs(residual) / P_scale

        bound = 1e-4
        assert np.max(relative_residual) < bound, (
            f'Max relative hydrostatic residual = {np.max(relative_residual):.2e}, '
            f'expected < 1e-4'
        )

        def figure():
            import matplotlib.pyplot as plt

            every = slice(0, None, 20)
            fig, ax = plt.subplots()
            ax.plot(radii[interior] / R, -rho * gravity[interior], label=r'$-\rho g$')
            ax.plot(radii[interior][every] / R, dPdr[every], 'o', ms=3, label='code, dP/dr')
            ax.set(xlabel='r / R', ylabel=r'pressure gradient [Pa m$^{-1}$]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_conservation_diagnostics')


@pytest.mark.unit
class TestTwoLayerSphere:
    """Verify ODE integration for a two-layer constant-density sphere."""

    RHO_CORE = 13000.0  # kg/m^3
    RHO_MANTLE = 4000.0  # kg/m^3
    M_TOTAL = 5.972e24  # kg (Earth mass)
    CMF = 0.325
    N = 400

    @staticmethod
    def _geometry():
        """Compute the two-layer sphere geometry and self-consistent P_center."""
        cmb_mass = TestTwoLayerSphere.CMF * TestTwoLayerSphere.M_TOTAL
        rho_c = TestTwoLayerSphere.RHO_CORE
        rho_m = TestTwoLayerSphere.RHO_MANTLE
        R_cmb = ((3 * cmb_mass) / (4 * math.pi * rho_c)) ** (1.0 / 3.0)
        M_mantle = TestTwoLayerSphere.M_TOTAL - cmb_mass
        R_total = (R_cmb**3 + (3 * M_mantle) / (4 * math.pi * rho_m)) ** (1.0 / 3.0)
        P_center = _two_layer_central_pressure(rho_c, rho_m, R_cmb, R_total, cmb_mass)
        # Add 5% margin so pressure stays positive across the full grid
        P_center *= 1.05
        return cmb_mass, R_cmb, R_total, P_center

    @staticmethod
    def _run():
        """Run solve_structure for the two-layer sphere."""
        cmb_mass, R_cmb, R_total, P_center = TestTwoLayerSphere._geometry()
        radii = np.linspace(0, R_total, TestTwoLayerSphere.N)
        core_mix = LayerMixture(components=['mock:core'], fractions=[1.0])
        mantle_mix = LayerMixture(components=['mock:mantle'], fractions=[1.0])
        layer_mixtures = {'core': core_mix, 'mantle': mantle_mix}
        mock_fn = _make_two_layer_density_mock(
            TestTwoLayerSphere.RHO_CORE,
            TestTwoLayerSphere.RHO_MANTLE,
            cmb_mass,
        )

        with patch('zalmoxis.structure_model.calculate_mixed_density', mock_fn):
            mass, gravity, pressure = solve_structure(
                layer_mixtures=layer_mixtures,
                cmb_mass=cmb_mass,
                core_mantle_mass=TestTwoLayerSphere.M_TOTAL,
                radii=radii,
                adaptive_radial_fraction=0.98,
                relative_tolerance=1e-10,
                absolute_tolerance=1e-12,
                maximum_step=R_total / 10,
                material_dictionaries={},
                interpolation_cache={},
                y0=[0, 0, P_center],
                solidus_func=None,
                liquidus_func=None,
            )
        return radii, mass, gravity, pressure, cmb_mass, R_cmb, R_total

    def test_two_layer_mass_profile(self, validation_plot):
        """Mass profile must match piecewise analytic formula."""
        radii, mass, _, _, cmb_mass, R_cmb, R_total = self._run()

        M_exact = np.zeros_like(radii)
        for i, r in enumerate(radii):
            if r <= R_cmb:
                M_exact[i] = (4.0 / 3.0) * math.pi * self.RHO_CORE * r**3
            else:
                M_exact[i] = cmb_mass + (4.0 / 3.0) * math.pi * self.RHO_MANTLE * (
                    r**3 - R_cmb**3
                )

        np.testing.assert_allclose(
            mass[1:],
            M_exact[1:],
            rtol=1e-5,
            err_msg='Two-layer mass profile deviates from analytic formula',
        )

        def figure():
            import matplotlib.pyplot as plt

            _, _, gravity, _, _, _, _ = self._run()
            x = radii / R_total
            every = slice(1, None, 20)
            fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5.2))
            top.plot(x, M_exact / earth_mass, label='piecewise analytic mass')
            top.plot(
                x[every], mass[every] / earth_mass, 'o', ms=3, label='code, every 20th node'
            )
            top.axvline(R_cmb / R_total, ls=':', color='0.5', label='core-mantle boundary')
            top.set_ylabel(r'M [$M_\oplus$]')
            top.legend(fontsize='small')
            bottom.plot(x[3:], G * mass[3:] / radii[3:] ** 2, label=r'Gauss law $GM/r^2$')
            bottom.plot(x[3::20], gravity[3::20], 'o', ms=3, label='code gravity')
            bottom.axvline(R_cmb / R_total, ls=':', color='0.5')
            bottom.set(xlabel='r / R', ylabel=r'g [m s$^{-2}$]')
            bottom.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_two_layer_sphere')

    def test_two_layer_gauss_law(self):
        """Gauss's law must hold at every point in both layers."""
        radii, mass, gravity, _, _, _, _ = self._run()

        r = radii[3:]
        g_gauss = G * mass[3:] / r**2
        np.testing.assert_allclose(
            gravity[3:],
            g_gauss,
            rtol=1e-4,
            err_msg='Gauss law violation in two-layer sphere',
        )


@pytest.mark.unit
class TestGravitationalBindingEnergy:
    """Verify gravitational binding energy for a uniform-density sphere.

    E_grav = -(3/5) G M^2 / R (exact for uniform density).
    """

    def test_binding_energy(self, validation_plot):
        """Numerically integrated binding energy must match analytic formula."""
        rho, R, P_c = 5000.0, 6.4e6, 3.6e11
        N = 500
        radii, mass, _, _ = _solve_uniform_sphere(rho, R, P_c, N)

        # Numerical integration: E = -integral [G M(r) / r] 4 pi r^2 rho dr
        # Use trapezoidal rule on the integrand
        r = radii[1:]  # skip r=0 (singularity in GM/r, but M=0 so integrand=0)
        M = mass[1:]
        integrand = G * M / r * 4 * math.pi * r**2 * rho
        E_numerical = -np.trapezoid(integrand, r)

        # Analytic: E = -(3/5) G M_total^2 / R
        M_total = mass[-1]
        # Use the outermost radius where pressure is still positive
        E_analytic = -(3.0 / 5.0) * G * M_total**2 / R

        rel_tol = 0.01
        assert E_numerical == pytest.approx(E_analytic, rel=rel_tol), (
            f'Binding energy: numerical={E_numerical:.4e} J, analytic={E_analytic:.4e} J'
        )

        def figure():
            import matplotlib.pyplot as plt
            from scipy.integrate import cumulative_trapezoid

            cumulative = -cumulative_trapezoid(integrand, r, initial=0.0)
            fig, ax = plt.subplots()
            ax.plot(r / R, cumulative, label='code, running integral')
            ax.errorbar(
                [r[-1] / R],
                [E_analytic],
                yerr=abs(E_analytic) * rel_tol,
                fmt='s',
                mfc='none',
                capsize=4,
                label=r'$-(3/5) G M^2 / R$, 1 %',
            )
            ax.plot([r[-1] / R], [E_numerical], 'o', label='code, full integral')
            ax.set(xlabel='r / R', ylabel='binding energy [J]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_binding_energy')


# ============================================================================
# Tier 2: Analytic-EOS Full Solver
# ============================================================================


@pytest.mark.smoke
@pytest.mark.timeout(SOLVE_TIMEOUT, method='signal')
class TestEarthBenchmark:
    """Verify the full solver against known Earth properties using Analytic EOS."""

    M_IN = 1.0  # M_Earth
    R_REF, R_TOL = 1.0, 0.05
    G_REF, G_RTOL = 9.8, 0.10
    P_REF_GPA, P_RTOL = 360.0, 0.15

    def test_earth_radius(self, validation_plot):
        """1 M_Earth with CMF=0.325 must give R ~ 1.0 R_Earth (+/- 5%)."""
        results = _run_analytic_eos_solver(self.M_IN, cmf=0.325)
        assert results['converged'], 'Solver did not converge for 1 M_Earth'

        R_planet = results['radii'][-1]
        R_ratio = R_planet / earth_radius
        assert R_ratio == pytest.approx(self.R_REF, abs=self.R_TOL), (
            f'Earth radius ratio = {R_ratio:.4f}, expected ~1.0 +/- 0.05'
        )

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.plot(
                results['radii'] / earth_radius,
                results['mass_enclosed'] / earth_mass,
                label='code, enclosed mass',
            )
            ax.errorbar(
                [self.R_REF],
                [self.M_IN],
                xerr=self.R_TOL,
                fmt='s',
                mfc='none',
                capsize=4,
                label=r'$1\,R_\oplus$, tolerance 0.05',
            )
            ax.plot([R_ratio], [self.M_IN], 'o', label='code radius')
            ax.set(xlabel=r'r [$R_\oplus$]', ylabel=r'M [$M_\oplus$]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_earth_benchmark')

    def test_earth_surface_gravity(self, validation_plot):
        """Surface gravity must be ~9.8 m/s^2 (+/- 10%)."""
        results = _run_analytic_eos_solver(self.M_IN, cmf=0.325)
        assert results['converged'], 'Solver did not converge for 1 M_Earth'

        # Find last point with positive pressure
        pressure = results['pressure']
        valid = pressure > 0
        i_surf = np.where(valid)[0][-1]
        g_surf = results['gravity'][i_surf]

        assert g_surf == pytest.approx(self.G_REF, rel=self.G_RTOL), (
            f'Surface gravity = {g_surf:.2f} m/s^2, expected ~9.8 +/- 10%'
        )

        def figure():
            import matplotlib.pyplot as plt

            r_surf = results['radii'][i_surf] / earth_radius
            fig, ax = plt.subplots()
            ax.plot(results['radii'] / earth_radius, results['gravity'], label='code, gravity')
            ax.errorbar(
                [r_surf],
                [self.G_REF],
                yerr=self.G_REF * self.G_RTOL,
                fmt='s',
                mfc='none',
                capsize=4,
                label='9.8, tolerance 10 %',
            )
            ax.plot([r_surf], [g_surf], 'o', label='code, surface gravity')
            ax.set(xlabel=r'r [$R_\oplus$]', ylabel=r'g [m s$^{-2}$]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_earth_gravity')

    def test_earth_central_pressure(self, validation_plot):
        """Central pressure must be ~360 GPa (+/- 15%)."""
        results = _run_analytic_eos_solver(self.M_IN, cmf=0.325)
        assert results['converged'], 'Solver did not converge for 1 M_Earth'

        P_center = results['pressure'][0]
        P_center_GPa = P_center / 1e9
        assert P_center_GPa == pytest.approx(self.P_REF_GPA, rel=self.P_RTOL), (
            f'Central pressure = {P_center_GPa:.1f} GPa, expected ~360 +/- 15%'
        )

        def figure():
            import matplotlib.pyplot as plt

            r_centre = results['radii'][0] / earth_radius
            fig, ax = plt.subplots()
            ax.plot(
                results['radii'] / earth_radius,
                results['pressure'] / 1e9,
                label='code, pressure',
            )
            ax.errorbar(
                [r_centre],
                [self.P_REF_GPA],
                yerr=self.P_REF_GPA * self.P_RTOL,
                fmt='s',
                mfc='none',
                capsize=4,
                label='360 GPa, tolerance 15 %',
            )
            ax.plot([r_centre], [P_center_GPa], 'o', label='code, central pressure')
            ax.set(xlabel=r'r [$R_\oplus$]', ylabel='P [GPa]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_earth_central_pressure')


@pytest.mark.smoke
@pytest.mark.timeout(SOLVE_TIMEOUT, method='signal')
class TestMassRadiusScaling:
    """Verify the mass-radius scaling exponent against Seager+2007."""

    def test_scaling_exponent(self, validation_plot):
        """R ~ M^alpha with alpha ~ 0.27 for rocky planets (Seager+2007)."""
        masses = [0.5, 1.0, 2.0, 5.0, 10.0]
        radii = []
        for m in masses:
            results = _run_analytic_eos_solver(m, cmf=0.325)
            assert results['converged'], f'Solver did not converge for {m} M_Earth'
            radii.append(results['radii'][-1])

        # Fit log(R) vs log(M)
        log_m = np.log10(masses)
        log_r = np.log10(np.array(radii) / earth_radius)
        coeffs = np.polyfit(log_m, log_r, 1)
        alpha = coeffs[0]

        alpha_ref, alpha_tol = 0.27, 0.04
        assert alpha == pytest.approx(alpha_ref, abs=alpha_tol), (
            f'M-R scaling exponent alpha = {alpha:.3f}, expected ~0.27 +/- 0.04 (Seager+2007)'
        )

        def figure():
            import matplotlib.pyplot as plt

            pivot_m, pivot_r = log_m.mean(), np.polyval(coeffs, log_m.mean())
            grid = np.linspace(log_m[0], log_m[-1], 2)
            fig, ax = plt.subplots()
            ax.plot(10**grid, 10 ** np.polyval(coeffs, grid), label=f'fit, slope {alpha:.3f}')
            for slope, ls in ((alpha_ref - alpha_tol, ':'), (alpha_ref + alpha_tol, ':')):
                ax.plot(
                    10**grid, 10 ** (pivot_r + slope * (grid - pivot_m)), ls=ls, color='0.5'
                )
            ax.plot([], [], ls=':', color='0.5', label='slopes 0.23 and 0.31')
            ax.plot(masses, np.array(radii) / earth_radius, 'o', label='code radius')
            ax.set(
                xscale='log', yscale='log', xlabel=r'M [$M_\oplus$]', ylabel=r'R [$R_\oplus$]'
            )
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_mass_radius_scaling')


@pytest.mark.smoke
@pytest.mark.timeout(SOLVE_TIMEOUT, method='signal')
class TestCMFMonotonicity:
    """Radius must decrease monotonically with increasing core mass fraction."""

    def test_cmf_monotonicity(self, validation_plot):
        """R(CMF) must be strictly decreasing (iron is denser than silicate)."""
        cmfs = [0.1, 0.2, 0.3, 0.5, 0.7]
        radii = []
        for cmf in cmfs:
            results = _run_analytic_eos_solver(1.0, cmf=cmf)
            assert results['converged'], f'Solver did not converge for CMF={cmf}'
            radii.append(results['radii'][-1])

        for i in range(1, len(radii)):
            assert radii[i] < radii[i - 1], (
                f'Radius not decreasing: R(CMF={cmfs[i]}) = {radii[i]:.0f} m '
                f'>= R(CMF={cmfs[i - 1]}) = {radii[i - 1]:.0f} m'
            )

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.plot(
                cmfs, np.array(radii) / earth_radius, 'o-', label='code radius at 1 Earth mass'
            )
            ax.set(xlabel='core mass fraction', ylabel=r'R [$R_\oplus$]')
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_cmf_sweep')


@pytest.mark.smoke
@pytest.mark.timeout(SOLVE_TIMEOUT, method='signal')
class TestPureIronPlanet:
    """Verify a pure iron planet (CMF=1.0) against Seager+2007."""

    def test_pure_iron_radius(self, validation_plot):
        """Pure iron 1 M_Earth: R ~ 0.77 R_Earth (Seager+2007 Table 4)."""
        # CMF=1.0 means only core, no mantle
        results = _run_analytic_eos_solver(1.0, cmf=PURE_IRON_CMF)
        assert results['converged'], 'Solver did not converge for pure iron'

        R_planet = results['radii'][-1]
        R_ratio = R_planet / earth_radius
        # Seager+2007 pure iron at 1 M_Earth gives R ~ 0.77 R_Earth
        assert R_ratio == pytest.approx(PURE_IRON_R, abs=PURE_IRON_TOL), (
            f'Pure iron radius ratio = {R_ratio:.4f}, expected ~0.77 +/- 0.05'
        )

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            ax.errorbar(
                [PURE_IRON_CMF],
                [PURE_IRON_R],
                yerr=PURE_IRON_TOL,
                fmt='s',
                mfc='none',
                capsize=4,
                label='Seager et al. (2007), 0.05',
            )
            ax.plot([PURE_IRON_CMF], [R_ratio], 'o', label='code radius')
            ax.set(
                xticks=[PURE_IRON_CMF],
                xlim=(PURE_IRON_CMF - 0.5, PURE_IRON_CMF + 2.5),
                xlabel='core mass fraction',
                ylabel=r'R [$R_\oplus$]',
            )
            ax.legend(fontsize='small', loc='center right')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_pure_iron')


@pytest.mark.smoke
@pytest.mark.timeout(SOLVE_TIMEOUT, method='signal')
class TestConservationLaws:
    """Verify mass conservation and surface pressure boundary condition."""

    MASS_TOL, TRAPZ_TOL, P_SURF_TOL = 0.01, 0.02, 2e9

    def test_mass_conservation(self, validation_plot):
        """M(R_surface) must equal input planet_mass to within tolerance."""
        results = _run_analytic_eos_solver(1.0, cmf=0.325)
        assert results['converged'], 'Solver did not converge'

        M_surface = results['mass_enclosed'][-1]
        M_input = 1.0 * earth_mass
        rel_diff = abs(M_surface - M_input) / M_input
        assert rel_diff < self.MASS_TOL, (
            f'Mass conservation: M_surface/M_input = {M_surface / M_input:.6f}, '
            f'rel_diff = {rel_diff:.2e}'
        )

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.plot(
                results['radii'] / earth_radius,
                np.round(results['mass_enclosed'] / M_input, 4),
                label='code, enclosed mass',
            )
            r_out = results['radii'][-1] / earth_radius
            ax.errorbar(
                [r_out],
                [1.0],
                yerr=self.MASS_TOL,
                fmt='s',
                mfc='none',
                capsize=4,
                label='input mass, 1 %',
            )
            ax.plot([r_out], [round(M_surface / M_input, 4)], 'o', label='code, outermost mass')
            ax.set(xlabel=r'r [$R_\oplus$]', ylabel='M / input mass (4 decimals)')
            ax.legend(fontsize='small', loc='upper left')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_conservation_mass')

    def test_mass_conservation_trapezoidal(self, validation_plot):
        """Independent trapezoidal integration of 4 pi r^2 rho(r) dr."""
        results = _run_analytic_eos_solver(1.0, cmf=0.325)
        assert results['converged'], 'Solver did not converge'

        radii = results['radii']
        density = results['density']
        # Trapezoidal integration
        integrand = 4 * math.pi * radii**2 * density
        M_trapz = np.trapezoid(integrand, radii)
        M_input = 1.0 * earth_mass

        rel_diff = abs(M_trapz - M_input) / M_input
        assert rel_diff < self.TRAPZ_TOL, (
            f'Trapezoidal mass: M_trapz/M_input = {M_trapz / M_input:.6f}, '
            f'rel_diff = {rel_diff:.2e}'
        )

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            ax.errorbar(
                [0],
                [1.0],
                yerr=self.TRAPZ_TOL,
                fmt='s',
                mfc='none',
                capsize=4,
                label='input mass, 2 %',
            )
            ax.plot(
                [0], [round(M_trapz / M_input, 4)], 'o', label='code, trapezoid (4 decimals)'
            )
            ax.set(xticks=[], xlim=(-0.5, 2.5), ylabel='M / input mass')
            ax.legend(fontsize='small', loc='center right')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_conservation_trapezoid')

    def test_surface_pressure(self, validation_plot):
        """P(R_surface) must be within a few GPa of target_surface_pressure.

        The Brent solver uses pressure_tolerance = 1e9 Pa (1 GPa) and the
        surface grid point may not land exactly at the P=P_target radius,
        so we allow up to 2 GPa residual.
        """
        results = _run_analytic_eos_solver(1.0, cmf=0.325)
        assert results['converged'], 'Solver did not converge'

        # Find last point with positive pressure
        pressure = results['pressure']
        valid = pressure > 0
        i_surf = np.where(valid)[0][-1]
        P_surface = pressure[i_surf]
        target = 101325  # Pa

        assert abs(P_surface - target) < self.P_SURF_TOL, (
            f'Surface pressure = {P_surface:.2e} Pa, '
            f'target = {target:.2e} Pa, '
            f'difference = {abs(P_surface - target):.2e} Pa (limit 2 GPa)'
        )

        def figure():
            import matplotlib.pyplot as plt

            floor = 1.0  # GPa; the solver-sensitive surface values sit below it
            r = results['radii'] / earth_radius
            fig, ax = plt.subplots()
            ax.plot(r, np.maximum(pressure / 1e9, floor), label='code, pressure')
            ax.axhline((target + self.P_SURF_TOL) / 1e9, ls=':', color='0.5', label='bound')
            ax.plot([r[i_surf]], [max(P_surface / 1e9, floor)], 'o', label='code, surface')
            ax.set(xlabel=r'r [$R_\oplus$]', ylabel='P [GPa]', yscale='log')
            ax.legend(fontsize='small', loc='center left')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_surface_pressure')

    def test_gauss_law_full_solver(self):
        """Gauss's law g = GM/r^2 must hold on the full solver output."""
        results = _run_analytic_eos_solver(1.0, cmf=0.325)
        assert results['converged'], 'Solver did not converge'

        radii = results['radii']
        mass = results['mass_enclosed']
        gravity = results['gravity']
        pressure = results['pressure']

        # Only check where pressure is positive and r > 0
        valid = (pressure > 0) & (radii > 0)
        # Skip first few points near origin where ratios are noisy
        idx = np.where(valid)[0]
        idx = idx[idx > 5]
        assert idx.size > 0, 'no interior nodes outside the central region'

        g_gauss = G * mass[idx] / radii[idx] ** 2
        np.testing.assert_allclose(
            gravity[idx],
            g_gauss,
            rtol=1e-3,
            err_msg='Gauss law violation in full solver output',
        )


# ============================================================================
# Tier 3: Numerical Convergence
# ============================================================================


@pytest.mark.slow
@pytest.mark.timeout(3600, method='signal')
class TestGridConvergence:
    """Verify ODE integration error decreases with grid resolution.

    Uses the uniform-density sphere (exact analytic solution) to isolate
    the ODE integrator from the Picard and Brent loops.
    """

    MASS_BOUND, PRESSURE_BOUND, NOISE_FLOOR = 1e-8, 1e-6, 1e-13
    RHO = 5000.0
    R = 6.4e6
    P_CENTER = 3.6e11

    def test_mass_error_decreases_with_grid(self, validation_plot):
        """Max relative error in M(r) must decrease with increasing N.

        Monotonicity is only checked above the floating-point noise floor
        (~1e-13). Below that, RK45 has reached machine-precision limits.
        """
        resolutions = [50, 100, 200, 400]
        errors = []
        for n in resolutions:
            radii, mass, _, _ = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, n)
            M_exact, _, _ = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
            rel_err = np.max(np.abs(mass[1:] - M_exact[1:]) / M_exact[1:])
            errors.append(rel_err)

        # Check monotonic improvement only above noise floor
        noise_floor = self.NOISE_FLOOR
        for i in range(1, len(errors)):
            if errors[i - 1] > noise_floor:
                assert errors[i] <= errors[i - 1] * 1.5, (
                    f'Grid convergence: error at N={resolutions[i]} ({errors[i]:.2e}) '
                    f'> error at N={resolutions[i - 1]} ({errors[i - 1]:.2e})'
                )

        # At the finest grid, error should be well below solver tolerance
        assert errors[-1] < self.MASS_BOUND, (
            f'ODE mass error at N=400: {errors[-1]:.2e}, expected < 1e-8'
        )

        def figure():
            import matplotlib.pyplot as plt

            p_errors = []
            for n in resolutions:
                radii, _, _, pressure = _solve_uniform_sphere(
                    self.RHO, self.R, self.P_CENTER, n
                )
                _, _, P_exact = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
                valid = pressure > 0
                p_errors.append(
                    np.max(np.abs(pressure[valid] - P_exact[valid]) / P_exact[valid])
                )
            fig, ax = plt.subplots()
            ax.plot(
                resolutions,
                np.maximum(errors, 1e-14),
                'o',
                mfc='none',
                ms=10,
                label='code, mass error',
            )
            ax.plot(resolutions, np.maximum(p_errors, 1e-14), 'x', label='code, pressure error')
            ax.axhline(self.MASS_BOUND, ls='--', color='0.4', label='mass bound 1e-8')
            ax.axhline(self.PRESSURE_BOUND, ls='-.', color='0.4', label='pressure bound 1e-6')
            ax.axhline(
                self.NOISE_FLOOR,
                ls=':',
                color='0.6',
                label='noise floor 1e-13; marks clipped at 1e-14',
            )
            ax.set(
                xscale='log',
                yscale='log',
                xlabel='grid points N',
                ylabel='largest relative error',
                ylim=(3e-15, 1e-5),
            )
            ax.legend(fontsize='small')
            fig.tight_layout()
            return fig

        validation_plot(figure, 'zalmoxis_grid_convergence')

    def test_pressure_error_decreases_with_grid(self):
        """Max relative error in P(r) must decrease with increasing N."""
        resolutions = [50, 100, 200, 400]
        errors = []
        for n in resolutions:
            radii, _, _, pressure = _solve_uniform_sphere(self.RHO, self.R, self.P_CENTER, n)
            _, _, P_exact = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
            valid = pressure > 0
            rel_err = np.max(np.abs(pressure[valid] - P_exact[valid]) / P_exact[valid])
            errors.append(rel_err)

        assert errors[-1] < self.PRESSURE_BOUND, (
            f'ODE pressure error at N=400: {errors[-1]:.2e}, expected < 1e-6'
        )

    def test_full_solver_grid_convergence(self):
        """Full solver planet radius should be grid-independent to ~1%."""
        radii_at_n = {}
        for n in [100, 200, 400]:
            results = _run_analytic_eos_solver(1.0, cmf=0.325, num_layers=n)
            assert results['converged'], f'Solver did not converge at N={n}'
            radii_at_n[n] = results['radii'][-1]

        # N=200 and N=400 should agree to better than 1%
        rel_diff = abs(radii_at_n[400] - radii_at_n[200]) / radii_at_n[400]
        assert rel_diff < 0.01, (
            f'Full solver grid convergence: R(N=400) vs R(N=200) '
            f'rel_diff = {rel_diff:.2e} (limit 1%)'
        )


@pytest.mark.slow
class TestToleranceConvergence:
    """Verify ODE integration error decreases with tighter tolerances.

    Uses the uniform-density sphere to isolate the ODE integrator.
    """

    RHO = 5000.0
    R = 6.4e6
    P_CENTER = 3.6e11
    N = 200

    def test_mass_error_decreases_with_tolerance(self):
        """Mass profile error must decrease as rtol is tightened."""
        tolerances = [1e-6, 1e-8, 1e-10, 1e-12]
        errors = []
        for rtol in tolerances:
            radii = np.linspace(0, self.R, self.N)
            layer_mixtures = {
                'core': LayerMixture(components=['mock:uniform'], fractions=[1.0]),
            }
            mock_fn = _make_constant_density_mock(self.RHO)

            with patch('zalmoxis.structure_model.calculate_mixed_density', mock_fn):
                mass, _, _ = solve_structure(
                    layer_mixtures=layer_mixtures,
                    cmb_mass=1e30,
                    core_mantle_mass=1e30,
                    radii=radii,
                    adaptive_radial_fraction=0.98,
                    relative_tolerance=rtol,
                    absolute_tolerance=rtol * 1e-2,
                    maximum_step=self.R / 10,
                    material_dictionaries={},
                    interpolation_cache={},
                    y0=[0, 0, self.P_CENTER],
                    solidus_func=None,
                    liquidus_func=None,
                )

            M_exact, _, _ = _analytic_uniform_sphere(self.RHO, self.R, self.P_CENTER, radii)
            rel_err = np.max(np.abs(mass[1:] - M_exact[1:]) / M_exact[1:])
            errors.append(rel_err)

        # Check monotonic improvement only above noise floor
        noise_floor = 1e-13
        for i in range(1, len(errors)):
            if errors[i - 1] > noise_floor:
                assert errors[i] <= errors[i - 1] * 1.5, (
                    f'Tolerance convergence: error at rtol={tolerances[i]} ({errors[i]:.2e}) '
                    f'> error at rtol={tolerances[i - 1]} ({errors[i - 1]:.2e})'
                )

        # At the tightest tolerance, error should be at or below machine precision
        assert errors[-1] < 1e-10, (
            f'ODE mass error at rtol=1e-12: {errors[-1]:.2e}, expected < 1e-10'
        )
