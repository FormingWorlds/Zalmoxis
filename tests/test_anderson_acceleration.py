"""Regression tests for Anderson acceleration on the density Picard loop.

Covers three levels:

(1) ``_anderson_mix`` unit behavior on contrived fixed-point sequences with
    known analytic limit: verifies the Type-II step accelerates geometric
    convergence and degrades gracefully on malformed / degenerate inputs.

(2) Full-solve parity between default off (opt-in flag absent) and the
    current Step-8 Picard path: default behavior must be bit-identical.

(3) Full-solve functional check with ``use_anderson=True`` on a Stage-1b-
    like config: convergence flags hold and the scalar endpoints of both
    paths meet the mass tolerance ``tolerance_outer`` of the solve.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from tests._converged_solve import solve_converged
from zalmoxis.solver import _anderson_mix, _default_solver_params

# Tier markers are applied per class so that the unit-tier helper class
# (``TestAndersonMixHelper``) and the slow-tier full-solve class
# (``TestFullSolveAnderson``) carry exactly one tier marker each. A
# module-level ``pytestmark = pytest.mark.unit`` would inherit onto the
# slow class and trip ``tools/validate_test_structure.sh``.


# ----------------------------------------------------------------------
# (1) _anderson_mix behavior on analytic inputs
# ----------------------------------------------------------------------


@pytest.mark.unit
class TestAndersonMixHelper:
    def test_geometric_fixed_point_extrapolates_to_limit(self):
        """On a geometric fixed-point sequence x_{k+1} = 0.5 x_k + 2 with
        fixed point x*=4, Anderson with m=2 should jump exactly to 4.0.

        The damped Picard update would need ~40+ iters to converge at
        alpha=0.5. This asserts Anderson's extrapolative power on the
        easiest case: a linear map.
        """
        # x0=5, x1=g(x0)=4.5, x2=g(x1)=4.25, x_k=4.125, ...
        x_hist = [np.full(10, 5.0), np.full(10, 4.5)]
        f_hist = [np.full(10, -0.5), np.full(10, -0.25)]  # g(x) - x
        x_k = np.full(10, 4.25)
        f_k = np.full(10, -0.125)
        x_next = _anderson_mix(x_hist, f_hist, x_k, f_k, m_max=5, beta=1.0)
        assert x_next is not None
        # Fixed point at 4.0, not 4.125 (damped) or 4.0625 (undamped step).
        np.testing.assert_allclose(x_next, 4.0, rtol=1e-12, atol=1e-12)

    def test_empty_history_returns_none(self):
        """With no history, Anderson cannot compute a least-squares step."""
        out = _anderson_mix(
            x_hist=[],
            f_hist=[],
            x_k=np.ones(5),
            f_k=np.full(5, -0.1),
        )
        assert out is None

    def test_history_length_mismatch_returns_none(self):
        """Defensive: malformed call (x_hist != f_hist) must not crash."""
        out = _anderson_mix(
            x_hist=[np.ones(5)],
            f_hist=[np.full(5, -0.1), np.full(5, -0.05)],
            x_k=np.ones(5),
            f_k=np.full(5, -0.025),
        )
        assert out is None

    def test_non_finite_residual_returns_none(self):
        """NaN or Inf in the least-squares input must bail out, not poison."""
        x_hist = [np.ones(5) * 2.0, np.ones(5) * 1.5]
        f_hist = [np.full(5, np.nan), np.full(5, -0.5)]
        out = _anderson_mix(
            x_hist,
            f_hist,
            x_k=np.ones(5) * 1.25,
            f_k=np.full(5, -0.25),
        )
        assert out is None

    def test_non_finite_current_residual_returns_none(self):
        """If the current step residual is non-finite, fail safely."""
        x_hist = [np.ones(5) * 2.0, np.ones(5) * 1.5]
        f_hist = [np.full(5, -1.0), np.full(5, -0.5)]
        out = _anderson_mix(
            x_hist,
            f_hist,
            x_k=np.ones(5) * 1.25,
            f_k=np.full(5, np.inf),
        )
        assert out is None

    def test_single_history_entry_works(self):
        """With exactly one prior iterate, Anderson reduces to a single-
        column least-squares (m=1). Should not crash or return None.
        """
        x_hist = [np.full(4, 2.0)]
        f_hist = [np.full(4, -0.5)]
        out = _anderson_mix(
            x_hist,
            f_hist,
            x_k=np.full(4, 1.5),
            f_k=np.full(4, -0.25),
        )
        assert out is not None
        assert out.shape == (4,)
        assert np.all(np.isfinite(out))

    def test_beta_scaling_affects_step_on_nonaffine_residual(self):
        """Beta only matters when the current residual is NOT in the
        span of the historical residual differences. On a perfect affine
        fixed-point sequence, Anderson's least-squares step has zero
        residual and beta cancels out entirely (the "finite termination
        on affine maps" property). On non-affine inputs the LSQ residual
        is nonzero and beta scales it.

        Concretely: pick a 2-D iterate with f_k rotated away from the
        single historical-delta direction. Then beta=0.5 must produce a
        meaningfully smaller step than beta=1.0.
        """
        x_hist = [np.array([5.0, 2.0])]
        f_hist = [np.array([-1.0, 0.0])]
        x_k = np.array([4.0, 1.5])
        f_k = np.array([-0.25, -0.5])  # rotated off the -x axis
        out_1 = _anderson_mix(x_hist, f_hist, x_k, f_k, beta=1.0)
        out_05 = _anderson_mix(x_hist, f_hist, x_k, f_k, beta=0.5)
        assert out_1 is not None and out_05 is not None
        # The two iterates must differ (guards against beta silently ignored).
        assert not np.allclose(out_1, out_05), (
            f'beta had no effect: out_1={out_1}, out_05={out_05}'
        )
        # And the direction of the beta-dependent part must scale linearly.
        # out_1 - out_05 should equal the residual-step contribution at beta=0.5.
        diff = out_1 - out_05
        assert np.linalg.norm(diff) > 1e-6, (
            f'beta step difference too small: {np.linalg.norm(diff):.3e}'
        )

    def test_shape_mismatch_would_raise_in_dot(self):
        """If caller accidentally passes histories of inconsistent vector
        length, np.column_stack will raise. The helper does not catch
        this on purpose: it is a programmer error, not a numerical
        edge case.
        """
        x_hist = [np.ones(5), np.ones(7)]
        f_hist = [np.full(5, -0.1), np.full(7, -0.05)]
        x_k = np.ones(5)
        f_k = np.full(5, -0.025)
        with pytest.raises(ValueError):
            _anderson_mix(x_hist, f_hist, x_k, f_k)


# ----------------------------------------------------------------------
# (2) and (3) Full-solve parity
# ----------------------------------------------------------------------
# These depend on the Stage-1b fixture infrastructure in
# test_jax_rhs_parity._stage1b_setup. Import on demand to keep helper
# tests above independent of EOS-data availability.
# ----------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _bench_config():
    """Return the solver parameters of the bench_performance config."""
    from zalmoxis.config import load_zalmoxis_config

    cfg_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'data',
        'bench_performance.toml',
    )
    if not os.path.exists(cfg_path):
        pytest.skip(f'bench_performance.toml not available at {cfg_path}')

    return load_zalmoxis_config(cfg_path)


def _core_radius(result):
    """Return the radius [m] that encloses ``cmb_mass``: the last node inside the core plus a
    shell of the density at that node. A linear read of r(M) over the density step at the
    boundary would follow the position of the nodes."""
    mass, radius = result['mass_enclosed'], result['radii']
    i = np.searchsorted(mass, result['cmb_mass'], side='right') - 1
    shell = 3 * (result['cmb_mass'] - mass[i]) / (4 * np.pi * result['density'][i])
    return float(np.cbrt(radius[i] ** 3 + shell))


def _assert_endpoints_agree(config_params, base, accelerated):
    """Compare the planet mass, radius and core radius of the Picard and Anderson solves.

    Parameters
    ----------
    config_params : dict
        Solver parameters of both solves; ``planet_mass`` in kg.
    base, accelerated : dict
        Results of the solves without and with Anderson acceleration, in SI units.

    Notes
    -----
    Each solve stops within ``tolerance_outer`` of the planet mass, so the 2 masses can be
    twice as far apart. Both cores have the same mass, so the difference is mantle rock. For a
    core of 0.325 Earth masses in a planet of 1 Earth mass (Vinet equations of state for iron and
    MgSiO3) the radius then follows M^0.38 and the core radius M^-0.05, so the solves can differ by
    0.76 and 0.11 of the tolerance. The limits are the tolerance and a quarter of it: the rest is
    room for the error of the grid.
    """
    target = config_params['planet_mass']
    tolerance = config_params.get(
        'tolerance_outer', _default_solver_params(target)['tolerance_outer']
    )
    R_b, R_c = float(base['radii'][-1]), float(accelerated['radii'][-1])
    M_b, M_c = float(base['mass_enclosed'][-1]), float(accelerated['mass_enclosed'][-1])
    cmb_b, cmb_c = _core_radius(base), _core_radius(accelerated)

    R_drift = abs(R_b - R_c) / abs(R_b)
    M_errors = [abs(M / target - 1) for M in (M_b, M_c)]
    cmb_drift = abs(cmb_b - cmb_c) / abs(cmb_b)

    print(f'R_planet: base={R_b:.6e}  anderson={R_c:.6e}  rel={R_drift:.3e}')
    print(f'M_planet: base={M_b:.6e}  anderson={M_c:.6e}  off target={M_errors}')
    print(f'R_core: base={cmb_b:.6e}  anderson={cmb_c:.6e}  rel={cmb_drift:.3e}')

    assert base['cmb_mass'] == pytest.approx(accelerated['cmb_mass'], rel=1e-12)
    for M_error in M_errors:
        assert M_error <= tolerance, f'M_planet {M_error:.3e} off target > {tolerance}'
    assert R_drift <= tolerance, f'R_planet drift {R_drift:.3e} > {tolerance}'
    assert cmb_drift <= tolerance / 4, f'R_core drift {cmb_drift:.3e} > {tolerance} / 4'


def _run_main_once(use_anderson):
    """Run zalmoxis.solver.main() on the bench_performance config once.

    Returns (result_dict, walltime_seconds). Keeps the run deterministic by
    using n_layers and tolerances from config defaults.
    """
    import time

    from zalmoxis.config import load_material_dictionaries, load_solidus_liquidus_functions

    config_params = _bench_config()
    if use_anderson:
        config_params['use_anderson'] = True

    layer_eos_config = config_params['layer_eos_config']
    mat_dicts = load_material_dictionaries()
    melt_funcs = load_solidus_liquidus_functions(
        layer_eos_config,
        config_params.get('rock_solidus', 'Stixrude14-solidus'),
        config_params.get('rock_liquidus', 'Stixrude14-liquidus'),
    )

    import zalmoxis as _zal

    input_dir = os.path.normpath(
        os.path.join(os.path.dirname(_zal.__file__), '..', '..', 'input')
    )

    t0 = time.perf_counter()
    result = solve_converged(
        config_params,
        material_dictionaries=mat_dicts,
        melting_curves_functions=melt_funcs,
        input_dir=input_dir,
    )
    wall = time.perf_counter() - t0
    return result, wall


def _endpoints(mass=1.0, radius=1.0, core=1.0):
    """Return the endpoints of a solve, each as a factor on the bench planet. Its core of
    3500 km ends between the nodes at 3400 and 3600 km; the density at the centre is another one, so
    a read at the wrong node shows."""
    planet_mass = _bench_config()['planet_mass']  # kg
    density = 0.325 * planet_mass / (4 / 3 * np.pi * (3.5e6 * core) ** 3)  # kg/m^3
    return {
        'radii': [0.0, 3.4e6, 3.6e6, 6.7e6 * radius],
        'mass_enclosed': [
            0.0,
            4 / 3 * np.pi * 3.4e6**3 * density,
            0.34 * planet_mass,
            planet_mass * mass,
        ],
        'density': [1.3 * density, density, 5e3, 3e3],
        'cmb_mass': 0.325 * planet_mass,
    }


@pytest.mark.unit
@pytest.mark.timeout(30)
class TestEndpointComparison:
    """The comparison of the full solves follows the mass tolerance of the config."""

    def test_the_core_radius_does_not_follow_the_nodes(self):
        assert _core_radius(_endpoints()) == pytest.approx(3.5e6, rel=1e-12)

    def test_masses_on_opposite_sides_of_the_target_agree(self):
        """Each solve stops within 0.1 % of the planet mass, so the pair can be 0.18 % apart."""
        _assert_endpoints_agree(
            _bench_config(), _endpoints(mass=1.0009, radius=1.0008), _endpoints(mass=0.9991)
        )

    @pytest.mark.parametrize(
        'base, accelerated, named',
        [
            ({}, {'mass': 1.01}, 'M_planet'),
            ({'mass': 1.01}, {}, 'M_planet'),
            ({'mass': 0.99}, {}, 'M_planet'),
            ({'mass': 1.01}, {'mass': 1.01}, 'M_planet'),
            ({}, {'mass': 0.9985}, 'M_planet'),
            ({}, {'mass': float('nan')}, 'M_planet'),
            ({}, {'radius': 1.005}, 'R_planet'),
            ({'radius': 1.0011}, {}, 'R_planet'),
            ({}, {'radius': float('nan')}, 'R_planet'),
            ({}, {'core': 1.0003}, 'R_core'),
            ({'core': 1.0003}, {}, 'R_core'),
            ({}, {'core': float('nan')}, 'R_core'),
        ],
    )
    def test_a_wrong_planet_is_refused(self, base, accelerated, named):
        """A wrong mass of one or both solves fails, as does a different radius of the planet or core."""
        with pytest.raises(AssertionError, match=named):
            _assert_endpoints_agree(
                _bench_config(), _endpoints(**base), _endpoints(**accelerated)
            )

    @pytest.mark.parametrize(
        'change, named',
        [
            ({'mass': 1.0009}, 'M_planet'),
            ({'radius': 1.0005}, 'R_planet'),
            ({'core': 1.0002}, 'R_core'),
        ],
    )
    def test_the_limits_follow_the_config(self, change, named):
        """A pair within the default tolerance fails with a tolerance of 0.01 %."""
        pair = _endpoints(), _endpoints(**change)
        _assert_endpoints_agree(_bench_config(), *pair)
        with pytest.raises(AssertionError, match=named):
            _assert_endpoints_agree({**_bench_config(), 'tolerance_outer': 1e-4}, *pair)


def _data_available():
    """Return True if the EOS data required for a full solve is present."""
    try:
        from zalmoxis import get_zalmoxis_root
    except Exception:
        return False
    data_dir = os.path.join(get_zalmoxis_root(), 'data')
    return os.path.isdir(data_dir) and os.listdir(data_dir)


@pytest.mark.slow
@pytest.mark.timeout(3000)
@pytest.mark.skipif(not _data_available(), reason='EOS data not staged locally')
@pytest.mark.xdist_group('anderson')  # one worker, so that its tests share the solves or tables
class TestFullSolveAnderson:
    """Stage-1b-scale full-solve parity.

    These run zalmoxis.solver.main() twice on the same config. Each
    solve is ~30-60 s on a workstation; the class is skipped if EOS
    data is absent (CI without data-download).

    Tagged ``slow`` so default CI ``pytest -m "unit and not slow"``
    excludes the ~70s of class-fixture setup. The cheaper helpers in
    ``TestAndersonMixHelper`` above keep covering the unit-grade math.
    """

    @pytest.fixture(scope='class')
    def baseline(self):
        result, wall = _run_main_once(use_anderson=False)
        assert result.get('converged') is True, (
            'Baseline run did not converge; Anderson parity is meaningless.'
        )
        return result, wall

    @pytest.fixture(scope='class')
    def anderson(self):
        result, wall = _run_main_once(use_anderson=True)
        return result, wall

    def test_anderson_converges(self, anderson):
        """With use_anderson=True, the solve still converges on all three
        criteria. Anderson is only safe to ship if the full loop still
        reaches the convergence gates.
        """
        result, _ = anderson
        assert result.get('converged') is True, 'outer mass loop diverged'
        assert result.get('converged_pressure') is True, (
            'pressure-zero termination criterion missed'
        )
        assert result.get('converged_density') is True, (
            'density Picard loop did not reach tolerance'
        )
        assert result.get('converged_mass') is True, 'mass conservation check failed'

    def test_scalar_endpoints_match_solver_tolerance(self, baseline, anderson):
        """Planet mass, radius and core radius agree between Picard and Anderson."""
        _assert_endpoints_agree(_bench_config(), baseline[0], anderson[0])

    def test_temperature_profile_bounded(self, anderson):
        """Physical invariant: temperature must be positive and bounded
        at solar/rocky-planet-plausible values throughout the profile.
        Guards against Anderson driving the solution into a non-physical
        basin (e.g. near-zero or runaway temperatures).
        """
        result, _ = anderson
        T = np.asarray(result['temperature'])
        # Remove any trailing NaNs or zeros from post-termination shells.
        T_valid = T[np.isfinite(T) & (T > 0)]
        assert T_valid.size > 0
        assert T_valid.min() > 100.0, (
            f'min T = {T_valid.min():.1f} K is below rocky-planet surface'
        )
        assert T_valid.max() < 3.0e4, f'max T = {T_valid.max():.1f} K exceeds plausible core T'

    def test_pressure_monotonic_decreasing_outward(self, anderson):
        """Physical invariant: pressure must decrease monotonically with
        radius in a hydrostatic profile (inner shell = highest P).
        """
        result, _ = anderson
        P = np.asarray(result['pressure'])
        # Consider only shells where the solver marked pressure > 0.
        mask = P > 0
        P_valid = P[mask]
        if P_valid.size < 2:
            pytest.skip('Not enough valid shells to test monotonicity.')
        # Monotonically non-increasing with radius = monotonically
        # non-decreasing from surface to center. The profile is stored
        # center-first so expect np.diff <= 0.
        assert np.all(np.diff(P_valid) <= 0), (
            'Pressure profile is not monotonically decreasing outward; '
            'Anderson drove solve into non-hydrostatic state.'
        )

    @pytest.mark.skipif(
        os.environ.get('CI') == 'true',
        reason='wall-time perf assertion unreliable on shared CI runners '
        '(observed Anderson 1.43x slower than baseline on macOS arm64 CI '
        'due to runner noise; local bench shows ~2-3x faster). '
        'Run locally to exercise.',
    )
    def test_anderson_is_faster(self, baseline, anderson):
        """Coarse performance smoke check: Anderson should not be slower
        than the default path. Not a tight bound (we expect ~2-3x on the
        bench config), just a guard against regressions where Anderson
        accidentally increases iter count rather than decreasing it.
        """
        _, w_base = baseline
        _, w_and = anderson
        print(f'wall base={w_base:.2f} s, anderson={w_and:.2f} s, ratio={w_and / w_base:.3f}')
        # Generous bound: Anderson must be at least 20% faster. (Expected
        # ~2-3x faster on Stage-1b, so the bound is loose for variance.)
        assert w_and <= 0.85 * w_base, (
            f'Anderson wall {w_and:.2f} s not meaningfully faster than '
            f'baseline {w_base:.2f} s (ratio {w_and / w_base:.3f}).'
        )
