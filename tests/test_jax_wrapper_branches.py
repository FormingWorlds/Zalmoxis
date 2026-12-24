"""Branch tests for ``zalmoxis.jax_eos.wrapper.solve_structure_via_jax``.

The end-to-end parity test in ``test_jax_wrapper_end_to_end.py`` exercises
the happy path on a Stage-1b 2-layer config. This file pins the
validation, fallback, and post-event-padding branches that the parity
test does not discriminate against:

- core format must be ``paleos_unified`` (raises ValueError otherwise)
- mantle must be PALEOS-2phase (solid_mantle + melted_mantle)
- ``temperature_arrays`` shape validation
- ``temperature_function=None`` default-fallback path (3000 K)
- post-terminal-event padding when diffrax returns ``inf`` past zero P
"""

from __future__ import annotations

import dataclasses
from unittest import mock

import numpy as np
import pytest

from zalmoxis.constants import G
from zalmoxis.jax_eos import wrapper as jw
from zalmoxis.mixing import LayerMixture

pytestmark = pytest.mark.unit


def _build_min_cache_dict():
    """Tiny synthetic unified-PALEOS cache, just enough for the wrapper's
    extract-and-pass-through. The actual numerical content is irrelevant
    because we mock ``solve_structure_jax``; we only need the keys."""
    n_p = n_t = 4
    log_p = np.linspace(9.0, 12.0, n_p)
    log_t = np.linspace(3.0, 4.0, n_t)
    grid = np.full((n_p, n_t), 5000.0)
    return {
        'type': 'paleos_unified',
        'density_grid': grid,
        'unique_log_p': log_p,
        'unique_log_t': log_t,
        'logp_min': log_p[0],
        'logt_min': log_t[0],
        'dlog_p': log_p[1] - log_p[0],
        'dlog_t': log_t[1] - log_t[0],
        'n_p': n_p,
        'n_t': n_t,
        'p_min': 10.0 ** log_p[0],
        'p_max': 10.0 ** log_p[-1],
        'logt_valid_min': np.full(n_p, log_t[0]),
        'logt_valid_max': np.full(n_p, log_t[-1]),
        'liquidus_log_p': log_p,
        'liquidus_log_t': np.linspace(np.log10(2000.0), np.log10(5000.0), n_p),
    }


def _common_fixtures(*, core_format='paleos_unified', mantle_2phase=True):
    """Minimal layer_mixtures + material_dictionaries + interpolation_cache
    for invoking ``solve_structure_via_jax`` with mocked downstream calls."""
    core_eos = 'PALEOS:iron'
    mantle_eos = 'PALEOS-2phase:MgSiO3'

    layer_mixtures = {
        'core': LayerMixture([core_eos], [1.0]),
        'mantle': LayerMixture([mantle_eos], [1.0]),
    }

    core_cache_file = '/synthetic/core.dat'
    sol_cache_file = '/synthetic/sol.dat'
    liq_cache_file = '/synthetic/liq.dat'

    core_mat = {
        'eos_file': core_cache_file,
        'format': core_format,
        '_api_resolved': True,
    }
    if mantle_2phase:
        mantle_mat = {
            'format': 'paleos_2phase',
            '_api_resolved': True,
            'solid_mantle': {'eos_file': sol_cache_file, 'format': 'paleos'},
            'melted_mantle': {'eos_file': liq_cache_file, 'format': 'paleos'},
        }
    else:
        # Neither supported representation: not unified, no sub-tables.
        mantle_mat = {'format': 'seager', '_api_resolved': True}

    material_dictionaries = {core_eos: core_mat, mantle_eos: mantle_mat}
    interpolation_cache = {
        core_cache_file: _build_min_cache_dict(),
        sol_cache_file: _build_min_cache_dict(),
        liq_cache_file: _build_min_cache_dict(),
    }
    return layer_mixtures, material_dictionaries, interpolation_cache


def _liquidus_func(P):
    return 3000.0 + 1e-9 * P


def _solidus_func(P):
    return 0.7 * (3000.0 + 1e-9 * P)


def _t_func(r, P):
    return 3000.0


_t_func.axis = 'pressure'


class TestCoreFormatValidation:
    """Core EOS must be ``paleos_unified`` for the JAX path."""

    def test_non_paleos_unified_core_raises(self):
        layer_mixtures, mds, cache = _common_fixtures(core_format='Seager2007')
        radii = np.linspace(1.0, 1e6, 20)
        with pytest.raises(ValueError, match='paleos_unified'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )


class TestCoreComponentCount:
    """The JAX core kernel holds one EOS table, so a light-element core is rejected."""

    def _call(self, layer_mixtures, mds, cache):
        return jw.solve_structure_via_jax(
            layer_mixtures=layer_mixtures,
            cmb_mass=2e23,
            core_mantle_mass=4e23,
            radii=np.linspace(1.0, 1e6, 20),
            adaptive_radial_fraction=0.5,
            relative_tolerance=1e-6,
            absolute_tolerance=1e-8,
            maximum_step=1e5,
            material_dictionaries=mds,
            interpolation_cache=cache,
            y0=[0.0, 0.0, 1e12],
            solidus_func=_solidus_func,
            liquidus_func=_liquidus_func,
            temperature_function=_t_func,
        )

    def test_two_component_core_raises_before_the_solve(self):
        """A 1 wt% second core component must reach numpy, not solve as pure iron."""
        layer_mixtures, mds, cache = _common_fixtures()
        layer_mixtures['core'] = LayerMixture(['PALEOS:iron', 'PALEOS:FeH'], [0.99, 0.01])
        fake = mock.Mock(return_value=(np.zeros((20, 3)), np.zeros(3)))
        with mock.patch.object(jw, 'solve_structure_jax', fake):
            with pytest.raises(ValueError) as exc:
                self._call(layer_mixtures, mds, cache)
        assert 'single-component core' in str(exc.value)
        assert "'PALEOS:FeH'" in str(exc.value)
        assert fake.call_count == 0

    def test_zero_alloy_core_reaches_the_solve_on_its_iron_base(self):
        """A light-element core with every fraction 0 is pure iron and stays on JAX."""
        layer_mixtures, mds, cache = _common_fixtures()
        layer_mixtures['core'] = LayerMixture(
            ['PALEOS:iron', 'CoreAlloy:H', 'CoreAlloy:O'], [1.0, 0.0, 0.0]
        )
        fake = mock.Mock(return_value=(np.zeros((20, 3)), np.zeros(3)))
        with mock.patch.object(jw, 'solve_structure_jax', fake):
            self._call(layer_mixtures, mds, cache)
        assert fake.call_count == 1

    def test_alloy_core_with_light_elements_raises_before_the_solve(self):
        """A core with 1 wt% H must reach numpy."""
        layer_mixtures, mds, cache = _common_fixtures()
        layer_mixtures['core'] = LayerMixture(['PALEOS:iron', 'CoreAlloy:H'], [0.99, 0.01])
        fake = mock.Mock(return_value=(np.zeros((20, 3)), np.zeros(3)))
        with mock.patch.object(jw, 'solve_structure_jax', fake):
            with pytest.raises(ValueError, match='light elements'):
                self._call(layer_mixtures, mds, cache)
        assert fake.call_count == 0

    def test_single_component_core_reaches_the_solve(self):
        """The guard leaves the supported pure-iron core on the JAX path."""
        layer_mixtures, mds, cache = _common_fixtures()
        fake = mock.Mock(return_value=(np.zeros((20, 3)), np.zeros(3)))
        with mock.patch.object(jw, 'solve_structure_jax', fake):
            self._call(layer_mixtures, mds, cache)
        assert fake.call_count == 1
        assert layer_mixtures['core'].components == ['PALEOS:iron']


class TestMantleFormatValidation:
    """Mantle must be paleos_unified or PALEOS-2phase (sub-table keys)."""

    def test_unsupported_mantle_format_raises(self):
        layer_mixtures, mds, cache = _common_fixtures(mantle_2phase=False)
        radii = np.linspace(1.0, 1e6, 20)
        with pytest.raises(ValueError, match='PALEOS-2phase'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )

    def test_unified_mantle_without_eos_file_raises(self):
        """A malformed unified entry raises ValueError (numpy fallback),
        not KeyError, which the caller's except clause would miss."""
        layer_mixtures, mds, cache = _common_fixtures(mantle_2phase=False)
        mds['PALEOS-2phase:MgSiO3'] = {'format': 'paleos_unified', '_api_resolved': True}
        radii = np.linspace(1.0, 1e6, 20)
        with pytest.raises(ValueError, match='no eos_file'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )

    def test_volatile_without_eos_file_raises(self):
        """The volatile branch mirrors the mantle guard: a resolved but
        incomplete paleos_unified volatile entry (format set, eos_file
        missing) raises ValueError for the numpy fallback, not KeyError."""
        from zalmoxis.mixing import LayerMixture, VolatileProfile

        layer_mixtures, mds, cache = _common_fixtures()
        layer_mixtures['mantle'] = LayerMixture(
            ['PALEOS-2phase:MgSiO3', 'PALEOS:H2O'], [0.99, 0.01]
        )
        mds['PALEOS:H2O'] = {'format': 'paleos_unified', '_api_resolved': True}
        profile = VolatileProfile(
            w_liquid={'PALEOS:H2O': 0.05},
            w_solid={'PALEOS:H2O': 0.0},
            primary_component='PALEOS-2phase:MgSiO3',
        )
        radii = np.linspace(1.0, 1e6, 20)
        with pytest.raises(ValueError, match='no eos_file'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
                volatile_profile=profile,
            )


class TestMissingMaterialEntries:
    """Missing registry entries raise ValueError (numpy fallback), not KeyError."""

    def test_missing_mantle_material_raises(self):
        layer_mixtures, mds, cache = _common_fixtures()
        del mds['PALEOS-2phase:MgSiO3']
        radii = np.linspace(1.0, 1e6, 20)
        with pytest.raises(ValueError, match='no material entry for mantle'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )

    def test_missing_core_material_raises(self):
        layer_mixtures, mds, cache = _common_fixtures()
        del mds['PALEOS:iron']
        radii = np.linspace(1.0, 1e6, 20)
        with pytest.raises(ValueError, match='no material entry for core'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )


class TestTemperatureArraysValidation:
    """``temperature_arrays`` must be two 1-D arrays of equal length."""

    def test_shape_mismatch_raises(self):
        layer_mixtures, mds, cache = _common_fixtures()
        radii = np.linspace(1.0, 1e6, 20)
        bad = (np.array([1.0, 2.0, 3.0]), np.array([300.0, 400.0]))  # mismatched
        with pytest.raises(ValueError, match='equal length'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_arrays=bad,
            )

    def test_2d_array_raises(self):
        layer_mixtures, mds, cache = _common_fixtures()
        radii = np.linspace(1.0, 1e6, 20)
        # Both arrays 2-D and same shape; ndim != 1 must trip the guard.
        two_d = np.zeros((3, 3))
        with pytest.raises(ValueError, match='equal length'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_arrays=(two_d, two_d),
            )


class TestTemperatureFallback:
    """Without ``temperature_arrays`` or ``temperature_function`` the wrapper
    uses a constant 3000 K fallback. Verify the JAX call receives a tabulated
    constant grid in that case."""

    def test_no_temperature_uses_3000K_constant(self):
        layer_mixtures, mds, cache = _common_fixtures()
        radii = np.linspace(1.0, 1e6, 20)

        captured = {}

        def fake_solve_jax(radii_arr, y0, **kwargs):
            captured['T_values'] = kwargs['T_values']
            captured['T_axis_is_radius'] = kwargs.get('T_axis_is_radius', False)
            return np.zeros((len(radii_arr), 3)), np.zeros(3)

        with mock.patch.object(jw, 'solve_structure_jax', side_effect=fake_solve_jax):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=None,
                temperature_arrays=None,
            )
        # Constant 3000 K everywhere is the documented fallback contract
        assert np.all(captured['T_values'] == pytest.approx(3000.0))
        # Without arrays, the axis is the log-P grid, not radius
        assert captured['T_axis_is_radius'] is False


class TestTemperatureArraysPath:
    """When ``temperature_arrays`` is provided, T is r-indexed."""

    def test_arrays_set_T_axis_is_radius_true(self):
        layer_mixtures, mds, cache = _common_fixtures()
        radii = np.linspace(1.0, 1e6, 20)
        r_arr = np.linspace(1.0, 1e6, 30)
        T_arr = np.linspace(5000.0, 1500.0, 30)

        captured = {}

        def fake_solve_jax(radii_arr, y0, **kwargs):
            captured['T_axis_is_radius'] = kwargs.get('T_axis_is_radius', False)
            captured['T_axis_grid'] = kwargs['T_axis_grid']
            captured['T_values'] = kwargs['T_values']
            return np.zeros((len(radii_arr), 3)), np.zeros(3)

        with mock.patch.object(jw, 'solve_structure_jax', side_effect=fake_solve_jax):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_arrays=(r_arr, T_arr),
            )
        assert captured['T_axis_is_radius'] is True
        np.testing.assert_array_equal(captured['T_axis_grid'], r_arr)
        np.testing.assert_array_equal(captured['T_values'], T_arr)


class TestPostEventPadding:
    """Diffrax returns ``inf`` for save-points past a stop. The wrapper pads them
    as numpy does: the mass at the stop, the gravity of that mass at each radius
    and pressure 0 for a stop at the surface, NaN for a stop deep inside."""

    @staticmethod
    def _run(y_end):
        layer_mixtures, mds, cache = _common_fixtures()
        ys = np.zeros((10, 3))
        ys[:5, 0] = np.linspace(0.0, 1e23, 5)
        ys[:5, 1] = np.linspace(0.0, 5.0, 5)
        ys[:5, 2] = np.linspace(1e12, 1e10, 5)
        ys[5:, :] = np.inf
        with mock.patch.object(jw, 'solve_structure_jax', return_value=(ys, y_end)):
            return jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=np.linspace(1.0, 1e6, 10),
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )

    def test_inf_past_event_replaced_with_holds(self):
        y_end = np.array([1.1e23, 5.2, 0.0])
        mass, gravity, pressure = self._run(y_end)
        # Padded entries hold the event state, not the last pre-event node
        assert mass[5:] == pytest.approx(np.full(5, y_end[0]))
        assert gravity[5:] == pytest.approx(G * y_end[0] / np.linspace(1.0, 1e6, 10)[5:] ** 2)
        assert mass[4] == pytest.approx(1e23)
        assert np.all(pressure[5:] == 0.0)

    def test_stop_deep_inside_falls_back_to_numpy(self):
        """A stop that is not the surface raises ValueError, the numpy fallback trigger."""
        with pytest.raises(ValueError, match='which is not the surface'):
            self._run(np.array([1.1e23, 5.2, 5e9]))


class TestMushyZoneFactorDispatch:
    """``mushy_zone_factors`` is forwarded as the core's mzf, accepting both
    a per-EOS dict and a single float."""

    def test_dict_mzf_picks_core_value(self):
        layer_mixtures, mds, cache = _common_fixtures()
        radii = np.linspace(1.0, 1e6, 10)
        captured = {}

        def fake_solve_jax(radii_arr, y0, **kwargs):
            captured['mzf'] = kwargs['mushy_zone_factor_core']
            return np.zeros((len(radii_arr), 3)), np.zeros(3)

        with mock.patch.object(jw, 'solve_structure_jax', side_effect=fake_solve_jax):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
                mushy_zone_factors={'PALEOS:iron': 0.42, 'other': 0.99},
            )
        assert captured['mzf'] == pytest.approx(0.42)

    def test_scalar_mzf_applies_to_core(self):
        layer_mixtures, mds, cache = _common_fixtures()
        radii = np.linspace(1.0, 1e6, 10)
        captured = {}

        def fake_solve_jax(radii_arr, y0, **kwargs):
            captured['mzf'] = kwargs['mushy_zone_factor_core']
            return np.zeros((len(radii_arr), 3)), np.zeros(3)

        with mock.patch.object(jw, 'solve_structure_jax', side_effect=fake_solve_jax):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=radii,
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
                mushy_zone_factors=0.55,
            )
        assert captured['mzf'] == pytest.approx(0.55)


def with_nan_rows(cached, rows, fill=True):
    """Copy of a table cache entry with NaN density ``rows`` and numpy's nearest-valid-node
    fallback over the other nodes (a NaN fallback if not ``fill``)."""
    from scipy.interpolate import NearestNDInterpolator

    grid = np.array(cached['density_grid'], dtype=float)
    grid[rows] = np.nan
    ip, it = np.nonzero(np.isfinite(grid))
    nodes = np.column_stack([cached['unique_log_p'][ip], cached['unique_log_t'][it]])
    nn = NearestNDInterpolator(nodes, grid[ip, it]) if fill else (lambda _: np.nan)
    out = {k: v for k, v in cached.items() if not k.startswith('_jax_sub_args')}
    return dict(out, density_grid=grid, density_nn=nn)


class TestNanNodeFill:
    """NaN nodes of a density grid are filled from the nearest valid node at extraction."""

    @staticmethod
    def _check(cached, sample=None):
        before = np.array(cached['density_grid'])
        ip, it = np.nonzero(~np.isfinite(before))
        assert len(ip)
        grid = jw._extract_sub_args(cached, 'core')['core_density_grid']
        k = slice(None) if sample is None else np.random.default_rng(0).choice(len(ip), sample)
        nodes = np.column_stack([cached['unique_log_p'][ip[k]], cached['unique_log_t'][it[k]]])
        assert np.all(np.isfinite(grid))
        np.testing.assert_array_equal(grid[ip[k], it[k]], cached['density_nn'](nodes))
        assert np.array_equal(grid[np.isfinite(before)], before[np.isfinite(before)])
        assert np.array_equal(cached['density_grid'], before, equal_nan=True)

    def test_synthetic_nan_row(self):
        from tests.test_jax_parity_synthetic import _synthetic_world

        self._check(with_nan_rows(_synthetic_world()['interp_cache']['/synthetic/core.dat'], 3))


class TestCacheKeyIdentity:
    """A new temperature or melting-curve function gets its own tabulation, also
    when it has the ``id`` of a function cached before."""

    @staticmethod
    def _make(value):
        def f(*args):
            return value

        f.axis = 'pressure'
        return f

    def _solve_captured(self, cache, temperature_function, solidus_func, liquidus_func):
        captured = {}

        def fake_solve_jax(radii_arr, y0, **kwargs):
            captured.update(kwargs)
            return np.zeros((len(radii_arr), 3)), np.zeros(3)

        layer_mixtures, mds, _ = _common_fixtures()
        with mock.patch.object(jw, 'solve_structure_jax', side_effect=fake_solve_jax):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=np.linspace(1.0, 1e6, 20),
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=solidus_func,
                liquidus_func=liquidus_func,
                temperature_function=temperature_function,
            )
        return captured

    def test_each_temperature_function_gets_its_own_tabulation(self, monkeypatch):
        """Every ``id`` in the wrapper module collides; each new temperature function
        still gets its own tabulation, and the same one again reuses its entry."""
        monkeypatch.setattr(jw, 'id', lambda obj: 7, raising=False)
        monkeypatch.setattr(jw, '_MELT_TABLE_CACHE', {})
        tabulated, tabulate = [], jw._tabulate_temperature
        monkeypatch.setattr(
            jw, '_tabulate_temperature', lambda *a: tabulated.append(1) or tabulate(*a)
        )
        _, _, cache = _common_fixtures()
        funcs = [self._make(t) for t in (1000.0, 1001.0, 1002.0)]
        for f in funcs + funcs[-1:]:
            got = self._solve_captured(cache, f, _solidus_func, _liquidus_func)
            np.testing.assert_array_equal(got['T_values'], f())
        assert len(tabulated) == 3

    def test_each_melting_curve_pair_gets_its_own_tables(self, monkeypatch):
        """As above for the melt tables; the solidus and the liquidus change one at a time."""
        monkeypatch.setattr(jw, 'id', lambda obj: 7, raising=False)
        monkeypatch.setattr(jw, '_MELT_TABLE_CACHE', {})
        _, _, cache = _common_fixtures()
        s1, s2 = self._make(2000.0), self._make(2100.0)
        l1, l2 = self._make(3000.0), self._make(3100.0)
        tables = []
        for sol, liq in ((s1, l1), (s1, l2), (s2, l2), (s2, l2)):
            got = self._solve_captured(cache, _t_func, sol, liq)
            np.testing.assert_array_equal(got['log_T_sol_table'], np.log10(sol()))
            np.testing.assert_array_equal(got['log_T_liq_table'], np.log10(liq()))
            tables.append(got['log_T_liq_table'])
        assert tables[3] is tables[2]

    def test_unhashable_callables_are_cached(self, monkeypatch):
        """A callable with ``__eq__`` and no ``__hash__`` works as T and as a melting curve."""

        @dataclasses.dataclass
        class Curve:
            value: float
            axis = 'pressure'

            def __call__(self, *args):
                return self.value

        monkeypatch.setattr(jw, '_MELT_TABLE_CACHE', {})
        tabulated, tabulate = [], jw._tabulate_temperature
        monkeypatch.setattr(
            jw, '_tabulate_temperature', lambda *a: tabulated.append(1) or tabulate(*a)
        )
        _, _, cache = _common_fixtures()
        t, sol, liq = Curve(1000.0), Curve(2000.0), Curve(3000.0)
        tables = []
        for _ in range(2):
            got = self._solve_captured(cache, t, sol, liq)
            np.testing.assert_array_equal(got['T_values'], 1000.0)
            np.testing.assert_array_equal(got['log_T_sol_table'], np.log10(2000.0))
            np.testing.assert_array_equal(got['log_T_liq_table'], np.log10(3000.0))
            tables.append(got['log_T_liq_table'])
        assert len(tabulated) == 1 and tables[1] is tables[0]

    def test_cached_functions_stay_available(self, monkeypatch):
        """With real ids, earlier functions keep their entries while new ones are added."""
        monkeypatch.setattr(jw, '_MELT_TABLE_CACHE', {})
        tabulated, tabulate = [], jw._tabulate_temperature
        monkeypatch.setattr(
            jw, '_tabulate_temperature', lambda *a: tabulated.append(1) or tabulate(*a)
        )
        _, _, cache = _common_fixtures()
        funcs = [self._make(t) for t in (1000.0, 1001.0, 1002.0)]
        curves = [(self._make(2000.0 + k), self._make(3000.0 + k)) for k in range(3)]
        tables = []
        for f, (sol, liq) in zip(funcs + funcs[:1], curves + curves[:1]):
            got = self._solve_captured(cache, f, sol, liq)
            np.testing.assert_array_equal(got['T_values'], f())
            tables.append(got['log_T_liq_table'])
        assert len(tabulated) == 3 and tables[3] is tables[0]


class TestNonPaleosTwoPhaseMantle:
    """A 2-phase mantle from P-T-rho tables (Wolf & Bower, RTPress) is refused, not crashed."""

    @pytest.mark.parametrize(
        'mantle_eos',
        ['WolfBower2018:MgSiO3', 'RTPress100TPa:MgSiO3', 'paleos_solid', 'paleos_melt'],
    )
    def test_tabulated_two_phase_mantle_raises_value_error(self, mantle_eos):
        """The real Wolf & Bower and RTPress registry entries, and a mantle with one PALEOS and
        one tabulated sub-table (either way round), are refused with ValueError, so
        solve_structure falls back to numpy."""
        import copy

        from zalmoxis.eos_properties import EOS_REGISTRY

        layer_mixtures, mds, cache = _common_fixtures()
        layer_mixtures['mantle'] = LayerMixture([mantle_eos], [1.0])
        if mantle_eos.startswith('paleos_'):
            entry = copy.deepcopy(EOS_REGISTRY['WolfBower2018:MgSiO3'])
            phase = 'solid_mantle' if mantle_eos == 'paleos_solid' else 'melted_mantle'
            entry[phase] = {'eos_file': '/synthetic/pal.dat', 'format': 'paleos'}
        else:
            entry = copy.deepcopy(EOS_REGISTRY[mantle_eos])
            assert (
                'format' not in entry['melted_mantle'] and 'format' not in entry['solid_mantle']
            )
        mds[mantle_eos] = {**entry, '_api_resolved': True}
        with pytest.raises(ValueError, match='PALEOS-2phase'):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=np.linspace(1.0, 1e6, 20),
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=_t_func,
            )

    def test_extract_sub_args_without_density_grid_raises_value_error(self):
        """A regular-grid seager cache has no density_grid: ValueError, never KeyError."""
        seager_cache = {'type': 'regular', 'interp': None, 'p_min': 0.0, 'p_max': 1e12}
        with pytest.raises(ValueError, match='liq EOS table has no density grid'):
            jw._extract_sub_args(seager_cache, 'liq')
        out = jw._extract_sub_args(_build_min_cache_dict(), 'liq')
        assert out['liq_n_p'] == 4
        assert out['liq_density_grid'].shape == (4, 4)


class TestLayeredTemperature:
    """A T function with a core table (``.core``) passes that table to the JAX core as
    ``core_T_P``/``core_T_values``; a caller table takes precedence; no ``.core``, no table."""

    @staticmethod
    def _call(t_func, core_arrays=None):
        layer_mixtures, mds, cache = _common_fixtures()
        fake = mock.Mock(return_value=(np.zeros((20, 3)), np.zeros(3)))
        with mock.patch.object(jw, 'solve_structure_jax', fake):
            jw.solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=2e23,
                core_mantle_mass=4e23,
                radii=np.linspace(1.0, 1e6, 20),
                adaptive_radial_fraction=0.5,
                relative_tolerance=1e-6,
                absolute_tolerance=1e-8,
                maximum_step=1e5,
                material_dictionaries=mds,
                interpolation_cache=cache,
                y0=[0.0, 0.0, 1e12],
                solidus_func=_solidus_func,
                liquidus_func=_liquidus_func,
                temperature_function=t_func,
                core_temperature_arrays=core_arrays,
            )
        return fake.call_args.kwargs

    def test_the_core_table_of_a_layered_t_reaches_the_jax_core(self):
        """A temperature function with a ``.core`` function gives the JAX solve its values on
        4500 pressures from 1e5 to 1e14 Pa (``core_T_P``, ``core_T_values``); a core table of
        the caller takes precedence, and a function without ``.core`` gives no core table."""

        def t_func(r, p):
            return 3000.0

        t_func.core = lambda r, p: 4000.0 + 1e-9 * p
        t_func.axis = t_func.core.axis = 'pressure'
        kw = self._call(t_func)
        assert 'core_T_P' in kw
        np.testing.assert_allclose(kw['core_T_P'], np.logspace(5.0, 14.0, 4500), rtol=1e-12)
        np.testing.assert_allclose(
            kw['core_T_values'], 4000.0 + 1e-9 * kw['core_T_P'], rtol=1e-12
        )
        given = (np.array([1e9, 1e12]), np.array([5000.0, 6000.0]))
        kw = self._call(t_func, given)
        np.testing.assert_array_equal(kw['core_T_values'], given[1])
        assert 'core_T_P' not in self._call(_t_func)
