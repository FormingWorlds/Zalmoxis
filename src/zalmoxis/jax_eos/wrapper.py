"""End-to-end wrapper: numpy-signature solve_structure → JAX path.

``solve_structure_via_jax`` takes the same arguments as
``zalmoxis.structure_model.solve_structure`` and produces the same
(mass, gravity, pressure) output arrays, but routes through the
JIT-compiled JAX path.

Scope: 2-layer config with a paleos_unified core (PALEOS:iron) and a
mantle in either representation: the unified single table
(PALEOS:MgSiO3, the production default) or the 2-phase solid/melted
sub-tables (PALEOS-2phase:MgSiO3). A wet mantle (VolatileProfile with
one paleos_unified volatile) is supported on top of either. Anything
outside this envelope (3-layer ice, uniform-spread multi-component
mixing, H2 profiles) falls back to the numpy path at the caller
(solver._solve).

The wrapper does three things per call:
 1. Extract cache contents into flat arrays the JIT function needs.
 2. Tabulate temperature_function(r, P) on a log-P or a radius grid,
    whichever it depends on, so the RHS can do jnp.interp without
    calling back into Python.
 3. Call solve_structure_jax and return numpy arrays in the same
    layout as the numpy solve_structure.

Caches are stored in the numpy interpolation_cache dict with a key
'_jax_extracted' so repeated calls within one _solve() reuse the
flat-array extraction.
"""

from __future__ import annotations

import os as _os
import time as _time

import numpy as np

from ..structure_model import pad_after_stop, stop_is_surface
from .solver import solve_structure_jax

_CALL_COUNT = 0
_TOTAL_WALL = 0.0
_DEBUG = bool(_os.environ.get('ZALMOXIS_JAX_DEBUG'))
# Phase timing buckets for deep profiling. Populated when
# ZALMOXIS_JAX_PROFILE=1 is set.
_PROFILE = bool(_os.environ.get('ZALMOXIS_JAX_PROFILE'))
_PHASE_TIMES = {'cache_extract': 0.0, 'adiabat_tab': 0.0, 'jit_solve': 0.0, 'other': 0.0}

# Mantle melting-curve tables on a shared log-P axis. This cache and the adiabat cache
# (in interpolation_cache) key by id and keep the functions with the tables; an entry is
# used only for the same objects, and the kept reference stops its id being reused.
_MELT_TABLE_CACHE: dict = {}


def _extract_sub_args(cached, prefix):
    """Flatten a paleos/paleos_unified cache entry into jax kwargs.

    Caches the extracted dict on the cache entry itself so we only build
    it once per (cached_id, prefix) pair. The hot-path inner Picard loop
    calls solve_structure_via_jax thousands of times per main(); without
    this cache the np.asarray + dict-allocation overhead dominates in
    coupled runs (~70 % of wall on the no-Anderson coupled bench).

    NaN nodes of the density grid are filled from ``cached['density_nn']`` at
    the node, the value numpy's lookup falls back to there. Inside a cell with
    a filled corner JAX interpolates bilinearly where numpy can return the
    nearest valid node, so the two agree at the nodes. Inside a cell with a
    filled corner the two can differ, by tens of percent on the shipped MgSiO3
    tables near log P 8.5, log T 3.69, which hot surfaces reach.
    """
    cache_key = f'_jax_sub_args::{prefix}'
    cached_args = cached.get(cache_key)
    if cached_args is not None:
        return cached_args
    # _ensure_unified_cache and seager.get_tabulated_eos already store
    # numpy arrays for these fields; np.asarray here is redundant.
    if 'density_grid' not in cached:
        raise ValueError(f'JAX path: the {prefix} EOS table has no density grid')
    grid = cached['density_grid']
    ip, it = np.nonzero(~np.isfinite(grid))
    if len(ip):
        grid = np.array(grid, dtype=float)
        nodes = np.column_stack([cached['unique_log_p'][ip], cached['unique_log_t'][it]])
        grid[ip, it] = cached['density_nn'](nodes)
    out = {
        f'{prefix}_density_grid': grid,
        f'{prefix}_unique_log_p': cached['unique_log_p'],
        f'{prefix}_unique_log_t': cached['unique_log_t'],
        f'{prefix}_logp_min': float(cached['logp_min']),
        f'{prefix}_logt_min': float(cached['logt_min']),
        f'{prefix}_dlog_p': float(cached['dlog_p']),
        f'{prefix}_dlog_t': float(cached['dlog_t']),
        f'{prefix}_n_p': int(cached['n_p']),
        f'{prefix}_n_t': int(cached['n_t']),
        f'{prefix}_p_min': float(cached['p_min']),
        f'{prefix}_p_max': float(cached['p_max']),
        f'{prefix}_lt_min_per_p': cached['logt_valid_min'],
        f'{prefix}_lt_max_per_p': cached['logt_valid_max'],
    }
    cached[cache_key] = out
    return out


def _extract_liquidus(cached, prefix='core'):
    """Flatten liquidus curve data for paleos_unified tables.

    Cached on the cache entry itself for the same reason as _extract_sub_args.
    """
    cache_key = f'_jax_liquidus::{prefix}'
    cached_args = cached.get(cache_key)
    if cached_args is not None:
        return cached_args
    liq_lp = np.asarray(cached.get('liquidus_log_p', []), dtype=float)
    liq_lt = np.asarray(cached.get('liquidus_log_t', []), dtype=float)
    out = {
        f'{prefix}_liquidus_log_p': liq_lp,
        f'{prefix}_liquidus_log_t': liq_lt,
        f'{prefix}_liquidus_min_log_p': float(liq_lp[0]) if len(liq_lp) else 0.0,
        f'{prefix}_liquidus_max_log_p': float(liq_lp[-1]) if len(liq_lp) else 0.0,
        f'{prefix}_has_liquidus_f': 1.0 if len(liq_lp) else 0.0,
    }
    cached[cache_key] = out
    return out


def _tabulate_adiabat(radii, temperature_function, n_pts=4000):
    """Build a log_P → T lookup covering the structure's pressure range.

    Samples ``temperature_function``, which must not depend on r, at ``n_pts`` pressures
    spanning the expected physical range. Uses a log-uniform grid.
    """
    # Cover 1 bar to 10 TPa, wider than any current PROTEUS config
    log_p_min = 5.0  # log10(1 bar)
    log_p_max = 13.0  # log10(10 TPa)
    log_p_grid = np.linspace(log_p_min, log_p_max, n_pts)
    P_grid = 10.0**log_p_grid
    r_mid = 0.5 * (float(radii[0]) + float(radii[-1]))
    T_values = np.array([float(temperature_function(r_mid, P)) for P in P_grid], dtype=float)
    return log_p_grid, T_values


def _tabulate_temperature(radii, temperature_function):
    """Tabulate T(r, P) on the one variable it depends on.

    Parameters
    ----------
    radii : ndarray
        Radial nodes [m] of the solve, in increasing order.
    temperature_function : callable
        ``T(r, P)`` [K] at a radius [m] and a pressure [Pa].

    Returns
    -------
    tuple
        ``(grid, T_values, on_radius)``. The grid is the radius [m] when T changes along the
        nodes, else log10(P / Pa). The radius grid holds every node and 9 points in each
        interval between them.

    Raises
    ------
    ValueError
        If T changes with both variables, or is NaN at a sampled state.
    """
    probe = np.array([[temperature_function(r, 10.0**p) for p in range(5, 14)] for r in radii])
    if np.all(probe == probe[0]):
        return *_tabulate_adiabat(radii, temperature_function), False
    if np.any(probe != probe[:, :1]):
        raise ValueError('JAX path: T is not a function of the radius or the pressure alone')
    grid = np.linspace(radii[0], radii[-1], 10 * (len(radii) - 1) + 1)
    return grid, np.array([float(temperature_function(r, 1e11)) for r in grid]), True


def _validate_wet_mantle(volatile_profile, mantle_lm, material_dictionaries):
    """Check a VolatileProfile against the JAX wet-mantle envelope.

    Supported: exactly one active volatile, paleos_unified format, no
    binodal physics (Chabrier:H needs the H2 suppression factor, which
    is not ported), no global miscibility, no x_interior. Anything else
    raises ValueError so the caller falls back to the numpy path.

    Returns (vol_eos_name, (w_liquid, w_solid)).
    """
    if getattr(volatile_profile, 'global_miscibility', False):
        raise ValueError('JAX wet path does not support global_miscibility profiles')
    if getattr(volatile_profile, 'x_interior', None):
        raise ValueError('JAX wet path does not support x_interior profiles')

    # A profile entry for the primary silicate itself is degenerate
    # input: numpy's VolatileProfile.blend() adds its weight to the
    # volatile total and then overwrites its fraction with the
    # remainder, a double-count this 2-component blend does not (and
    # should not) replicate. Reject nonzero primary weights so the
    # numpy fallback preserves that behavior; zero-weight primary
    # entries contribute nothing in blend() and are tolerated.
    primary = volatile_profile.primary_component
    w_l_primary = float(volatile_profile.w_liquid.get(primary, 0.0))
    w_s_primary = float(volatile_profile.w_solid.get(primary, 0.0))
    if w_l_primary > 0.0 or w_s_primary > 0.0:
        raise ValueError(
            'JAX wet path: the profile carries nonzero weights for its '
            f'primary component {primary!r}'
        )

    managed = (set(volatile_profile.w_liquid) | set(volatile_profile.w_solid)) - {primary}
    active = {}
    for key in managed:
        w_l = float(volatile_profile.w_liquid.get(key, 0.0))
        w_s = float(volatile_profile.w_solid.get(key, 0.0))
        if (w_l > 0.0 or w_s > 0.0) and key in mantle_lm.components:
            active[key] = (w_l, w_s)
    if len(active) != 1:
        raise ValueError(
            'JAX wet path supports exactly one active volatile in the '
            f'mantle mixture, got {sorted(active) or "none"}'
        )
    # Every mixture component must be the primary silicate, the active
    # volatile, or profile-managed with zero weight in both phases
    # (which contributes nothing in numpy's apply_to_mixture either).
    # An unmanaged extra component keeps its fraction on the numpy path,
    # so dropping it here would silently misrepresent the density;
    # reject instead, and the caller falls back to numpy.
    allowed = managed | {primary}
    extras = [c for c in mantle_lm.components if c not in allowed]
    if extras:
        raise ValueError(
            'JAX wet path: mantle mixture carries components outside the '
            f'volatile profile: {extras!r}'
        )
    ((vol_eos, scalars),) = active.items()
    if vol_eos == 'Chabrier:H':
        raise ValueError(
            'JAX wet path does not support Chabrier:H (binodal suppression not ported)'
        )
    vol_mat = material_dictionaries.get(vol_eos)
    if vol_mat is None:
        raise ValueError(f'JAX wet path: no material entry for {vol_eos!r}')
    return vol_eos, scalars


def solve_structure_via_jax(
    layer_mixtures,
    cmb_mass,
    core_mantle_mass,
    radii,
    adaptive_radial_fraction,  # unused in JAX path (Tsit5 adaptive internal)
    relative_tolerance,
    absolute_tolerance,
    maximum_step,  # unused in JAX path
    material_dictionaries,
    interpolation_cache,
    y0,
    solidus_func,
    liquidus_func,
    temperature_function=None,
    temperature_arrays=None,  # (r_arr, T_arr): r-indexed T profile
    mushy_zone_factors=None,
    condensed_rho_min=None,  # sigmoid center for the wet-mantle harmonic mean
    condensed_rho_scale=None,
    binodal_T_scale=None,
    volatile_profile=None,  # VolatileProfile: single-volatile wet mantle
    surface_pressure=0.0,  # target surface pressure [Pa], for pad_after_stop
    core_temperature_arrays=None,  # (P_arr, T_arr): core T(P), checked by solver.main
):
    """Drop-in replacement for ``solve_structure`` using the JAX path.

    Returns (mass_enclosed, gravity, pressure) numpy arrays on the
    ``radii`` grid, matching numpy's solve_structure output contract.

    Temperature input
    -----------------
    One (and only one) of ``temperature_arrays`` and
    ``temperature_function`` should carry the T profile:

    * ``temperature_arrays = (r_arr, T_arr)`` — explicit r-indexed T
      profile. The JAX RHS interpolates T directly on radius
      (``T_axis_is_radius=True``). Use this when the caller's T is
      naturally a function of r alone (e.g. PROTEUS'
      ``update_structure_from_interior`` with SPIDER/Aragog's T(r)
      staggered grid).

    * ``temperature_function(r, P) -> T`` — a Python callable. The
      wrapper samples it on the variable it depends on
      (``_tabulate_temperature``) and caches the table per function
      object: ``log10(P)`` for an adiabat, the radius for a linear or
      prescribed profile. Its attribute ``core``, the temperature
      function of the core nodes, must depend on P alone.

    If neither is provided, the RHS uses a constant 3000 K fallback
    (bench idealisation only; not physically meaningful for real
    structure solves).

    Providing both is rejected to avoid ambiguity.

    Raises
    ------
    ValueError
        When the temperature depends on both r and P, or that of the core on r.
        When the solve stops before ``radii[-1]`` and the stop is not the
        surface (``stop_is_surface``). ``solve_structure`` then retries on
        numpy. Such a solve costs the diffrax ``max_steps`` spin (about 10 s)
        plus a numpy solve.
    """
    from ..eos.core_alloy import is_alloy_mixture, split_alloy
    from ..eos.interpolation import _ensure_unified_cache
    from ..eos.seager import get_tabulated_eos

    _p_t0 = _time.perf_counter() if _PROFILE else 0.0

    radii_arr = np.asarray(radii, dtype=float)

    # Core cache: paleos_unified (load via _ensure_unified_cache)
    core_lm = layer_mixtures['core']
    if 'inner_core' in layer_mixtures:
        raise ValueError('JAX path requires a one-layer core, got an inner_core layer')
    # The core kernel reads one EOS table; a core with light elements solves on numpy.
    core_eos = core_lm.components[0]
    if is_alloy_mixture(core_lm):
        core_eos, w = split_alloy(core_lm)
        if any(w.values()):
            raise ValueError(f'JAX path requires a core without light elements, got {w!r}')
    elif len(core_lm.components) != 1:
        raise ValueError(
            f'JAX path requires a single-component core, got {core_lm.components!r}'
        )
    core_mat = material_dictionaries.get(core_eos)
    if core_mat is None:
        # Same fallback contract as the mantle guard below.
        raise ValueError(f'JAX path: no material entry for core {core_eos!r}')
    # Resolve PALEOS-API lazily if needed (matches numpy dispatch)
    from ..eos.dispatch import _is_paleos_api

    if '_api_resolved' not in core_mat:
        if _is_paleos_api(
            core_mat
        ):  # pragma: no cover - PALEOS-API lazy resolve; same path as dispatch.calculate_density (tested there)
            from ..eos.paleos_api_cache import resolve_registry_entry

            resolve_registry_entry(core_mat)
        core_mat['_api_resolved'] = True
    if core_mat.get('format') != 'paleos_unified':
        raise ValueError(
            f'JAX path requires paleos_unified core, got format {core_mat.get("format")!r}'
        )
    core_cached = _ensure_unified_cache(core_mat['eos_file'], interpolation_cache)

    # Mantle components. The dry path requires a single-component
    # mantle; a multi-component mixture without a profile has no JAX
    # implementation of the uniform-spread harmonic mean, and silently
    # taking components[0] would drop the other components' mass, so
    # reject it (numpy fallback). With a VolatileProfile, exactly one
    # paleos_unified volatile is supported alongside the Tdep silicate.
    mantle_lm = layer_mixtures['mantle']
    vol_eos = None
    if volatile_profile is not None:
        vol_eos, vol_scalars = _validate_wet_mantle(
            volatile_profile, mantle_lm, material_dictionaries
        )
        mantle_eos = volatile_profile.primary_component
        if mantle_eos not in mantle_lm.components:
            raise ValueError(
                'JAX wet path: profile primary component '
                f'{mantle_eos!r} not in mantle mixture {mantle_lm.components!r}'
            )
    else:
        if len(mantle_lm.components) != 1:
            raise ValueError(
                'JAX path requires a single-component mantle without a '
                f'volatile profile, got {mantle_lm.components!r}'
            )
        mantle_eos = mantle_lm.components[0]
    mantle_mat = material_dictionaries.get(mantle_eos)
    if mantle_mat is None:
        # ValueError, not KeyError: the caller's numpy fallback only
        # catches ValueError.
        raise ValueError(f'JAX path: no material entry for mantle {mantle_eos!r}')
    if '_api_resolved' not in mantle_mat:
        if _is_paleos_api(
            mantle_mat
        ):  # pragma: no cover - PALEOS-API lazy resolve; same path as dispatch.calculate_density (tested there)
            from ..eos.paleos_api_cache import resolve_registry_entry

            resolve_registry_entry(mantle_mat)
        mantle_mat['_api_resolved'] = True
    # Two supported mantle representations. Unified: a single PALEOS
    # table (the production default), consumed by the same kernel as the
    # core with the mantle's mushy zone factor; its solidus derives
    # internally from the table's own liquidus, so the external melting
    # curves below matter only for the wet blend's phi. 2-phase: solid +
    # melted sub-tables through the Tdep kernel.
    mantle_is_unified = mantle_mat.get('format') == 'paleos_unified'
    sol_cached = liq_cached = mantle_cached = None
    if mantle_is_unified:
        _mantle_file = mantle_mat.get('eos_file')
        if not _mantle_file:
            # Raise ValueError, not KeyError: the caller's numpy
            # fallback only catches ValueError.
            raise ValueError(
                f'paleos_unified mantle entry for {mantle_eos!r} carries no eos_file'
            )
        mantle_cached = _ensure_unified_cache(_mantle_file, interpolation_cache)
    elif all(
        mantle_mat.get(k, {}).get('format') == 'paleos'
        for k in ('melted_mantle', 'solid_mantle')
    ):
        # Lazy-load both sub-tables via numpy's get_tabulated_eos
        _ = get_tabulated_eos(1e10, mantle_mat, 'solid_mantle', 3000.0, interpolation_cache)
        _ = get_tabulated_eos(1e10, mantle_mat, 'melted_mantle', 5000.0, interpolation_cache)
        sol_file = mantle_mat['solid_mantle']['eos_file']
        liq_file = mantle_mat['melted_mantle']['eos_file']
        sol_cached = interpolation_cache[sol_file]
        liq_cached = interpolation_cache[liq_file]
    else:
        raise ValueError(
            'JAX path requires a paleos_unified mantle or a PALEOS-2phase '
            'mantle with solid_mantle+melted_mantle, got format '
            f'{mantle_mat.get("format")!r} for {mantle_eos!r}'
        )

    # Volatile cache (wet mantle only): paleos_unified, same extraction
    # as the core. Resolve the PALEOS-API entry lazily like the others.
    vol_cached = None
    if vol_eos is not None:
        vol_mat = material_dictionaries[vol_eos]
        if '_api_resolved' not in vol_mat:
            if _is_paleos_api(vol_mat):
                from ..eos.paleos_api_cache import resolve_registry_entry

                resolve_registry_entry(vol_mat)
            vol_mat['_api_resolved'] = True
        if vol_mat.get('format') != 'paleos_unified':
            raise ValueError(
                f'JAX wet path requires a paleos_unified volatile, got '
                f'format {vol_mat.get("format")!r} for {vol_eos!r}'
            )
        _vol_file = vol_mat.get('eos_file')
        if not _vol_file:
            # Raise ValueError, not KeyError: the caller's numpy
            # fallback only catches ValueError (mirrors the mantle guard).
            raise ValueError(
                f'paleos_unified volatile entry for {vol_eos!r} carries no eos_file'
            )
        vol_cached = _ensure_unified_cache(_vol_file, interpolation_cache)

    # mushy_zone_factor for the CORE (paleos_unified takes one; mantle uses Tdep
    # which handles its own solid/liquid separately).
    core_mzf = 1.0
    if mushy_zone_factors is not None:
        if isinstance(mushy_zone_factors, dict):
            core_mzf = float(mushy_zone_factors.get(core_eos, 1.0))
        else:
            core_mzf = float(mushy_zone_factors)

    if _PROFILE:  # pragma: no cover - dev profiling, gated on ZALMOXIS_JAX_PROFILE
        _PHASE_TIMES['cache_extract'] += _time.perf_counter() - _p_t0
        _p_t0 = _time.perf_counter()

    # Temperature-profile setup. Two paths (see function docstring for
    # when to use which):
    #   1. temperature_arrays=(r_arr, T_arr): r-indexed. Used by PROTEUS.
    #   2. temperature_function callable: r- or P-indexed.
    # When both are provided, temperature_arrays wins. Zalmoxis' inner
    # solver loop always constructs an internal `_temperature_func`
    # (linear guess / adiabat blend) even when the caller hands in
    # r-indexed arrays, so rejecting the pair would force every caller
    # to monkey-patch solver.py; we just let arrays take precedence.
    if temperature_arrays is not None:
        _r_arr, _T_arr = temperature_arrays
        T_axis_grid = np.asarray(_r_arr, dtype=float)
        T_values = np.asarray(_T_arr, dtype=float)
        if T_axis_grid.shape != T_values.shape or T_axis_grid.ndim != 1:
            raise ValueError(
                'temperature_arrays must be two 1-D arrays of equal length, '
                f'got shapes {T_axis_grid.shape} and {T_values.shape}.'
            )
        T_axis_is_radius = True
    elif temperature_function is None:
        T_axis_grid = np.linspace(5.0, 13.0, 4)
        T_values = np.full(4, 3000.0)
        T_axis_is_radius = False
    else:
        # One tabulation per temperature function and grid (constant within an outer pass).
        _adia_cache = interpolation_cache.setdefault('_jax_adiabat_cache', {})

        def _tab(f):
            key = id(f), radii_arr[0], radii_arr[-1]
            _entry = _adia_cache.get(key)
            if _entry is None or _entry[0] is not f:
                _entry = (f, *_tabulate_temperature(radii_arr, f))
                # Persists across main() calls (solver._interpolation_cache): fills to the cap.
                if len(_adia_cache) > 64:
                    _adia_cache.pop(next(iter(_adia_cache)))
                _adia_cache[key] = _entry
            return _entry[1:]

        T_axis_grid, T_values, T_axis_is_radius = _tab(temperature_function)
        core_tf = getattr(temperature_function, 'core', None)  # a layered T: its core table
        if core_temperature_arrays is None and core_tf is not None:
            grid, values, on_radius = _tab(core_tf)
            if on_radius:
                raise ValueError('JAX path: the core temperature depends on the radius')
            core_temperature_arrays = (10.0**grid, values)

    if _PROFILE:  # pragma: no cover - dev profiling, gated on ZALMOXIS_JAX_PROFILE
        _PHASE_TIMES['adiabat_tab'] += _time.perf_counter() - _p_t0
        _p_t0 = _time.perf_counter()

    # Both melting curves sampled in log T on a 256-point log-P axis (exact for power laws).
    # Missing curves are valid for an all-unified mantle: NaN tables send phi to the same
    # 0.5 fallback numpy uses; a 2-phase Tdep mantle needs the curves.
    if solidus_func is None or liquidus_func is None:
        if not mantle_is_unified:
            raise ValueError(
                'JAX path needs solidus/liquidus functions for a PALEOS-2phase mantle'
            )
        _nan4 = np.full(4, np.nan)
        melt_curves = {
            'melt_log_p_min': 8.0,
            'melt_dlog_p': 1.0,
            'melt_n': 4,
            'log_T_liq_table': _nan4,
            'log_T_sol_table': _nan4,
        }
        _entry = melt_curves
        _key = None
    else:
        _key = (id(solidus_func), id(liquidus_func))
        _hit = _MELT_TABLE_CACHE.get(_key)
        _same = _hit is not None and _hit[0] is solidus_func and _hit[1] is liquidus_func
        _entry = _hit[2] if _same else None
    _melt_cache = _MELT_TABLE_CACHE
    if _entry is None:
        n_melt = 256
        log_p_axis = np.linspace(np.log10(1e8), np.log10(5e12), n_melt)
        p_axis = 10.0**log_p_axis
        T_liq_samples = np.array([float(liquidus_func(P)) for P in p_axis], dtype=float)
        T_sol_samples = np.array([float(solidus_func(P)) for P in p_axis], dtype=float)
        _entry = {
            'melt_log_p_min': float(log_p_axis[0]),
            'melt_dlog_p': float(log_p_axis[1] - log_p_axis[0]),
            'melt_n': int(n_melt),
            'log_T_liq_table': np.ascontiguousarray(
                np.log10(T_liq_samples),
                dtype=np.float64,
            ),
            'log_T_sol_table': np.ascontiguousarray(
                np.log10(T_sol_samples),
                dtype=np.float64,
            ),
        }
        if len(_melt_cache) > 64:
            _melt_cache.pop(next(iter(_melt_cache)))
        _melt_cache[_key] = (solidus_func, liquidus_func, _entry)
    melt_curves = _entry

    # Physical constant G matching numpy path
    from ..constants import G

    jax_args = {
        'cmb_mass': float(cmb_mass),
        'T_axis_grid': T_axis_grid,
        'T_values': T_values,
        'mushy_zone_factor_core': core_mzf,
        'G': float(G),
    }
    jax_args.update(_extract_sub_args(core_cached, 'core'))
    jax_args.update(_extract_liquidus(core_cached, 'core'))
    if mantle_is_unified:
        from ..mixing import _get_mushy_zone_factor

        jax_args.update(_extract_sub_args(mantle_cached, 'mun'))
        jax_args.update(_extract_liquidus(mantle_cached, 'mun'))
        jax_args['mushy_zone_factor_mantle'] = float(
            _get_mushy_zone_factor(mantle_eos, mushy_zone_factors)
        )
    else:
        jax_args.update(_extract_sub_args(sol_cached, 'sol'))
        jax_args.update(_extract_sub_args(liq_cached, 'liq'))
    jax_args.update(melt_curves)

    has_volatile = vol_cached is not None
    if has_volatile:
        from ..mixing import (
            _COMPONENT_RHO_MIN,
            _COMPONENT_RHO_SCALE,
            CONDENSED_RHO_MIN_DEFAULT,
            CONDENSED_RHO_SCALE_DEFAULT,
            _get_mushy_zone_factor,
        )

        # Sigmoid centers and widths exactly as calculate_mixed_density
        # resolves them: per-component override, else the config value,
        # else the mixing-module default.
        _rho_min_cfg = (
            float(condensed_rho_min)
            if condensed_rho_min is not None
            else CONDENSED_RHO_MIN_DEFAULT
        )
        _rho_scale_cfg = (
            float(condensed_rho_scale)
            if condensed_rho_scale is not None
            else CONDENSED_RHO_SCALE_DEFAULT
        )
        w_liq_v, w_sol_v = vol_scalars
        jax_args.update(_extract_sub_args(vol_cached, 'vol'))
        jax_args.update(_extract_liquidus(vol_cached, 'vol'))
        jax_args.update(
            {
                'vol_w_liquid': float(w_liq_v),
                'vol_w_solid': float(w_sol_v),
                'vol_mushy_zone_factor': float(
                    _get_mushy_zone_factor(vol_eos, mushy_zone_factors)
                ),
                'sil_rho_min': _COMPONENT_RHO_MIN.get(mantle_eos, _rho_min_cfg),
                'sil_rho_scale': _COMPONENT_RHO_SCALE.get(mantle_eos, _rho_scale_cfg),
                'vol_rho_min': _COMPONENT_RHO_MIN.get(vol_eos, _rho_min_cfg),
                'vol_rho_scale': _COMPONENT_RHO_SCALE.get(vol_eos, _rho_scale_cfg),
            }
        )

    if core_temperature_arrays is not None:  # the core density reads T(P) of the table
        jax_args['core_T_P'], jax_args['core_T_values'] = (
            np.asarray(a, dtype=float) for a in core_temperature_arrays
        )

    global _CALL_COUNT, _TOTAL_WALL
    _CALL_COUNT += 1
    _t0 = _time.perf_counter()
    ys, y_end = solve_structure_jax(
        radii_arr,
        np.asarray(y0, dtype=float),
        rtol=float(relative_tolerance),
        atol=float(absolute_tolerance),
        T_axis_is_radius=T_axis_is_radius,
        has_volatile=has_volatile,
        mantle_is_unified=mantle_is_unified,
        **jax_args,
    )
    # np.asarray on a jnp.ndarray yields a read-only view of the JAX
    # buffer; np.array would copy (writable) but adds a ~1 ms host-device
    # sync per call, which dominates in coupled PROTEUS where the wrapper
    # is called tens of thousands of times per main(). Keep this cheap;
    # callers that need to write to the return must take their own
    # writable copy at the write site. The one known write site (solver.
    # _solve wall-timeout handler) does so.
    ys = np.asarray(ys)
    _dt = _time.perf_counter() - _t0

    if _PROFILE:  # pragma: no cover - dev profiling, gated on ZALMOXIS_JAX_PROFILE
        _PHASE_TIMES['jit_solve'] += _dt
        if _CALL_COUNT % 200 == 0:
            total = sum(_PHASE_TIMES.values())
            print(
                f'[jax_profile] {_CALL_COUNT} calls | '
                f'cache_extract={_PHASE_TIMES["cache_extract"]:.2f}s '
                f'({100 * _PHASE_TIMES["cache_extract"] / max(total, 1e-9):.1f}%) | '
                f'adiabat_tab={_PHASE_TIMES["adiabat_tab"]:.2f}s '
                f'({100 * _PHASE_TIMES["adiabat_tab"] / max(total, 1e-9):.1f}%) | '
                f'jit_solve={_PHASE_TIMES["jit_solve"]:.2f}s '
                f'({100 * _PHASE_TIMES["jit_solve"] / max(total, 1e-9):.1f}%) | '
                f'total={total:.2f}s',
                flush=True,
            )
    _TOTAL_WALL += _dt
    if _DEBUG and (
        _CALL_COUNT <= 5 or _CALL_COUNT % 100 == 0
    ):  # pragma: no cover - dev debug, gated on ZALMOXIS_JAX_DEBUG
        print(
            f'[jax_wrapper] call {_CALL_COUNT}: {_dt * 1000:.1f} ms, cumulative '
            f'{_TOTAL_WALL:.2f} s',
            flush=True,
        )
    mass_enclosed = ys[:, 0]
    gravity = ys[:, 1]
    pressure = ys[:, 2]

    # Past a mid-grid stop diffrax returns inf; pad as solve_structure does.
    post_event = ~np.isfinite(pressure)
    if np.any(post_event):
        n = int(np.argmax(post_event))
        if not stop_is_surface(y_end, float(y0[2]), surface_pressure):
            raise ValueError(
                f'JAX solve stopped at P = {float(y_end[2]):.3e} Pa before '
                f'r = {radii_arr[n]:.6e} m, which is not the surface'
            )
        return pad_after_stop(
            radii_arr,
            mass_enclosed[:n],
            gravity[:n],
            pressure[:n],
            y_end,
            float(y0[2]),
            surface_pressure,
        )
    return mass_enclosed, gravity, pressure
