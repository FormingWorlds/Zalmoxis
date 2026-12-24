"""End-to-end wrapper: numpy-signature solve_structure → JAX path.

``solve_structure_via_jax`` takes the same arguments as
``zalmoxis.structure_model.solve_structure`` and produces the same
(mass, gravity, pressure) output arrays, but routes through the
JIT-compiled JAX path.

Scope: 2-layer config with a paleos_unified core (PALEOS:iron) and a
mantle in either representation: the unified single table
(PALEOS:MgSiO3, the production default) or the 2-phase solid/melted
sub-tables (PALEOS-2phase:MgSiO3). A wet mantle (VolatileProfile with
paleos_unified volatiles, such as H2 and H2O together) is supported on
top of either. Anything outside this envelope (3-layer ice,
uniform-spread multi-component mixing, binodal-controlled profiles)
falls back to the numpy path at the caller (solver._solve).

The wrapper does three things per call:
 1. Extract cache contents into flat arrays the JIT function needs.
 2. Tabulate temperature_function(r, P) on the axis that it states,
    log P or radius, so the RHS can do jnp.interp without calling back
    into Python.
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

    Cached on the cache entry itself for the same reason as _extract_sub_args. A table without
    a liquidus gets one zero as its curve, since jnp.interp needs a point; its flag is 0, and
    the density then never uses the curve.
    """
    cache_key = f'_jax_liquidus::{prefix}'
    cached_args = cached.get(cache_key)
    if cached_args is not None:
        return cached_args
    liq_lp = np.asarray(cached.get('liquidus_log_p', []), dtype=float)
    liq_lt = np.asarray(cached.get('liquidus_log_t', []), dtype=float)
    out = {
        f'{prefix}_liquidus_log_p': liq_lp if len(liq_lp) else np.zeros(1),
        f'{prefix}_liquidus_log_t': liq_lt if len(liq_lt) else np.zeros(1),
        f'{prefix}_liquidus_min_log_p': float(liq_lp[0]) if len(liq_lp) else 0.0,
        f'{prefix}_liquidus_max_log_p': float(liq_lp[-1]) if len(liq_lp) else 0.0,
        f'{prefix}_has_liquidus_f': 1.0 if len(liq_lp) else 0.0,
    }
    cached[cache_key] = out
    return out


_LOG_P_TABLE_MAX = 14.0  # log10(100 TPa), the top of the PALEOS tables


def _tabulate_adiabat(radii, temperature_function, n_pts=4500):
    """T [K] of a function of P alone at ``n_pts`` pressures from 1 bar to 100 TPa, equally
    spaced in log10(P / Pa), and that axis."""
    log_p_grid = np.linspace(5.0, _LOG_P_TABLE_MAX, n_pts)
    r_mid = 0.5 * (float(radii[0]) + float(radii[-1]))
    T_values = [float(temperature_function(r_mid, P)) for P in 10.0**log_p_grid]
    return log_p_grid, np.array(T_values)


def _tabulate_temperature(radii, temperature_function):
    """Tabulate T(r, P) on the one variable that it states in its attribute ``axis``.

    Parameters
    ----------
    radii : ndarray
        Radial nodes [m] of the solve, in increasing order.
    temperature_function : callable
        ``T(r, P)`` [K] at a radius [m] and a pressure [Pa], with ``axis`` 'radius' or 'pressure'.

    Returns
    -------
    tuple
        ``(grid, T_values, on_radius)``: the radius [m] at every node and at 9 points in each
        interval between them, or log10(P / Pa), with T [K] there.

    Raises
    ------
    ValueError
        If the function does not state its axis, or T is not finite and above 0 K.
    """
    axis = getattr(temperature_function, 'axis', None)
    if axis not in ('radius', 'pressure'):
        raise ValueError(
            "the temperature function does not state its axis, 'radius' or 'pressure'"
        )
    if axis == 'pressure':
        grid, T_values = _tabulate_adiabat(radii, temperature_function)
    else:
        n = len(radii)
        grid = np.interp(np.arange(10 * n - 9) / 10, np.arange(n), radii)
        T_values = np.array([float(temperature_function(r, 1e11)) for r in grid])
    if not np.all((T_values > 0) & np.isfinite(T_values)):
        raise ValueError(f'the temperature on the {axis} axis is not finite and above 0 K')
    return grid, T_values, axis == 'radius'


def _validate_wet_mantle(volatile_profile, mantle_lm, material_dictionaries):
    """Check a VolatileProfile against the JAX wet-mantle envelope.

    Supported: one or more active volatiles, no global miscibility, no
    x_interior. Anything else raises ValueError so the caller falls back
    to the numpy path.

    Returns {EOS name: (w_liquid, w_solid)} of the active volatiles, in
    the order of the mantle mixture.
    """
    if getattr(volatile_profile, 'global_miscibility', False):
        raise ValueError('JAX wet path does not support global_miscibility profiles')
    if getattr(volatile_profile, 'x_interior', None):
        raise ValueError('JAX wet path does not support x_interior profiles')

    # The primary silicate is the remainder, also where the profile lists it
    primary = volatile_profile.primary_component
    managed = (set(volatile_profile.w_liquid) | set(volatile_profile.w_solid)) - {primary}
    active = {}
    for key in mantle_lm.components:
        w_l = float(volatile_profile.w_liquid.get(key, 0.0))
        w_s = float(volatile_profile.w_solid.get(key, 0.0))
        if key in managed and (w_l > 0.0 or w_s > 0.0):
            active[key] = (w_l, w_s)
    if not active:
        raise ValueError('JAX wet path: the mantle mixture holds no active volatile')
    # numpy takes the silicate as the remainder of the whole profile, also of such a species.
    for phase in (volatile_profile.w_liquid, volatile_profile.w_solid):
        missing = [k for k in managed if phase.get(k, 0.0) > 0.0 and k not in active]
        if missing:
            raise ValueError(f'JAX wet path: {missing!r} is not in the mantle mixture')
    # A component outside the profile keeps its fraction on numpy, so dropping it here would
    # change the density. One that the profile sets to zero in both phases adds nothing.
    allowed = managed | {primary}
    extras = [c for c in mantle_lm.components if c not in allowed]
    if extras:
        raise ValueError(
            'JAX wet path: mantle mixture carries components outside the '
            f'volatile profile: {extras!r}'
        )
    for vol_eos in active:
        if material_dictionaries.get(vol_eos) is None:
            raise ValueError(f'JAX wet path: no material entry for {vol_eos!r}')
    return active


def _volatile_args(
    active,
    volatile_profile,
    material_dictionaries,
    interpolation_cache,
    mushy_zone_factors=None,
    condensed_rho_min=None,
    condensed_rho_scale=None,
):
    """Build the ``volatiles`` argument of ``coupled_odes_jax``.

    Parameters
    ----------
    active : dict
        Mass fractions (melt, solid) per volatile, from ``_validate_wet_mantle``.
    volatile_profile : VolatileProfile
        Profile of the mantle; decides whether its H2 counts as dissolved.
    material_dictionaries, interpolation_cache : dict
        EOS registry and table cache.
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors.
    condensed_rho_min, condensed_rho_scale : float or None
        Vapour weight of a volatile without own values [kg/m^3]; None gives the defaults.

    Returns
    -------
    tuple of dict
        Per volatile the mass fractions, the vapour weight, ``dissolved`` (weight 1), the
        pressure floor [Pa] of the lookup, and ``table``, the arguments of
        ``get_paleos_unified_density_jax`` after the temperature.

    Raises
    ------
    ValueError
        If the table of a volatile is not a paleos_unified one with a file.
    """
    from ..eos.dispatch import _is_paleos_api
    from ..eos.interpolation import _ensure_unified_cache
    from ..mixing import DISSOLVED_H2_P_FLOOR, _get_mushy_zone_factor, is_dissolved_h2

    out = []
    for vol_eos, (w_liquid, w_solid) in active.items():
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
        if not vol_mat.get('eos_file'):
            raise ValueError(
                f'paleos_unified volatile entry for {vol_eos!r} carries no eos_file'
            )
        cached = _ensure_unified_cache(vol_mat['eos_file'], interpolation_cache)
        table = {**_extract_sub_args(cached, 'vol'), **_extract_liquidus(cached, 'vol')}
        table = {k.removeprefix('vol_'): v for k, v in table.items()}
        table['mushy_zone_factor'] = float(_get_mushy_zone_factor(vol_eos, mushy_zone_factors))
        rho_min, rho_scale = _vapour_weight(vol_eos, condensed_rho_min, condensed_rho_scale)
        dissolved = is_dissolved_h2(vol_eos, volatile_profile)
        out.append(
            {
                'w_liquid': w_liquid,
                'w_solid': w_solid,
                'rho_min': rho_min,
                'rho_scale': rho_scale,
                'dissolved': dissolved,
                'p_floor': DISSOLVED_H2_P_FLOOR if dissolved else 0.0,
                'table': table,
            }
        )
    return tuple(out)


def _vapour_weight(eos_name, condensed_rho_min, condensed_rho_scale):
    """Centre and width [kg/m^3] of the vapour weight of one component, as
    ``calculate_mixed_density`` resolves them: its own value, else the config, else the default."""
    from .. import mixing

    if condensed_rho_min is None:
        condensed_rho_min = mixing.CONDENSED_RHO_MIN_DEFAULT
    if condensed_rho_scale is None:
        condensed_rho_scale = mixing.CONDENSED_RHO_SCALE_DEFAULT
    return (
        mixing._COMPONENT_RHO_MIN.get(eos_name, float(condensed_rho_min)),
        mixing._COMPONENT_RHO_SCALE.get(eos_name, float(condensed_rho_scale)),
    )


def _melting_curve_nodes(solidus_func, liquidus_func, n=400, tol=2e-7):
    """Nodes on which linear interpolation in (log10 P, log10 T) gives both melting curves.

    Parameters
    ----------
    solidus_func, liquidus_func : callable
        Melting temperature [K] at a pressure [Pa].
    n : int
        Number of equal cells in log10 P from 1 bar to 5 TPa to start from.
    tol : float
        Largest error in log10 T at the middle of a cell; a cell that misses it is halved.

    Returns
    -------
    tuple of ndarray
        log10 P [Pa], log10 of the solidus and log10 of the liquidus [K] at the nodes.

    Notes
    -----
    Where a curve goes from one published fit to the next it has a kink (PALEOS, 2.55 GPa) or a
    jump (Monteux et al. 2016, 20 GPa). Within a cell with either one, the largest error is at
    most twice that at the middle. A jump, and the end of a tabulated curve (NaN beyond it),
    lie between 2 neighbouring floating-point numbers; exactly at either one, rounding decides
    which side JAX takes.
    """

    def curves(x):
        return np.log10([float(solidus_func(10.0**x)), float(liquidus_func(10.0**x))])

    def between(a, b):
        middle = 0.5 * (a[0] + b[0]), curves(0.5 * (a[0] + b[0]))
        off = np.abs(middle[1] - 0.5 * (a[1] + b[1])) > tol
        end = np.isnan(a[1]) != np.isnan(b[1])  # a tabulated curve has no value on one side
        if not np.any(off | end) or not a[0] < middle[0] < b[0]:
            return []
        return [*between(a, middle), middle, *between(middle, b)]

    start = [(x, curves(x)) for x in np.linspace(5.0, np.log10(5e12), n + 1)]
    nodes = start[:1]
    for a, b in zip(start, start[1:]):
        nodes += [*between(a, b), b]
    log_p, log_t = map(np.array, zip(*nodes))
    return log_p, *log_t.T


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
    volatile_profile=None,  # VolatileProfile of a wet mantle
    surface_pressure=0.0,  # target surface pressure [Pa], for pad_after_stop
    core_temperature_arrays=None,  # (P_arr, T_arr): core T(P), checked by solver.main
):
    """Drop-in replacement for ``solve_structure`` using the JAX path.

    Returns (mass_enclosed, gravity, pressure) numpy arrays on the
    ``radii`` grid, matching numpy's solve_structure output contract.

    Temperature input
    -----------------
    ``temperature_arrays`` or ``temperature_function`` carries the T profile:

    * ``temperature_arrays = (r_arr, T_arr)`` — explicit r-indexed T
      profile. The JAX RHS interpolates T directly on radius
      (``T_axis_is_radius=True``). Use this when the caller's T is
      naturally a function of r alone (e.g. PROTEUS'
      ``update_structure_from_interior`` with SPIDER/Aragog's T(r)
      staggered grid).

    * ``temperature_function(r, P) -> T`` — a Python callable whose
      attribute ``axis`` states the one variable T depends on, 'radius'
      or 'pressure'. The wrapper samples it there
      (``_tabulate_temperature``) and caches the table per function
      object and radial grid. Its attribute ``core``, the temperature
      function of the core nodes, must have the axis 'pressure'.

    If neither is provided, the RHS uses a constant 3000 K fallback
    (bench idealisation only; not physically meaningful for real
    structure solves).

    When both are given, the arrays win.

    Raises
    ------
    ValueError
        When a temperature function states no axis or gives an invalid T, when that of the
        core is on the radius, or when the central pressure is above a pressure table.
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
    if 'ice_layer' in layer_mixtures:
        raise ValueError('JAX path requires a core and a mantle only, got an ice_layer')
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

    # Without a profile only a single-component mantle has a JAX density (the uniform-spread
    # mean is not ported); with one, any paleos_unified volatiles beside the silicate.
    mantle_lm = layer_mixtures['mantle']
    active = {}
    if volatile_profile is not None:
        active = _validate_wet_mantle(volatile_profile, mantle_lm, material_dictionaries)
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

    volatiles = _volatile_args(
        active,
        volatile_profile,
        material_dictionaries,
        interpolation_cache,
        mushy_zone_factors,
        condensed_rho_min,
        condensed_rho_scale,
    )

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

    # temperature_arrays win over temperature_function: the solver always passes the function
    # of its own temperature mode, also when the caller gives arrays.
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
            if getattr(f, 'axis', None) == 'pressure' and y0[2] > 10.0**_LOG_P_TABLE_MAX:
                raise ValueError(f'central pressure {y0[2]:.3g} Pa above the T table (1e14 Pa)')
            key = id(f), radii_arr.tobytes()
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
                raise ValueError('JAX path: the core temperature is on the radius')
            core_temperature_arrays = (10.0**grid, values)

    if _PROFILE:  # pragma: no cover - dev profiling, gated on ZALMOXIS_JAX_PROFILE
        _PHASE_TIMES['adiabat_tab'] += _time.perf_counter() - _p_t0
        _p_t0 = _time.perf_counter()

    # Both melting curves as log T on nodes in log P from 1 bar to 5 TPa.
    # Missing curves are valid for an all-unified mantle: NaN tables send phi to the same
    # 0.5 fallback numpy uses; a 2-phase Tdep mantle needs the curves.
    if solidus_func is None or liquidus_func is None:
        if not mantle_is_unified:
            raise ValueError(
                'JAX path needs solidus/liquidus functions for a PALEOS-2phase mantle'
            )
        _nan4 = np.full(4, np.nan)
        _entry = {
            'melt_log_p': np.array([8.0, 9.0, 10.0, 11.0]),
            'log_T_liq_table': _nan4,
            'log_T_sol_table': _nan4,
        }
        _key = None
    else:
        _key = (id(solidus_func), id(liquidus_func))
        _hit = _MELT_TABLE_CACHE.get(_key)
        _same = _hit is not None and _hit[0] is solidus_func and _hit[1] is liquidus_func
        _entry = _hit[2] if _same else None
    if _entry is None:
        log_p, log_T_sol, log_T_liq = _melting_curve_nodes(solidus_func, liquidus_func)
        _entry = {
            'melt_log_p': log_p,
            'log_T_liq_table': log_T_liq,
            'log_T_sol_table': log_T_sol,
        }
        if len(_MELT_TABLE_CACHE) > 64:
            _MELT_TABLE_CACHE.pop(next(iter(_MELT_TABLE_CACHE)))
        _MELT_TABLE_CACHE[_key] = (solidus_func, liquidus_func, _entry)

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
    jax_args.update(_entry)

    if volatiles:
        jax_args['volatiles'] = volatiles
        jax_args['sil_rho_min'], jax_args['sil_rho_scale'] = _vapour_weight(
            mantle_eos, condensed_rho_min, condensed_rho_scale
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
