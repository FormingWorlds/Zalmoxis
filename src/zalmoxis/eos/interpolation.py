"""Shared interpolation helpers for PALEOS EOS tables.

Provides table loading, bilinear interpolation, and per-cell temperature
clamping used by all PALEOS-based EOS lookups.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import logging
import math
import os
import pickle
import threading
import types
import uuid

import numpy as np
from scipy.interpolate import (
    NearestNDInterpolator,
    RegularGridInterpolator,
)

from .mantle_melt_water import get_mantle_melt_water
from .melt_overlay import get_melt_heat, melt_grids, refuse_unified_melt
from .paleos_overlay import as_in_file, brg_cells, nabla_ad_factor
from .registry_guard import StaleTableError, file_md5, verify, verify_digest

logger = logging.getLogger('fwl.' + __name__)

# Track whether the per-cell clamping warning has been issued for each file,
# to avoid flooding the log with repeated messages.
_paleos_clamp_warned = set()


def require_eos_file(eos_file):
    """Raise unless an EOS or melting-curve file is present and, for a PALEOS table, current.

    A ``data/`` folder is a link into FWL_DATA, so a table behind a link whose
    target is gone (a moved FWL_DATA or a pruned version) names that link and
    the setup script that remakes it. A PALEOS table must have the md5 the
    fwl-io registry pins (:func:`zalmoxis.eos.registry_guard.verify`).

    Raises
    ------
    FileNotFoundError
        If ``eos_file`` is not a file.
    StaleTableError
        If ``eos_file`` is a PALEOS table that differs from its pinned release, or
        (:class:`~zalmoxis.eos.registry_guard.MissingFwlIoError`) if fwl-io cannot be
        imported.
    """
    if os.path.isfile(eos_file):
        verify(eos_file)
        return
    path = os.path.abspath(eos_file)
    while path != os.path.dirname(path):
        if os.path.islink(path) and not os.path.exists(path):
            raise FileNotFoundError(
                f'Data file {eos_file} is missing: {path} links to {os.readlink(path)}, '
                'which does not exist; run bash tools/setup/get_zalmoxis.sh to relink it'
            )
        path = os.path.dirname(path)
    raise FileNotFoundError(
        f'Data file {eos_file} is missing; for a file under data/, run bash '
        'tools/setup/get_zalmoxis.sh, remove any data/ path it lists at the end, and run it again'
    )


# One row of a PALEOS table: P, T, rho, u, s, cp, cv, alpha, nabla_ad, phase label.
ROW_DTYPE = [(f'c{i}', float) for i in range(9)] + [('phase', 'U32')]


def read_table_columns(eos_file, usecols, dtype=float):
    """Read whitespace-separated columns of a PALEOS text table, skipping ``#`` comments.

    ``dtype`` may be a structured dtype with one field per column in ``usecols``.
    Give string fields a width (``'U32'``): an unsized ``str`` makes numpy read
    in chunks and warn about the comment lines.

    ``np.loadtxt`` parses these 50-140 MB files several times faster than
    ``np.genfromtxt`` and returns the same arrays for numeric input. A token
    that is not a number (``N/A``, ``---``) raises ``ValueError`` where
    ``genfromtxt`` gave NaN. The file must exist, and a PALEOS table must be its pinned
    release (:func:`require_eos_file`).
    """
    require_eos_file(eos_file)
    return np.loadtxt(eos_file, usecols=usecols, dtype=dtype, comments='#')


def _nearest_fallbacks(coords, density, nabla_ad):
    """Return the nearest-neighbour interpolators of density and nabla_ad over ``coords``.

    ``coords`` holds pairs of log10(P [Pa]) and log10(T [K]), ``density`` is in kg/m^3 and
    ``nabla_ad``, d ln T / d ln P at constant entropy, has no unit. Nodes with a non-finite
    nabla_ad are left out of the second interpolator. Without such a node both search the same
    nodes, so they share one KD tree.
    """
    density_nn = NearestNDInterpolator(coords, density)
    finite = np.isfinite(nabla_ad)
    if finite.all():
        nabla_ad_nn = copy.copy(density_nn)
        nabla_ad_nn.values = nabla_ad
    else:
        nabla_ad_nn = NearestNDInterpolator(coords[finite], nabla_ad[finite])
    return density_nn, nabla_ad_nn


def load_paleos_table(eos_file):
    """Load a PALEOS MgSiO3 table and build RegularGridInterpolator objects.

    The PALEOS tables have 10 columns (SI units):
    P, T, rho, u, s, cp, cv, alpha, nabla_ad, phase_id(string).
    The grid is log-uniform in both P and T with 150 points per decade.
    Some grid cells are missing (unconverged corners), filled with NaN.
    A P=0 row may exist and is excluded for log interpolation. A table of MgSiO3 melt gets the
    melt of the option in :mod:`zalmoxis.eos.melt_overlay`.

    Parameters
    ----------
    eos_file : str
        Path to the PALEOS table file.

    Returns
    -------
    dict
        Cache entry with keys:
        - ``'type'``: ``'paleos'``
        - ``'density_interp'``: RegularGridInterpolator for rho(log10P, log10T)
        - ``'nabla_ad_interp'``: RegularGridInterpolator for nabla_ad(log10P, log10T)
        - ``'s_grid'``, ``'cp_grid'``, ``'brg_cells'``: entropy, heat capacity and the
          bridgmanite and post-perovskite cells, for :func:`brg_nabla_ad`
        - ``'p_min'``, ``'p_max'``: pressure bounds in Pa
        - ``'t_min'``, ``'t_max'``: temperature bounds in K

    Raises
    ------
    ValueError
        If a data line holds a token that is not a number (``N/A``, ``---``,
        ``1.0D+00``, a byte-order mark, ``1_0``). Every ``#`` line is a
        comment; a header line without ``#`` is such a token.
    StaleTableError
        If the option ``'twostate'`` is selected and the melt of the table is unknown, or the
        table holds solid MgSiO3 as well.
    """
    require_eos_file(eos_file)
    rows = read_table_columns(eos_file, range(10), dtype=ROW_DTYPE)
    rows = rows[rows['c0'] > 0]  # log10(0) is undefined
    pressures, temps = rows['c0'], rows['c1']

    # Work in log10 space for the grid axes
    log_p = np.log10(pressures)
    log_t = np.log10(temps)

    unique_log_p = np.unique(log_p)
    unique_log_t = np.unique(log_t)

    n_p = len(unique_log_p)
    n_t = len(unique_log_t)

    # Build 2D grids filled with NaN for missing cells
    density_grid, nabla_ad_grid, s_grid, cp_grid = np.full((4, n_p, n_t), np.nan)
    is_brg, brg_grid = brg_cells(rows['phase']), np.zeros((n_p, n_t), dtype=bool)

    # Map log_p and log_t values to grid indices
    p_idx_map = {v: i for i, v in enumerate(unique_log_p)}
    t_idx_map = {v: i for i, v in enumerate(unique_log_t)}

    for k in range(len(pressures)):
        ip = p_idx_map[log_p[k]]
        it = t_idx_map[log_t[k]]
        density_grid[ip, it] = rows['c2'][k]
        nabla_ad_grid[ip, it] = rows['c8'][k]
        s_grid[ip, it] = rows['c4'][k]
        cp_grid[ip, it] = rows['c5'][k]
        brg_grid[ip, it] = is_brg[k]

    refuse_unified_melt(rows, 'phase', eos_file)
    melt = melt_grids(unique_log_p, unique_log_t, s_grid, rows['phase'], eos_file)
    if melt:  # writable copies, as SciPy evaluates a read-only grid on another path
        density_grid, nabla_ad_grid, s_grid, cp_grid = (
            melt[name].copy() for name in ('rho', 'nabla_ad', 's', 'cp')
        )

    density_interp = RegularGridInterpolator(
        (unique_log_p, unique_log_t),
        density_grid,
        bounds_error=False,
        fill_value=np.nan,
    )
    nabla_ad_interp = RegularGridInterpolator(
        (unique_log_p, unique_log_t),
        nabla_ad_grid,
        bounds_error=False,
        fill_value=np.nan,
    )

    # Per-pressure valid T bounds for per-cell clamping.
    # At each pressure row, find the min and max log10(T) with finite density.
    # This lets us clamp queries into the valid domain when the grid has NaN
    # holes in the corners (e.g. high T at low P in the liquid table).
    logt_valid_min = np.full(n_p, np.nan)
    logt_valid_max = np.full(n_p, np.nan)
    for ip in range(n_p):
        finite_mask = np.isfinite(density_grid[ip, :])
        if finite_mask.any():
            valid_indices = np.where(finite_mask)[0]
            logt_valid_min[ip] = unique_log_t[valid_indices[0]]
            logt_valid_max[ip] = unique_log_t[valid_indices[-1]]

    # Nearest-neighbor fallback interpolators built from valid cells only.
    # Used when bilinear interpolation returns NaN near the ragged domain
    # boundary (a valid cell neighboring a NaN cell poisons bilinear output).
    valid_cells = np.isfinite(density_grid)
    ip_valid, it_valid = np.where(valid_cells)
    coords_valid = np.column_stack([unique_log_p[ip_valid], unique_log_t[it_valid]])

    density_nn, nabla_ad_nn = _nearest_fallbacks(
        coords_valid, density_grid[valid_cells], nabla_ad_grid[valid_cells]
    )

    # Precompute grid spacing for O(1) bilinear interpolation.
    dlog_p = (unique_log_p[-1] - unique_log_p[0]) / (n_p - 1) if n_p > 1 else 1.0
    dlog_t = (unique_log_t[-1] - unique_log_t[0]) / (n_t - 1) if n_t > 1 else 1.0

    return {
        'type': 'paleos',
        'density_interp': density_interp,
        'nabla_ad_interp': nabla_ad_interp,
        'density_nn': density_nn,
        'nabla_ad_nn': nabla_ad_nn,
        'p_min': 10.0 ** unique_log_p[0],
        'p_max': 10.0 ** unique_log_p[-1],
        't_min': 10.0 ** unique_log_t[0],
        't_max': 10.0 ** unique_log_t[-1],
        'unique_log_p': unique_log_p,
        'unique_log_t': unique_log_t,
        'logt_valid_min': logt_valid_min,
        'logt_valid_max': logt_valid_max,
        # Fast bilinear interpolation data
        'density_grid': density_grid,
        'nabla_ad_grid': nabla_ad_grid,
        's_grid': s_grid,
        'cp_grid': cp_grid,
        'brg_cells': brg_grid,
        'logp_min': unique_log_p[0],
        'logp_max': unique_log_p[-1],
        'logt_min': unique_log_t[0],
        'logt_max': unique_log_t[-1],
        'dlog_p': dlog_p,
        'dlog_t': dlog_t,
        'n_p': n_p,
        'n_t': n_t,
    }


def load_paleos_unified_table(eos_file):
    """Load a unified PALEOS table (single file per material) and build interpolators.

    The unified tables use the same 10-column format as the 2-phase tables
    (P, T, rho, u, s, cp, cv, alpha, nabla_ad, phase_id) but contain all
    stable phases for a material in a single file. The thermodynamically
    stable phase at each (P, T) is encoded in the phase column.

    In addition to density and nabla_ad interpolators, this function
    extracts the liquidus boundary from the phase column: for each pressure
    row, it finds the lowest temperature where the phase is 'liquid'.

    Parameters
    ----------
    eos_file : str
        Path to the unified PALEOS table file.

    Returns
    -------
    dict
        Cache entry with keys:
        - ``'type'``: ``'paleos_unified'``
        - ``'density_interp'``: RegularGridInterpolator for rho(log10P, log10T)
        - ``'nabla_ad_interp'``: RegularGridInterpolator for nabla_ad(log10P, log10T)
        - ``'s_grid'``, ``'cp_grid'``, ``'brg_cells'``: entropy, heat capacity and the
          bridgmanite and post-perovskite cells, for :func:`brg_nabla_ad`
        - ``'density_nn'``, ``'nabla_ad_nn'``: NearestNDInterpolator fallbacks
        - ``'p_min'``, ``'p_max'``: pressure bounds in Pa
        - ``'t_min'``, ``'t_max'``: temperature bounds in K
        - ``'unique_log_p'``: unique log10(P) grid values
        - ``'logt_valid_min'``, ``'logt_valid_max'``: per-pressure T bounds
        - ``'liquidus_log_p'``: log10(P) array for the extracted liquidus
        - ``'liquidus_log_t'``: log10(T_liquidus) array at each pressure
        - ``'phase_codes'``: 2D int8 array of positions in ``'phase_labels'``
        - ``'phase_labels'``: the phase labels of the table; read one node with
          :func:`phase_label`. The first one, ``''``, marks a node without a row.

    Raises
    ------
    StaleTableError
        If the rows with P > 0 have more than 127 different phase labels, which int8
        cannot count.
    """
    require_eos_file(eos_file)
    # Single-pass read: parse numeric columns and phase string together.
    # Avoids the 2x penalty of calling genfromtxt twice on 50-140 MB files.
    numeric_rows = []
    codes = {'': 0}  # phase label -> code
    row_codes = []
    with open(eos_file) as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            numeric_rows.append([float(x) for x in parts[:9]])
            label = parts[9] if len(parts) > 9 else ''
            # A row without P > 0 is dropped below, so its label takes no code
            code = codes.setdefault(label, len(codes)) if numeric_rows[-1][0] > 0 else 0
            if code > np.iinfo(np.int8).max:
                raise StaleTableError(
                    f'{eos_file}, line {number}: phase label {label!r} is number {code} of '
                    'the table, which can have at most 127 different labels'
                )
            row_codes.append(code)

    data_numeric = np.array(numeric_rows)

    pressures = data_numeric[:, 0]
    temps = data_numeric[:, 1]
    densities, entropies, heat_capacities, nabla_ad = data_numeric[:, [2, 4, 5, 8]].T

    # Filter out P=0 rows
    valid = pressures > 0
    pressures = pressures[valid]
    temps = temps[valid]
    densities = densities[valid]
    entropies = entropies[valid]
    heat_capacities = heat_capacities[valid]
    nabla_ad = nabla_ad[valid]
    row_codes = np.array(row_codes, dtype=np.int8)[valid]

    # Work in log10 space
    log_p = np.log10(pressures)
    log_t = np.log10(temps)

    unique_log_p = np.unique(log_p)
    unique_log_t = np.unique(log_t)

    n_p = len(unique_log_p)
    n_t = len(unique_log_t)

    # Build 2D grids
    density_grid, nabla_ad_grid, s_grid, cp_grid = np.full((4, n_p, n_t), np.nan)
    phase_codes = np.zeros((n_p, n_t), dtype=np.int8)

    p_idx_map = {v: i for i, v in enumerate(unique_log_p)}
    t_idx_map = {v: i for i, v in enumerate(unique_log_t)}

    for k in range(len(pressures)):
        ip = p_idx_map[log_p[k]]
        it = t_idx_map[log_t[k]]
        density_grid[ip, it] = densities[k]
        nabla_ad_grid[ip, it] = nabla_ad[k]
        s_grid[ip, it] = entropies[k]
        cp_grid[ip, it] = heat_capacities[k]
        phase_codes[ip, it] = row_codes[k]

    density_interp = RegularGridInterpolator(
        (unique_log_p, unique_log_t),
        density_grid,
        bounds_error=False,
        fill_value=np.nan,
    )
    nabla_ad_interp = RegularGridInterpolator(
        (unique_log_p, unique_log_t),
        nabla_ad_grid,
        bounds_error=False,
        fill_value=np.nan,
    )

    # Per-pressure valid T bounds
    logt_valid_min = np.full(n_p, np.nan)
    logt_valid_max = np.full(n_p, np.nan)
    for ip in range(n_p):
        finite_mask = np.isfinite(density_grid[ip, :])
        if finite_mask.any():
            valid_indices = np.where(finite_mask)[0]
            logt_valid_min[ip] = unique_log_t[valid_indices[0]]
            logt_valid_max[ip] = unique_log_t[valid_indices[-1]]

    # Nearest-neighbor fallback interpolators
    valid_cells = np.isfinite(density_grid)
    ip_valid, it_valid = np.where(valid_cells)
    coords_valid = np.column_stack([unique_log_p[ip_valid], unique_log_t[it_valid]])

    density_nn, nabla_ad_nn = _nearest_fallbacks(
        coords_valid, density_grid[valid_cells], nabla_ad_grid[valid_cells]
    )

    # Extract liquidus boundary from the phase column.
    # For each pressure row, find the lowest T where phase == 'liquid'.
    liquidus_log_p = []
    liquidus_log_t = []
    for ip in range(n_p):
        liquid_mask = phase_codes[ip, :] == codes.get('liquid', -1)
        if liquid_mask.any():
            first_liquid_idx = np.where(liquid_mask)[0][0]
            liquidus_log_p.append(unique_log_p[ip])
            liquidus_log_t.append(unique_log_t[first_liquid_idx])

    liquidus_log_p = np.array(liquidus_log_p)
    liquidus_log_t = np.array(liquidus_log_t)

    # Precompute grid spacing for O(1) bilinear interpolation.
    # Both PALEOS and Chabrier grids are log-uniform (constant dlogP, dlogT).
    dlog_p = (unique_log_p[-1] - unique_log_p[0]) / (n_p - 1) if n_p > 1 else 1.0
    dlog_t = (unique_log_t[-1] - unique_log_t[0]) / (n_t - 1) if n_t > 1 else 1.0

    # Verify grid is log-uniform (required for O(1) bilinear interpolation)
    if n_p > 2:
        p_spacings = np.diff(unique_log_p)
        if not np.allclose(p_spacings, dlog_p, rtol=1e-3):
            logger.warning(
                f'P grid is not log-uniform: spacing range '
                f'[{p_spacings.min():.6f}, {p_spacings.max():.6f}] '
                f'vs mean {dlog_p:.6f}. Bilinear interpolation may be inaccurate.'
            )
    if n_t > 2:
        t_spacings = np.diff(unique_log_t)
        if not np.allclose(t_spacings, dlog_t, rtol=1e-3):
            logger.warning(
                f'T grid is not log-uniform: spacing range '
                f'[{t_spacings.min():.6f}, {t_spacings.max():.6f}] '
                f'vs mean {dlog_t:.6f}. Bilinear interpolation may be inaccurate.'
            )

    return {
        'type': 'paleos_unified',
        'density_interp': density_interp,
        'nabla_ad_interp': nabla_ad_interp,
        'density_nn': density_nn,
        'nabla_ad_nn': nabla_ad_nn,
        'p_min': 10.0 ** unique_log_p[0],
        'p_max': 10.0 ** unique_log_p[-1],
        't_min': 10.0 ** unique_log_t[0],
        't_max': 10.0 ** unique_log_t[-1],
        'unique_log_p': unique_log_p,
        'unique_log_t': unique_log_t,
        'logt_valid_min': logt_valid_min,
        'logt_valid_max': logt_valid_max,
        'liquidus_log_p': liquidus_log_p,
        'liquidus_log_t': liquidus_log_t,
        'phase_codes': phase_codes,
        'phase_labels': tuple(codes),
        # Fast bilinear interpolation data
        'density_grid': density_grid,
        'nabla_ad_grid': nabla_ad_grid,
        's_grid': s_grid,
        'cp_grid': cp_grid,
        'brg_cells': brg_cells(np.array(tuple(codes), dtype=object))[phase_codes],
        'logp_min': unique_log_p[0],
        'logp_max': unique_log_p[-1],
        'logt_min': unique_log_t[0],
        'logt_max': unique_log_t[-1],
        'dlog_p': dlog_p,
        'dlog_t': dlog_t,
        'n_p': n_p,
        'n_t': n_t,
    }


def phase_label(cached, ip, it):
    """Return the phase label of node (``ip``, ``it``) of a unified table entry, ``''`` where
    the table has no row."""
    return cached['phase_labels'][cached['phase_codes'][ip, it]]


def _fast_bilinear(log_p, log_t, grid, cached):
    """O(1) bilinear interpolation on a log-uniform grid (scalar).

    Optimized for the hot path: called ~2M times per structure solve.
    Uses direct floor indexing (no rounding, no max/min builtins).

    Parameters
    ----------
    log_p : float
        log10 of pressure, already clamped to grid bounds.
    log_t : float
        log10 of temperature, already clamped to valid range.
    grid : numpy.ndarray
        2D array of values, shape (n_p, n_t).
    cached : dict
        Cache entry with grid metadata.

    Returns
    -------
    float
        Interpolated value. NaN if any corner is NaN.
    """
    n_p_m2 = cached['n_p'] - 2
    n_t_m2 = cached['n_t'] - 2

    if n_p_m2 < 0 or n_t_m2 < 0:
        return grid[0, 0]

    # O(1) lower-bound index via floor division
    fp = (log_p - cached['logp_min']) / cached['dlog_p']
    ft = (log_t - cached['logt_min']) / cached['dlog_t']

    ip = int(fp)
    it = int(ft)

    # Clamp to valid range without max/min builtins
    if ip < 0:
        ip = 0
    elif ip > n_p_m2:
        ip = n_p_m2
    if it < 0:
        it = 0
    elif it > n_t_m2:
        it = n_t_m2

    # Fractional position within cell
    dp = fp - ip
    dt = ft - it
    if dp < 0.0:
        dp = 0.0
    elif dp > 1.0:
        dp = 1.0
    if dt < 0.0:
        dt = 0.0
    elif dt > 1.0:
        dt = 1.0

    # Bilinear blend
    omdp = 1.0 - dp
    omdt = 1.0 - dt
    return (
        grid[ip, it] * omdp * omdt
        + grid[ip, it + 1] * omdp * dt
        + grid[ip + 1, it] * dp * omdt
        + grid[ip + 1, it + 1] * dp * dt
    )


def brg_nabla_ad(cached, eos_file):
    """Return the entry of a structure table with nabla_ad for the selected bridgmanite entropy.

    For either PALEOS layout, return ``cached`` itself for ``'paleos'`` or when no node needs a
    correction. Otherwise make once, and keep in ``cached``, a copy whose nabla_ad grid is
    corrected before both of its interpolators are built, as in the export tables. ``eos_file``
    names the table in the error message.
    """
    if as_in_file():
        return cached
    if 'brg_nabla_ad' not in cached:
        factor = nabla_ad_factor(cached, eos_file)
        cached['brg_nabla_ad'] = None if factor is None else _scale_nabla_ad(cached, factor)
    corrected = cached['brg_nabla_ad']
    return cached if corrected is None else corrected


def _scale_nabla_ad(cached, factor):
    """Return a copy of a table entry with nabla_ad times ``factor`` at each node.

    Its grid is a read-only view, as the arrays of :func:`shared_table`.
    """
    log_p, log_t = cached['unique_log_p'], cached['unique_log_t']
    grid = cached['nabla_ad_grid'] * factor
    view = grid.view()
    view.flags.writeable = False
    valid = np.isfinite(cached['density_grid']) & np.isfinite(grid)
    ip, it = np.nonzero(valid)
    return cached | {  # s_grid and cp_grid stay those of the file
        'brg_nabla_ad': None,  # needs no correction
        'nabla_ad_grid': view,
        'nabla_ad_interp': RegularGridInterpolator(
            (log_p, log_t), grid, bounds_error=False, fill_value=np.nan
        ),
        'nabla_ad_nn': NearestNDInterpolator(
            np.column_stack([log_p[ip], log_t[it]]), grid[valid]
        ),
    }


def outside_table(P, T, cached):
    """Boolean array of the states (``P`` [Pa], ``T`` [K]) that a table entry clamps or cannot read.

    A state is outside where its pressure is outside the table, its temperature outside the
    valid band of its pressure row (where a read clamps it) or the bilinear density there is
    not finite (where a read takes the nearest neighbour).
    """

    def outside(p, t):
        if not cached['p_min'] <= p <= cached['p_max'] or not 0 < t < math.inf:
            return True
        lp, lt = math.log10(p), math.log10(t)
        clamped = _paleos_clamp_temperature(lp, lt, cached)[1]
        density = _fast_bilinear(lp, lt, cached['density_grid'], cached)
        return clamped or not math.isfinite(density)

    return np.array([outside(p, t) for p, t in zip(P, T)], dtype=bool)


def fast_bilinear_batch(log_p_arr, log_t_arr, grid, cached):
    """Vectorized O(1) bilinear interpolation on a log-uniform grid.

    Batch version of ``_fast_bilinear`` for arrays of query points.
    Uses numpy vectorized operations instead of Python loops, giving
    5-10x speedup over calling ``_fast_bilinear`` in a loop or using
    scipy ``RegularGridInterpolator`` for small-to-medium batches.

    Parameters
    ----------
    log_p_arr : numpy.ndarray
        1D array of log10(pressure) values.
    log_t_arr : numpy.ndarray
        1D array of log10(temperature) values (same length as log_p_arr).
    grid : numpy.ndarray
        2D array of values, shape (n_p, n_t).
    cached : dict
        Cache entry with grid metadata.

    Returns
    -------
    numpy.ndarray
        Interpolated values. NaN where any corner is NaN.
    """
    n_p = cached['n_p']
    n_t = cached['n_t']

    if n_p < 2 or n_t < 2:
        return np.full(len(log_p_arr), grid[0, 0])

    logp_min = cached['logp_min']
    logt_min = cached['logt_min']
    dlog_p = cached['dlog_p']
    dlog_t = cached['dlog_t']

    # O(1) index computation for log-uniform grids
    fp = (np.asarray(log_p_arr) - logp_min) / dlog_p
    ft = (np.asarray(log_t_arr) - logt_min) / dlog_t

    # Lower bounding indices (clamp to valid range)
    ip = np.clip(np.floor(fp).astype(int), 0, n_p - 2)
    it = np.clip(np.floor(ft).astype(int), 0, n_t - 2)

    # Fractional positions within cell
    ulp = cached['unique_log_p']
    ult = cached['unique_log_t']
    span_p = ulp[ip + 1] - ulp[ip]
    span_t = ult[it + 1] - ult[it]

    dp = np.where(span_p > 0, (np.asarray(log_p_arr) - ulp[ip]) / span_p, 0.0)
    dt = np.where(span_t > 0, (np.asarray(log_t_arr) - ult[it]) / span_t, 0.0)
    dp = np.clip(dp, 0.0, 1.0)
    dt = np.clip(dt, 0.0, 1.0)

    # Four corners
    v00 = grid[ip, it]
    v01 = grid[ip, it + 1]
    v10 = grid[ip + 1, it]
    v11 = grid[ip + 1, it + 1]

    # Bilinear blend
    return v00 * (1 - dp) * (1 - dt) + v01 * (1 - dp) * dt + v10 * dp * (1 - dt) + v11 * dp * dt


def _paleos_clamp_temperature(log_p, log_t, cached):
    """Clamp log10(T) to the per-pressure valid range of a PALEOS table.

    Uses O(1) index computation on the log-uniform pressure grid instead
    of np.interp (which does binary search on 1000+ elements). This is
    called millions of times in the scalar ODE path.

    Parameters
    ----------
    log_p : float
        log10 of pressure in Pa (already clamped to table bounds).
    log_t : float
        log10 of temperature in K.
    cached : dict
        PALEOS cache entry.

    Returns
    -------
    float
        Clamped log10(T).
    bool
        True if clamping was applied.
    """
    lt_min = cached['logt_valid_min']
    lt_max = cached['logt_valid_max']

    # O(1) path for log-uniform grids (has dlog_p metadata)
    if 'dlog_p' in cached:
        fp = (log_p - cached['logp_min']) / cached['dlog_p']
        n_p_m1 = cached['n_p'] - 2
        ip = int(fp)
        if ip < 0:
            ip = 0
        elif ip > n_p_m1:
            ip = n_p_m1
        frac = fp - ip
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        local_tmin = lt_min[ip] + frac * (lt_min[ip + 1] - lt_min[ip])
        local_tmax = lt_max[ip] + frac * (lt_max[ip + 1] - lt_max[ip])
    else:
        # Fallback for legacy/test cache dicts without grid metadata
        ulp = cached['unique_log_p']
        local_tmin = float(np.interp(log_p, ulp, lt_min))
        local_tmax = float(np.interp(log_p, ulp, lt_max))

    # Guard: NaN bounds near table edges
    if not (local_tmin == local_tmin and local_tmax == local_tmax):  # fast NaN check
        return log_t, False

    if log_t < local_tmin:
        return local_tmin, True
    elif log_t > local_tmax:
        return local_tmax, True
    return log_t, False


# Layout of the cached entry; a change to load_paleos_unified_table raises it.
CACHE_FORMAT = 3


def _code_text(code):
    """Return the bytecode, constants and names of ``code`` (nested code objects by the same
    rule, frozensets sorted), without its file name or line numbers."""
    consts = []
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            c = _code_text(c)
        elif isinstance(c, frozenset):
            c = sorted(map(repr, c))
        consts.append(repr(c))
    return f'{code.co_code.hex()}|{",".join(consts)}|{code.co_names}'


def _code_identity(fn):
    """Return the source of ``fn``, or when it cannot be read its :func:`_code_text` and the
    repr of its defaults."""
    try:
        return inspect.getsource(fn)
    except Exception:  # no source, or a source file that changed and no longer tokenizes
        return _code_text(fn.__code__) + repr((fn.__defaults__, fn.__kwdefaults__))


# The identity of the functions that build a cache entry, taken once at import
_CACHE_LOADER_CODE = '\n'.join(
    map(_code_identity, (load_paleos_unified_table, _nearest_fallbacks, brg_cells))
)


@functools.cache
def cache_builder():
    """Return the identity of the code that builds a cache entry: a digest of the identities of
    ``load_paleos_unified_table``, ``_nearest_fallbacks`` and ``brg_cells`` at import
    (:func:`_code_identity`) and the numpy and scipy versions."""
    import scipy

    text = f'{_CACHE_LOADER_CODE}\nnumpy {np.__version__}\nscipy {scipy.__version__}'
    return hashlib.sha256(text.encode()).hexdigest()


def write_cache_bytes(cache_path, body):
    """Write ``body`` after a line with its sha256, to a temporary file renamed into place.

    The temporary name is random: two nodes that share a data folder can have equal process
    numbers.
    """
    tmp = f'{cache_path}.tmp.{uuid.uuid4().hex}'
    try:
        with open(tmp, 'wb') as f:
            f.write(hashlib.sha256(body).hexdigest().encode() + b'\n')
            f.write(body)
        os.replace(tmp, cache_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_cache(cache_path, stored):
    """Write a cache payload with :func:`write_cache_bytes`."""
    write_cache_bytes(cache_path, pickle.dumps(stored, protocol=5))


def read_cache(cache_path):
    """Return a cache payload; ``_StaleCache`` unless its bytes match their sha256 line,
    so damaged bytes are never unpickled."""
    with open(cache_path, 'rb') as f:
        head, sep, body = f.read().partition(b'\n')
    if not sep or hashlib.sha256(body).hexdigest().encode() != head:
        raise _StaleCache(cache_path)
    return pickle.loads(body)


def cache_path_for(eos_file):
    """Return the binary cache path of a unified PALEOS table: ``x.cache-v3.pkl`` for ``x.dat``.

    The name holds the format, so installs with different formats can share a data folder and
    each keeps its own cache.
    """
    return f'{os.path.splitext(eos_file)[0]}.cache-v{CACHE_FORMAT}.pkl'


class _StaleCache(Exception):
    """Raised when a binary cache was not built from the text table beside it."""


def _stat_key(path):
    """Return (device, inode, size, mtime, ctime) of ``path``, or None when it cannot be read."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


# The tables this process holds, by reader, file name and resolved path
_TABLES: dict[tuple, dict] = {}
_TABLES_LOCK = threading.Lock()


def _renew_tables_lock():
    """Give a forked child a free lock: the thread that can hold the old one is not in it."""
    global _TABLES_LOCK
    _TABLES_LOCK = threading.Lock()


if hasattr(os, 'register_at_fork'):  # not on Windows
    os.register_at_fork(after_in_child=_renew_tables_lock)


def table_version(eos_file):
    """Return the resolved path and the :func:`_stat_key` of ``eos_file``, for a table that
    cannot be read also that of the binary cache that stands in for it, and the selected melt
    with its water, so a table that was read with another melt counts as changed."""
    cache = None if os.access(eos_file, os.R_OK) else _stat_key(cache_path_for(eos_file))
    melt = get_melt_heat(), get_mantle_melt_water()
    return os.path.realpath(eos_file), _stat_key(eos_file), cache, melt


def shared_table(eos_file, read):
    """Return the entry that ``read(eos_file)`` gives, read once per process and file version.

    Every caller gets the same dict. Its arrays are read-only views, so a write into one stops
    with an error. The arrays inside the interpolators stay writable, because SciPy evaluates a
    read-only grid on another path, which can change the last bits: do not write into them.

    Parameters
    ----------
    eos_file : str
        Path to the table. Paths with one file name that resolve to one file share its entry;
        a link with another name is read by itself, because ``read`` checks the name.
    read : callable
        Reader of the table, called with ``eos_file`` for a table that is not held or whose
        :func:`table_version` changed since it was read.

    Returns
    -------
    dict
        The entry, with ``eos_file`` and the version of the file under ``'file_version'``: None
        for a file that changed during the read, so that the next lookup reads it again.
    """
    with _TABLES_LOCK:
        version = table_version(eos_file)
        key = read, os.path.basename(eos_file), version[0]
        if key not in _TABLES or _TABLES[key]['file_version'] != version:
            # Free every replaced table before the new one is read
            for held in [k for k, v in _TABLES.items() if _changed(v, v['eos_file'])]:
                del _TABLES[held]
            entry = read(eos_file)
            for name, value in entry.items():
                if isinstance(value, np.ndarray):
                    entry[name] = value.view()
                    entry[name].flags.writeable = False
            entry['eos_file'] = eos_file
            entry['file_version'] = version if table_version(eos_file) == version else None
            _TABLES[key] = entry
        return _TABLES[key]


def _changed(entry, path):
    """Return whether ``path`` leads to another file version than the one of ``entry``."""
    return entry['file_version'] != table_version(path)


def drop_changed_tables(interpolation_functions):
    """Remove the shared tables whose file changed since they were read from a cache that lives
    longer than one structure solve; the next lookup reads them again.

    Call it between solves: the solves of one process use one cache, and a solve in progress
    must keep its tables.
    """
    for path, entry in list(interpolation_functions.items()):
        if isinstance(entry, dict) and 'file_version' in entry and _changed(entry, path):
            interpolation_functions.pop(path, None)


def _ensure_unified_cache(eos_file, interpolation_functions):
    """Return the shared entry of a unified PALEOS table, through an interpolation cache.

    Parameters
    ----------
    eos_file : str
        Path to the unified PALEOS table file.
    interpolation_functions : dict
        Interpolation cache of the caller. It gets a reference to the entry of
        :func:`shared_table` on the first lookup, and later lookups do not check the file.

    Returns
    -------
    dict
        The entry for this file.

    Raises
    ------
    StaleTableError
        If the table holds the PALEOS melt of MgSiO3 and another melt is selected.
    """
    if eos_file not in interpolation_functions:
        entry = shared_table(eos_file, _read_unified_table)
        refuse_unified_melt(entry, 'phase_labels', eos_file)
        interpolation_functions[eos_file] = entry
    return interpolation_functions[eos_file]


def _read_unified_cache(eos_file, source_md5):
    """Return the entry in the binary cache of ``eos_file``, or None when it cannot be used.

    The cache must hold the layout and the :func:`cache_builder` of this code and the md5 of
    the table, ``source_md5``. With None, for a table that cannot be read, its md5 must be a
    pinned one (:class:`StaleTableError` otherwise).
    """
    cache_path = cache_path_for(eos_file)
    try:
        stored = read_cache(cache_path)
        if (
            not isinstance(stored, dict)
            or stored.get('format') != CACHE_FORMAT
            or stored.get('builder') != cache_builder()
            or 'entry' not in stored
        ):
            raise _StaleCache(cache_path)
        if source_md5 is None:
            verify_digest(eos_file, stored.get('source_md5'), label=cache_path)
        elif stored.get('source_md5') != source_md5:
            raise _StaleCache(cache_path)
        logger.debug('Loaded PALEOS cache from %s', cache_path)
        return stored['entry']
    except FileNotFoundError:
        logger.info('Loading PALEOS table from text: %s', eos_file)
    except _StaleCache:
        logger.info(
            'PALEOS binary cache %s was not built from %s; rebuilding from text table',
            cache_path,
            eos_file,
        )
    except (OSError, EOFError, pickle.UnpicklingError, ImportError, AttributeError) as exc:
        # The reason tells a cache of another scipy build from a damaged or closed file.
        logger.info(
            'PALEOS binary cache %s could not be loaded (%s: %s); rebuilding from text table',
            cache_path,
            type(exc).__name__,
            exc,
        )
        logger.debug('PALEOS cache load failure traceback', exc_info=True)
    return None


def _source_identity(eos_file):
    """Return the :func:`_stat_key` and the md5 of a table after the check of its release,
    which can fetch the file again."""
    require_eos_file(eos_file)
    return _stat_key(eos_file), file_md5(eos_file)


def _read_unified_table(eos_file):
    """Return the entry of a unified PALEOS table from its binary cache, else from the text.

    A text read saves the binary cache where the folder can be written. A readable table must
    be current (:func:`require_eos_file`).

    Raises
    ------
    StaleTableError
        If the table is not its pinned release, or changes during two reads in a row.
    """
    source_md5 = before = None
    if os.path.isfile(eos_file) and os.access(eos_file, os.R_OK):
        before, source_md5 = _source_identity(eos_file)
    entry = _read_unified_cache(eos_file, source_md5)
    if entry is not None:
        return entry
    entry = load_paleos_unified_table(eos_file)
    if _stat_key(eos_file) != before:
        logger.warning('%s changed while it was read; reading it again', eos_file)
        before, source_md5 = _source_identity(eos_file)
        entry = load_paleos_unified_table(eos_file)
        if _stat_key(eos_file) != before:
            raise StaleTableError(f'{eos_file} changed while it was read, twice')
    cache_path = cache_path_for(eos_file)
    stored = {
        'format': CACHE_FORMAT,
        'builder': cache_builder(),
        'source_md5': source_md5,
        'entry': entry,
    }
    try:
        write_cache(cache_path, stored)
        logger.info('Saved PALEOS binary cache: %s', cache_path)
    except OSError:
        logger.debug('Could not save cache to %s', cache_path)
    return entry
