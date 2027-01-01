"""Export Zalmoxis/PALEOS EOS data to SPIDER-compatible P-S format.

SPIDER uses entropy-pressure (P-S) coordinates for its 2D EOS lookup
tables and 1D phase boundaries. Zalmoxis and the PALEOS unified tables
use pressure-temperature (P-T) coordinates. This module converts
between the two coordinate systems.

Phase boundary conversion:
    T(P) melting curves -> S(P) phase boundaries via direct PALEOS
    S(P,T) lookup. With the two-phase tables, the table generation below
    replaces the solidus by the one read back from its solid table.

Full EOS table generation:
    PALEOS P-T tables -> SPIDER P-S tables for density, temperature,
    heat capacity, thermal expansion, and adiabatic gradient, split
    into separate solid and melt files.
"""

from __future__ import annotations

import logging
import os
import stat
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from zalmoxis.eos.interpolation import ROW_DTYPE, read_table_columns, require_eos_file
from zalmoxis.eos.mantle_melt_water import (
    dilution_entropy,
    get_mantle_melt_water,
    melting_entropy,
)
from zalmoxis.eos.mantle_melting_curve import get_mantle_melting_curve
from zalmoxis.eos.melt_overlay import get_melt_heat, melt_grids, refuse_unified_melt
from zalmoxis.eos.paleos_overlay import as_in_file, shift_table
from zalmoxis.eos.registry_guard import verify
from zalmoxis.melting_curves import (
    check_liquidus,
    check_wet_solidus,
    equilibrium_liquidus,
    mantle_liquidus,
)

logger = logging.getLogger('fwl.' + __name__)


# ── PALEOS unified table loader ─────────────────────────────────────


#: Parsed tables kept in memory per process; a super-liquidus solve uses the
#: unified table plus a solid and liquid pair, so four covers one working set.
_TABLE_CACHE_SIZE = 4

#: Start [K] of the ``n_S`` solid entropy nodes; colder solid states add nodes below them.
_T_SOLID_AXIS = 300.0


def load_paleos_all_properties(eos_file):
    """Load all properties from a PALEOS unified table on a regular (logP, logT) grid.

    Unlike ``eos_functions.load_paleos_unified_table`` (which only builds
    density and nabla_ad interpolators), this function retains all 9
    numeric columns for EOS export.

    The parsed table is cached per process and file version, since a solve reads
    the same tables many times; the arrays are read-only, so copy one to change it.

    Parameters
    ----------
    eos_file : str or Path
        Path to the PALEOS unified table (10-column format).

    Returns
    -------
    dict
        Keys:
        - ``'unique_log_p'``, ``'unique_log_t'``: 1D grid axes (log10 Pa, log10 K)
        - ``'rho'``: density grid [kg/m^3], shape (nP, nT)
        - ``'u'``: internal energy grid [J/kg]
        - ``'s'``: specific entropy grid [J/(kg*K)]
        - ``'cp'``: isobaric heat capacity grid [J/(kg*K)]
        - ``'cv'``: isochoric heat capacity grid [J/(kg*K)]
        - ``'alpha'``: thermal expansion coefficient grid [1/K]
        - ``'nabla_ad'``: adiabatic gradient grid [dimensionless]
        - ``'phase'``: phase identifier grid (string, object dtype)
        - ``'p_min'``, ``'p_max'``: pressure bounds [Pa]
        - ``'t_min'``, ``'t_max'``: temperature bounds [K]

    Raises
    ------
    FileNotFoundError
        If ``eos_file`` is not a regular file: missing, an empty path, a
        directory, a FIFO, a broken link or link loop, or a path through a file.
    PermissionError
        If the table or a directory on its path cannot be read.
    ValueError
        If a data line holds a token that is not a number (``N/A``, ``---``,
        ``1.0D+00``, a byte-order mark, ``1_0``) or a phase label of 32
        characters or longer. Every ``#`` line is a comment; a header line
        without ``#`` is such a token. Also if the table holds no data row with P > 0.
    StaleTableError
        If the table is not the release its registry pins, if its bridgmanite entropy is
        neither that of PALEOS v2 nor the higher one, or if its melt is unknown to
        :mod:`zalmoxis.eos.melt_overlay` with the option ``'twostate'``.

    Notes
    -----
    s, cp, cv, u and nabla_ad of bridgmanite and post-perovskite follow the option of
    :mod:`zalmoxis.eos.paleos_overlay`, and all columns of a liquid table that of
    :mod:`zalmoxis.eos.melt_overlay`.
    """
    path = os.path.realpath(str(eos_file))
    msg = f'PALEOS table {str(eos_file)!r} is not a file'
    try:
        st = os.stat(path)
    except PermissionError:
        raise
    except OSError as exc:
        require_eos_file(eos_file)
        raise FileNotFoundError(msg) from exc
    if not stat.S_ISREG(st.st_mode):
        raise FileNotFoundError(msg)
    verify(eos_file)
    st = os.stat(path)  # a fetch in verify may have replaced the file
    file_id = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    melt = get_melt_heat(), get_mantle_melt_water()
    cached = _parse_paleos_table(path, file_id, as_in_file(), melt)
    return {k: v.view() if isinstance(v, np.ndarray) else v for k, v in cached.items()}


@lru_cache(maxsize=_TABLE_CACHE_SIZE)
def _parse_paleos_table(eos_file, file_id, in_file, selected_melt):
    """Parse one table file, with its own bridgmanite entropy when ``in_file`` and else with
    the higher one, and a liquid table with the selected melt; ``file_id`` and
    ``selected_melt`` only key the cache."""
    rows = np.atleast_1d(read_table_columns(eos_file, range(10), dtype=ROW_DTYPE))
    if np.char.str_len(rows['phase']).max(initial=0) >= 32:
        raise ValueError(f'{eos_file}: a phase label is 32 characters or longer')
    data = np.column_stack([rows[f'c{i}'] for i in range(9)])
    phase_strings = rows['phase']

    pressures = data[:, 0]
    temps = data[:, 1]

    # Filter out P=0 rows (present in some tables as padding)
    valid = pressures > 0
    pressures = pressures[valid]
    temps = temps[valid]
    data = data[valid]
    phase_strings = np.char.strip(phase_strings[valid])
    if pressures.size == 0:
        raise ValueError(f'{eos_file}: the table holds no data rows with P > 0')

    log_p = np.log10(pressures)
    log_t = np.log10(temps)
    unique_log_p = np.unique(log_p)
    unique_log_t = np.unique(log_t)
    n_p = len(unique_log_p)
    n_t = len(unique_log_t)

    # Column names: P(0), T(1), rho(2), u(3), s(4), cp(5), cv(6), alpha(7), nabla_ad(8)
    prop_names = ['rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad']
    prop_cols = [2, 3, 4, 5, 6, 7, 8]

    grids = {}
    for name, col in zip(prop_names, prop_cols):
        grids[name] = np.full((n_p, n_t), np.nan)

    phase_grid = np.full((n_p, n_t), '', dtype=object)

    p_idx_map = {v: i for i, v in enumerate(unique_log_p)}
    t_idx_map = {v: i for i, v in enumerate(unique_log_t)}

    for k in range(len(pressures)):
        ip = p_idx_map[log_p[k]]
        it = t_idx_map[log_t[k]]
        for name, col in zip(prop_names, prop_cols):
            grids[name][ip, it] = data[k, col]
        phase_grid[ip, it] = phase_strings[k]

    result = {
        'unique_log_p': unique_log_p,
        'unique_log_t': unique_log_t,
        'phase': phase_grid,
        'p_min': 10.0 ** unique_log_p[0],
        'p_max': 10.0 ** unique_log_p[-1],
        't_min': 10.0 ** unique_log_t[0],
        't_max': 10.0 ** unique_log_t[-1],
    }
    result.update(grids)
    melt = melt_grids(unique_log_p, unique_log_t, grids['s'], phase_grid, eos_file)
    if melt:
        result.update(melt)
        result['phase'] = np.where(np.isfinite(melt['rho']), 'liquid', '').astype(object)
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result if in_file else shift_table(result, eos_file)


def _load_melt_table(eos_file, other_melt=False):
    """Load a table that an export reads, and refuse the unified table with the calculated melt
    (:func:`refuse_unified_melt`); with ``other_melt`` the phase tables give every state."""
    table = load_paleos_all_properties(eos_file)
    if not other_melt:
        refuse_unified_melt(table, 'phase', eos_file)
    return table


def _load_entropy_table(eos_file, solid_eos_file, liquid_eos_file, curves):
    """Load the table that gives the entropy below the solidus and without a melting curve.

    With the calculated melt, both phase files and ``curves``, it is the solid table, which the
    structure reads there too: the unified table can hold the PALEOS melt at such a state.
    """
    if get_melt_heat() != 'paleos' and curves and solid_eos_file and liquid_eos_file:
        eos_file = solid_eos_file
    return _load_melt_table(eos_file)


def clear_table_cache():
    """Release the tables that :func:`load_paleos_all_properties` keeps.

    A later call parses its table again. Arrays that a caller still holds stay valid.

    Returns
    -------
    int
        Number of tables released.
    """
    released = _parse_paleos_table.cache_info().currsize
    _parse_paleos_table.cache_clear()
    return released


def _build_interpolator(unique_log_p, unique_log_t, grid):
    """Build a RegularGridInterpolator for a 2D property grid.

    Parameters
    ----------
    unique_log_p : ndarray
        Unique log10(P) values (copied).
    unique_log_t : ndarray
        Unique log10(T) values (copied).
    grid : ndarray
        2D array of shape (nP, nT). It is copied: SciPy's linear evaluation
        of a read-only array (such as a cached table) can differ from that of
        a writable one in the last bits.

    Returns
    -------
    RegularGridInterpolator
    """
    return RegularGridInterpolator(
        (np.array(unique_log_p), np.array(unique_log_t)),
        np.array(grid),
        bounds_error=False,
        fill_value=np.nan,
    )


def _fill_nan_nearest(grid):
    """Fill NaN cells in a 2D grid using the nearest valid neighbor.

    Operates in-place, one pressure column (axis 1) at a time: a NaN
    cell is filled from the nearest valid cell in its own column along
    the entropy axis (axis 0). Filling column by column keeps the
    extrapolation below a phase boundary such as the liquidus anchored
    to that column's own boundary node, instead of a global 2D nearest
    search picking up a neighboring column's value whenever its
    boundary sits at a different entropy. A column with no valid cells
    at all falls back to the nearest cell, by Euclidean distance in index
    space, that held original, non-filled data anywhere in the grid.

    Parameters
    ----------
    grid : ndarray, shape (nS, nP)
        2D array with NaN gaps to fill.
    """
    from scipy.ndimage import distance_transform_edt

    mask = np.isnan(grid)
    if not mask.any():
        return

    original_valid = ~mask
    nP = grid.shape[1]
    for ip in range(nP):
        col_mask = mask[:, ip]
        if not col_mask.any() or not (~col_mask).any():
            continue
        _, idx = distance_transform_edt(col_mask, return_distances=True, return_indices=True)
        grid[col_mask, ip] = grid[idx[0][col_mask], ip]

    remaining = np.isnan(grid)
    if remaining.any():
        # Search for the nearest cell that held real data before the
        # per-column pass, so a fully-empty column never donates from a
        # neighboring column's own extrapolated fill.
        # A fully-empty column has no same-column donor, so it takes another column's value.
        _, indices = distance_transform_edt(
            ~original_valid, return_distances=True, return_indices=True
        )
        grid[remaining] = grid[tuple(indices[:, remaining])]


# ── Phase boundary generation ───────────────────────────────────────


#: Form of the written liquidus, see the Notes of :func:`generate_spider_phase_boundaries`.
LIQUIDUS_CURVES = ('flat', 'exact')

#: Largest relative error of the melt temperature at the exact liquidus.
_LIQUIDUS_RTOL = 0.01

#: Largest relative error of the entropy of melting that the water in the melt acts on.
_MELTING_ENTROPY_RTOL = 0.06


def _check_liquidus_curve(
    liquidus_curve, solidus_func, liquidus_func, solid_eos_file, liquid_eos_file
):
    """Raise ValueError unless the given tables and the selected melting curve allow
    ``liquidus_curve`` and the 2 curves (:func:`zalmoxis.melting_curves.check_liquidus`)."""
    if liquidus_curve not in LIQUIDUS_CURVES:
        raise ValueError(
            f'liquidus_curve must be one of {LIQUIDUS_CURVES}, not {liquidus_curve!r}'
        )
    if liquidus_curve == 'exact' and not (solid_eos_file and liquid_eos_file):
        raise ValueError(
            "liquidus_curve = 'exact' needs the solid and the liquid PALEOS table: the unified "
            'table jumps from the solid to the liquid entropy at the liquidus'
        )
    check_liquidus(liquidus_func, solidus_func)
    if liquidus_curve == 'flat' and get_mantle_melting_curve() == 'equilibrium':
        raise ValueError(
            "mantle_melting_curve = 'equilibrium' needs liquidus_curve = 'exact': the 20 points "
            "of 'flat' do not follow its change of slope at 21.64 GPa"
        )


def _check_exact_liquidus(P, S_solidus, S_liquidus):
    """Raise ValueError unless ``S_liquidus`` is above ``S_solidus`` [J/(kg K)], both finite, at
    each pressure ``P`` [Pa]: an exact curve has no fit that could bridge a gap."""
    finite = np.isfinite(S_solidus) & np.isfinite(S_liquidus)
    bad = np.flatnonzero(~(finite & (S_liquidus > S_solidus)))
    if bad.size:
        raise ValueError(
            'the exact liquidus needs a liquid entropy above the solidus entropy at each '
            f'pressure: {bad.size} of {P.size} have none, first at P = {P[bad[0]]:.4g} Pa'
        )


def _check_wet_curve(P, T_solidus, T_liquidus, s_solid, s_melt):
    """Stop a build with water in the melt whose curve does not belong to the tables.

    Parameters
    ----------
    P : ndarray
        Rising pressures [Pa].
    T_solidus, T_liquidus : ndarray
        Melting curves of the build at these pressures [K].
    s_solid, s_melt : callable
        Entropy [J/(kg K)] of each phase of the tables, that of the melt with its water, at rows
        of log10 Pa and log10 K.

    Raises
    ------
    ValueError
        Unless the liquidus is the selected one and rises with pressure, the solidus is one share
        of it, at most 1, and the entropy of melting that lowers it is within 6 % of that of the
        tables.
    """
    if not (water := get_mantle_melt_water()):
        return
    selected = np.allclose(T_liquidus, mantle_liquidus()(P), rtol=1e-6, atol=0.0)
    if not (selected and (np.diff(T_liquidus) > 0).all()):  # also for NaN
        raise ValueError(
            f'the liquidus with {water:g} wt% of water in the melt must be that of '
            'mantle_liquidus() and rise with pressure'
        )
    check_wet_solidus(T_solidus, T_liquidus)
    state = np.column_stack([np.log10(P), np.log10(equilibrium_liquidus(P))])
    dS = s_melt(state) - dilution_entropy() - s_solid(state)
    miss = np.abs(dS / melting_entropy(P) - 1.0)
    if not (miss < _MELTING_ENTROPY_RTOL).all():
        worst = np.argmax(np.nan_to_num(miss, nan=np.inf))
        raise ValueError(
            'the entropy of melting that lowers the liquidus for the water in the melt is '
            f'{100 * miss[worst]:.1f} % off the tables at P = {P[worst]:.4g} Pa (nan: no melt or '
            f'solid there); the limit is {100 * _MELTING_ENTROPY_RTOL:.0f} %'
        )


def _check_melt_at_liquidus(P, S, P_out, S_grid, T_melt, liquidus_func):
    """Raise ValueError when the melt table misses the exact liquidus by over 1 %.

    ``T_melt`` [K] on (``S_grid`` [J/(kg K)], ``P_out`` [Pa]) is read with bilinear interpolation,
    as SPIDER and Aragog read it, along the written curve (``P`` [Pa], ``S`` [J/(kg K)]): at the
    columns, at the points of the curve and halfway between them. A column without a melt state
    is NaN and stops the build. ``liquidus_func`` gives the liquidus [K] at a pressure [Pa].
    """
    empty = np.isnan(T_melt).all(axis=0)
    if empty.any():
        raise ValueError(f'the melt table has no melt state at P = {P_out[empty][0]:.4g} Pa')
    P_all = np.union1d(P_out, P).clip(P_out[0], P_out[-1])
    P_all = np.union1d(P_all, 0.5 * (P_all[1:] + P_all[:-1]))
    S_all = np.interp(P_all, P, S)
    # The curve at the lowest pressure can be the lowest node, to rounding.
    S_all = np.where(np.isclose(S_all, S_grid[0], rtol=1e-9, atol=0.0), S_grid[0], S_all)
    read = RegularGridInterpolator((S_grid, P_out), T_melt, bounds_error=False)
    T = read((S_all, P_all))
    T_liq = np.array([float(liquidus_func(p)) for p in P_all])
    if not np.isclose(T, T_liq, rtol=_LIQUIDUS_RTOL, atol=0.0).all():  # also for inf and NaN
        worst = np.argmax(np.nan_to_num(np.abs(T / T_liq - 1.0), nan=np.inf))
        raise ValueError(
            f'the melt table reads {T[worst]:.0f} K at the exact liquidus, which is '
            f'{T_liq[worst]:.0f} K at P = {P_all[worst]:.4g} Pa; the limit is 1 %'
        )


def _check_pressure_axis(P_range, n_P):
    """Raise ValueError unless ``n_P`` pressures over ``P_range`` [Pa] hold an interval."""
    if not (n_P >= 2 and 0 < P_range[0] < P_range[1] < np.inf):  # also for NaN
        raise ValueError(
            f'the tables need at least 2 pressures over a rising range above 0 Pa: '
            f'n_P = {n_P}, P_range = {P_range}'
        )


def generate_spider_phase_boundaries(
    solidus_func,
    liquidus_func,
    eos_file,
    P_range=(1e5, 200e9),
    n_P=1000,
    output_dir=None,
    solid_eos_file=None,
    liquid_eos_file=None,
    liquidus_curve='flat',
):
    """Generate SPIDER S(P) phase boundary files from T(P) melting curves.

    For each pressure on a log-spaced grid, the solidus and liquidus
    temperatures are computed from the provided melting curve functions,
    then the corresponding entropy is looked up directly from the PALEOS
    unified table's entropy column. This avoids the numerical inversion
    required by the legacy approach (tools/generate_spider_phase_boundaries.py).

    Parameters
    ----------
    solidus_func : callable
        P [Pa] -> T_solidus [K]. Must accept scalar or array.
    liquidus_func : callable
        P [Pa] -> T_liquidus [K]. Must accept scalar or array.
    eos_file : str or Path
        Path to the PALEOS unified EOS table.
    P_range : tuple of float
        (P_min, P_max) in Pa. Default: (1e5, 200 GPa).
    n_P : int
        Number of pressure points (log-spaced). Default: 1000.
    output_dir : str or Path or None
        Directory where ``solidus_P-S.dat`` and ``liquidus_P-S.dat``
        are written. If None, files are not written and results are
        only returned.
    solid_eos_file, liquid_eos_file : str or Path or None
        Two-phase PALEOS solid and liquid tables, used for the entropies when both are set.
    liquidus_curve : {'flat', 'exact'}
        Form of the written liquidus, see Notes; ``'exact'`` needs the two-phase tables.

    Returns
    -------
    dict
        Keys:
        - ``'P_Pa'``: pressure grid [Pa], shape (n_valid,)
        - ``'S_solidus'``: solidus entropy [J/(kg*K)], shape (n_valid,)
        - ``'S_liquidus'``: liquidus entropy [J/(kg*K)], shape (n_valid,)
        - ``'solidus_path'``: path to written solidus file (or None)
        - ``'liquidus_path'``: path to written liquidus file (or None)

        With ``'flat'`` and fewer than 2 pressures that have both entropies the arrays are
        empty, the paths are None, and both files of an earlier build in ``output_dir`` are
        removed.

    Raises
    ------
    ValueError
        When ``n_P`` is below 2, ``P_range`` does not rise from above 0 Pa to a finite
        pressure, ``liquidus_curve`` is unknown, ``'exact'`` without both two-phase tables or
        ``'flat'`` with ``mantle_melting_curve = 'equilibrium'``, the curves fail
        :func:`check_liquidus` or, with water in the melt, :func:`_check_wet_curve`,
        or the exact liquidus has a gap or is not above the solid entropy or the solidus that
        is written (:func:`_check_exact_liquidus`); no file is touched.

    Notes
    -----
    With ``liquidus_curve='exact'`` the written liquidus is the entropy of the liquid table at
    the liquidus temperature at each of the ``n_P`` pressures, without the fit and the plateau
    below. It then falls with pressure where the liquid entropy does.

    The solidus and, with ``'flat'``, the liquidus come from a PCHIP fit through 20 anchors
    spread over the pressure range of the table, and each is then held at its running
    maximum in pressure (``np.maximum.accumulate``), so it is non-decreasing
    and flat above its highest value. This plateau is a solver-stability
    choice, not a property of the tables: for PALEOS MgSiO3 the liquid-table
    entropy along the liquidus peaks near 145 GPa and then falls, and with
    the falling curve the time step of coupled SPIDER and Aragog runs
    collapses at the onset of crystallisation. The size of the plateau in
    entropy, temperature, melt fraction and entropy of fusion for 1 to 10
    Earth-mass planets is given on the documentation page "Equation of
    state", section "Size of the liquidus plateau".

    SPIDER and Aragog do not read this fitted solidus: with the two-phase tables,
    :func:`generate_spider_eos_tables` writes ``solidus_P-S.dat`` from its own
    temperature table, and the liquidus again. Call it second when both write to one directory, as PROTEUS does.
    """
    _check_pressure_axis(P_range, n_P)
    _check_liquidus_curve(
        liquidus_curve, solidus_func, liquidus_func, solid_eos_file, liquid_eos_file
    )
    # Load PALEOS table and build entropy interpolators.
    # When 2-phase tables are provided, use phase-specific entropy to
    # avoid interpolation across the melting curve discontinuity.
    logger.info('Loading PALEOS table for phase boundary generation: %s', eos_file)
    table = _load_melt_table(eos_file, other_melt=solid_eos_file and liquid_eos_file)
    s_interp = _build_interpolator(table['unique_log_p'], table['unique_log_t'], table['s'])

    # Phase-specific entropy interpolators (if 2-phase tables provided)
    s_sol_interp = s_interp  # default: use unified table for both
    s_liq_interp = s_interp
    if solid_eos_file and liquid_eos_file:
        solid_tab = _load_melt_table(solid_eos_file)
        liquid_tab = _load_melt_table(liquid_eos_file)
        if solid_tab is not None and liquid_tab is not None:
            s_sol_interp = _build_interpolator(
                solid_tab['unique_log_p'], solid_tab['unique_log_t'], solid_tab['s']
            )
            s_liq_interp = _build_interpolator(
                liquid_tab['unique_log_p'], liquid_tab['unique_log_t'], liquid_tab['s']
            )
            logger.info('Using 2-phase PALEOS tables for phase boundary entropy')

    # Build log-spaced pressure grid
    P_grid = np.logspace(np.log10(P_range[0]), np.log10(P_range[1]), n_P)
    log_P = np.log10(P_grid)

    # Compute melting curve temperatures
    T_sol = np.atleast_1d(solidus_func(P_grid))
    T_liq = np.atleast_1d(liquidus_func(P_grid))
    _check_wet_curve(P_grid, T_sol, T_liq, s_sol_interp, s_liq_interp)

    # Look up entropy at (P, T_solidus) from solid table
    # and at (P, T_liquidus) from liquid table
    S_solidus = np.full(n_P, np.nan)
    S_liquidus = np.full(n_P, np.nan)

    for i in range(n_P):
        if np.isnan(T_sol[i]) or T_sol[i] <= 0:
            continue
        S_solidus[i] = float(s_sol_interp((log_P[i], np.log10(T_sol[i]))))

        if np.isnan(T_liq[i]) or T_liq[i] <= 0:
            continue
        S_liquidus[i] = float(s_liq_interp((log_P[i], np.log10(T_liq[i]))))

    if liquidus_curve == 'exact':
        _check_exact_liquidus(P_grid, S_solidus, S_liquidus)

    # Filter to valid points
    valid = np.isfinite(S_solidus) & np.isfinite(S_liquidus)
    n_valid = np.sum(valid)
    logger.info(
        'Phase boundary conversion: %d/%d valid points (P = %.1e - %.1e Pa)',
        n_valid,
        n_P,
        P_grid[valid][0] if n_valid > 0 else 0,
        P_grid[valid][-1] if n_valid > 0 else 0,
    )

    if n_valid < 2:  # a linear read needs an interval
        if output_dir is not None:  # no curve of an earlier build stays
            for curve in ('solidus', 'liquidus'):
                (Path(output_dir) / f'{curve}_P-S.dat').unlink(missing_ok=True)
        logger.error(
            'No valid phase boundary points. Check that the melting curve '
            'temperature range overlaps the PALEOS table temperature range '
            '(%.0f - %.0f K).',
            table['t_min'],
            table['t_max'],
        )
        return {
            'P_Pa': np.array([]),
            'S_solidus': np.array([]),
            'S_liquidus': np.array([]),
            'solidus_path': None,
            'liquidus_path': None,
        }

    P_valid = P_grid[valid]
    S_sol_valid = S_solidus[valid]
    S_liq_valid = S_liquidus[valid]

    # Smooth S(P) phase boundaries. The PALEOS entropy surface has fine
    # structure that produces wild dS/dP oscillations (100+ sign changes)
    # when sampled along the liquidus T(P). These oscillations produce
    # extreme mixing fluxes that crash SPIDER's CVode solver.
    #
    # Fix: fit a monotonic PCHIP spline through the S(P) data, using a
    # coarsened version (every Nth point) to eliminate oscillations, then
    # evaluate on the full P grid. PCHIP preserves monotonicity.
    if n_valid > 10:
        from scipy.interpolate import PchipInterpolator

        # Coarsen to ~20 anchor points to remove oscillations
        n_anchor = min(20, n_valid)
        indices = np.linspace(0, n_valid - 1, n_anchor, dtype=int)

        log_P_anchors = np.log10(P_valid[indices])
        S_sol_anchors = S_sol_valid[indices]

        # PCHIP interpolation on coarsened anchors -> smooth curve
        sol_pchip = PchipInterpolator(log_P_anchors, S_sol_anchors)
        S_sol_valid = sol_pchip(np.log10(P_valid))
        if liquidus_curve == 'flat':
            liq_pchip = PchipInterpolator(log_P_anchors, S_liq_valid[indices])
            S_liq_smooth = liq_pchip(np.log10(P_valid))
            rising = [np.diff(S) > 0 for S in (S_liq_valid, S_liq_smooth)]
            logger.info(
                'Smoothed phase boundaries (PCHIP, %d anchors): '
                'liquidus dS/dP sign changes %d -> %d',
                n_anchor,
                *(np.sum(up[:-1] != up[1:]) for up in rising),
            )
            S_liq_valid = S_liq_smooth

    # Hold both entropies at their running maximum in pressure: a solver-stability
    # choice, see the Notes of this function.
    if n_valid > 1:
        S_sol_before = S_sol_valid.copy()
        S_liq_before = S_liq_valid.copy()
        S_sol_valid = np.maximum.accumulate(S_sol_valid)
        if liquidus_curve == 'flat':
            S_liq_valid = np.maximum.accumulate(S_liq_valid)
        n_sol_clipped = int(np.sum(S_sol_valid > S_sol_before + 1e-6))
        n_liq_clipped = int(np.sum(S_liq_valid > S_liq_before + 1e-6))
        if n_sol_clipped > 0 or n_liq_clipped > 0:
            logger.info(
                'Monotonised phase boundaries (cumulative max): %d solidus '
                'points clipped, %d liquidus points clipped; peaks at '
                'S_sol=%.1f J/kg/K and S_liq=%.1f J/kg/K',
                n_sol_clipped,
                n_liq_clipped,
                float(S_sol_valid[-1]),
                float(S_liq_valid.max()),
            )

    # Write files
    solidus_path = None
    liquidus_path = None
    if output_dir is not None:
        if liquidus_curve == 'exact':  # also against the fitted solidus that is written
            _check_exact_liquidus(P_valid, S_sol_valid, S_liq_valid)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        solidus_path = str(output_dir / 'solidus_P-S.dat')
        liquidus_path = str(output_dir / 'liquidus_P-S.dat')
        _write_curves(
            output_dir, solidus=(P_valid, S_sol_valid), liquidus=(P_valid, S_liq_valid)
        )

    return {
        'P_Pa': P_valid,
        'S_solidus': S_sol_valid,
        'S_liquidus': S_liq_valid,
        'solidus_path': solidus_path,
        'liquidus_path': liquidus_path,
    }


# ── SPIDER file writers ──────────────────────────────────────────────

# Properties tabulated per phase in the SPIDER P-S tables.
_SPIDER_TABLE_PROPERTIES = ('rho', 'temperature', 'cp', 'alpha', 'nabla_ad')

# Default scaling factors (matching SPIDER's internal conventions)
_P_SCALE = 1e9  # Pa
_S_SCALE = 4824266.84604467  # J/(kg*K), SPIDER's entropy scale


def _write_spider_1d(filepath, P_Pa, S_SI, P_scale=_P_SCALE, S_scale=_S_SCALE):
    """Write a SPIDER-format 1D phase boundary file (P, S).

    Parameters
    ----------
    filepath : str or Path
        Output file path.
    P_Pa : ndarray
        Pressure values [Pa].
    S_SI : ndarray
        Entropy values [J/(kg*K)].
    P_scale : float
        Pressure scaling factor.
    S_scale : float
        Entropy scaling factor.
    """
    N = len(P_Pa)
    P_nd = P_Pa / P_scale
    S_nd = S_SI / S_scale

    with open(filepath, 'w') as f:
        f.write(f'# 5 {N}\n')
        f.write('# Pressure [nondim], Entropy [nondim]\n')
        f.write('# column * scaling factor = SI units: Pressure [Pa], Entropy [J/kg/K]\n')
        f.write('# scaling factors (constant) for each column given on line below\n')
        f.write(f'# {P_scale} {S_scale}\n')
        for p, s in zip(P_nd, S_nd):
            f.write(f'{p:.18e} {s:.18e}\n')


def _write_curves(output_dir, **curves):
    """Write ``<name>_P-S.dat`` for each ``name=(P [Pa], S [J/(kg K)])``; an empty curve removes
    the file of an earlier build."""
    for name, (P, S) in curves.items():
        path = output_dir / f'{name}_P-S.dat'
        if P.size:
            _write_spider_1d(path, P, S)
            logger.info('Wrote %s (%d points)', path, P.size)
        else:
            path.unlink(missing_ok=True)


def _write_spider_2d(
    filepath, P_Pa, S_SI, values, quantity_scale, P_scale=_P_SCALE, S_scale=_S_SCALE
):
    """Write a SPIDER-format 2D lookup table file (P, S, quantity).

    The grid layout is: S is the slow (outer) index, P is the fast
    (inner) index. This matches SPIDER's expected format.

    Parameters
    ----------
    filepath : str or Path
        Output file path.
    P_Pa : ndarray
        Pressure grid [Pa], shape (nP,).
    S_SI : ndarray
        Entropy grid [J/(kg*K)], shape (nS,).
    values : ndarray
        Property values, shape (nS, nP).
    quantity_scale : float
        Scaling factor for the quantity.
    P_scale : float
        Pressure scaling factor.
    S_scale : float
        Entropy scaling factor.
    """
    nP = len(P_Pa)
    nS = len(S_SI)
    P_nd = P_Pa / P_scale
    S_nd = S_SI / S_scale
    Q_nd = values / quantity_scale

    with open(filepath, 'w') as f:
        f.write(f'# 5 {nP} {nS}\n')
        f.write('# Pressure [nondim], Entropy [nondim], Quantity [nondim]\n')
        f.write('# column * scaling factor = SI units\n')
        f.write('# scaling factors (constant) for each column given on line below\n')
        f.write(f'# {P_scale} {S_scale} {quantity_scale}\n')
        for j in range(nS):
            for i in range(nP):
                f.write(f'{P_nd[i]:.18e} {S_nd[j]:.18e} {Q_nd[j, i]:.18e}\n')


def _write_valid_mask(filepath, mask, phase):
    """Write a P-S validity mask as a 0/1 integer grid that ``np.loadtxt`` reads.

    Parameters
    ----------
    filepath : str or Path
        Output file path.
    mask : ndarray of bool
        Shape (nS, nP): one row per entropy node and one column per pressure
        node, the nodes of the property tables of the same phase.
    phase : str
        ``'solid'`` or ``'melt'``, named in the header.
    """
    nS, nP = mask.shape
    with open(filepath, 'w') as f:
        f.write(
            f'# {phase} validity mask: {nS} rows (entropy nodes) x {nP} columns '
            f'(pressure nodes), the nodes of the {phase} P-S tables\n'
            '# 1: inside the phase temperature window with a finite PALEOS value for '
            'all five properties; 0: a filled value or nabla_ad written as 0\n'
        )
        f.write('\n'.join(' '.join(row) for row in np.where(mask, '1', '0')))
        f.write('\n')


# ── Full EOS table generation ───────────────────────────────────────


def _merge_gap(grids, nad_finite, ext_grids, ext_nad_finite):
    """Copy into ``grids`` the cells it left NaN that ``ext_grids`` inverted.

    Parameters
    ----------
    grids, ext_grids : dict of ndarray
        Property grids of shape (nS, nP), keyed by ``_SPIDER_TABLE_PROPERTIES``;
        ``grids`` and ``nad_finite`` are changed in place.
    nad_finite, ext_nad_finite : ndarray of bool
        Shape (nS, nP): the table nabla_ad was finite.

    Returns
    -------
    int
        Number of cells copied.
    """
    gap = ~np.isfinite(grids['temperature']) & np.isfinite(ext_grids['temperature'])
    for prop in _SPIDER_TABLE_PROPERTIES:
        grids[prop][gap] = ext_grids[prop][gap]
    nad_finite[gap] = ext_nad_finite[gap]
    return int(gap.sum())


def _rising_branch_start(P, T_lo, T_hi, s_interp):
    """Lowest probe temperature in [T_lo, T_hi] above which S(P, T) rises up to T_hi.

    If the liquid entropy falls and then rises with temperature, two temperatures
    can give the same entropy. The 400 probes are geometric. A NaN entropy or
    a step without a rise counts as a drop.

    Parameters
    ----------
    P : float
        Pressure [Pa].
    T_lo, T_hi : float
        Window bounds [K]; returned unchanged as ``T_lo`` unless 0 < T_lo < T_hi.
    s_interp : RegularGridInterpolator
        Entropy on the (log10 P, log10 T) grid.

    Returns
    -------
    float
        Start temperature of the rising branch [K]; ``T_hi`` when S(T_hi) is NaN.
    """
    if not (T_lo > 0 and T_hi > T_lo):  # also False for NaN
        return T_lo
    T = np.geomspace(T_lo, T_hi, 400)
    S = s_interp(np.column_stack([np.full(T.size, np.log10(P)), np.log10(T)]))
    drop = np.flatnonzero(~(np.diff(S) > 0))
    return float(T[drop[-1] + 1]) if drop.size else float(T_lo)


def _liquidus_node_temperature(P, T_liq, S_curve, S_grid, s_interp):
    """Temperature below the liquidus where the liquid entropy is below the node under S_liq.

    S_liq, the lower of S(P, T_liq) and the written liquidus entropy, lies in the cell between
    nodes k and k + 1 of ``S_grid`` (k = 0 when only the written entropy is below the axis);
    a melt window that starts at or below the returned temperature holds node k.

    Parameters
    ----------
    P : float
        Pressure [Pa].
    T_liq : float
        Liquidus temperature [K]; returned unchanged unless it is finite and positive.
    S_curve : float
        Lowest written liquidus entropy that the column is read at [J/(kg*K)]; NaN to use
        S(P, T_liq) alone.
    S_grid : ndarray
        Melt entropy axis [J/(kg*K)].
    s_interp : RegularGridInterpolator
        Liquid entropy on the (log10 P, log10 T) grid.

    Returns
    -------
    float
        The highest of 400 geometric probes over [T_liq / 2, T_liq) whose entropy is below
        node k or NaN, so at most one probe step (0.17 %) below the node; T_liq / 2 when
        there is none (a cell wider than that window), and T_liq when S(P, T_liq) is NaN or
        lies below the axis.
    """
    if not 0 < T_liq < np.inf:  # also False for NaN
        return T_liq
    T = np.geomspace(0.5 * T_liq, T_liq, 400)
    S = s_interp(np.column_stack([np.full(T.size, np.log10(P)), np.log10(T)]))
    k = max(np.searchsorted(S_grid, np.fmin(S[-1], S_curve), side='right') - 1, 0)
    if not (np.isfinite(S[-1]) and S[-1] >= S_grid[0]):
        return T_liq
    below = np.flatnonzero(~(S[:-1] >= S_grid[k]))
    return float(T[below.max(initial=0)])


def _solid_window_end(P, T_sol, T_liq, S_curve, S_grid, s_interp):
    """Upper end of the solid window above the solidus that holds the node above S_sol.

    S_sol, the higher of S(P, T_sol) and the written solidus entropy, lies in the cell
    between nodes k and k + 1 of ``S_grid`` (k + 1 the top node when only the written entropy
    is above the axis). The window ends at the first of 400 geometric probes over
    [T_sol, T_liq] whose solid entropy reaches node k + 1. It never passes T_liq, the PALEOS
    melting curve, below which the PALEOS tables label the solid the stable phase.

    Parameters
    ----------
    P : float
        Pressure [Pa].
    T_sol, T_liq : float
        Solidus and liquidus temperatures [K]; ``T_sol`` is returned unless
        0 < T_sol < T_liq < inf.
    S_curve : float
        Highest written solidus entropy that the column is read at [J/(kg*K)]; NaN to use
        S(P, T_sol) alone.
    S_grid : ndarray
        Solid entropy axis [J/(kg*K)].
    s_interp : RegularGridInterpolator
        Solid entropy on the (log10 P, log10 T) grid.

    Returns
    -------
    float
        End temperature [K]; the last probe before the first drop (a NaN entropy or a step
        without a rise) when node k + 1 is not reached, and ``T_sol`` when S(P, T_sol) is NaN
        or not inside the axis.
    """
    if not 0 < T_sol < T_liq < np.inf:  # also False for NaN
        return T_sol
    T = np.geomspace(T_sol, T_liq, 400)
    S = s_interp(np.column_stack([np.full(T.size, np.log10(P)), np.log10(T)]))
    k = min(np.searchsorted(S_grid, np.fmax(S[0], S_curve), side='right') - 1, S_grid.size - 2)
    if not (np.isfinite(S[0]) and k >= 0 and S[0] < S_grid[-1]):
        return T_sol
    drop = np.flatnonzero(~(np.diff(S) > 0))
    end = drop[0] if drop.size else T.size - 1
    reach = np.flatnonzero(S[: end + 1] >= S_grid[k + 1])
    return float(T[reach[0]] if reach.size else T[end])


def _curve_reach(P_out, S_curve, P, S):
    """Lowest and highest entropy of a written curve between the neighbours of each column.

    ``S_curve`` is the curve at the columns ``P_out`` and ``S`` the curve at its own
    pressures ``P``. A read between 2 columns uses both, so a column is read at every curve
    entropy from the column before it to the column after it.
    """
    ends = np.r_[S_curve[0], S_curve, S_curve[-1]]
    interval = np.searchsorted(P_out, P, side='right')  # i: from column i - 1 to column i
    out = []
    for f in (np.fmin, np.fmax):
        extreme = f(ends[:-1], ends[1:])
        f.at(extreme, interval, S)
        out.append(f(extreme[:-1], extreme[1:]))
    return tuple(out)


def _check_curve_cells(
    phase, P_out, S_grid, valid, S_curve, edge_func, s_interp, held=None, reach=None
):
    """Check the table cells read at a written phase-boundary curve; raise or warn for padding.

    SPIDER and Aragog read the solid table at the written solidus and the melt table at the
    written liquidus, bilinearly between 2 pressure columns, so column i is read in every
    cell between the lowest and the highest curve entropy from column i - 1 to i + 1.
    An entropy is read in the cell whose lower node is the last node at or below it, and off
    the axis or on its top node in the end cell, as Aragog clips it. The check covers each
    column with a finite curve. A column without any state of the phase is padded from
    another column; one warning counts such columns. In the other columns a node of the
    span must be valid unless it lies beyond the window edge (above the upper end of the
    solid window, below the lower end of the melt window); a NaN edge puts no node beyond
    it. The outer node on the other side must be valid only when the column holds a state
    at it or beyond it. A node beyond the edge stays padded, and one warning gives the
    number of columns whose node at the edge is padded so.

    Parameters
    ----------
    phase : {'solid', 'melt'}
        Table phase; the solid table is read at the solidus, the melt table at the liquidus.
    P_out : ndarray, shape (nP,)
        Pressures of the table columns [Pa].
    S_grid : ndarray, shape (nS,)
        Entropy axis of the phase [J/(kg*K)].
    valid : ndarray of bool, shape (nS, nP)
        Validity mask of the phase.
    S_curve : ndarray, shape (nP,)
        Written curve entropy at each column [J/(kg*K)].
    edge_func : callable
        P [Pa] -> T [K]: the upper end of the solid window, or the lower end of the melt window.
    s_interp : RegularGridInterpolator
        Entropy of the phase on the (log10 P, log10 T) grid.
    held : ndarray of bool, shape (nS, nP), optional
        Cells that hold a state of the phase, an inverted temperature; ``valid`` is added.
    reach : tuple of 2 ndarray, optional
        :func:`_curve_reach` of the curve; by default from ``S_curve``, linear in pressure.

    Raises
    ------
    ValueError
        When a covered column has an invalid node inside the window reach.
    """
    solid, sign = (True, 1.0) if phase == 'solid' else (False, -1.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        S_e = s_interp(
            np.column_stack([np.log10(P_out), np.log10([edge_func(P) for P in P_out])])
        )
    lowest, highest = reach or _curve_reach(P_out, S_curve, P_out, S_curve)

    def cell(S):  # lower node of the cell an entropy is read in
        return np.clip(np.searchsorted(S_grid, S, side='right') - 1, 0, S_grid.size - 2)

    lo, hi = cell(lowest), cell(highest) + 1
    e, o = (-1, 0) if solid else (0, -1)  # the node at the window edge, the outer node
    bad, edge = [], []
    covered = np.isfinite(S_curve)
    held = valid if held is None else held | valid
    empty = np.flatnonzero(covered & ~held.any(axis=0))
    for c in np.flatnonzero(covered & held.any(axis=0)):
        j = np.arange(lo[c], hi[c] + 1)
        need = ~(sign * S_grid[j] > sign * S_e[c])  # also True for a NaN window edge
        need[o] &= (held[: j[0] + 1, c] if solid else held[j[-1] :, c]).any()
        bad += [c] * int((need & ~valid[j, c]).any())
        edge += [c] * int(not (need[e] or valid[j[e], c]))
    if empty.size:
        logger.warning(
            '%d %s columns hold no state of the phase (padded from another column), '
            'first at P = %.4g Pa',
            empty.size,
            phase,
            P_out[empty[0]],
        )
    curve = 'solidus' if solid else 'liquidus'
    if bad:
        raise ValueError(
            f'{len(bad)} {phase} columns have a node without a PALEOS value in a cell at the '
            f'{curve} entropy, first at P = {P_out[bad[0]]:.4g} Pa, '
            f'S = {S_curve[bad[0]]:.6g} J/(kg K)'
        )
    if edge:
        logger.warning(
            '%d %s columns have the %s node of the %s cell %s the %s window (padded), '
            'first at P = %.4g Pa',
            len(edge),
            phase,
            'upper' if solid else 'lower',
            curve,
            'above' if solid else 'below',
            phase,
            P_out[edge[0]],
        )


def _curve_at_columns(name, P_out, P, S):
    """Curve entropy S(P) at the columns ``P_out``; NaN with a warning for an empty curve."""
    if P.size:
        return np.interp(P_out, P, S)
    logger.warning('No written %s: the cells at this curve are unchecked', name)
    return np.full(P_out.size, np.nan)


def _solidus_columns(P_range, P_out):
    """Pressures of the written solidus: the table columns and ``P_out.size`` log-spaced ones.

    The solidus temperature is steep in pressure below the second table column, so the
    log-spaced pressures resolve it there. One closer than 1e-6 of a table step to a table
    column is left out, so the slope between 2 columns is not a ratio of rounding errors.
    """
    P_log = np.geomspace(*P_range, P_out.size)
    P_log = P_log[(P_log > P_out[0]) & (P_log < P_out[-1])]
    right = np.searchsorted(P_out, P_log)
    distance = np.minimum(P_log - P_out[right - 1], P_out[right] - P_log)
    apart = distance > 1e-6 * (P_out[-1] - P_out[0]) / P_out.size
    return np.sort(np.concatenate([P_out, P_log[apart]]))


def _solidus_from_table(P, T_sol, S_eos, P_out, S_grid, T_grid):
    """Entropy at which the solid temperature table gives the solidus temperature.

    SPIDER and Aragog read the table bilinearly at (P, S_solidus(P)). At each pressure the
    2 table columns around it are blended with the weights of that read, and the entropy
    follows from linear interpolation in the cell where the blend, with rising entropy, goes
    from at or below ``T_sol`` to above it, so the read returns ``T_sol`` to rounding.

    Parameters
    ----------
    P : ndarray, shape (n,)
        Pressures of the solidus [Pa].
    T_sol : ndarray, shape (n,)
        Solidus temperatures [K].
    S_eos : ndarray, shape (n,)
        Solid entropy of the PALEOS table at (P, T_sol) [J/(kg*K)].
    P_out : ndarray, shape (nP,)
        Pressures of the table columns [Pa].
    S_grid : ndarray, shape (nS,)
        Entropy axis of the solid table [J/(kg*K)].
    T_grid : ndarray, shape (nS, nP)
        Written solid temperatures [K].

    Returns
    -------
    S : ndarray, shape (n,)
        Solidus entropy [J/(kg*K)]: the crossing nearest to ``S_eos``, and ``S_eos`` itself
        where there is none.
    found : ndarray of bool, shape (n,)
        There is a crossing.
    """
    i = np.clip(np.searchsorted(P_out, P, side='right') - 1, 0, P_out.size - 2)
    w = (P - P_out[i]) / (P_out[i + 1] - P_out[i])
    dT = (1 - w) * T_grid[:, i] + w * T_grid[:, i + 1] - T_sol
    crosses = (dT[:-1] <= 0) & (dT[1:] > 0)
    step = np.where(crosses, dT[1:] - dT[:-1], 1.0)
    S = S_grid[:-1, None] - dT[:-1] * np.diff(S_grid)[:, None] / step
    nearest = np.where(crosses, np.abs(S - S_eos), np.inf).argmin(axis=0)
    found = crosses.any(axis=0)
    return np.where(found, S[nearest, np.arange(P.size)], S_eos), found


def _find_valid_T_bounds(logP, T_lo, T_hi, s_interp, n_probe=50):
    """Find the valid temperature bounds where S(P,T) is finite.

    The PALEOS table has NaN entries at extreme temperatures. This
    function narrows [T_lo, T_hi] to the largest sub-interval where
    entropy lookups return finite values at both endpoints.

    Parameters
    ----------
    logP : float
        log10(pressure in Pa).
    T_lo, T_hi : float
        Initial temperature bounds [K].
    s_interp : RegularGridInterpolator
        Entropy interpolator on (log10P, log10T) grid.
    n_probe : int
        Number of probe points to test.

    Returns
    -------
    tuple or (None, None)
        (T_lo_valid, T_hi_valid) or (None, None) if no valid range found.
    """
    T_probes = np.geomspace(T_lo, T_hi, n_probe)
    valid_T = []
    for T in T_probes:
        S_val = float(s_interp((logP, np.log10(T))))
        if np.isfinite(S_val):
            valid_T.append(T)

    if len(valid_T) < 2:
        return None, None

    return valid_T[0], valid_T[-1]


def _column_window(logP, T_lo, T_hi, s_interp):
    """Temperature bounds and entropy range that one pressure column can invert.

    Parameters
    ----------
    logP : float
        log10(pressure in Pa).
    T_lo, T_hi : float
        Temperature limits of the phase at this pressure [K].
    s_interp : RegularGridInterpolator
        Entropy interpolator on (log10P, log10T) grid.

    Returns
    -------
    tuple or None
        (T_lo_valid, T_hi_valid, S_lo, S_hi), or None when the column cannot be inverted.
    """
    if not (T_lo > 0 and T_hi > T_lo):  # also False for NaN
        return None
    T_lo_valid, T_hi_valid = _find_valid_T_bounds(logP, T_lo, T_hi, s_interp)
    if T_lo_valid is None:
        return None
    Sa = float(s_interp((logP, np.log10(T_lo_valid))))
    Sb = float(s_interp((logP, np.log10(T_hi_valid))))
    return T_lo_valid, T_hi_valid, min(Sa, Sb), max(Sa, Sb)


def _check_cold_solid(table, T_top, eos_file):
    """Stop when the states of a solid table below ``T_top`` [K] do not give one T(S).

    From its coldest state up to the first node at or above ``T_top`` a pressure row must hold
    every state, with finite rho, s, cp, alpha and nabla_ad, rho and cp above 0, and s rising
    with T. Every row of the unified and the solid PALEOS v2 table starts at 100 K. The
    ValueError names ``eos_file`` and the lowest pressure of a row that breaks one of these
    conditions.
    """
    k_end = np.searchsorted(table['unique_log_t'], np.log10(T_top)) + 1
    cold = np.array([table[key][:, :k_end] for key in ('rho', 's', 'cp', 'alpha', 'nabla_ad')])
    rho, s, cp = cold[:3]
    above_coldest = np.logical_or.accumulate(table['phase'][:, :k_end] != '', axis=1)
    good = (rho > 0) & (cp > 0) & np.isfinite(cold).all(axis=0)
    good[:, 1:] &= ~(np.diff(s, axis=1) <= 0)
    bad_rows = np.flatnonzero((above_coldest & ~good).any(axis=1))
    if bad_rows.size:
        raise ValueError(
            f'{eos_file}: no unique T(S) below {T_top:.0f} K at P = '
            f'{10.0 ** table["unique_log_p"][bad_rows[0]]:.6e} Pa: a state is missing or not '
            'finite, rho or cp is not above 0, or s does not rise with T'
        )


def _add_nodes_below(S_grid, S_lo):
    """Entropy axis ``S_grid`` with nodes of the same step below it, none below ``S_lo``."""
    dS = (S_grid[-1] - S_grid[0]) / (S_grid.size - 1)
    n_add = int((S_grid[0] - S_lo) / dS)
    return np.concatenate([S_grid[0] - dS * np.arange(n_add, 0, -1), S_grid])


def generate_spider_eos_tables(
    eos_file,
    solidus_func,
    liquidus_func,
    P_range=(1e5, 200e9),
    n_P=150,
    n_S=150,
    output_dir=None,
    solid_eos_file=None,
    liquid_eos_file=None,
    liquidus_curve='flat',
):
    """Generate full SPIDER P-S EOS lookup tables from a PALEOS unified table.

    For each phase (solid, melt), generates 5 files:
    - density_{phase}.dat
    - temperature_{phase}.dat
    - heat_capacity_{phase}.dat
    - thermal_exp_{phase}.dat
    - adiabat_temp_grad_{phase}.dat

    plus ``valid_mask_{phase}.dat`` (see :func:`_write_valid_mask`). A cell is
    1 where it lies inside the phase's temperature window and PALEOS gives a
    finite value for all five properties there. The solid window ends at the
    solidus; with the two-phase tables it ends higher, at the entropy node above
    the solidus entropy, but never above the liquidus
    (:func:`_solid_window_end`), so the solid cell that holds the solidus entropy
    has two solid states. A column whose cell at the written solidus is still
    padded gets the solid up to the liquidus. With the two-phase tables the melt window
    starts at the solidus, or at the entropy node below the liquidus entropy when that is
    colder (:func:`_liquidus_node_temperature`), and higher where the liquid entropy drops
    below the liquidus (:func:`_rising_branch_start`): the liquid table holds the liquid
    below its liquidus, so the melt cell that holds the liquidus entropy has two liquid
    states. With the unified table only, the melt window starts at the liquidus, because the
    unified table holds solid states below it, and the solid window ends at the solidus; a
    warning says that both tables are padded there. A cell is 0
    where it is padded, each property with its nearest finite value in the pressure column
    (SPIDER tables cannot hold NaN), and 0 where the temperature inverts but the
    table nabla_ad is not finite: that cell keeps its other values and has
    nabla_ad written as 0.

    With the two-phase tables the solidus file ``solidus_P-S.dat`` is written too, with the
    entropy at which the solid temperature table itself gives the solidus temperature
    (:func:`_solidus_from_table`), at the table columns and at ``n_P`` log-spaced pressures.
    It has no fit and no running maximum, so it can fall with pressure, as the entropy of the
    solid does at a phase change. ``liquidus_P-S.dat`` is written too, with the
    ``liquidus_curve`` that the melt table is built for. A warning counts the columns where
    the melt temperature at the written liquidus is not above the solid temperature at
    the written solidus.

    The algorithm:
    1. Load PALEOS P-T table with all properties (rho, s, cp, alpha, nabla_ad)
    2. At each (P, T) grid point, we have S directly from the table
    3. Fill each phase in its temperature window: the solid from the lowest temperature of
       its table to the solidus, the melt from the liquidus up; with the two-phase tables the
       windows described above extend the solid up to the entropy node above the solidus
       entropy and the melt down to the entropy node below the liquidus entropy
    4. For each phase, build a P-S grid by interpolation
    5. Write 2D tables in SPIDER format

    Parameters
    ----------
    eos_file : str or Path
        Path to the PALEOS unified EOS table.
    solidus_func : callable
        P [Pa] -> T_solidus [K].
    liquidus_func : callable
        P [Pa] -> T_liquidus [K].
    P_range : tuple of float
        (P_min, P_max) in Pa.
    n_P : int
        Number of pressure points in the output grid.
    n_S : int
        Number of entropy points of the melt axis, and of the solid axis from 300 K (or from
        the lowest temperature of ``eos_file``, when that is higher) up. A solid table that
        starts at a lower temperature adds solid nodes of the same step below them, down to
        its lowest entropy at the output pressures. The added nodes change no node and no
        valid cell of the other ``n_S``.
    output_dir : str or Path or None
        Directory for output files. If None, returns data without writing.
    solid_eos_file, liquid_eos_file : str or Path or None
        Two-phase PALEOS solid and liquid tables, used for every lookup when both are set.
    liquidus_curve : {'flat', 'exact'}
        Form of the liquidus that the tables are built and checked for; see the Notes of
        :func:`generate_spider_phase_boundaries`. With the two-phase tables
        ``liquidus_P-S.dat`` in ``output_dir`` is written with it.

    Returns
    -------
    dict
        Keys: ``'P_Pa'``, ``'S_solid'``, ``'S_melt'``, property grids for
        each phase under ``'solid'`` and ``'melt'``, the boolean validity
        masks under ``'valid'`` (keys ``'solid'`` and ``'melt'``, shape
        (nS, nP)), the written solidus and liquidus entropy at each column under
        ``'S_curve'`` (keys ``'solid'`` and ``'melt'``), the written solidus under
        ``'P_solidus_Pa'`` and ``'S_solidus'`` (these 3 are None without the two-phase
        tables), and ``'output_dir'`` (None when nothing was written).
        With ``'flat'`` an empty dict when the table gives no entropy range for a phase;
        ``'exact'`` raises.

    Raises
    ------
    ValueError
        When ``n_P`` or ``n_S`` is below 2 or ``P_range`` does not rise from above 0 Pa to a
        finite pressure, or when the solid states below 300 K do not give one T(S)
        (:func:`_check_cold_solid`); with the two-phase tables,
        when a cell read at the written liquidus
        (melt) or solidus (solid) has an invalid node (:func:`_check_curve_cells`; a column
        without any state of the phase warns instead); a NaN solidus at some pressures gives
        no melt window there, so the melt check raises where the column holds melt states.
        When ``liquidus_curve`` is unknown or ``'exact'`` without both two-phase tables, when
        the curves fail :func:`check_liquidus` or, with water, :func:`_check_wet_curve`, when
        the exact liquidus has a gap or is not above the solidus (:func:`_check_exact_liquidus`),
        or when the melt table at it misses the liquidus temperature by over 1 % or has a column
        without a melt state (:func:`_check_melt_at_liquidus`).
    """
    logger.info('Generating SPIDER P-S EOS tables from %s', eos_file)
    _check_pressure_axis(P_range, n_P)
    _check_liquidus_curve(
        liquidus_curve, solidus_func, liquidus_func, solid_eos_file, liquid_eos_file
    )
    if n_S < 2:
        raise ValueError(f'the tables need at least 2 entropies: n_S = {n_S}')
    table = _load_melt_table(eos_file, other_melt=solid_eos_file and liquid_eos_file)

    log_p_grid = table['unique_log_p']
    log_t_grid = table['unique_log_t']

    # Build interpolators for all needed properties.
    # Default: unified table for everything.
    s_interp = _build_interpolator(log_p_grid, log_t_grid, table['s'])
    rho_interp = _build_interpolator(log_p_grid, log_t_grid, table['rho'])
    cp_interp = _build_interpolator(log_p_grid, log_t_grid, table['cp'])
    alpha_interp = _build_interpolator(log_p_grid, log_t_grid, table['alpha'])
    nad_interp = _build_interpolator(log_p_grid, log_t_grid, table['nabla_ad'])

    # When 2-phase tables are available, use phase-specific interpolators
    # for ALL lookups (entropy, density, cp, alpha, nabla_ad), not just
    # entropy ranges. This avoids interpolation artifacts across the
    # thermodynamically inconsistent melting curve in the unified table,
    # and ensures SPIDER uses the same phase-specific properties as Aragog.
    s_solid_interp = s_interp
    s_melt_interp = s_interp
    # Phase-specific property interpolators (default to unified)
    rho_solid_interp = rho_interp
    rho_melt_interp = rho_interp
    cp_solid_interp = cp_interp
    cp_melt_interp = cp_interp
    alpha_solid_interp = alpha_interp
    alpha_melt_interp = alpha_interp
    nad_solid_interp = nad_interp
    nad_melt_interp = nad_interp
    twophase = False

    if solid_eos_file and liquid_eos_file:
        solid_tab = _load_melt_table(solid_eos_file)
        liquid_tab = _load_melt_table(liquid_eos_file)
        if solid_tab is not None and liquid_tab is not None:
            sol_lp = solid_tab['unique_log_p']
            sol_lt = solid_tab['unique_log_t']
            liq_lp = liquid_tab['unique_log_p']
            liq_lt = liquid_tab['unique_log_t']

            s_solid_interp = _build_interpolator(sol_lp, sol_lt, solid_tab['s'])
            s_melt_interp = _build_interpolator(liq_lp, liq_lt, liquid_tab['s'])
            rho_solid_interp = _build_interpolator(sol_lp, sol_lt, solid_tab['rho'])
            rho_melt_interp = _build_interpolator(liq_lp, liq_lt, liquid_tab['rho'])
            cp_solid_interp = _build_interpolator(sol_lp, sol_lt, solid_tab['cp'])
            cp_melt_interp = _build_interpolator(liq_lp, liq_lt, liquid_tab['cp'])
            alpha_solid_interp = _build_interpolator(sol_lp, sol_lt, solid_tab['alpha'])
            alpha_melt_interp = _build_interpolator(liq_lp, liq_lt, liquid_tab['alpha'])
            nad_solid_interp = _build_interpolator(sol_lp, sol_lt, solid_tab['nabla_ad'])
            nad_melt_interp = _build_interpolator(liq_lp, liq_lt, liquid_tab['nabla_ad'])
            twophase = True
            logger.info('Using 2-phase PALEOS tables for SPIDER (all properties)')
    if not twophase:
        logger.warning(
            'No 2-phase liquid table: the melt table is padded below the liquidus, and the '
            'solid table above the solidus, with the nearest valid node of each pressure column'
        )

    # Output pressure grid. SPIDER's Interp2d assumes uniform spacing
    # for the P (x) coordinate: indx = floor((P - P_min) / dP). Log-spaced
    # pressure causes indx to overflow for large P and segfault SPIDER.
    P_out = np.linspace(P_range[0], P_range[1], n_P)
    # For each pressure, determine the entropy range for solid and melt phases
    # by scanning T from T_min to T_solidus (solid) and T_liquidus to T_max (melt)
    S_min_solid = np.full(n_P, np.inf)
    S_max_solid = np.full(n_P, -np.inf)
    S_min_melt = np.full(n_P, np.inf)
    S_max_melt = np.full(n_P, -np.inf)

    # Sample T finely to determine S ranges (vectorized per pressure)
    n_T_sample = 500
    T_lo_global = max(table['t_min'], _T_SOLID_AXIS)
    T_hi_global = min(table['t_max'], 1e5)

    for ip in range(n_P):
        P_Pa = P_out[ip]
        T_sol = solidus_func(P_Pa)
        T_liq = liquidus_func(P_Pa)

        if np.isnan(T_sol) or np.isnan(T_liq) or T_sol <= 0 or T_liq <= 0:
            continue

        logP = np.log10(P_Pa)

        # Solid phase: vectorized S lookup over T range
        if T_sol > T_lo_global:
            T_arr = np.linspace(T_lo_global, T_sol, n_T_sample)
            pts = np.column_stack([np.full(n_T_sample, logP), np.log10(T_arr)])
            S_arr = s_solid_interp(pts)
            finite = np.isfinite(S_arr)
            if finite.any():
                S_min_solid[ip] = np.min(S_arr[finite])
                S_max_solid[ip] = np.max(S_arr[finite])

        # Melt phase: vectorized S lookup over T range
        if T_liq < T_hi_global:
            T_arr = np.linspace(T_liq, T_hi_global, n_T_sample)
            pts = np.column_stack([np.full(n_T_sample, logP), np.log10(T_arr)])
            S_arr = s_melt_interp(pts)
            finite = np.isfinite(S_arr)
            if finite.any():
                S_min_melt[ip] = np.min(S_arr[finite])
                S_max_melt[ip] = np.max(S_arr[finite])

    # Build global S ranges for each phase
    valid_solid = np.isfinite(S_min_solid) & np.isfinite(S_max_solid)
    valid_melt = np.isfinite(S_min_melt) & np.isfinite(S_max_melt)

    if not valid_solid.any() or not valid_melt.any():
        message = 'Cannot determine entropy ranges for solid and/or melt phases.'
        if liquidus_curve == 'exact':
            raise ValueError(message)
        logger.error(message)
        return {}

    # The curves SPIDER and Aragog read: the liquidus as PROTEUS writes it with these
    # arguments, the solidus as the entropy of the solid table until its cells are filled.
    S_curve = P_sol = S_sol = None
    if twophase:
        P_sol = _solidus_columns(P_range, P_out)
        T_sol = np.array([float(solidus_func(P)) for P in P_sol])
        with np.errstate(invalid='ignore', divide='ignore'):
            S_sol = s_solid_interp(np.column_stack([np.log10(P_sol), np.log10(T_sol)]))
        finite = np.isfinite(S_sol)
        P_sol, T_sol, S_sol = P_sol[finite], T_sol[finite], S_sol[finite]
        c = generate_spider_phase_boundaries(
            *(
                lambda P, f=f: np.array([float(f(p)) for p in np.atleast_1d(P)])
                for f in (solidus_func, liquidus_func)
            ),  # one pressure per call, as the passes below call them
            eos_file,
            P_range,
            n_P,
            None,
            solid_eos_file,
            liquid_eos_file,
            liquidus_curve,
        )
        S_curve = {
            'solid': _curve_at_columns('solidus', P_out, P_sol, S_sol),
            'melt': _curve_at_columns('liquidus', P_out, c['P_Pa'], c['S_liquidus']),
        }
        solid_limit = _curve_reach(P_out, S_curve['solid'], P_sol, S_sol)[1]
        melt_reach = _curve_reach(P_out, S_curve['melt'], c['P_Pa'], c['S_liquidus'])

    S_global_min_solid = np.min(S_min_solid[valid_solid])
    S_global_max_solid = np.max(S_max_solid[valid_solid])
    S_global_min_melt = np.min(S_min_melt[valid_melt])
    S_global_max_melt = np.max(S_max_melt[valid_melt])

    # SPIDER queries both solid and melt tables near the phase boundary.
    # When the initial adiabat entropy (e.g. 3000 J/kg/K) exceeds the
    # solid-phase table range, SPIDER clamps to the table edge, producing
    # unphysical material properties and convergence failures.
    # Fix: extend the solid-phase entropy range to cover at least the
    # melt-phase maximum. The solid-phase properties beyond the actual
    # solidus are extrapolated (constant from the edge value), which is
    # acceptable because SPIDER only queries those cells when the material
    # is fully molten and the solid contribution is zero.
    S_global_max_solid_ext = max(S_global_max_solid, S_global_max_melt)
    if S_global_max_solid_ext > S_global_max_solid:
        logger.info(
            'Extending solid entropy range from %.0f to %.0f J/(kg*K) '
            'to match melt range (SPIDER compatibility)',
            S_global_max_solid,
            S_global_max_solid_ext,
        )
        S_global_max_solid = S_global_max_solid_ext

    S_solid_grid = np.linspace(S_global_min_solid, S_global_max_solid, n_S)
    S_melt_grid = np.linspace(S_global_min_melt, S_global_max_melt, n_S)

    # Solid states below the start of that axis: added nodes, filled in a pass of their own
    cold_tab, cold_file = (solid_tab, solid_eos_file) if twophase else (table, eos_file)
    has_cold = cold_tab['t_min'] < T_lo_global

    def _T_hi_cold(P):
        return np.minimum(T_lo_global, solidus_func(P))

    if has_cold:
        _check_cold_solid(cold_tab, T_lo_global, cold_file)
        windows = [
            _column_window(np.log10(P), cold_tab['t_min'], _T_hi_cold(P), s_solid_interp)
            for P in P_out
        ]
        S_lo = min((w[2] for w in windows if w is not None), default=S_global_min_solid)
        S_solid_grid = _add_nodes_below(S_solid_grid, S_lo)
        logger.info(
            '%d solid entropy nodes added below %.0f K', S_solid_grid.size - n_S, T_lo_global
        )

    logger.info(
        'Entropy ranges: solid [%.0f, %.0f], melt [%.0f, %.0f] J/(kg*K)',
        S_solid_grid[0],
        S_global_max_solid,
        S_global_min_melt,
        S_global_max_melt,
    )

    # For each (P, S) in the output grid, invert S(P, T) to find T,
    # then look up rho, cp, alpha, nabla_ad at that (P, T).
    # Inversion: at fixed P, S(T) is monotonically increasing, so we
    # can use a simple bisection over the T range.

    def _fill_phase_grid(
        P_grid,
        S_grid,
        T_lo_func,
        T_hi_func,
        phase_name,
        s_phase_interp,
        rho_phase_interp,
        cp_phase_interp,
        alpha_phase_interp,
        nad_phase_interp,
    ):
        """Fill 2D grids for a single phase by inverting S(P,T) -> T(P,S).

        Parameters
        ----------
        P_grid : ndarray, shape (nP,)
        S_grid : ndarray, shape (nS,)
        T_lo_func : callable
            P [Pa] -> T_min for this phase
        T_hi_func : callable
            P [Pa] -> T_max for this phase
        phase_name : str
            'solid' or 'melt', for logging.
        s_phase_interp, rho_phase_interp, cp_phase_interp,
        alpha_phase_interp, nad_phase_interp : callable
            Phase-specific interpolators for S(logP,logT) -> value.

        Returns
        -------
        dict of ndarray
            Keys: 'rho', 'temperature', 'cp', 'alpha', 'nabla_ad',
            each shape (nS, nP).
        ndarray of bool
            Shape (nS, nP): the table nabla_ad was finite. A non-finite one
            is written as 0, so this is the only record of it.
        """
        nP_out = len(P_grid)
        nS_out = len(S_grid)
        result = {
            'rho': np.full((nS_out, nP_out), np.nan),
            'temperature': np.full((nS_out, nP_out), np.nan),
            'cp': np.full((nS_out, nP_out), np.nan),
            'alpha': np.full((nS_out, nP_out), np.nan),
            'nabla_ad': np.full((nS_out, nP_out), np.nan),
        }
        nad_finite = np.zeros((nS_out, nP_out), dtype=bool)

        n_filled = 0
        n_total = nP_out * nS_out

        for ip in range(nP_out):
            P_Pa = P_grid[ip]
            logP = np.log10(P_Pa)
            window = _column_window(logP, T_lo_func(P_Pa), T_hi_func(P_Pa), s_phase_interp)
            if window is None:
                continue
            T_lo_valid, T_hi_valid, S_lo, S_hi = window

            # Vectorized bisection: invert S(P,T) -> T for all S values at once
            valid_s = (S_grid >= S_lo) & (S_grid <= S_hi)
            idx_s = np.where(valid_s)[0]
            if len(idx_s) == 0:
                continue

            S_batch = S_grid[idx_s]
            Ta_arr = np.full(len(idx_s), T_lo_valid)
            Tb_arr = np.full(len(idx_s), T_hi_valid)

            for _ in range(40):
                Tm_arr = 0.5 * (Ta_arr + Tb_arr)
                logT_arr = np.log10(Tm_arr)
                pts_arr = np.column_stack([np.full(len(idx_s), logP), logT_arr])
                Sm_arr = s_phase_interp(pts_arr)

                below = Sm_arr < S_batch
                Ta_arr = np.where(below, Tm_arr, Ta_arr)
                Tb_arr = np.where(below, Tb_arr, Tm_arr)

                if np.max(Tb_arr - Ta_arr) < 0.01:
                    break

            T_found = 0.5 * (Ta_arr + Tb_arr)
            logT_arr = np.log10(T_found)
            pts = np.column_stack([np.full(len(idx_s), logP), logT_arr])

            result['temperature'][idx_s, ip] = T_found
            result['rho'][idx_s, ip] = rho_phase_interp(pts)
            result['cp'][idx_s, ip] = cp_phase_interp(pts)
            result['alpha'][idx_s, ip] = alpha_phase_interp(pts)
            nad_vals = nad_phase_interp(pts)
            nad_finite[idx_s, ip] = np.isfinite(nad_vals)
            if P_Pa > 0:
                result['nabla_ad'][idx_s, ip] = np.where(
                    np.isfinite(nad_vals), nad_vals * T_found / P_Pa, 0.0
                )
            n_filled += len(idx_s)

        fill_frac = n_filled / n_total if n_total > 0 else 0
        logger.info(
            '%s phase: filled %d/%d cells (%.1f%%)',
            phase_name,
            n_filled,
            n_total,
            100 * fill_frac,
        )
        return result, nad_finite

    # Fill solid and melt phase grids in parallel (independent computations)
    def _T_hi_melt(P):
        return min(table['t_max'], 1e5)

    from concurrent.futures import ThreadPoolExecutor

    def _fill_solid(T_lo_func, T_hi_func, label):
        return _fill_phase_grid(
            P_out,
            S_solid_grid,
            T_lo_func,
            T_hi_func,
            label,
            s_phase_interp=s_solid_interp,
            rho_phase_interp=rho_solid_interp,
            cp_phase_interp=cp_solid_interp,
            alpha_phase_interp=alpha_solid_interp,
            nad_phase_interp=nad_solid_interp,
        )

    def _fill_melt(T_lo_func, T_hi_func, label):
        return _fill_phase_grid(
            P_out,
            S_melt_grid,
            T_lo_func,
            T_hi_func,
            label,
            s_phase_interp=s_melt_interp,
            rho_phase_interp=rho_melt_interp,
            cp_phase_interp=cp_melt_interp,
            alpha_phase_interp=alpha_melt_interp,
            nad_phase_interp=nad_melt_interp,
        )

    # Invert only the branch on which entropy rises up to the liquidus.
    def _melt_window_lo(P):
        T_liq = liquidus_func(P)
        T_node = _liquidus_node_temperature(
            P, T_liq, np.interp(P, P_out, melt_reach[0]), S_melt_grid, s_melt_interp
        )
        return _rising_branch_start(
            P, np.minimum(solidus_func(P), T_node), T_liq, s_melt_interp
        )

    def _solid_window_hi(P):
        return _solid_window_end(
            P,
            solidus_func(P),
            liquidus_func(P),
            np.interp(P, P_out, solid_limit),
            S_solid_grid,
            s_solid_interp,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_solid = pool.submit(_fill_solid, lambda P: T_lo_global, solidus_func, 'solid')
        fut_above = (
            pool.submit(_fill_solid, solidus_func, _solid_window_hi, 'solid above the solidus')
            if twophase
            else None
        )
        fut_cold = (
            pool.submit(_fill_solid, lambda P: cold_tab['t_min'], _T_hi_cold, 'cold solid')
            if has_cold
            else None
        )
        fut_melt = pool.submit(_fill_melt, liquidus_func, _T_hi_melt, 'melt')
        fut_below = (
            pool.submit(_fill_melt, _melt_window_lo, liquidus_func, 'melt below the liquidus')
            if twophase
            else None
        )
        solid_grids, solid_nad_finite = fut_solid.result()
        if fut_above is not None:
            n_above = _merge_gap(solid_grids, solid_nad_finite, *fut_above.result())
            logger.info('solid phase: %d cells above the solidus from the solid table', n_above)
        if fut_cold is not None:
            n_cold = _merge_gap(solid_grids, solid_nad_finite, *fut_cold.result())
            logger.info(
                'solid phase: %d cells below %.0f K from the solid table', n_cold, T_lo_global
            )
        melt_grids, melt_nad_finite = fut_melt.result()
        if fut_below is not None:
            n_below = _merge_gap(melt_grids, melt_nad_finite, *fut_below.result())
            logger.info(
                'melt phase: %d cells below the liquidus from the liquid table', n_below
            )

    # The linear read between 2 columns can need a hotter solid than the PALEOS entropy at the
    # solidus showed: those columns get the solid up to the liquidus and the read starts again.
    if twophase and P_sol.size:
        S_eos, top, columns = S_sol, S_solid_grid[-1], np.arange(n_P)
        while True:
            T_read = solid_grids['temperature'].copy()
            _fill_nan_nearest(T_read)
            S_sol, found = _solidus_from_table(P_sol, T_sol, S_eos, P_out, S_solid_grid, T_read)
            S_curve['solid'] = np.interp(P_out, P_sol, S_sol)
            needed = _curve_reach(P_out, S_curve['solid'], P_sol, np.where(found, S_sol, top))
            node = np.searchsorted(S_solid_grid[1:-1], needed[1], side='right') + 1
            short = np.isnan(solid_grids['temperature'][node, columns])
            short &= solid_limit < top
            if not short.any():
                break
            solid_limit[short] = top
            hotter = _fill_solid(solidus_func, _solid_window_hi, 'solid up to the liquidus')
            _merge_gap(solid_grids, solid_nad_finite, *hotter)
        if not found.all():
            logger.warning(
                '%d of %d solidus pressures keep the entropy of the PALEOS solid table: the P-S '
                'table does not pass the solidus temperature there, first at P = %.4g Pa',
                np.count_nonzero(~found),
                P_sol.size,
                P_sol[~found][0],
            )

    # Record the valid cells before the fill below overwrites the gaps.
    phases = {'solid': (solid_grids, solid_nad_finite), 'melt': (melt_grids, melt_nad_finite)}
    held = {ph: np.isfinite(g['temperature']) for ph, (g, _) in phases.items()}
    valid_masks = {
        ph: np.all([np.isfinite(g[prop]) for prop in _SPIDER_TABLE_PROPERTIES], axis=0) & nad
        for ph, (g, nad) in phases.items()
    }
    for phase_name, mask in valid_masks.items():
        logger.info(
            '%s phase: %d/%d cells valid; each other cell has a filled value '
            'or nabla_ad written as 0',
            phase_name,
            int(mask.sum()),
            mask.size,
        )

    # Fill NaN cells by nearest-neighbor extrapolation. SPIDER does
    # not handle NaN in its lookup tables.
    for phase_name, grids in [('solid', solid_grids), ('melt', melt_grids)]:
        for prop in _SPIDER_TABLE_PROPERTIES:
            grid = grids[prop]
            n_nan_before = np.sum(np.isnan(grid))
            if n_nan_before > 0:
                _fill_nan_nearest(grid)
                n_nan_after = np.sum(np.isnan(grid))
                if n_nan_after > 0:
                    logger.warning(
                        '%s %s: %d NaN remain after fill (of %d total)',
                        phase_name,
                        prop,
                        n_nan_after,
                        grid.size,
                    )

    if twophase:
        solid_reach = _curve_reach(P_out, S_curve['solid'], P_sol, S_sol)
        for phase, grid, edge, s_int, reach in (
            ('solid', S_solid_grid, _solid_window_hi, s_solid_interp, solid_reach),
            ('melt', S_melt_grid, _melt_window_lo, s_melt_interp, melt_reach),
        ):
            _check_curve_cells(
                phase,
                P_out,
                grid,
                valid_masks[phase],
                S_curve[phase],
                edge,
                s_int,
                held[phase],
                reach,
            )
        # a mush between the curves needs the melt read above the solid read
        T_m, T_s = (
            np.array(
                [
                    np.interp(S_curve[ph][c], S, g['temperature'][:, c])
                    for c in range(P_out.size)
                ]
            )
            for ph, S, g in (
                ('melt', S_melt_grid, melt_grids),
                ('solid', S_solid_grid, solid_grids),
            )
        )
        if liquidus_curve == 'exact':
            # The solidus also has the points of the liquidus, and both are linear between them.
            _check_exact_liquidus(P_sol, S_sol, np.interp(P_sol, c['P_Pa'], c['S_liquidus']))
            T_held = np.where(held['melt'].any(axis=0), melt_grids['temperature'], np.nan)
            _check_melt_at_liquidus(
                c['P_Pa'], c['S_liquidus'], P_out, S_melt_grid, T_held, liquidus_func
            )
        inv = np.flatnonzero(T_m <= T_s)
        if inv.size:
            logger.warning(
                '%d columns have the melt temperature at the written liquidus not above the '
                'solid temperature at the written solidus, first at P = %.4g Pa',
                inv.size,
                P_out[inv[0]],
            )

    # Write files
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Scaling factors for each property
        scales = {
            'rho': 1000.0,  # kg/m^3
            'temperature': 1000.0,  # K
            'cp': 1000.0,  # J/(kg*K)
            'alpha': 1e-5,  # 1/K
            'nabla_ad': 1e-9,  # K/Pa (dT/dP_s, converted from dimensionless nabla_ad)
        }
        spider_names = {
            'rho': 'density',
            'temperature': 'temperature',
            'cp': 'heat_capacity',
            'alpha': 'thermal_exp',
            'nabla_ad': 'adiabat_temp_grad',
        }

        for prop in _SPIDER_TABLE_PROPERTIES:
            spider_name = spider_names[prop]
            scale = scales[prop]

            # Solid
            fpath = str(output_dir / f'{spider_name}_solid.dat')
            _write_spider_2d(fpath, P_out, S_solid_grid, solid_grids[prop], scale)
            logger.info('Wrote %s', fpath)

            # Melt
            fpath = str(output_dir / f'{spider_name}_melt.dat')
            _write_spider_2d(fpath, P_out, S_melt_grid, melt_grids[prop], scale)
            logger.info('Wrote %s', fpath)

        if twophase:
            _write_curves(
                output_dir, solidus=(P_sol, S_sol), liquidus=(c['P_Pa'], c['S_liquidus'])
            )

        for phase_name, mask in valid_masks.items():
            fpath = str(output_dir / f'valid_mask_{phase_name}.dat')
            _write_valid_mask(fpath, mask, phase_name)
            logger.info('Wrote %s', fpath)

    return {
        'P_Pa': P_out,
        'S_solid': S_solid_grid,
        'S_melt': S_melt_grid,
        'solid': solid_grids,
        'melt': melt_grids,
        'valid': valid_masks,
        'S_curve': S_curve,
        'P_solidus_Pa': P_sol,
        'S_solidus': S_sol,
        'output_dir': str(output_dir) if output_dir else None,
    }


# ── Aragog P-T format table generation ─────────────────────────────


def generate_aragog_pt_tables(
    eos_file,
    P_range=(1e5, 200e9),
    n_P=1000,
    n_T=1000,
    output_dir=None,
    solidus_func=None,
    liquidus_func=None,
):
    """Generate Aragog-format P-T lookup tables from a PALEOS unified table.

    Writes the full PALEOS P-T table as both solid-phase and melt-phase
    files for density, heat capacity, and thermal expansivity. Each file
    has 3 columns (pressure, temperature, value) in tab-separated format
    with a 1-line header, matching the format Aragog reads from
    ``interior_lookup_tables/EOS/dynamic/<eos_dir>/P-T/``.

    Both solid and melt files contain the same complete rectangular grid.
    Aragog handles the solid-liquid transition internally via its own
    solidus/liquidus curves and PhaseMixedParameters.

    Parameters
    ----------
    eos_file : str or Path
        Path to the PALEOS unified EOS table.
    P_range : tuple of float
        (P_min, P_max) in Pa.
    n_P : int
        Number of pressure points.
    n_T : int
        Number of temperature points.
    output_dir : str or Path or None
        Directory for output files. Creates it if needed.
    solidus_func : callable or None
        Unused. Kept for backward compatibility.
    liquidus_func : callable or None
        Unused. Kept for backward compatibility.

    Returns
    -------
    dict or None
        Keys: ``'output_dir'``, ``'properties'`` list. None if eos_file
        not found.
    """
    table = _load_melt_table(eos_file)
    if table is None:
        return None

    log_p_grid = table['unique_log_p']
    log_t_grid = table['unique_log_t']

    # Build interpolators
    rho_interp = _build_interpolator(log_p_grid, log_t_grid, table['rho'])
    cp_interp = _build_interpolator(log_p_grid, log_t_grid, table['cp'])
    alpha_interp = _build_interpolator(log_p_grid, log_t_grid, table['alpha'])
    s_interp = _build_interpolator(log_p_grid, log_t_grid, table['s'])

    # P and T grids (linear, matching WB2018 format)
    P_arr = np.linspace(P_range[0], P_range[1], n_P)
    T_arr = np.linspace(max(table['t_min'], 300.0), min(table['t_max'], 1e5), n_T)

    # File names use short form (density, heat_capacity, thermal_exp) to
    # match the existing WB2018 file names that Aragog's PROTEUS wrapper
    # references. The header column name (3rd column) must match Aragog's
    # _ScalingsParameters attribute name for nondimensionalization.
    properties = {
        'density': ('density', rho_interp),
        'heat_capacity': ('heat_capacity', cp_interp),
        'thermal_exp': ('thermal_expansivity', alpha_interp),
        'entropy': ('entropy', s_interp),
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Build full P-T meshgrid for vectorized interpolation.
    # The PALEOS unified table covers the entire P-T rectangle (no gaps
    # except at high T / low P corners for MgSiO3). Write the COMPLETE
    # table for both "melt" and "solid" files: Aragog handles the
    # solid-liquid transition internally via its own solidus/liquidus
    # curves and PhaseMixedParameters. Writing incomplete tables (with
    # phase filtering) creates an irregular grid that forces scipy to
    # use slow unstructured interpolation instead of fast regular-grid
    # interpolation.
    PP, TT = np.meshgrid(P_arr, T_arr, indexing='ij')  # (n_P, n_T)
    logPP = np.log10(np.maximum(PP, 1.0))
    logTT = np.log10(np.maximum(TT, 1.0))
    pts = np.column_stack([logPP.ravel(), logTT.ravel()])

    for file_name, (header_name, interp) in properties.items():
        # Evaluate property on full rectangular grid (vectorized)
        vals = interp(pts).reshape(PP.shape)
        vals = np.where(np.isfinite(vals) & (vals > 0), vals, 1e-15)

        # Write both melt and solid files with the identical full table.
        # PALEOS unified tables do not distinguish phases; Aragog's
        # mushy zone model handles the transition via solidus/liquidus.
        data_out = np.column_stack([PP.ravel(), TT.ravel(), vals.ravel()])

        for phase in ('melt', 'solid'):
            if output_dir is not None:
                fname = output_dir / f'{file_name}_{phase}.dat'
                with open(fname, 'w') as f:
                    f.write(f'#pressure\ttemperature\t{header_name}\n')
                    np.savetxt(f, data_out, fmt='%.10e', delimiter='\t')
                logger.info('Wrote %s (%d rows)', fname, len(data_out))

    return {
        'output_dir': str(output_dir) if output_dir else None,
        'properties': list(properties.keys()),
    }


def generate_aragog_pt_tables_2phase(
    solid_eos_file,
    liquid_eos_file,
    P_range=(1e5, 200e9),
    n_P=1000,
    n_T=1000,
    output_dir=None,
):
    """Generate Aragog-format P-T lookup tables from PALEOS 2-phase tables.

    Unlike ``generate_aragog_pt_tables`` (which uses the unified table and
    writes identical solid/melt files), this function reads from separate
    solid-phase and liquid-phase PALEOS tables. Each Aragog output file
    contains the correct phase-specific properties, giving clean values
    at the solidus and liquidus without interpolation across the melting
    curve discontinuity.

    This is essential for:
    - Correct Delta_S = S_liq(T_liq) - S_sol(T_sol) in the mixing flux
    - Entropy-conserving adiabatic IC via S(P,T) inversion
    - Matching SPIDER's entropy-based formulation

    Parameters
    ----------
    solid_eos_file : str or Path
        Path to the PALEOS solid-phase table (10-column format).
    liquid_eos_file : str or Path
        Path to the PALEOS liquid-phase table (10-column format).
    P_range : tuple of float
        (P_min, P_max) in Pa.
    n_P : int
        Number of pressure points.
    n_T : int
        Number of temperature points.
    output_dir : str or Path or None
        Directory for output files.

    Returns
    -------
    dict or None
        Keys: ``'output_dir'``, ``'properties'`` list.
    """
    solid_table = _load_melt_table(solid_eos_file)
    liquid_table = _load_melt_table(liquid_eos_file)
    if solid_table is None or liquid_table is None:
        return None

    # Properties to export: (file_name_stem, header_column_name)
    prop_map = {
        'density': 'density',
        'heat_capacity': 'heat_capacity',
        'thermal_exp': 'thermal_expansivity',
        'entropy': 'entropy',
    }
    # Map file stems to PALEOS table column names
    paleos_keys = {
        'density': 'rho',
        'heat_capacity': 'cp',
        'thermal_exp': 'alpha',
        'entropy': 's',
    }

    # P and T grids (intersection of solid and liquid T ranges)
    P_arr = np.linspace(P_range[0], P_range[1], n_P)
    T_min = max(solid_table['t_min'], liquid_table['t_min'], 300.0)
    T_max = min(solid_table['t_max'], liquid_table['t_max'], 1e5)
    T_arr = np.linspace(T_min, T_max, n_T)

    logger.info(
        '2-phase table T intersection: [%.0f, %.0f] K '
        '(solid: [%.0f, %.0f], liquid: [%.0f, %.0f])',
        T_min,
        T_max,
        solid_table['t_min'],
        solid_table['t_max'],
        liquid_table['t_min'],
        liquid_table['t_max'],
    )
    if T_max < 6000:
        logger.warning(
            '2-phase T_max=%.0f K is below typical CMB temperatures for '
            'super-Earths. Entropy and density lookups above this T will '
            'be extrapolated.',
            T_max,
        )

    PP, TT = np.meshgrid(P_arr, T_arr, indexing='ij')
    logPP = np.log10(np.maximum(PP, 1.0))
    logTT = np.log10(np.maximum(TT, 1.0))
    pts = np.column_stack([logPP.ravel(), logTT.ravel()])

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    for file_stem, header_name in prop_map.items():
        paleos_key = paleos_keys[file_stem]

        for phase_tag, table in [('solid', solid_table), ('melt', liquid_table)]:
            interp = _build_interpolator(
                table['unique_log_p'], table['unique_log_t'], table[paleos_key]
            )
            vals = interp(pts).reshape(PP.shape)
            vals = np.where(np.isfinite(vals) & (vals > 0), vals, 1e-15)

            data_out = np.column_stack([PP.ravel(), TT.ravel(), vals.ravel()])

            if output_dir is not None:
                fname = output_dir / f'{file_stem}_{phase_tag}.dat'
                with open(fname, 'w') as f:
                    f.write(f'#pressure\ttemperature\t{header_name}\n')
                    np.savetxt(f, data_out, fmt='%.10e', delimiter='\t')
                logger.info('Wrote %s (%d rows)', fname, len(data_out))

    return {
        'output_dir': str(output_dir) if output_dir else None,
        'properties': list(prop_map.keys()),
    }


def _entropy_point(P, T, log_t_min):
    """(log10 P [Pa], log10 T [K]) of an entropy read, at least 1 Pa and ``log_t_min``."""
    return np.array([[np.log10(max(P, 1.0)), max(np.log10(T), log_t_min)]])


def _surface_start(T_surface, log_t_min):
    """Temperature [K] of the surface state: ``T_surface``, or the table start if it is colder."""
    if not 0.0 < T_surface < np.inf:
        raise ValueError(
            f'the surface temperature must be above 0 K and finite, got {T_surface}'
        )
    return max(T_surface, 10.0**log_t_min)


def _no_surface_entropy(P_surface, T_surface, files):
    """Error for a surface at P [Pa] and T [K] where the tables ``files`` hold no entropy."""
    return ValueError(
        f'PALEOS entropy lookup at (P={P_surface:.2e} Pa, T={T_surface:.1f} K) returned NaN. '
        f'This should not happen at surface conditions. Check the tables {files}.'
    )


def compute_surface_entropy(
    eos_file,
    T_surface,
    P_surface=1e5,
    solidus_func=None,
    liquidus_func=None,
    solid_eos_file=None,
    liquid_eos_file=None,
):
    """Compute the entropy of a single (P, T) point using PALEOS tables.

    Thin wrapper that performs just the surface-entropy lookup used to
    initialise an isentropic adiabat, without integrating the full T(P)
    profile down to the CMB. Needed by the entropy-IC cross-check paths
    (``AragogRunner._verify_entropy_ic`` and
    ``common._verify_initial_entropy``) which only need the scalar
    ``S(P_surface, T_surface)`` for comparison against the primary
    ``EntropyEOS.invert_temperature`` inversion.

    The full ``compute_entropy_adiabat`` routine integrates an adiabat
    from the surface to P_cmb and during bracket expansion can reach
    (P_surface, 2*T_surface) tuples that land in the PALEOS "low-P
    high-T" non-converged region (~100% NaN at P<1e7 Pa, T>5000 K for
    MgSiO3 liquid). That region is physically vapour/plasma which the
    liquid EOS fit does not cover. Since the cross-check only needs
    entropy at the surface, this helper avoids the problematic bracket
    expansion entirely.

    Parameters
    ----------
    eos_file : str or Path
        Path to the PALEOS unified EOS table (used when 2-phase tables
        are not provided).
    T_surface : float
        Surface temperature [K], above 0. Below the first temperature of ``eos_file`` the
        entropy is that of the first temperature, and an error if the table starts above 300 K.
    P_surface : float
        Surface pressure [Pa]. Default 1 bar = 1e5 Pa.
    solidus_func, liquidus_func : callable or None
        Optional T_solidus(P) and T_liquidus(P) functions. Used only when
        (P_surface, T_surface) falls inside the mushy zone, in which
        case S is computed via phase-weighted blending.
    solid_eos_file, liquid_eos_file : str or Path or None
        Optional PALEOS 2-phase tables. When provided and the point is
        inside the mushy zone, phase-specific entropy values are used
        instead of the unified-table lookup. Avoids the Clausius-
        Clapeyron inconsistency at the melting curve.

    Returns
    -------
    dict
        Keys:
            ``'S_target'`` : float
                Entropy at (P_surface, T_surface) [J/(kg*K)].
            ``'P_surface'`` : float (echoed back).
            ``'T_surface'`` : float (echoed back).

    Raises
    ------
    FileNotFoundError
        If ``eos_file`` cannot be loaded.
    ValueError
        If the curves fail :func:`check_liquidus`, if
        ``T_surface`` is not above 0 K and finite, or if the entropy lookup at
        (P_surface, T_surface) returns NaN. The last is a genuine out-of-table
        call (rare at surface conditions) and indicates a config mismatch or a
        corrupt table.
    """
    check_liquidus(liquidus_func, solidus_func)
    curves = solidus_func is not None and liquidus_func is not None
    files = eos_file, solid_eos_file, liquid_eos_file
    table = _load_entropy_table(*files, curves)
    if table is None:
        raise FileNotFoundError(f'PALEOS table not found: {eos_file}')

    s_interp = _build_interpolator(table['unique_log_p'], table['unique_log_t'], table['s'])
    log_t_min = min(table['unique_log_t'][0], np.log10(_T_SOLID_AXIS))

    s_solid_interp = None
    s_liquid_interp = None
    if solid_eos_file and liquid_eos_file:
        solid_tab = _load_melt_table(solid_eos_file)
        liquid_tab = _load_melt_table(liquid_eos_file)
        if solid_tab is not None and liquid_tab is not None:
            s_solid_interp = _build_interpolator(
                solid_tab['unique_log_p'], solid_tab['unique_log_t'], solid_tab['s']
            )
            s_liquid_interp = _build_interpolator(
                liquid_tab['unique_log_p'], liquid_tab['unique_log_t'], liquid_tab['s']
            )

    def _lookup_unified(P, T):
        pt = _entropy_point(P, T, log_t_min)
        return float(s_interp(pt).item())

    def _lookup_phase_weighted(P, T):
        if solidus_func is not None and liquidus_func is not None:
            # Coerce to scalar floats: ``solidus_func`` / ``liquidus_func`` may
            # return 1-element ndarrays from a vectorised callable, which would
            # break the chained comparison and the array constructor below.
            # Going via ``.item()`` accepts scalars and 1-element arrays but
            # raises on truly multi-element input, which is the right contract
            # for a single-point lookup.
            T_sol = float(np.asarray(solidus_func(P)).item())
            T_liq = float(np.asarray(liquidus_func(P)).item())
            # Fully molten: read the liquid table at the actual (P, T). The
            # single-phase table is the solid (or unified) table, which has
            # no converged cells at molten temperatures for a 2-phase mantle,
            # so a molten anchor falling through to it returns NaN and trips
            # the guard below. T_liq >= T_sol uses >= so that collapsed
            # melting curves (solidus equal to the liquidus, no mushy
            # interval) still route molten points to the liquid table.
            if s_liquid_interp is not None and T_liq >= T_sol and T >= T_liq:
                pt = _entropy_point(P, T, log_t_min)
                return float(s_liquid_interp(pt).item())
            if T_sol < T < T_liq and T_liq > T_sol:
                phi = (T - T_sol) / (T_liq - T_sol)
                pt_sol = _entropy_point(P, T_sol, log_t_min)
                pt_liq = _entropy_point(P, T_liq, log_t_min)
                if s_solid_interp is not None and s_liquid_interp is not None:
                    S_sol = float(s_solid_interp(pt_sol).item())
                    S_liq = float(s_liquid_interp(pt_liq).item())
                else:
                    S_sol = float(s_interp(pt_sol).item())
                    S_liq = float(s_interp(pt_liq).item())
                return phi * S_liq + (1 - phi) * S_sol
        return _lookup_unified(P, T)

    S_target = _lookup_phase_weighted(P_surface, _surface_start(T_surface, log_t_min))
    if not np.isfinite(S_target):
        raise _no_surface_entropy(P_surface, T_surface, files)

    logger.info(
        'Surface entropy: T_surf=%.1f K, P_surf=%.2e Pa, S_target=%.2f J/(kg*K)',
        T_surface,
        P_surface,
        S_target,
    )

    return {
        'S_target': S_target,
        'P_surface': float(P_surface),
        'T_surface': float(T_surface),
    }


def compute_entropy_adiabat(
    eos_file,
    T_surface,
    P_surface=1e5,
    P_cmb=135e9,
    n_points=500,
    solidus_func=None,
    liquidus_func=None,
    solid_eos_file=None,
    liquid_eos_file=None,
):
    """Compute an entropy-conserving adiabatic T(P) profile from PALEOS.

    Starting from T_surface at P_surface, computes the target entropy
    S_target = S(P_surface, T_surface) and then inverts S(P, T) = S_target
    at each pressure to find T. This correctly handles phase boundaries
    (solidus/liquidus) where the Clausius-Clapeyron slope differs from
    the single-phase adiabatic gradient.

    When ``solid_eos_file`` and ``liquid_eos_file`` are provided (2-phase
    PALEOS tables), uses phase-specific entropy values for the mushy zone.
    This gives clean Delta_S without interpolation across the melting curve
    discontinuity. Falls back to the unified table if 2-phase tables are
    not provided.

    Parameters
    ----------
    eos_file : str or Path
        Path to the PALEOS unified EOS table (used for single-phase regions
        and as fallback).
    T_surface : float
        Surface temperature [K], above 0. Below the first temperature of ``eos_file`` the
        adiabat starts at the first temperature. At a pressure where every state has more
        entropy than the surface, the adiabat takes the first temperature, with a warning.
        Above the last state at ``P_surface``, ``S_target`` is NaN and the profile is flat.
    P_surface : float
        Surface pressure [Pa].
    P_cmb : float
        CMB pressure [Pa].
    n_points : int
        Number of pressure points in the profile, at least 2 (the surface
        and the CMB).
    solidus_func : callable or None
        P [Pa] -> T_solidus [K]. Required for mixed-phase entropy.
    liquidus_func : callable or None
        P [Pa] -> T_liquidus [K]. Required for mixed-phase entropy.
    solid_eos_file : str or Path or None
        Path to PALEOS solid-phase table. When provided with
        ``liquid_eos_file``, uses phase-specific entropy.
    liquid_eos_file : str or Path or None
        Path to PALEOS liquid-phase table.

    Returns
    -------
    dict
        Keys: ``'P'`` [Pa], ``'T'`` [K], ``'S_target'`` [J/(kg*K)],
        ``'S_profile'`` [J/(kg*K)] (entropy at each point for verification).

    Raises
    ------
    ValueError
        If the curves fail :func:`check_liquidus`, if
        ``n_points`` is below 2, if ``T_surface`` is not above 0 K and finite, or if it is
        below the start of a table that starts above 300 K.
    FileNotFoundError
        If the PALEOS table is not found.
    """
    from scipy.optimize import brentq

    if n_points < 2:
        raise ValueError('n_points must be >= 2')

    check_liquidus(liquidus_func, solidus_func)
    curves = solidus_func is not None and liquidus_func is not None
    files = eos_file, solid_eos_file, liquid_eos_file
    table = _load_entropy_table(*files, curves)
    if table is None:
        raise FileNotFoundError(f'PALEOS table not found: {eos_file}')

    log_p_grid = table['unique_log_p']
    log_t_grid = table['unique_log_t']
    s_interp = _build_interpolator(log_p_grid, log_t_grid, table['s'])
    log_t_min = min(log_t_grid[0], np.log10(_T_SOLID_AXIS))

    # Build phase-specific entropy interpolators if 2-phase tables available
    s_solid_interp = None
    s_liquid_interp = None
    if solid_eos_file and liquid_eos_file:
        solid_tab = _load_melt_table(solid_eos_file)
        liquid_tab = _load_melt_table(liquid_eos_file)
        if solid_tab is not None and liquid_tab is not None:
            s_solid_interp = _build_interpolator(
                solid_tab['unique_log_p'], solid_tab['unique_log_t'], solid_tab['s']
            )
            s_liquid_interp = _build_interpolator(
                liquid_tab['unique_log_p'], liquid_tab['unique_log_t'], liquid_tab['s']
            )
            logger.debug('Using PALEOS-2phase tables for entropy adiabat')

    def entropy_single_phase(P, T):
        """Evaluate single-phase entropy from PALEOS."""
        pt = _entropy_point(P, T, log_t_min)
        return float(s_interp(pt).item())

    def entropy_total(P, T):
        """Evaluate total entropy, phase-routing molten and mushy points.

        With 2-phase PALEOS tables the fully molten region (``T >= T_liq``)
        is read from the liquid table at the actual ``(P, T)``, and the mushy
        zone (``T_sol < T < T_liq``) is the melt-fraction-weighted blend
        S = phi * S_liq(P, T_liq) + (1-phi) * S_sol(P, T_sol) of the phase
        entropies at the enclosing solidus and liquidus. Subsolidus points,
        and every point when no phase-specific tables are provided, read the
        single (unified) table.
        """
        if solidus_func is not None and liquidus_func is not None:
            # Coerce to scalar floats: ``solidus_func`` / ``liquidus_func`` may
            # return 1-element ndarrays from a vectorised callable, which would
            # break the chained comparison and the array constructor below.
            # Going via ``.item()`` accepts scalars and 1-element arrays but
            # raises on truly multi-element input, which is the right contract
            # for a single-point lookup.
            T_sol = float(np.asarray(solidus_func(P)).item())
            T_liq = float(np.asarray(liquidus_func(P)).item())
            # Fully molten: read the liquid table at the actual (P, T) so the
            # molten region sits on the liquid-table entropy scale at every
            # depth. The single-phase table is the solid (or unified) table;
            # the solid table has no converged cells at molten temperatures
            # and returns NaN there, which flattens a super-liquidus adiabat
            # and breaks isentropy. T_liq >= T_sol uses >= so that collapsed
            # melting curves (solidus equal to the liquidus, no mushy
            # interval) still route molten points to the liquid table.
            if s_liquid_interp is not None and T_liq >= T_sol and T >= T_liq:
                pt = _entropy_point(P, T, log_t_min)
                return float(s_liquid_interp(pt).item())
            if T_sol < T < T_liq and T_liq > T_sol:
                phi = (T - T_sol) / (T_liq - T_sol)
                pt_sol = _entropy_point(P, T_sol, log_t_min)
                pt_liq = _entropy_point(P, T_liq, log_t_min)
                if s_solid_interp is not None and s_liquid_interp is not None:
                    S_sol = float(s_solid_interp(pt_sol).item())
                    S_liq = float(s_liquid_interp(pt_liq).item())
                else:
                    S_sol = float(s_interp(pt_sol).item())
                    S_liq = float(s_interp(pt_liq).item())
                return phi * S_liq + (1 - phi) * S_sol
        return entropy_single_phase(P, T)

    # Compute target entropy at the surface, which is not colder than the table
    T_min = 10.0**log_t_min
    T_start = _surface_start(T_surface, log_t_min)
    S_target = entropy_total(P_surface, T_start)
    if np.isnan(S_target) and np.log10(T_start) < log_t_grid[0]:
        raise _no_surface_entropy(P_surface, T_surface, files)
    logger.debug(
        'Entropy adiabat: T_surf=%.1f K, P_surf=%.2e Pa, S_target=%.2f J/(kg*K)',
        T_surface,
        P_surface,
        S_target,
    )

    # Build pressure grid (log-spaced for better resolution at low P). The
    # ends are pinned to the exact inputs so T[-1] is the temperature at P_cmb.
    P_grid = np.logspace(np.log10(P_surface), np.log10(P_cmb), n_points)
    P_grid[0] = P_surface
    P_grid[-1] = P_cmb
    T_profile = np.zeros(n_points)
    S_profile = np.zeros(n_points)

    T_prev = T_start
    n_nan_bracket = 0
    excess_at_start = []  # S - S_target [J/kg/K] at the pressures that stay at T_min
    for i, P_i in enumerate(P_grid):

        def residual(T_cand):
            return entropy_total(P_i, T_cand) - S_target

        # Bracket: expand around previous T. If either endpoint lands
        # in a non-converged PALEOS cell (NaN), shrink it toward T_prev
        # rather than expanding, because the PALEOS tables have a 100%
        # NaN region at low P / high T (MgSiO3 vapour regime). Expanding
        # into that region propagates NaN into brentq via the standard
        # `NaN > 0 == False` pitfall and crashes the whole run.
        T_lo = max(T_prev * 0.8, T_min)  # the entropy is constant below
        T_hi = T_prev * 2.0
        s_lo = residual(T_lo)
        s_hi = residual(T_hi)

        n_expand = 0
        while (
            not np.isfinite(s_lo) or not np.isfinite(s_hi) or s_lo * s_hi > 0
        ) and n_expand < 30:
            if not np.isfinite(s_lo):
                # Shrink T_lo back toward T_prev instead of expanding
                T_lo = 0.5 * (T_lo + T_prev)
                s_lo = residual(T_lo)
            elif not np.isfinite(s_hi):
                # Shrink T_hi back toward T_prev instead of expanding.
                # This is the critical case: at P=P_surface the default
                # T_hi = 2*T_surface can land in the vapour/plasma region
                # where the PALEOS liquid table has no data.
                T_hi = 0.5 * (T_hi + T_prev)
                s_hi = residual(T_hi)
            elif s_lo > 0:
                T_lo = max(T_lo * 0.5, T_min)
                s_lo = residual(T_lo)
            else:
                T_hi *= 2.0
                s_hi = residual(T_hi)
            n_expand += 1

        bracket_ok = np.isfinite(s_lo) and np.isfinite(s_hi) and s_lo * s_hi <= 0
        if not bracket_ok and T_lo == T_min and s_lo > 0:
            excess_at_start.append(s_lo)
            T_profile[i] = T_min
        elif not bracket_ok:  # pragma: no cover - PALEOS-table NaN-bracket fallback; defensive
            n_nan_bracket += 1
            logger.warning(
                'Could not bracket S root at P=%.2e Pa '
                '(s_lo=%s, s_hi=%s). Using previous T=%.1f K.',
                P_i,
                s_lo,
                s_hi,
                T_prev,
            )
            T_profile[i] = T_prev
        else:
            T_profile[i] = brentq(residual, T_lo, T_hi, rtol=1e-10)

        S_profile[i] = entropy_total(P_i, T_profile[i])
        T_prev = T_profile[i]

    if n_nan_bracket > 0:
        logger.warning(
            'Entropy adiabat: %d/%d bracket-expansion failures due to '
            'PALEOS non-converged cells. Profile may be flat in those '
            'regions; treat with caution.',
            n_nan_bracket,
            n_points,
        )

    if excess_at_start:
        logger.warning(
            'Entropy adiabat: at %d of %d pressures every state has more entropy than the '
            'surface. The profile stays at %.1f K there, up to %.3g J/kg/K above S_target.',
            len(excess_at_start),
            n_points,
            T_min,
            max(excess_at_start),
        )

    S_drift = S_profile[-1] - S_target
    logger.debug('Entropy adiabat: T_cmb=%.1f K, S_drift=%.4g J/kg/K', T_profile[-1], S_drift)

    return {
        'P': P_grid,
        'T': T_profile,
        'S_target': S_target,
        'S_profile': S_profile,
    }
