"""Core solver loop for the Zalmoxis interior structure model.

Contains the main() function that implements the three nested iterative
procedures: mass-radius convergence (outer), Picard density iteration
(middle), and Brent root-finding on central pressure with RK45 ODE
integration (inner).

Numerical solver parameters (tolerances, iteration limits, step sizes)
are set internally via `_default_solver_params()` with mass-adaptive
scaling. Callers do not need to provide them. If a first solve attempt
fails to converge, `main()` automatically retries with tighter settings.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import time

import numpy as np
from scipy.optimize import brentq

from .config import (
    CORE_LAYERS,
    PALEOS_MAX_MASS_EARTH,
    PALEOS_UNIFIED_MAX_MASS_EARTH,
    RTPRESS100TPA_MAX_MASS_EARTH,
    WOLFBOWER2018_MAX_MASS_EARTH,
    _check_icb_rule,
    _check_two_layer_core,
    band_limit,
)
from .constants import (
    CONDENSED_RHO_MIN_DEFAULT,
    CONDENSED_RHO_SCALE_DEFAULT,
    TDEP_EOS_NAMES,
    earth_center_pressure,
    earth_mass,
    earth_radius,
)
from .core_profile import (
    core_arrays,
    icb_from_profile,
    icb_misses,
    icb_superheat,
    outside_side_tables,
)
from .eos import (
    calculate_temperature_profile,
    compute_adiabatic_temperature,
    create_pressure_density_files,
)
from .eos.core_alloy import IRON_SIDES, is_alloy_mixture
from .eos.interpolation import (
    drop_changed_tables,
    load_paleos_table,
    outside_table,
    shared_table,
)
from .eos.melt_overlay import get_melt_heat
from .eos.seager import _band_debug_seen
from .eos.temperature import ADIABAT_P_FLOOR, cmb_point_temperature
from .invariants import StructureInvariantError, _layer, check_accepted
from .melting_curves import get_melting_curve_function
from .mixing import (
    _PALEOS_2PHASE_NAMES,
    _PALEOS_UNIFIED_NAMES,
    BINODAL_T_SCALE_DEFAULT,
    any_component_is_tdep,
    build_partition_profile,
    calculate_mixed_density_batch,
    check_volatile_profile,
    compute_melt_fraction,
    get_mixed_nabla_ad,
    parse_all_layer_mixtures,
    split_mantle_volatile_inventory,
    strong_partition_phi_floor,
)
from .structure_model import (
    check_core_temperature_arrays,
    core_temperature,
    coupled_odes,
    get_layer_mixture,
    is_core,
    solve_structure,
    temperature_from_arrays,
    temperature_of_caller,
)

logger = logging.getLogger('fwl.' + __name__)


class StructureSolveError(RuntimeError):
    """A structure solve gave a non-finite profile, e.g. a stop deep inside the planet."""


def _require_finite(radii, profiles, reason, outer_iter, inner_iter):
    """Raise StructureSolveError unless every profile (m, g, P) on ``radii`` is finite."""
    bad = ~np.all(np.isfinite(profiles), axis=0)
    if not bad.any():
        return
    i = int(np.argmax(bad))
    stop = f'between r = {radii[i - 1]:.4e} and {radii[i]:.4e} m' if i > 0 else 'at r = 0'
    raise StructureSolveError(
        f'Structure solve failed at R = {radii[-1]:.6e} m (outer iteration {outer_iter}, '
        f'inner {inner_iter}): {reason}; stop {stop}.'
    )


# A pressure root that misses P_t by more than this share of P_t is solved again on its
# nearest sign pair with an xtol of this share of P_t over the slope of that pair.
_REFINE_MISS_PT = 0.1

# dP(R)/dP_c of a smooth profile whose density does not fall with pressure at fixed radius
# is at most 1; a steeper sign pair whose reached end misses P_t by more than the cap is
# treated as a jump at the stop or scatter of P(R), and gets no second solve.
_MAX_PAIR_SLOPE = 1.0

# A reached pair end replaces a padded root, or lets a steep pair be solved again, only when
# it misses P_t by at most this many P_t.
_REACHED_END_MAX_MISS_PT = 1.0


def _nearest_sign_pair(evals, root):
    """Adjacent evaluated central pressures (a, b), finite f(a) < 0 < f(b), nearest the root.

    Parameters
    ----------
    evals : dict
        Surface pressure residual f [Pa] of each evaluated central pressure P_c [Pa].
    root : float
        Central pressure [Pa] the pair is chosen nearest to, by its lower end.

    Returns
    -------
    tuple of float or None
        The pair (a, b) with a < b, or None when no adjacent pair brackets the target.
    """
    xs = sorted(evals)
    pairs = [
        (a, b)
        for a, b in zip(xs, xs[1:])
        if np.isfinite(evals[a]) and np.isfinite(evals[b]) and evals[a] < 0.0 < evals[b]
    ]
    return min(pairs, key=lambda ab: abs(ab[0] - root)) if pairs else None


def _refine_pressure_root(root, info, evals, residual, p_target, maxiter):
    """Refine the brentq root of the surface pressure residual.

    brentq with xtol 1e6 Pa returns the end of its last bracket with the smaller |f|,
    which is a stopped (padded) profile with f = -P_t when the reached end has
    P(R) > 2 P_t. A root that misses P_t by more than ``_REFINE_MISS_PT`` P_t is solved
    again on its nearest sign pair with xtol = ``_REFINE_MISS_PT`` P_t over the secant slope
    of that pair, when that xtol is below 1e6 Pa and either the slope is at most
    ``_MAX_PAIR_SLOPE`` or the reached end misses P_t by at most
    ``_REACHED_END_MAX_MISS_PT`` P_t. The second solve takes f at the pair ends from
    ``evals``; one that raises adds no root. The result is the candidate with the smallest
    finite |f| (on a tie a reached one, then the later one): the first root, for a padded
    first root the reached ends of its first sign pair and of its nearest sign pair after
    the second solve when they miss P_t by at most ``_REACHED_END_MAX_MISS_PT`` P_t, so the
    evaluations of a failed second solve count, and the second-solve root. For finite
    residuals the result never misses P_t by more than the first root or than the result
    without the second solve.
    A padded first root and a failed second solve log at DEBUG.

    Parameters
    ----------
    root : float
        Central pressure brentq returned [Pa].
    info : RootResults or None
        brentq convergence record of ``root``.
    evals : dict
        f [Pa] of every evaluated central pressure [Pa]; ``residual`` adds to it.
    residual : callable
        Surface pressure residual f(P_c) = P(R) - P_t [Pa].
    p_target : float
        Target surface pressure P_t [Pa].
    maxiter : int
        Iteration limit of the second brentq.

    Returns
    -------
    tuple
        The refined root [Pa] and the brentq record of the solve that gave it; a padded
        root replaced by a reached end keeps the record of the solve that returned it.
    """
    f_root, pair = evals[root], _nearest_sign_pair(evals, root)
    cap = _REACHED_END_MAX_MISS_PT * p_target
    second = []
    if pair is not None and abs(f_root) > _REFINE_MISS_PT * p_target:
        a, b = pair
        slope = (evals[b] - evals[a]) / (b - a)
        xtol = _REFINE_MISS_PT * p_target / slope
        if xtol < 1e6 and (slope <= _MAX_PAIR_SLOPE or evals[b] <= cap):
            try:
                second.append(
                    brentq(
                        lambda x: evals[x] if x in evals else residual(x),
                        a,
                        b,
                        xtol=xtol,
                        rtol=1e-10,
                        maxiter=maxiter,
                        full_output=True,
                    )
                )
            except (RuntimeError, ValueError) as err:
                logger.debug('Second pressure solve failed (%s).', err)
    # A padded first root also offers the reached end of its first pair and of its nearest
    # pair after the second solve, which counts the evaluations of a failed second solve.
    cands = [(root, info)]
    if f_root == -p_target:
        ends = [q[1] for q in (pair, _nearest_sign_pair(evals, root)) if q is not None]
        cands += [(e, info) for e in ends if evals[e] <= cap]
    cands += second
    # Smallest |f| wins (a non-finite f never), then a reached root, then the later one.
    best, best_info = min(
        reversed(cands),
        key=lambda c: (
            abs(evals[c[0]]) if math.isfinite(evals[c[0]]) else math.inf,
            evals[c[0]] == -p_target,
        ),
    )
    if f_root == -p_target:
        logger.debug(
            'Padded pressure root P_c = %.6e Pa: %s.',
            root,
            'the solve keeps the padded root'
            if evals[best] == -p_target
            else f'taking P_c = {best:.6e} Pa, which misses P_t by {abs(evals[best]):.3e} Pa',
        )
    return best, best_info


# EOS interpolation cache of the main() calls of this process. Its PALEOS tables are references
# to the shared ones (eos.interpolation.shared_table); each main() drops those that changed.
_interpolation_cache = {}


def _anderson_mix(x_hist, f_hist, x_k, f_k, m_max=5, beta=1.0):
    """Type-II Anderson mixing step for a fixed-point iteration.

    Given history of iterates ``x_hist`` (list of 1-D ``np.ndarray``, each
    the density profile from a previous Picard iter) and residuals
    ``f_hist`` (same length, with ``f_i = g(x_i) - x_i``), plus the
    current iterate ``x_k`` and its residual ``f_k``, compute the next
    iterate by least-squares-combining previous residuals.

    Anderson Type-II update (following Walker & Ni 2011 Eq. 5):
        F_k = [f_k - f_{k-m}, ..., f_k - f_{k-1}]
        X_k = [x_k - x_{k-m}, ..., x_k - x_{k-1}]
        gamma_k = argmin_gamma || f_k - F_k gamma ||_2  (least squares)
        x_{k+1} = x_k + beta * f_k - (X_k + beta * F_k) gamma_k

    Returns the next iterate, or ``None`` if Anderson fails
    (matrix singular, non-finite result, too-short history). Caller
    must fall back to damped Picard when None is returned.

    Notes
    -----
    - ``m_max`` is the maximum history window (typically 3-5 for
      convergence problems in R^n). More history = more accelerative
      but also more risk of ill-conditioning.
    - beta=1.0 is Anderson without additional damping. beta<1.0 mixes
      Anderson with the plain residual step (conservative).
    """
    if len(f_hist) < 1 or len(x_hist) != len(f_hist):
        return None

    m = min(len(f_hist), m_max - 1)
    x_list = list(x_hist[-m:]) + [x_k]
    f_list = list(f_hist[-m:]) + [f_k]

    # Build delta columns (columns m: each col = f_k - f_{k-i}, X analogously)
    F_cols = []
    X_cols = []
    for i in range(m):
        F_cols.append(f_list[-1] - f_list[i])
        X_cols.append(x_list[-1] - x_list[i])
    F = np.column_stack(F_cols)
    X = np.column_stack(X_cols)

    # Early bail on non-finite inputs. LAPACK lstsq prints DLASCL warnings
    # on NaN/Inf and would still return (we always check isfinite on the
    # result), but checking up front avoids the spurious warning spam.
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(f_k))):
        return None

    # Least-squares: gamma = argmin || F gamma - f_k ||_2
    try:
        gamma, *_ = np.linalg.lstsq(F, f_k, rcond=None)
    except (
        np.linalg.LinAlgError
    ):  # pragma: no cover - lstsq with rcond=None is robust; defensive
        return None

    x_next = x_k + beta * f_k - (X + beta * F) @ gamma

    if not np.all(
        np.isfinite(x_next)
    ):  # pragma: no cover - finite F implies finite x_next; defensive
        return None
    return x_next


def _default_solver_params(planet_mass):
    """Compute default numerical solver parameters with mass-adaptive scaling.

    Parameters
    ----------
    planet_mass : float
        Planet mass in kg.

    Returns
    -------
    dict
        Numerical solver parameters. Keys match what `_solve()` expects.
    """
    mass_in_earth = max(planet_mass, 0.01 * earth_mass) / earth_mass

    # Estimated planet radius from mass-radius scaling (Seager+2007)
    r_est = earth_radius * mass_in_earth**0.282

    # Estimated central pressure from scaling law
    p_center_est = earth_center_pressure * mass_in_earth**0.87

    # Ensure ~5 steps in the outer 2% of the radial domain
    maximum_step = r_est * 0.004

    # Brent bracket cap: 10x the estimated central pressure.
    # Only active for WolfBower2018 in _solve(), but set for all cases.
    max_center_pressure_guess = 10.0 * p_center_est

    return {
        'max_iterations_outer': 50,
        'tolerance_outer': 1e-3,
        'max_iterations_inner': 50,
        'tolerance_inner': 1e-4,
        'relative_tolerance': 1e-5,
        'absolute_tolerance': 1e-6,
        'maximum_step': maximum_step,
        'adaptive_radial_fraction': 0.98,
        'max_center_pressure_guess': max_center_pressure_guess,
        'pressure_tolerance': 1e9,
        'max_iterations_pressure': 100,
        # Outer mass-radius solver: 'picard' (damped fixed-point, default)
        # or 'newton' (Newton + brentq bracketing). 'newton' is required
        # to escape the basin attractor that damped Picard's R-search
        # falls into on hot fully-molten mantle profiles.
        'outer_solver': 'picard',
    }


_VALID_OUTER_SOLVERS = ('picard', 'newton')

# Mass-error ceiling below which a structure solve that did not tighten to the
# requested tolerance is still accepted as a usable "timeout" solution: the
# radius is accurate to under ~1% and the outer mass-radius loop corrects the
# residual across iterations, so accepting it beats crashing the caller on a
# hot fully-molten profile the inner Picard cannot tighten further. The accept
# gate and the warning message both read this one value so the reported
# threshold can never drift from the gate it describes.
_TIMEOUT_ACCEPT_MASS_ERR = 0.03
# a linear-T pass within max(tolerance_outer, this) of the mass starts the adiabat blend ramp
_ADIABAT_RAMP_TRIGGER = 1e-3
# secant tail of a ramp that main starts: largest radius step, and the secant steps only while
# the mass error is above _SECANT_FLOOR times tolerance_outer
_SECANT_CLAMP = 0.02
_SECANT_FLOOR = 2.0
_SEED_KEYS = ('radii', 'pressure', 'mass_enclosed')
_SEED_TABLE_BLEND = -1.0  # adiabat_table_blend of a pass whose T table comes from adiabat_seed
_ICB_SUPERHEAT_TOL = 0.5  # bound [K] of the zero-superheat ICB test on an adiabat
_CORE_T_MAX_EXCESS = 0.1  # core nodes beyond core_temperature_arrays, as a part of its range
_LIQUID_BRANCH_RTOL = 1e-12  # liquid branch against the T table above the ICB
# T table pressures over the top cell (the shell), see _adiabat_table
_TOP_SHELL_POINTS = 64


def _table_end(lp, ts, top=True):
    """T [K] past one end of a T(P) table (log10 P [Pa], T [K]): the adiabat of its end
    interval, log10 T linear in log10 P with the slope of that interval, so a query past the
    pressures of the pass that built the table reads the adiabat there instead of a constant T.
    A table of 1 point, or with a flat end interval, holds its end T."""
    i, j = (-1, -2) if top else (0, 1)
    if len(lp) < 2 or not abs(lp[i] - lp[j]) > 0:
        return lambda x: float(ts[i])
    s = math.log10(ts[i] / ts[j]) / (lp[i] - lp[j])
    return lambda x: float(ts[i] * 10.0 ** (s * (x - lp[i])))


def _table_lookup(lp, ts, low=False):
    """T [K] at P [Pa] of a T(P) table (log10 P [Pa] ascending, T [K]): linear in log10 P
    inside it, the adiabat of the end interval (``_table_end``) past its top and, with
    ``low``, past its bottom (else its bottom T); capped at 1e5 K (the PALEOS table maximum),
    floored at 100 K."""
    top, bottom = _table_end(lp, ts), _table_end(lp, ts, top=False)

    def t_adi(P):
        x = math.log10(P)  # math.log10 avoids numpy scalar dispatch
        if x > lp[-1]:
            T = top(x)
        elif low and x < lp[0]:
            T = bottom(x)
        else:
            T = float(np.interp(x, lp, ts))
        return max(100.0, min(T, 100000.0))

    return t_adi


def _layer_lags(T, adiabat, mass, pressure, cmb_mass):
    """Largest |T - adiabat| [K] over the mantle nodes and over the core nodes (``is_core``)
    with a positive pressure, each None for a layer without such a node; NaN propagates."""
    lag = np.abs(np.asarray(T, dtype=float) - np.asarray(adiabat, dtype=float))
    up, core = np.asarray(pressure) > 0, is_core(np.asarray(mass), cmb_mass)
    return tuple(float(lag[k].max()) if k.any() else None for k in (~core & up, core & up))


def _layer_tables(pressure, T, mass, cmb_mass, top_shell, outward=False, boundary=None):
    """The T(P) table of the adiabat ``T`` on a pass (``_adiabat_table``) split at its CMB into
    the table of the mantle nodes and that of the core nodes (``is_core``), so that a query
    reads the adiabat of its own layer also where the CMB of the querying pass lies at another
    pressure. The core part is None when either layer holds fewer than 2 nodes; the mantle part
    is then the table of all nodes. ``boundary`` is the ice boundary mass [kg] or None."""
    pressure, T, mass = (np.asarray(a, dtype=float) for a in (pressure, T, mass))
    in_core = is_core(mass, cmb_mass)
    core = in_core & (pressure > 0)
    if core.sum() < 2 or (~in_core).sum() < 2:
        return _adiabat_table(pressure, T, mass, top_shell, outward, boundary), None
    s = np.argsort(pressure[core])
    mantle = _adiabat_table(
        pressure[~in_core], T[~in_core], mass[~in_core], top_shell, outward, boundary
    )
    return mantle, (np.log10(pressure[core][s]), T[core][s])


def _adiabat_table(pressure, T, mass, top_shell, outward=False, boundary=None):
    """log10 P [Pa] and T [K] of the adiabat ``T`` on the nodes at P > 0, sorted by P: the T(P)
    lookup of the density solve. The top cell gains ``_TOP_SHELL_POINTS`` geometric pressures q
    [Pa] when its upper end lies more than 1e-9 (relative) above its lower end, with T
    ``top_shell(q, T_top, m)``: the adiabat inward from T_top at q[0] at the enclosed masses
    m [kg] of the points. Over an unpadded cell m is linear in P between its 2 nodes, the rule
    of the ice boundary of the adiabat, so the shell changes layer where the adiabat does. Over
    a padded cell m is the mass of the node whose mixture the adiabat of the solve takes over
    the cell: the deeper node for an adiabat integrated inward, and the node outside it (next
    in the node order, along which P falls) for one integrated ``outward`` from the CMB. When an
    unpadded cell holds the ice boundary mass ``boundary`` [kg], its pressure is one more
    shell point, so the lookup does not interpolate across the change of slope there. A deeper
    node segment that holds it gains the point at its pressure (P linear in m), with T from
    ``top_shell`` stepped from the outer node of the segment.

    Padded top (P <= 0 at the outer node): the cell runs from ``ADIABAT_P_FLOOR`` to the lowest
    positive node, from the T of the padded node. Unpadded top: from the top node (from the
    floor when its log10 P lies below that of the floor, the node keeping its place) to the
    next node, from the T of the top node. log10 P does not decrease, and it is strictly
    increasing over the shell."""
    s = np.argsort(pressure)
    keep = pressure[s] > 0
    P, Ts = pressure[s][keep], T[s][keep]
    pad = pressure[-1] <= 0
    j = 0 if pad else 1  # the deeper node of the cell
    ms = mass[s][keep]
    k = [] if boundary is None else np.flatnonzero((ms[:-1] > boundary) & (ms[1:] < boundary))
    if len(k) and k[0] >= j:  # the ice boundary inside a segment below the top cell
        k = int(k[0])
        p_b = np.interp(boundary, (ms[k + 1], ms[k]), (P[k + 1], P[k]))
        t_b = top_shell(np.array([P[k], p_b]), Ts[k], np.array([ms[k], boundary]))[-1]
        P, Ts = (np.insert(a, k + 1, v) for a, v in ((P, p_b), (Ts, t_b)))
    if P.size <= j:
        return np.log10(P), Ts
    lo = ADIABAT_P_FLOOR if pad else max(P[0], ADIABAT_P_FLOOR)
    if P[j] > lo * (1 + 1e-9):
        q = np.geomspace(lo, P[j], _TOP_SHELL_POINTS + 1)[:-1]
        k = int(np.log10(P[0]) < np.log10(lo))  # a top node below the floor stays
        # min: a guard if P is not in node order
        node = min(s[keep][j] + int(outward), mass.size - 1)
        if not pad and boundary is not None:
            p_b = np.interp(boundary, (ms[j], ms[0]), (P[j], P[0]))
            q = np.union1d(q, p_b) if lo < p_b < P[j] else q
        m_q = mass[node] if pad else np.interp(q, (P[0], P[j]), (ms[0], ms[j]))
        shell = top_shell(q, T[-1] if pad else Ts[0], m_q)
        P, Ts = np.concatenate([P[:k], q, P[j:]]), np.concatenate([Ts[:k], shell, Ts[j:]])
    return np.log10(P), Ts


def _shell_adiabat(adiabat, q, T_top, m):
    """T [K] at the shell pressures ``q`` [Pa], ascending from the top: ``adiabat(radii,
    pressure, mass, top=T_top)`` inward from ``T_top`` at ``q[0]``, with the shell points at the
    enclosed masses ``m`` [kg] (one value for all points, or one per point)."""
    return adiabat(np.arange(q.size), q[::-1], np.full(q.size, m)[::-1], top=T_top)[::-1]


def _inner_density_diff(density, old_density, pressure):
    """Largest relative density change [-] of an inner Picard iteration over the nodes with
    P > 0, or over every node when none has P > 0. A padded node (P <= 0) takes density 0 from
    the EOS, so damped Picard moves it by exactly alpha per iteration; it is left out."""
    rd = np.abs((density - old_density) / (old_density + 1e-20))
    live = np.asarray(pressure[: rd.size]) > 0
    return float(np.max(rd[live] if live.any() else rd))


def _secant_radius(R, M, R_prev, M_prev, M_target, R_fallback):
    """Radius [m] of the next outer pass from the secant of M(R) - M_target through the passes
    (R, M) and (R_prev, M_prev), clamped to ``_SECANT_CLAMP`` of R. Returns ``R_fallback``
    when the secant is not usable: a non-finite input, R <= 0, equal radii, a slope that is
    not positive (the mass grows with the radius) or a non-finite root."""
    if not np.all(np.isfinite((R, M, R_prev, M_prev, M_target))) or R <= 0 or R == R_prev:
        return R_fallback
    slope = (M - M_prev) / (R - R_prev)
    root = R - (M - M_target) / slope if np.isfinite(slope) and slope > 0 else np.nan
    if not np.isfinite(root):
        return R_fallback
    return min(max(root, (1.0 - _SECANT_CLAMP) * R), (1.0 + _SECANT_CLAMP) * R)


def _ramp_tolerance(config_params):
    """Mass tolerance of a ramp that main starts with the Newton outer solver:
    min(tolerance_outer, newton_tol)."""
    tol = config_params.get(
        'tolerance_outer',
        _default_solver_params(config_params['planet_mass'])['tolerance_outer'],
    )
    return min(tol, config_params.get('newton_tol', _NEWTON_DEFAULT_TOL))


def _adiabat_seed(seed, config_params):
    """The ``_SEED_KEYS`` arrays of ``seed`` as float copies, or None, with a warning that names
    the fault, when they cannot seed a solve of ``config_params``: not readable, not 1-D of
    length num_layers, not finite, radii not increasing from r >= 0, mass_enclosed decreasing
    or not positive at the top, pressure increasing, negative or not positive at the centre, a
    top mass more than 5 % from planet_mass, or an outer radius outside 0.2 to 5 times the
    estimate R_earth (M / M_earth)^0.282 of ``_default_solver_params``."""
    try:
        arrays = {k: np.array(seed[k], dtype=float) for k in _SEED_KEYS}
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        fault = f'not readable ({exc!r})'
    else:
        r, P, m = (arrays[k] for k in _SEED_KEYS)
        mass_in_earth = max(config_params['planet_mass'], 0.01 * earth_mass) / earth_mass
        r_est = earth_radius * mass_in_earth**0.282
        n = config_params['num_layers']
        if any(a.shape != (n,) for a in arrays.values()):
            fault = f'shapes {[a.shape for a in arrays.values()]}, not ({n},)'
        elif not all(np.all(np.isfinite(a)) for a in arrays.values()):
            fault = 'a value is not finite'
        elif r[0] < 0 or np.any(np.diff(r) <= 0):
            fault = 'radii do not increase from r >= 0'
        elif np.any(np.diff(m) < 0) or m[-1] <= 0:
            fault = 'mass_enclosed decreases or is not positive at the top'
        elif np.any(np.diff(P) > 0) or P[-1] < 0 or P[0] <= 0:
            fault = 'pressure increases, is negative or is not positive at the centre'
        elif abs(m[-1] / config_params['planet_mass'] - 1.0) > 0.05:
            fault = f'top mass {m[-1]:.4e} kg more than 5 % from the planet mass'
        elif not 0.2 * r_est < r[-1] < 5.0 * r_est:
            fault = f'outer radius {r[-1]:.4e} m outside 0.2 to 5 times {r_est:.4e} m'
        else:
            return arrays
    logger.warning('adiabat_seed refused: %s; the solve starts without it.', fault)
    return None


def _mass_error(mass_enclosed, planet_mass):
    """Return the relative error of the total mass of a profile, or None if it is not finite."""
    m = np.asarray(mass_enclosed, dtype=float)
    if m.size == 0 or not np.isfinite(m[-1]):
        return None
    return float(abs(m[-1] - planet_mass) / planet_mass)


def _log_loose_accept(level, label, mass_error, limit, flags):
    """Log the accept of a pass that met only the loose mass limit.

    ``label`` is its ``accepted_on``, ``mass_error`` its relative mass error, ``limit`` the
    limit to report and ``flags`` a mapping with ``converged_density`` and
    ``converged_pressure``.
    """
    logger.log(
        level,
        'Accepting %s solution: mass error %.4f%% (threshold %.3g%%), '
        'density_converged=%s, pressure_converged=%s.',
        label,
        mass_error * 100,
        limit * 100,
        flags['converged_density'],
        flags['converged_pressure'],
    )


def _newton_verdict(result, converged, accepted_on, tol):
    """Set ``converged``, ``accepted_on`` and ``accept_mass_limit`` of a Newton result.

    ``converged`` needs the mass test of the caller and, from the inner solve of the
    returned profile, a converged pressure and the EOS density (``density_from_eos``).
    ``accepted_on`` is None if not converged, and 'timeout' if the inner solve of the
    returned profile stopped on the wall clock. ``accept_mass_limit`` is ``tol``, the
    newton_tol of the mass test, or None if not converged. A result built without a
    profile gets the per-profile keys as None or False. The trial solves log a loose
    accept at DEBUG; the one of the returned profile is logged here as a warning.
    """
    inner_ok = result.get('converged_pressure') and result.get('density_from_eos')
    ok = result['converged'] = bool(converged and inner_ok)
    label = result.get('accepted_on')
    loose = result.get('accept_mass_limit') == _TIMEOUT_ACCEPT_MASS_ERR
    if ok and loose and label in ('max_iter', 'timeout'):
        _log_loose_accept(logging.WARNING, label, result['mass_error_at_accept'], tol, result)
    wall = result.setdefault('stopped_on_wall_clock', False)
    result['accepted_on'] = ('timeout' if wall else accepted_on) if ok else None
    result['accept_mass_limit'] = tol if ok else None
    result.setdefault('mass_error_at_accept', None)
    result.setdefault('density_from_eos', False)


def _tighten_solver_params(params):
    """Return a copy of solver params with tighter settings for retry.

    Parameters
    ----------
    params : dict
        Original solver parameters.

    Returns
    -------
    dict
        Tightened parameters: doubled iteration counts, 10x tighter
        tolerances, halved maximum step.
    """
    tightened = dict(params)
    tightened['max_iterations_outer'] = params['max_iterations_outer'] * 2
    tightened['max_iterations_inner'] = params['max_iterations_inner'] * 2
    tightened['max_iterations_pressure'] = params['max_iterations_pressure'] * 2
    tightened['tolerance_outer'] = params['tolerance_outer'] * 0.1
    tightened['tolerance_inner'] = params['tolerance_inner'] * 0.1
    tightened['relative_tolerance'] = params['relative_tolerance'] * 0.1
    tightened['absolute_tolerance'] = params['absolute_tolerance'] * 0.1
    tightened['maximum_step'] = params['maximum_step'] * 0.5
    tightened['pressure_tolerance'] = params['pressure_tolerance'] * 0.1
    tightened['wall_timeout'] = params.get('wall_timeout', 300.0) * 2
    return tightened


def _eos_params(config_params):
    """Return (mushy_zone_factors, condensed_rho_min, condensed_rho_scale, binodal_T_scale).

    ``mushy_zone_factors`` is the per-material dict of the caller, or the single global
    ``mushy_zone_factor`` for every mzf-aware EOS name.
    """
    if 'mushy_zone_factors' in config_params:
        mzf = config_params['mushy_zone_factors']
    else:
        mzf = dict.fromkeys(_PALEOS_UNIFIED_NAMES, config_params.get('mushy_zone_factor', 1.0))
    return (
        mzf,
        config_params.get('condensed_rho_min', CONDENSED_RHO_MIN_DEFAULT),
        config_params.get('condensed_rho_scale', CONDENSED_RHO_SCALE_DEFAULT),
        config_params.get('binodal_T_scale', BINODAL_T_SCALE_DEFAULT),
    )


def _adiabat_asked(config_params, layer_mixtures, temperature_function, temperature_arrays):
    """True when the solve computes the temperature itself in an adiabatic mode with a
    T-dependent EOS, so an accepted profile must be the full adiabat (blend 1)."""
    mixes = layer_mixtures or parse_all_layer_mixtures(config_params['layer_eos_config'])
    return (
        config_params.get('temperature_mode') in ('adiabatic', 'adiabatic_from_cmb')
        and temperature_function is None
        and not (config_params.get('use_jax', False) and temperature_arrays is not None)
        and any_component_is_tdep(mixes)
    )


def _short_of_adiabat(result, asked):
    """True when ``asked`` and the profile of ``result`` is not the full adiabat."""
    blends = (result.get('adiabat_blend'), result.get('adiabat_table_blend'))
    full = result.get('adiabat_computed') and all((b or 0.0) >= 1.0 for b in blends)
    return bool(asked and not full)


# the accept keys of a result that the full-adiabat rule, the ICB tests or the core-table
# range test refuses after the mass test (the table band check keeps accepted_on)
_REFUSED = {
    'converged': False,
    'converged_mass': False,
    'accepted_on': None,
    'accept_mass_limit': None,
}


def _cmb_point_rule(core_table, t_func, radii, mass, cmb_mass, core_nabla, ramp_asked=False):
    """T rule of the CMB point of the ICB readers (``core_profile.icb_from_profile``), from the
    core side of the T source of a pass: the caller core table; on the full adiabat (``t_func``
    with ``full`` set) the core gradient ``core_nabla(P, T)`` stepped from the last core node
    (``cmb_point_temperature``); None before the full adiabat of a solve that computes its own
    adiabat (``ramp_asked``: the linear first guess and the blend ramp) or without a T function;
    else ``t_func``, or its ``core`` part, at the CMB radius, with r^3 linear in the enclosed
    mass (a T function with a step at the CMB radius can then return either side)."""
    if core_table is not None:
        return lambda p, *_: float(core_temperature(p, core_table))
    if getattr(t_func, 'full', False):
        return cmb_point_temperature(core_nabla)
    if ramp_asked or t_func is None:
        return None
    r_cmb = float(np.interp(cmb_mass, mass, np.asarray(radii) ** 3)) ** (1.0 / 3.0)
    core = getattr(t_func, 'core', None) or t_func
    return lambda p, *_: float(core(r_cmb, p))


def _check_full_adiabat_accept(converged, ramp_asked, t_func):
    """Raise ``StructureInvariantError`` for an accepted pass of a solve that computes its
    adiabat when its T function ``t_func`` is not the full adiabat (``full``), from which its
    ICB readers take the CMB point."""
    if converged and ramp_asked and not getattr(t_func, 'full', False):
        raise StructureInvariantError(
            'the accepted pass is not on the full adiabat (blend 1), so its ICB readers took '
            'the CMB point from the interpolation, not the core step'
        )


def _check_core_table(result, table, used, mantle_T):
    """Add ``core_T_used``, ``core_T_nodes_outside`` and ``core_T_max_excess`` (``main``) to
    ``result`` when a core table ``table`` is given; an unused table counts no node. With
    ``used``, an accepted result raises StructureInvariantError at a core node of T <= 0 or
    a node off its source (table(P) in the core, ``mantle_T(r, P)`` above), and is no longer
    accepted when a core node lies more than ``_CORE_T_MAX_EXCESS`` of the table range
    beyond it."""
    if table is None or 'mass_enclosed' not in result:
        return result
    p = np.asarray(result['pressure'], dtype=float)
    core = is_core(np.asarray(result['mass_enclosed']), result['cmb_mass'])
    lo, hi = table[0][0], table[0][-1]
    beyond = np.maximum(np.maximum(lo - p[core], p[core] - hi), 0.0) if used else np.zeros(0)
    result['core_T_used'] = used
    result['core_T_nodes_outside'] = int(np.count_nonzero(beyond))
    result['core_T_max_excess'] = excess = float(beyond.max(initial=0.0) / (hi - lo))
    if result['core_T_nodes_outside']:
        logger.warning(
            '%d core nodes lie outside the pressures of core_temperature_arrays, up to %.3g '
            'of its range beyond it.',
            result['core_T_nodes_outside'],
            excess,
        )
    if not used or result.get('accepted_on') is None:
        return result
    t = np.asarray(result['temperature'], dtype=float)
    cold = core & (p < lo) & (t <= 0.0)  # only the extension below the table goes cold
    if cold.any():
        k = int(np.argmax(cold))
        raise StructureInvariantError(
            f'core_temperature_arrays gives T = {t[k]:.4g} K at the core node of P = '
            f'{p[k]:.4g} Pa, below the table range [{lo:.4g}, {hi:.4g}] Pa, by its end-slope '
            'extension'
        )
    mantle = [mantle_T(r_, p_) for r_, p_ in zip(result['radii'], p)]
    want = np.where(core, core_temperature(p, table), mantle)
    for name, sel in (('core', core), ('mantle', ~core)):
        if not np.allclose(t[sel], want[sel], rtol=1e-9, atol=0.0):
            raise StructureInvariantError(
                f'a {name} node of the accepted result misses its temperature source by '
                f'{np.max(np.abs(t[sel] / want[sel] - 1.0)):.3g} (relative)'
            )
    if excess > _CORE_T_MAX_EXCESS:
        logger.warning(
            'Not accepted: core nodes lie up to %.3g of the range of core_temperature_arrays '
            'beyond it (limit %.3g); check the table and its units (P in Pa, T in K).',
            excess,
            _CORE_T_MAX_EXCESS,
        )
        result.update(_REFUSED)
    return result


def _check_melt_nodes(result, config_params, mixes, material_dictionaries, curves):
    """Raise StructureInvariantError when an accepted mantle node reads a melt that the selected
    MgSiO3 melt does not have: its density would be the one of a neighbour state.

    ``curves`` are the functions of the solidus and the liquidus. A node reads the liquid table
    above the solidus where both are finite, a node with P = 0 at the target surface pressure,
    and a pressure below the table at its lowest pressure. With the melt of the files
    (:func:`zalmoxis.eos.melt_overlay.get_melt_heat` is ``'paleos'``) no node is checked.
    """
    if get_melt_heat() == 'paleos':
        return
    mix = mixes['mantle']
    used = [c for c, f in zip(mix.components, mix.fractions) if f > 0]
    melts = [material_dictionaries.get(c, {}).get('melted_mantle', {}) for c in used]
    files = [melt['eos_file'] for melt in melts if melt.get('format') == 'paleos']
    if not files:  # without a 2-phase mantle there can be no curves
        return
    P, T, m = (
        np.asarray(result[key], float) for key in ('pressure', 'temperature', 'mass_enclosed')
    )
    P = np.where(P > 0, P, config_params['target_surface_pressure'])
    layers = _layer(m, result['cmb_mass'], result['core_mantle_mass'], 'ice_layer' in mixes)
    solidus, liquidus = curves
    nodes = np.array(
        [
            i
            for i in np.flatnonzero(layers == 'mantle')
            if np.isfinite(liquidus(P[i])) and T[i] > solidus(P[i])
        ],
        dtype=int,
    )
    if not nodes.size:
        return
    for eos_file in files:
        table = shared_table(eos_file, load_paleos_table)
        out = nodes[outside_table(np.maximum(P[nodes], table['p_min']), T[nodes], table)]
        if out.size:
            i = out[0]
            raise StructureInvariantError(
                f'Accepted structure has {out.size} mantle nodes outside the melt table '
                f'{eos_file}, the first at node {i}, {P[i]:.4g} Pa and {T[i]:.0f} K: the '
                f"'{get_melt_heat()}' melt has no value there."
            )


def _check_accepted(
    result,
    run_params,
    config_params,
    material_dictionaries,
    melting_curves_functions,
    layer_mixtures,
    volatile_profile,
    adiabat_asked=False,
):
    """Run ``invariants.check_accepted`` on an accepted result, with the batch EOS call of
    the solve per layer as the density reference and the tolerances of ``run_params``, which
    the result keeps as ``integration_tolerances`` (rtol, atol). With ``adiabat_asked`` an
    accepted profile short of the full adiabat raises StructureInvariantError."""
    if not result.get('converged'):
        return result
    if _short_of_adiabat(result, adiabat_asked):
        raise StructureInvariantError(
            f'accepted_on={result.get("accepted_on")!r} at adiabat blend '
            f'{result.get("adiabat_blend")} on a table of blend '
            f'{result.get("adiabat_table_blend")} '
            f'(adiabat_computed={result.get("adiabat_computed")}); '
            f'temperature_mode={config_params["temperature_mode"]!r} asks for the full adiabat.'
        )
    defaults = _default_solver_params(config_params['planet_mass'])
    rtol, atol = (
        float(run_params.get(k, defaults[k]))
        for k in ('relative_tolerance', 'absolute_tolerance')
    )
    rtol = max(rtol, 100 * np.finfo(float).eps)  # the floor of scipy's RK45, as it integrated
    mixes = layer_mixtures or parse_all_layer_mixtures(config_params['layer_eos_config'])
    melt, eos = melting_curves_functions or (None, None), _eos_params(config_params)

    def density_at(P, T, layer):
        vp = volatile_profile if layer == 'mantle' else None
        args = (mixes[layer], material_dictionaries, *melt, _interpolation_cache, *eos)
        return calculate_mixed_density_batch(P, T, *args, volatile_profile=vp)

    result['integration_tolerances'] = (rtol, atol)

    def box_at(P, T, layer):
        return outside_side_tables(
            P, T, mixes[layer], material_dictionaries, _interpolation_cache
        )

    check_accepted(result, config_params, rtol, atol, density_at, 'ice_layer' in mixes, box_at)
    _check_melt_nodes(result, config_params, mixes, material_dictionaries, melt)
    if result.get('padded'):
        logger.warning(
            'The accepted profile ends in a surface stop: P = 0 at the outer radius instead '
            'of the target surface pressure %.4g Pa (padded).',
            config_params['target_surface_pressure'],
        )
        p, m = (np.asarray(result.get(k, ())) for k in ('pressure', 'mass_enclosed'))
        cmm = result.get('core_mantle_mass')
        # an ice boundary between the outermost node with P > 0 and the stop mass is not cut
        uncut = cmm is not None and (p > 0).any() and m[p > 0][-1] < cmm <= m[-1]
        if adiabat_asked and 'ice_layer' in mixes and uncut:
            logger.warning(
                'The mantle and ice boundary lies in the padded top cell, which the adiabat '
                'does not cut, so %s misses the adiabat of the cut boundary (known limit: '
                'docs/Explanations/adiabat_integration.md, Known limits of the integration).',
                'only the padded node'
                if config_params.get('temperature_mode') == 'adiabatic_from_cmb'
                else 'every node below it',
            )
    return result


def _report_table_bands(
    result, config_params, material_dictionaries, melting_curves_functions, layer_mixtures
):
    """Check the converged mantle profile against the valid T band of each regular-grid table.

    A table counts at a mantle node when the solve read it there: the solid table at or
    below the solidus, below the liquidus, or where the melting curves are undefined; the
    melt table above the solidus; the gradient table at the start node of each segment the
    adiabat integration stepped, when the solve computed the adiabat. Its midpoint substeps,
    the read at the cut pressure of a layer boundary inside a segment and the read at 1e5 Pa
    of a segment whose start node lies below that pressure are between nodes and are not
    checked. The check uses the final P and T, which are the values the
    adiabat integration read only once its blend reached 1. Only tables in
    the interpolation cache are checked. A node with a non-finite P or T counts as
    infinitely far outside. One warning names the tables with a node outside their band,
    and a second one the limit when an excess exceeds it.

    Parameters
    ----------
    result : dict
        Result of a structure solve; gets ``'table_band_excess'``, {table path: (nodes
        outside the band, largest weighted excess in K)}, ``'converged_bands'``, and
        ``'converged'`` set to False when an excess exceeds ``max_band_excess``.
    config_params : dict
        Configuration; ``max_band_excess`` in K, default ``MAX_BAND_EXCESS_DEFAULT``.
    material_dictionaries : dict
        EOS registry.
    melting_curves_functions : tuple or None
        (solidus_func, liquidus_func) of the mantle.
    layer_mixtures : dict or None
        The per-layer mixtures of the solve; parsed from ``layer_eos_config`` if None.

    Returns
    -------
    dict
        ``result``, updated in place.
    """
    from .eos.seager import band_excess

    limit = band_limit(config_params)
    if layer_mixtures is None:
        layer_mixtures = parse_all_layer_mixtures(config_params['layer_eos_config'])
    tables = {}
    mantle_mix = layer_mixtures.get('mantle')
    used = (
        [c for c, f in zip(mantle_mix.components, mantle_mix.fractions) if f > 0]
        if mantle_mix
        else []
    )
    for comp in used:  # a component at fraction 0 reads no table in this solve
        mat = material_dictionaries.get(comp, {})
        melt = mat.get('melted_mantle', {})
        tables[mat.get('solid_mantle', {}).get('eos_file')] = 'solid'
        tables[melt.get('eos_file')] = 'melt'
        if result.get('adiabat_computed'):
            tables[melt.get('adiabat_grad_file')] = 'grad'
    tables = {k: v for k, v in tables.items() if 't_lo' in _interpolation_cache.get(k, {})}
    report = {}
    result['table_band_excess'] = report
    result['converged_bands'] = None  # not checked
    if not tables or 'mass_enclosed' not in result:
        return result
    m = np.asarray(result['mass_enclosed'])
    P = np.asarray(result['pressure'], dtype=float)
    T = np.asarray(result['temperature'], dtype=float)
    rtol = 1e-12  # the layer rule of structure_model.get_layer_mixture
    mantle = m >= result['cmb_mass'] * (1.0 - rtol)
    ice = cut = np.zeros(len(P), bool)
    if 'ice_layer' in layer_mixtures:
        ice = m >= result['core_mantle_mass'] * (1.0 - rtol)
        cut = m > result['core_mantle_mass']  # the adiabat cuts a segment that ends there
        mantle &= ~ice
    sol, liq = melting_curves_functions or (lambda p: np.nan,) * 2
    t_sol, t_liq = np.full(len(P), np.nan), np.full(len(P), np.nan)
    t_sol[mantle] = [sol(p) for p in P[mantle]]
    t_liq[mantle] = [liq(p) for p in P[mantle]]
    undefined = ~(np.isfinite(t_sol) & np.isfinite(t_liq))
    # For P falling outward the adiabat (eos/temperature.py) reads nabla at the start node of
    # each segment above ADIABAT_P_FLOOR: inward the outer node, outward the inner one.
    inner, outer = P[:-1], P[1:]
    grad = np.zeros(len(P), bool)
    if config_params.get('temperature_mode') == 'adiabatic_from_cmb':
        cmb = max(1, min(int(np.searchsorted(m, result['cmb_mass'])), len(P) - 1))
        step = (inner > ADIABAT_P_FLOOR) & (outer < np.inf)  # a NaN or inf end is not stepped
        # the segment cut at the ice boundary reads its mantle node too
        grad[:-1] = (mantle[1:] | (mantle[:-1] & ice[1:])) & step & (np.arange(1, len(P)) > cmb)
    else:  # the segment across the CMB reads the mantle node above it; the one cut at the
        # ice boundary starts its mantle piece there, not at the ice node above it
        core = m < result['cmb_mass'] * (1.0 - rtol)
        span = (inner >= ADIABAT_P_FLOOR) & (outer >= ADIABAT_P_FLOOR)
        grad[1:] = ((mantle[:-1] & ~cut[1:]) | (core[:-1] & mantle[1:])) & span
    bad = mantle & ~(np.isfinite(P) & np.isfinite(T))
    reads = {
        'solid': mantle & (undefined | (T <= t_sol) | (T < t_liq)),
        'melt': mantle & ~undefined & (T > t_sol),
        'grad': grad,
    }
    for path, use in tables.items():
        read = reads[use] | bad
        cached = _interpolation_cache[path]
        excess = np.array([band_excess(cached, p, t) for p, t in zip(P[read], T[read])])
        excess[~np.isfinite(excess)] = np.inf
        report[path] = (int(np.sum(excess > 0)), float(excess.max(initial=0.0)))
        if len(excess):
            result['converged_bands'] = True
    outside = {os.path.basename(k): v for k, v in report.items() if v[0]}
    if outside:
        logger.warning(
            'Converged mantle nodes outside the valid T band of a table (nodes, largest '
            'excess in K): %s; the value there is taken at the band edge.',
            ', '.join(f'{k} {n}, {x:.0f}' for k, (n, x) in outside.items()),
        )
    if any(x > limit for _, x in report.values()):
        logger.warning(
            'A mantle node lies more than max_band_excess = %.0f K beyond a table band; '
            'the structure is returned with converged=False.',
            limit,
        )
        result['converged'] = result['converged_bands'] = False
    return result


def main(
    config_params,
    material_dictionaries,
    melting_curves_functions,
    input_dir,
    layer_mixtures=None,
    volatile_profile=None,
    temperature_function=None,
    temperature_arrays=None,
    p_center_hint=None,
    initial_density=None,
    initial_radii=None,
    adiabat_seed=None,
    core_temperature_arrays=None,
):
    """Run the exoplanet internal structure model with automatic retry.

    Calls `_solve()` with mass-adaptive default parameters. If the first
    attempt does not converge, automatically retries once with tighter
    tolerances and doubled iteration limits.

    Parameters
    ----------
    config_params : dict
        Configuration parameters for the model. Numerical solver
        parameters (tolerances, iteration limits, step sizes) are
        optional; sensible mass-adaptive defaults are used when absent.
    material_dictionaries : dict
        EOS registry dict keyed by EOS identifier string.
    melting_curves_functions : tuple or None
        (solidus_func, liquidus_func) for EOS needing external melting curves.
    input_dir : str
        Directory containing input files.
    layer_mixtures : dict or None, optional
        Per-layer LayerMixture objects. If None, parsed from
        ``config_params['layer_eos_config']``. PROTEUS/CALLIOPE can provide
        pre-built mixtures with runtime-updated fractions.
    volatile_profile : VolatileProfile or None, optional
        Volatile profile for binodal-aware structure. Passed through to
        ``_solve()`` but not used directly by the retry logic.
    temperature_function : callable or None, optional
        External temperature function with signature ``f(r, P) -> T``
        where ``r`` is radius in m, ``P`` is pressure in Pa, and ``T``
        is temperature in K. When provided, bypasses the internal
        temperature mode dispatch (isothermal/linear/prescribed/adiabatic).
        Used by PROTEUS to pass SPIDER/Aragog T(r) profiles directly
        in memory. Its attribute ``axis``, 'radius' or 'pressure', states the
        one variable T depends on; without it the solve runs on numpy. Its
        attribute ``core``, if any, is the temperature function of the core nodes.
        The solve can also ask for T at P <= 0: in trial steps of the numpy
        integration and at nodes above the surface.
    temperature_arrays : tuple[ndarray, ndarray] or None, optional
        Explicit r-indexed T profile ``(r_arr, T_arr)``, ``r_arr`` not falling.
        Consumed only with ``config_params['use_jax']=True``; it then gives T
        everywhere, in place of ``temperature_function`` and the temperature
        mode: in the JAX structure solves, their numpy fallback, the density
        update at the nodes and the output temperature. Preferred
        over ``temperature_function`` when the caller's T is naturally
        r-indexed (e.g. SPIDER/Aragog-coupled runs): the JAX solves then
        read the caller's own nodes, not a table sampled from a callable.
    initial_density : numpy.ndarray or None, optional
        Density profile from a previous solve, used to seed the Picard
        iteration. Must be paired with ``initial_radii``. Interpolated
        onto the current radial grid. Dramatically accelerates convergence
        when the structure changes incrementally between coupling steps.
    initial_radii : numpy.ndarray or None, optional
        Radial grid corresponding to ``initial_density``.
    adiabat_seed : mapping or None, optional
        ``radii`` [m], ``pressure`` [Pa] and ``mass_enclosed`` [kg] of an earlier solve of
        the same planet, each of length ``num_layers``. When the solve computes the adiabat
        of its temperature mode, it skips the Newton root and the blend ramp: the first pass
        reads the adiabat of the seed structure at blend 1 on a table labelled
        ``adiabat_table_blend`` -1.0, which no accept test takes, and the solve runs at
        min(tolerance_outer, newton_tol) with the Newton outer solver. A seed that fails the
        checks of ``_adiabat_seed`` is refused with a warning; a seeded solve that does not
        converge or raises StructureSolveError is repeated without the seed, and its time
        counts in ``total_time``. A seeded result has no ``newton_*`` keys. Ignored with an
        external temperature.
    core_temperature_arrays : tuple[ndarray, ndarray] or None, optional
        Core temperature table ``(P_arr, T_arr)``: pressures [Pa], finite, positive and
        strictly increasing, and temperatures [K], finite, positive and not falling with P; 2
        one-dimensional arrays of equal length >= 2 (else ValueError). Every core node and core ODE evaluation
        (enclosed mass below ``cmb_mass``, outer and inner core) takes T(P) from the table,
        linear in P and extended with the end slopes outside it; the mantle keeps
        ``temperature_function``, or ``temperature_arrays`` with ``use_jax``, one of which must
        be given (else ValueError). A core without a T-dependent EOS ignores the table (one
        INFO line). The result then holds ``core_T_used`` (True when the table set the core
        T), ``core_T_nodes_outside`` (core nodes with P outside the table) and
        ``core_T_max_excess`` (their largest distance beyond the table as a fraction of
        ``P_arr[-1] - P_arr[0]``, 0.0 for none; a WARNING when above 0). Above 0.1 the result
        is not accepted (``converged`` False, ``accepted_on`` None). An accepted result with a
        core node at T <= 0, or a node off its source by more than a relative 1e-9, raises
        StructureInvariantError. With a table, ``core_liquidus`` and ``temperature_mode =
        'adiabatic_from_cmb'`` are accepted together.

    Returns
    -------
    dict
        Model results including radii, density, gravity, pressure, temperature,
        mass enclosed, convergence status, and timing. ``accepted_on`` names the
        test that accepted the solve ('strict', 'mass_only', 'max_iter', 'timeout',
        'oscillation', 'retry_skip', 'newton_tol' or 'brentq_best'; None when it
        was not accepted), and ``mass_error_at_accept`` is the relative mass error
        of the returned profile. 'timeout' replaces the other labels when the wall
        clock stopped the solve of the returned profile. In an adiabatic mode with a
        T-dependent EOS and no external temperature only the full adiabat on a table of a
        full-adiabat pass (``adiabat_blend`` and ``adiabat_table_blend`` 1) is accepted, on its
        strict test only when the pass that built the table was itself within
        ``tolerance_outer`` in mass; the table is read by layer (the core part at core masses)
        and continued past its high-pressure end with the adiabat slope of its end interval,
        the core part also past its low-pressure end, while the mantle part holds its
        low-pressure end T; and
        ``adiabat_self_consistency`` gives the largest difference in K between the returned
        mantle T and the adiabat recomputed on the returned structure (None below blend 1),
        and ``adiabat_self_consistency_core`` the same at the core nodes, whose T comes from
        the T table of the pass before (None with ``temperature_mode = 'adiabatic_from_cmb'``,
        which integrates no core adiabat);
        a Newton root there seeds the Picard blend ramp at min(tolerance_outer, newton_tol),
        and the result keeps its ``newton_*`` keys and its time in ``total_time``. In a ramp
        that main starts (after a Newton root or from ``adiabat_seed``), a pass on a
        full-adiabat table more than 2 times the mass tolerance of the ramp off the mass takes
        the next radius from the secant of the mass through the last 2 such passes, within 2 %
        of its radius; the cube-root update takes over once a secant step does not shrink the
        mass error.
        ``adiabat_seeded`` is True when the returned solve started from the seed. A failed
        table band check sets ``converged`` to False and leaves ``accepted_on`` as it is. A
        converged result has ``integration_tolerances``, the (rtol, atol) of the solve
        that returned, with rtol at least the RK45 floor of 100 eps, which the invariant
        check used; an unconverged result has none. ``padded`` (bool) is True when
        the pressure at the outer radius is 0: the integration stopped at P = 0 before
        the outer radius, and the nodes past the stop hold P = 0. ``main`` logs one
        warning when it returns a converged padded result. With ``core_liquidus``,
        ``icb_converged`` is True when the returned pass meets the ICB tests;
        ``icb_superheat`` [K] is the superheat S of the outer-core liquid at the ICB on an
        adiabat (at the centre with no inner core, at the core mass with a full one; None
        on a given profile), and ``icb_adiabat`` [kg] the inner-core mass that the adiabat of
        the returned pass took (None without an adiabat).

    Raises
    ------
    StructureSolveError
        A structure solve gave a non-finite profile (a stop in the integration
        deep inside the planet), with either outer solver. Any trial central
        pressure counts, including a bracket end of the pressure search.
    StructureInvariantError
        An accepted result breaks a physical invariant of ``zalmoxis.invariants``:
        the layer masses, the padding, positive and monotone profiles, gravity, the
        mass closure within ``accept_mass_limit``, or the EOS density; or, in such an
        adiabatic mode, the accepted profile is not the full adiabat. It is not a
        RuntimeError, so a caller that keeps its structure after a failed solve does
        not catch it.
    """
    _interpolation_cache.pop('_jax_fell_back', None)  # set by solve_structure's numpy fallback
    drop_changed_tables(_interpolation_cache)
    _band_debug_seen.clear()
    # Validate outer-solver choice. Default is 'picard' (the damped
    # fixed-point loop inside `_solve()`); 'newton' dispatches to
    # `_solve_newton_outer()`.
    outer_solver_explicit = 'outer_solver' in config_params
    outer_solver = config_params.get('outer_solver', 'picard')
    if outer_solver not in _VALID_OUTER_SOLVERS:
        raise ValueError(
            f'outer_solver must be one of {_VALID_OUTER_SOLVERS!r}, got {outer_solver!r}.'
        )

    # Advisory: when outer_solver is implicitly picard AND the profile
    # is hot fully-molten (T_surf > 3000 K) or super-Earth scale
    # (planet_mass > 2 M_E), log a one-line INFO suggesting Newton.
    # Damped Picard has a basin attractor on hot fully-molten and
    # super-Earth-scale profiles where the outer R-search oscillates
    # without converging; Newton + brentq is robust across 1-10 M_E.
    # The default stays at picard so that opting into Newton (which
    # requires tighter integrator tolerances) is an explicit user choice.
    if not outer_solver_explicit:
        _planet_mass = float(config_params.get('planet_mass') or 0.0)
        _surface_temperature = float(config_params.get('surface_temperature') or 0.0)
        _is_hot = _surface_temperature > 3000.0
        _is_massive = _planet_mass > 2.0 * earth_mass
        if _is_hot or _is_massive:
            _trigger = []
            if _is_massive:
                _trigger.append(f'planet_mass={_planet_mass / earth_mass:.2f} M_E > 2 M_E')
            if _is_hot:
                _trigger.append(f'surface_temperature={_surface_temperature:.0f} K > 3000 K')
            logger.info(
                "Zalmoxis using outer_solver='picard' (default). "
                "For this regime (%s), 'newton' is recommended: damped "
                'Picard has a known basin attractor on hot fully-molten '
                "and super-Earth profiles. Set outer_solver='newton' "
                'in your config to opt in. This advisory does not '
                'change behaviour.',
                ', '.join(_trigger),
            )
    band_limit(config_params)  # a bad limit fails before the solve, not after it
    if volatile_profile is not None:
        mixes = layer_mixtures or parse_all_layer_mixtures(config_params['layer_eos_config'])
        trial = config_params.get('_trial_profile')
        check_volatile_profile(volatile_profile, mixes.get('mantle'), warn=not trial)
    table = mantle_T = None
    if core_temperature_arrays is not None:
        core_temperature_arrays = table = check_core_temperature_arrays(core_temperature_arrays)
        jax_arrays = config_params.get('use_jax', False) and temperature_arrays is not None
        mantle_T = (
            temperature_from_arrays(temperature_arrays) if jax_arrays else temperature_function
        )
        if mantle_T is None:
            raise ValueError(
                'core_temperature_arrays needs a mantle temperature: temperature_function, or '
                'temperature_arrays with use_jax'
            )
        mixes = layer_mixtures or parse_all_layer_mixtures(config_params['layer_eos_config'])
        if not any_component_is_tdep({k: v for k, v in mixes.items() if k in CORE_LAYERS}):
            logger.info('The core EOS reads no temperature; core_temperature_arrays is unused.')
            core_temperature_arrays = None
    # the layer and ICB checks also for callers that skip validate_config
    _check_two_layer_core(config_params['layer_eos_config'])
    _check_icb_rule(config_params, core_table=table is not None)
    bands = (config_params, material_dictionaries, melting_curves_functions, layer_mixtures)
    asked = _adiabat_asked(
        config_params, layer_mixtures, temperature_function, temperature_arrays
    )
    newton_keys, newton_time, seed_time, result = {}, 0.0, 0.0, None
    seed = (
        _adiabat_seed(adiabat_seed, config_params)
        if asked and adiabat_seed is not None
        else None
    )
    if seed is not None:  # the ramp starts at blend 1 on the adiabat of the seed structure
        seeded_params = {
            **config_params,
            '_initial_radius_guess': float(seed['radii'][-1]),
            '_secant_tail': True,
        }
        if outer_solver == 'newton':
            seeded_params['tolerance_outer'] = _ramp_tolerance(config_params)
        seed_start = time.time()
        try:
            result = _solve(
                seeded_params,
                material_dictionaries,
                melting_curves_functions,
                input_dir,
                layer_mixtures=layer_mixtures,
                volatile_profile=volatile_profile,
                temperature_function=temperature_function,
                temperature_arrays=temperature_arrays,
                core_temperature_arrays=core_temperature_arrays,
                p_center_hint=float(seed['pressure'][0])
                if p_center_hint is None
                else p_center_hint,
                initial_density=initial_density,
                initial_radii=initial_radii,
                adiabat_seed=seed,
            )
        except StructureSolveError as err:
            logger.info('The seeded solve raised (%s); solving without the seed.', err)
            seed_time = time.time() - seed_start
        else:
            if not result['converged']:
                logger.info('The seeded solve did not converge; solving without the seed.')
                seed_time, result = result['total_time'], None
    if result is None and outer_solver == 'newton':
        result = _solve_newton_outer(
            config_params,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures=layer_mixtures,
            volatile_profile=volatile_profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
            core_temperature_arrays=core_temperature_arrays,
            p_center_hint=p_center_hint,
            initial_density=initial_density,
            initial_radii=initial_radii,
        )
        if not (asked and result['converged']):
            result = _report_table_bands(result, *bands)
            if seed_time:
                result['total_time'] += seed_time
            result = _check_core_table(
                result, table, core_temperature_arrays is not None, mantle_T
            )
            return _check_accepted(result, config_params, *bands, volatile_profile, asked)
        # the Newton root holds the linear first guess; the blend ramp from it makes the adiabat
        logger.info(
            'Newton root on the linear first guess; continuing with the adiabat blend ramp.'
        )
        newton_keys = {
            k: result[k] for k in ('newton_n_iter', 'newton_history', 'newton_used_brentq')
        }
        newton_time = result['total_time']
        config_params = {
            **config_params,
            '_initial_radius_guess': float(result['radii'][-1]),
            '_secant_tail': True,
            'tolerance_outer': _ramp_tolerance(config_params),
        }
        p_center_hint = float(result['pressure'][0])
        initial_density, initial_radii = result['density'], result['radii']
        result = None

    if result is None:
        result = _solve(
            config_params,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures=layer_mixtures,
            volatile_profile=volatile_profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
            core_temperature_arrays=core_temperature_arrays,
            p_center_hint=p_center_hint,
            initial_density=initial_density,
            initial_radii=initial_radii,
        )

    # Skip the retry when density and pressure converged and the mass error is within
    # `_RETRY_SKIP_MASS_ERR` (on hot molten T(r) the retry takes 600+ s for no better mass and the
    # caller's next re-solve corrects it); a ramp after a Newton root always retries.
    _RETRY_SKIP_MASS_ERR = 0.07
    _first_mass_err = result.get('mass_error_at_accept')
    run_params = config_params  # the parameters of the solve that returns
    _retry_skipped = (
        not result['converged']
        and result.get('icb_converged', True)
        and result.get('converged_density', False)
        and result.get('converged_pressure', False)
        and _first_mass_err is not None
        and _first_mass_err < _RETRY_SKIP_MASS_ERR
        and not _short_of_adiabat(result, asked)
        and not newton_keys
    )
    if _retry_skipped:
        logger.info(
            'Skipping retry: density and pressure converged, mass error '
            '%.4f%% < %.2f%% threshold. Accepting first-attempt solution.',
            _first_mass_err * 100,
            _RETRY_SKIP_MASS_ERR * 100,
        )
        result['converged'] = True
        result['converged_mass'] = True
        result['accepted_on'] = (
            'timeout' if result.get('stopped_on_wall_clock') else 'retry_skip'
        )
        result['accept_mass_limit'] = _RETRY_SKIP_MASS_ERR

    if not result['converged']:
        # Build tightened params for retry
        planet_mass = config_params['planet_mass']
        defaults = _default_solver_params(planet_mass)
        # Merge: explicit caller values override defaults
        effective = dict(defaults)
        for key in defaults:
            if key in config_params:
                effective[key] = config_params[key]
        tightened = _tighten_solver_params(effective)
        if newton_keys:  # the hand-off already runs at the Newton mass tolerance
            tightened['tolerance_outer'] = config_params['tolerance_outer']
        if config_params.get('wall_timeout') == np.inf:
            tightened['wall_timeout'] = np.inf

        logger.warning(
            'Structure solve did not converge (mass=%s, density=%s, pressure=%s). '
            'Retrying with tighter parameters.',
            result.get('converged_mass', False),
            result.get('converged_density', False),
            result.get('converged_pressure', False),
        )

        # Seed retry with the first attempt's results
        retry_params = copy.copy(config_params)
        retry_params.update(tightened)
        retry_density = None
        retry_radii = None
        if 'radii' in result and result['radii'] is not None and len(result['radii']) > 0:
            r_last = result['radii'][-1]
            mass_in_earth = max(planet_mass, 0.01 * earth_mass) / earth_mass
            r_seager = earth_radius * mass_in_earth**0.282
            if np.isfinite(r_last) and r_last > 0 and 0.2 * r_seager < r_last < 5.0 * r_seager:
                retry_params['_initial_radius_guess'] = r_last
            # Use first attempt's density as seed for retry
            if result.get('density') is not None and np.any(result['density'] > 0):
                retry_density = result['density']
                retry_radii = result['radii']

        run_params = retry_params
        result = _solve(
            retry_params,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures=layer_mixtures,
            volatile_profile=volatile_profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
            core_temperature_arrays=core_temperature_arrays,
            p_center_hint=p_center_hint,
            initial_density=retry_density,
            initial_radii=retry_radii,
        )

        if not result['converged']:  # the retry also failed
            logger.warning(
                'Structure solve did not converge after retry. '
                'Returning best result with converged=False.'
            )

    result = _report_table_bands(result, *bands)
    if newton_keys or seed_time:
        result.update(newton_keys, total_time=result['total_time'] + newton_time + seed_time)
    result = _check_core_table(result, table, core_temperature_arrays is not None, mantle_T)
    return _check_accepted(result, run_params, *bands, volatile_profile, asked)


# Newton outer-loop defaults: 3-6 Newton iterations are typically
# enough to converge dM/M to <= _NEWTON_DEFAULT_TOL on hot fully-molten
# profiles, with a 30-iter ceiling to bound the worst case before
# brentq fall-back kicks in.
_NEWTON_DEFAULT_MAX_ITER = 30
_NEWTON_DEFAULT_TOL = 1.0e-4
_NEWTON_DEFAULT_DR_REL = 1.0e-3
# Trust region: cap each Newton step to 10% of current R. The M(R)
# map has internal nonlinearity from the integrator's terminal-event
# tolerance and EOS phase boundaries, so a generous trust region tends
# to overshoot on the first 1-2 iters from a poor R0.
_NEWTON_DEFAULT_TRUST_REGION_FRAC = 0.1
# Hard physical bounds on R; Newton step gets clamped, brentq hits
# error if any bracket lookup escapes these.
_NEWTON_DEFAULT_R_MIN = 2.0e6
_NEWTON_DEFAULT_R_MAX = 3.0e7
# Required minimum integrator tolerance for Newton: with looser tols
# the M(R) map has noise > 1e-3 which Newton cannot beat.
_NEWTON_REQUIRED_REL_TOL = 1.0e-7


def _brentq_fallback_outer(
    R_current,
    M_target,
    eval_M_at_R,
    history,
    *,
    R_min,
    R_max,
    tol,
    start_time,
    best,
    n_newton_iter=None,
):
    """Brentq fall-back for the Newton outer mass-radius loop.

    Builds a sign-flipping bracket ``[R_lo, R_hi]`` for
    ``f(R) = M(R) - M_target`` and runs ``scipy.optimize.brentq`` to
    find the root. The bracket-search strategy minimises extra inner
    Picard solves:

    1. **Reuse Newton history first**: if any pair of Newton's prior
       evaluations already straddles the root in M (one above target,
       one below), use them as the bracket. ZERO extra evals.
    2. **Sweep outward** from ``R_current`` if no history bracket
       exists: f(R_current) > 0 means M is too large -> sweep R down;
       f(R_current) < 0 means M too small -> sweep R up. Geometric
       step (0.5x or 1.3x) until sign flips.
    3. **brentq** on the bracket, with ``xtol`` back-calculated from
       ``tol * M_target / |dM/dR|`` so the resulting R-tolerance gives
       M-error within ``tol`` of M_target.

    Used when Newton diverges (vanishing dM/dR, out-of-bounds step,
    or max_iter exhausted). With tight integrator tolerances Newton
    converges directly and brentq never fires; the fall-back exists
    as a safety net for hard regimes.

    Parameters
    ----------
    R_current : float
        Current Newton R (the radius where Newton bailed).
    M_target : float
        Target mass in kg.
    eval_M_at_R : callable
        ``(R) -> (M, result)`` from ``_solve_newton_outer``'s
        ``_M_at_R`` closure. The full inner-Picard solve.
    history : list of (R, M, rel)
        Newton trajectory so far; reused for bracket if straddling.
    R_min, R_max : float
        Hard physical bounds; brentq raises if it escapes these.
    tol : float
        Convergence on ``|M - M_target| / M_target``.
    start_time : float
        ``time.time()`` from when ``_solve_newton_outer`` started; used
        to set ``total_time`` on return.
    best : dict
        ``{'rel': smallest relative mass error over the evaluations, 'result': the
        inner-Picard result dict of that evaluation}``, updated by ``_M_at_R`` on every
        evaluation, also those of this function.

    Returns
    -------
    dict
        Same shape as ``_solve()`` for caller compatibility, with
        bookkeeping keys ``newton_n_iter``, ``newton_history``, and
        ``newton_used_brentq=True``. ``accepted_on`` is 'newton_tol' at the
        brentq root, 'brentq_best' when the bracket search or brentq stopped
        early with the best evaluation within ``tol`` (the profile is then
        that of ``best``), 'timeout' when the wall clock stopped the
        inner solve of the returned profile, and None when not converged.
        ``mass_error_at_accept`` is the relative mass error of the returned
        profile. Every label needs a converged pressure and the EOS density in the
        inner solve of the returned profile.
    """

    def _best_seen(converged, accepted_on, pick=best, n_iter=None):
        result = dict(pick['result'] or {})
        _newton_verdict(result, converged, accepted_on, tol)
        result['converged_mass'] = bool(pick['rel'] < tol)
        result['best_mass_error'] = float(pick['rel'])
        result['total_time'] = time.time() - start_time
        result['newton_n_iter'] = n_iter or (
            int(n_newton_iter) if n_newton_iter is not None else len(history)
        )
        result['newton_history'] = history
        result['newton_used_brentq'] = True
        return result

    # Step 1: try to reuse Newton history.
    R_lo, R_hi = None, None
    if len(history) >= 2:
        R_seen = [h[0] for h in history]
        M_seen = [h[1] for h in history]
        f_hist = [m - M_target for m in M_seen]
        # Tightest pair with sign-flipping f.
        best_width = float('inf')
        for i in range(len(history)):
            for j in range(i + 1, len(history)):
                if f_hist[i] * f_hist[j] < 0:
                    rl, rh = sorted((R_seen[i], R_seen[j]))
                    width = rh - rl
                    if width < best_width:
                        best_width = width
                        R_lo, R_hi = rl, rh

    if R_lo is not None:
        logger.info(
            'Brentq: reusing Newton-history bracket [%.4e, %.4e] '
            '(width %.3e m, no extra evals).',
            R_lo,
            R_hi,
            R_hi - R_lo,
        )
    else:
        # Step 2: sweep outward from R_current.
        logger.info(
            'Brentq: searching bracket from R=%.4e in [%.3e, %.3e]',
            R_current,
            R_min,
            R_max,
        )
        M_at_current, _ = eval_M_at_R(R_current)
        if not np.isfinite(M_at_current):  # pragma: no cover - cannot recover; defensive
            raise RuntimeError(
                f'Brentq fall-back: M(R={R_current:.4e}) is not finite. Cannot recover.'
            )
        f0 = M_at_current - M_target
        history.append((R_current, M_at_current, abs(f0) / M_target))
        if abs(f0) / M_target < tol:
            return _best_seen(best['rel'] < tol, 'brentq_best')
        if f0 > 0:  # pragma: no cover - bracket sweep direction; defensive
            # M too large -> shrink R.
            R_test = R_current * 0.5
            while R_test > R_min:
                M_test, _ = eval_M_at_R(R_test)
                if not np.isfinite(M_test):
                    R_test *= 0.5
                    continue
                history.append((R_test, M_test, abs(M_test - M_target) / M_target))
                if M_test - M_target < 0:
                    R_lo, R_hi = R_test, R_current
                    break
                R_test *= 0.5
        else:  # pragma: no cover - bracket sweep direction; defensive
            # M too small -> grow R.
            R_test = R_current * 1.5
            while R_test < R_max:
                M_test, _ = eval_M_at_R(R_test)
                if not np.isfinite(M_test):
                    R_test *= 1.3
                    continue
                history.append((R_test, M_test, abs(M_test - M_target) / M_target))
                if M_test - M_target > 0:
                    R_lo, R_hi = R_current, R_test
                    break
                R_test *= 1.3

    if R_lo is None or R_hi is None:
        logger.warning(
            'Brentq: no sign-flipping bracket in [%.2e, %.2e]; returning the best '
            'evaluation, rel=%.3e (converged=False).',
            R_min,
            R_max,
            best['rel'],
        )
        return _best_seen(False, None)

    # Step 3: brentq.
    # Guard against degenerate bracket (R_lo == R_hi or near-equal) which
    # would make brentq raise ValueError. This can happen if Newton's
    # trust region clamped two consecutive iterations to the same R.
    if R_hi - R_lo < 1.0:
        logger.warning(
            'Brentq: bracket width %.3e m too narrow; returning the best evaluation.',
            R_hi - R_lo,
        )
        return _best_seen(best['rel'] < tol, 'brentq_best')

    # Estimate |dM/dR| from bracket endpoints to set xtol such that
    # the returned R yields M within `tol` of M_target. Lookup is by
    # value (history may carry float64 entries from sorted()); next()
    # raises StopIteration if the value drifted, so default to a safe
    # Earth-scale slope rather than crashing.
    try:
        M_lo_seen = next(h[1] for h in history if h[0] == R_lo)
        M_hi_seen = next(h[1] for h in history if h[0] == R_hi)
        dMdR_est = abs((M_hi_seen - M_lo_seen) / (R_hi - R_lo))
    except (
        StopIteration,
        ZeroDivisionError,
    ):  # pragma: no cover - float-drift fallback; defensive
        dMdR_est = 1.0e18  # Earth-scale fallback
    if dMdR_est <= 0 or not np.isfinite(
        dMdR_est
    ):  # pragma: no cover - non-finite dM/dR; defensive
        dMdR_est = 1.0e18  # Earth-scale fallback
    xtol_target = max(1.0, 0.5 * tol * M_target / dMdR_est)
    logger.info(
        'Brentq: xtol=%.2e m (|dM/dR| est=%.2e kg/m), rtol=%.2e',
        xtol_target,
        dMdR_est,
        tol,
    )

    # Closure for brentq: side-effects history.
    def _f(R_query):
        M_q, _ = eval_M_at_R(R_query)
        history.append((float(R_query), float(M_q), abs(M_q - M_target) / M_target))
        return float(M_q - M_target)

    # Guard the brentq call: ValueError ('f(a) and f(b) must have
    # different signs') can fire if the cached M values at R_lo/R_hi
    # got stale (e.g. the inner Picard converged to a different fixed
    # point on a re-eval). Return best-seen on any brentq failure
    # rather than letting the exception propagate.
    try:
        R_root = brentq(_f, R_lo, R_hi, xtol=xtol_target, rtol=tol)
    except StructureSolveError:
        raise
    except (ValueError, RuntimeError) as exc:
        logger.warning(
            'Brentq raised %s: %s. Returning the best evaluation.', type(exc).__name__, exc
        )
        return _best_seen(best['rel'] < tol, 'brentq_best')

    # Final eval at the converged root for the returned profiles.
    M_root, root_result = eval_M_at_R(R_root)
    rel = abs(M_root - M_target) / M_target
    history.append((float(R_root), float(M_root), rel))
    logger.info(
        'Brentq converged: R=%.5e M=%.5e dM/M=%.3e',
        R_root,
        M_root,
        rel,
    )
    pick = {'rel': rel, 'result': root_result}
    return _best_seen(rel < tol, 'newton_tol', pick, len(history))


def _attach_newton_bookkeeping(last_result, history, start_time, tol, n_newton_iter):
    """The result of the Newton converge path: ``last_result`` with the Newton bookkeeping.

    The mass test compares the best Newton step of ``history`` with ``tol``;
    ``n_newton_iter`` is the number of completed outer Newton steps.
    """
    result = dict(last_result)
    best_rel = min(h[2] for h in history)
    mass_ok = bool(best_rel < tol)
    _newton_verdict(result, mass_ok, 'newton_tol', tol)
    result['converged_mass'] = mass_ok
    result['best_mass_error'] = float(best_rel)
    result['total_time'] = time.time() - start_time
    result['newton_n_iter'] = int(n_newton_iter)
    result['newton_history'] = history
    result['newton_used_brentq'] = False
    return result


def _solve_newton_outer(
    config_params,
    material_dictionaries,
    melting_curves_functions,
    input_dir,
    layer_mixtures=None,
    volatile_profile=None,
    temperature_function=None,
    temperature_arrays=None,
    core_temperature_arrays=None,
    p_center_hint=None,
    initial_density=None,
    initial_radii=None,
):
    """Newton outer mass-radius loop on ``f(R) = M(R) - M_target``.

    Replaces the damped-Picard outer loop in ``_solve()`` with a Newton
    iteration. The inner Picard density loop is untouched: each Newton
    step calls ``_solve()`` with ``max_iterations_outer=1`` and a
    forced ``_initial_radius_guess`` to evaluate ``M(R)``.

    Algorithm:

    1. Evaluate ``f(R_k) = M(R_k) - M_target`` via inner Picard.
    2. If ``|f|/M_target < tol``, return.
    3. Estimate ``dM/dR`` via central difference at ``R_k +/- dR``.
    4. ``R_{k+1} = R_k - f / (dM/dR)``, clamped to a 10 %-of-R trust
       region.
    5. Damping: if previous step did not reduce ``|f|``, halve the
       proposed step.

    Degenerate cases (vanishing derivative, out-of-bounds step,
    max-iter without convergence) hand off to ``_brentq_fallback_outer``,
    which brackets the root via bisection and converges scipy's
    ``brentq`` on it. A failed structure solve at any radius raises
    ``StructureSolveError``.

    Parameters
    ----------
    Same as :func:`main`. ``config_params['outer_solver']`` must be
    ``'newton'`` to dispatch here. Recognised numerical knobs:

    - ``newton_max_iter`` (default 30): Newton iter cap.
    - ``newton_tol`` (default 1e-4): convergence on
      ``|M-M_target|/M_target``.
    - ``newton_dR_rel`` (default 1e-3): central-difference step as
      fraction of R.
    - ``newton_trust_region_frac`` (default 0.1): max ``|dR|/R`` per step.
    - ``newton_R_min``, ``newton_R_max`` (defaults 2e6, 3e7 m): hard
      bounds on R.

    The integrator tolerances (``relative_tolerance``,
    ``absolute_tolerance``) MUST be at least 1e-7 / 1e-8: looser tols
    leave ~1e-3 noise on M(R) which dominates Newton's central diff.
    Caller will get a ``ValueError`` on entry if this is violated.

    Returns
    -------
    dict
        Same shape as ``_solve()`` for caller compatibility:
        ``{radii, density, gravity, pressure, temperature, mass_enclosed,
        cmb_mass, core_mantle_mass, total_time, converged,
        converged_pressure, converged_density, converged_mass,
        best_mass_error, p_center, layer_eos_config}``. A Newton step result is
        converged on the mass test, the pressure flag and ``density_from_eos``, and
        ``accepted_on`` is then 'newton_tol' ('timeout' when the wall clock stopped its
        inner solve); the brentq exits (:func:`_brentq_fallback_outer`) test the mass
        only. ``mass_error_at_accept`` is the relative mass error of the returned profile.

    Raises
    ------
    ValueError
        If integrator tolerances are too loose for Newton to converge.
    RuntimeError
        If both Newton and the brentq fall-back fail to converge.
    StructureSolveError
        If a structure solve at any evaluated radius is not finite.
    """
    M_target = float(config_params['planet_mass'])
    defaults = _default_solver_params(M_target)

    # Newton numerical knobs (use defaults if absent).
    max_iter = int(config_params.get('newton_max_iter', _NEWTON_DEFAULT_MAX_ITER))
    tol = float(config_params.get('newton_tol', _NEWTON_DEFAULT_TOL))
    dR_rel = float(config_params.get('newton_dR_rel', _NEWTON_DEFAULT_DR_REL))
    trust_region_frac = float(
        config_params.get('newton_trust_region_frac', _NEWTON_DEFAULT_TRUST_REGION_FRAC)
    )
    R_min = float(config_params.get('newton_R_min', _NEWTON_DEFAULT_R_MIN))
    R_max = float(config_params.get('newton_R_max', _NEWTON_DEFAULT_R_MAX))

    # Integrator-tolerance precondition: enforce rel_tol <= 1e-7 so M(R)
    # is smooth enough for central-difference dM/dR.
    rel_tol_eff = float(
        config_params.get('relative_tolerance') or defaults['relative_tolerance']
    )
    if rel_tol_eff > _NEWTON_REQUIRED_REL_TOL:
        raise ValueError(
            f'Newton outer requires relative_tolerance <= {_NEWTON_REQUIRED_REL_TOL!r}; '
            f'got {rel_tol_eff!r}. With looser tols, M(R) noise (~1e-3) '
            f"dominates Newton's central-difference dM/dR. Tighten the "
            'integrator (recommended: relative_tolerance=1e-9, '
            'absolute_tolerance=1e-10) when using outer_solver="newton".'
        )

    # Initial radius guess. Same Seager+2007 estimate that _solve uses,
    # unless caller supplied _initial_radius_guess.
    initial_radius_guess = config_params.get('_initial_radius_guess', None)
    if initial_radius_guess is not None:
        R = float(initial_radius_guess)
    else:
        # Mass-adaptive initial guess (matches _solve line ~541).
        core_mass_fraction = float(config_params.get('core_mass_fraction', 0.0))
        R = 1000 * (7030 - 1840 * core_mass_fraction) * (M_target / earth_mass) ** 0.282
    R = float(max(R_min, min(R_max, R)))

    # ----- Inner-Picard-at-fixed-R helper -----
    # Each Newton step calls _solve(max_iterations_outer=1, _initial_radius_guess=R)
    # to get M(R) via one full inner Picard density iteration.
    def _M_at_R(R_query, density_seed=None, radii_seed=None):
        cp = dict(config_params)
        cp['max_iterations_outer'] = 1
        cp['_initial_radius_guess'] = float(R_query)
        # outer_solver knob would route us back here; force picard for
        # the inner _solve call so we hit the actual inner Picard.
        cp['outer_solver'] = 'picard'
        cp['_newton_probe'] = True
        sub_result = _solve(
            cp,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures=layer_mixtures,
            volatile_profile=volatile_profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
            core_temperature_arrays=core_temperature_arrays,
            p_center_hint=p_center_hint,
            initial_density=density_seed if density_seed is not None else initial_density,
            initial_radii=radii_seed if radii_seed is not None else initial_radii,
        )
        mass_arr = np.asarray(sub_result.get('mass_enclosed', [np.nan]))
        M_val = float(mass_arr[-1]) if mass_arr.size > 0 else float('nan')
        rel = abs(M_val - M_target) / M_target
        if rel < best['rel']:  # a NaN never replaces the best evaluation
            best.update(rel=rel, result=sub_result)
        return M_val, sub_result

    # ----- Newton iteration -----
    history = []  # list of (R, M, |f|/M_target) per outer iter
    side_evals = []  # +/-dR evaluations, only for brentq bracket reuse
    last_result = None
    best = {'rel': np.inf, 'result': None}  # the evaluation with the smallest mass error

    start_time = time.time()
    logger.info(
        'Newton outer: M_target=%.4e kg, R0=%.4e m, tol=%.1e, max_iter=%d',
        M_target,
        R,
        tol,
        max_iter,
    )

    for k in range(max_iter):
        M_k, last_result = _M_at_R(R)
        if not np.isfinite(
            M_k
        ):  # pragma: no cover - non-finite M(R) -> brentq fallback; defensive
            logger.warning(
                'Newton iter %d: M(R=%.4e) not finite; falling back to brentq.',
                k,
                R,
            )
            return _brentq_fallback_outer(
                R,
                M_target,
                _M_at_R,
                history,
                R_min=R_min,
                R_max=R_max,
                tol=tol,
                start_time=start_time,
                best=best,
                n_newton_iter=k,
            )
        f_k = M_k - M_target
        rel = abs(f_k) / M_target
        history.append((R, M_k, rel))
        logger.debug(
            'Newton iter %2d: R=%.5e M=%.5e f=%+.3e rel=%.3e',
            k,
            R,
            M_k,
            f_k,
            rel,
        )
        if rel < tol:
            logger.info(
                'Newton converged in %d iter(s): dM/M=%.3e <= tol=%.3e',
                k + 1,
                rel,
                tol,
            )
            return _attach_newton_bookkeeping(last_result, history, start_time, tol, k + 1)

        # Central-difference dM/dR.
        dR = dR_rel * R
        M_plus, _ = _M_at_R(R + dR)
        M_minus, _ = _M_at_R(R - dR)
        # Record FINITE +/-dR evals into a side list for brentq's
        # history-bracket reuse, but NOT into ``history`` itself: that
        # list is one-entry-per-Newton-step (damping logic at line ~946
        # and ``newton_n_iter`` both depend on that invariant).
        if np.isfinite(M_plus):
            side_evals.append((float(R + dR), float(M_plus), abs(M_plus - M_target) / M_target))
        if np.isfinite(M_minus):
            side_evals.append(
                (float(R - dR), float(M_minus), abs(M_minus - M_target) / M_target)
            )
        if not (
            np.isfinite(M_plus) and np.isfinite(M_minus)
        ):  # pragma: no cover - non-finite +/-dR -> brentq fallback; defensive
            logger.info(
                'Newton iter %d: M(R+/-dR) not finite at R=%.4e; falling back to brentq.',
                k,
                R,
            )
            return _brentq_fallback_outer(
                R,
                M_target,
                _M_at_R,
                history + side_evals,
                R_min=R_min,
                R_max=R_max,
                tol=tol,
                start_time=start_time,
                best=best,
                n_newton_iter=k,
            )
        dMdR = (M_plus - M_minus) / (2.0 * dR)

        # Reject vanishing derivative. M_target/earth_radius ~ 1e18 kg/m;
        # below 1e15 the slope is effectively zero and Newton step blows up.
        if abs(dMdR) < 1.0e15 or not np.isfinite(dMdR):
            logger.info(
                'Newton iter %d: |dM/dR|=%.3e below 1e15 threshold; falling back to brentq.',
                k,
                dMdR,
            )
            return _brentq_fallback_outer(
                R,
                M_target,
                _M_at_R,
                history + side_evals,
                R_min=R_min,
                R_max=R_max,
                tol=tol,
                start_time=start_time,
                best=best,
                n_newton_iter=k + 1,
            )

        R_new = R - f_k / dMdR
        # Clamp to physical bounds. Newton step OUTSIDE [R_min, R_max]
        # signals a bad derivative or a poor R0; route to brentq.
        if R_new < R_min or R_new > R_max:
            logger.info(
                'Newton iter %d: R_new=%.4e out of bounds [%.2e, %.2e]; '
                'falling back to brentq.',
                k,
                R_new,
                R_min,
                R_max,
            )
            return _brentq_fallback_outer(
                R,
                M_target,
                _M_at_R,
                history + side_evals,
                R_min=R_min,
                R_max=R_max,
                tol=tol,
                start_time=start_time,
                best=best,
                n_newton_iter=k + 1,
            )

        # Trust-region: cap step.
        max_step = trust_region_frac * R
        step = R_new - R
        if abs(step) > max_step:
            step = float(np.sign(step) * max_step)
            R_new = R + step
            logger.debug(
                'Newton iter %d: step capped at %.0f%% of R (was %.3e -> %.3e).',
                k,
                trust_region_frac * 100,
                R - f_k / dMdR,
                R_new,
            )

        # Damping: if previous step did not reduce |f|, halve this one.
        if len(history) >= 2:
            f_prev = history[-2][1] - M_target
            if abs(f_k) >= abs(f_prev):
                R_new = R + 0.5 * (R_new - R)
                logger.debug(
                    'Newton iter %d: previous step did not improve |f|; '
                    'halving step to R=%.4e.',
                    k,
                    R_new,
                )

        R = R_new

    # Out of iters without convergence. Hand off to brentq.
    logger.info(
        'Newton hit max_iter=%d without converging (best |dM/M|=%.3e); falling back to brentq.',
        max_iter,
        min(h[2] for h in history),
    )
    return _brentq_fallback_outer(
        R,
        M_target,
        _M_at_R,
        history + side_evals,
        R_min=R_min,
        R_max=R_max,
        tol=tol,
        start_time=start_time,
        best=best,
        n_newton_iter=max_iter,
    )


def _surface_density(
    T, m_stop, p_surface, cmb_mass, core_mantle_mass, layer_mixtures, eos_args, volatile_profile
):
    """Return rho_EOS at the target surface pressure for the padded surface nodes.

    The padded nodes share the stop mass, so its layer holds them all. A density that is not
    finite is returned as it is: in an accepted result it breaks the ``positive`` invariant.

    Parameters
    ----------
    T : numpy.ndarray
        Temperatures of the padded nodes [K].
    m_stop : float
        Mass at the stop [kg].
    p_surface : float
        Target surface pressure [Pa].
    cmb_mass, core_mantle_mass : float
        Layer boundaries [kg].
    layer_mixtures : dict
        Per-layer mixtures.
    eos_args : tuple
        Arguments of ``calculate_mixed_density_batch`` after the mixture.
    volatile_profile : VolatileProfile or None
        Applied only when the stop lies in the mantle.

    Returns
    -------
    numpy.ndarray
        Density of each padded node [kg/m^3].
    """
    mix = get_layer_mixture(m_stop, cmb_mass, core_mantle_mass, layer_mixtures)
    vp = volatile_profile if mix is layer_mixtures.get('mantle') else None
    return calculate_mixed_density_batch(
        np.full(len(T), p_surface), T, mix, *eos_args, volatile_profile=vp
    )


def _adiabat_to_surface(P0, T0, p_surface, mix, eos_args, n_steps=64):
    """Continue an adiabat from (``P0``, ``T0``) down to the target surface pressure.

    Integrates d ln T / d ln P = nabla_ad(P, T) with the midpoint rule in ln P. T0 is returned
    when it is not finite, the mixture has no T-dependent component or there is no pressure
    drop; T is held from the first step where nabla_ad is missing or not positive.

    Parameters
    ----------
    P0, T0 : float
        Pressure [Pa] and temperature [K] of the last node with P > 0.
    p_surface : float
        Target surface pressure [Pa].
    mix : LayerMixture
        Mixture of the layer at the surface.
    eos_args : tuple
        The ``eos_args`` of ``_surface_density``; ``get_mixed_nabla_ad`` takes them with the
        interpolation cache before the melting curves.
    n_steps : int, optional
        Number of steps in ln P.

    Returns
    -------
    float
        Temperature at ``p_surface`` [K].
    """
    if not np.isfinite(T0) or not mix.has_tdep() or not 0 < p_surface < P0:
        return T0
    md, solidus, liquidus, cache, *rest = eos_args
    nabla_args = (md, cache, solidus, liquidus, *rest)
    h = np.log(p_surface / P0) / n_steps
    lnp, T = np.log(P0), T0
    for _ in range(n_steps):
        n1 = get_mixed_nabla_ad(np.exp(lnp), T, mix, *nabla_args)
        n2 = (
            get_mixed_nabla_ad(np.exp(lnp + h / 2), T * np.exp(n1 * h / 2), mix, *nabla_args)
            if n1 is not None and n1 > 0
            else None
        )
        if n2 is None or not n2 > 0:
            logger.warning(
                'Surface adiabat continuation holds T = %.1f K from P = %.3e Pa: nabla_ad '
                'missing or not positive.',
                T,
                np.exp(lnp),
            )
            return T
        T = min(max(T * np.exp(n2 * h), 100.0), 100000.0)
        lnp += h
    return T


def _solve(
    config_params,
    material_dictionaries,
    melting_curves_functions,
    input_dir,
    layer_mixtures=None,
    volatile_profile=None,
    temperature_function=None,
    temperature_arrays=None,
    core_temperature_arrays=None,
    p_center_hint=None,
    initial_density=None,
    initial_radii=None,
    adiabat_seed=None,
):
    """Internal solver: single attempt at the structure solve.

    Parameters
    ----------
    config_params : dict
        Configuration parameters. Numerical solver params are optional;
        mass-adaptive defaults are used when absent.
    material_dictionaries : dict
        EOS registry dict keyed by EOS identifier string.
    melting_curves_functions : tuple or None
        (solidus_func, liquidus_func) for EOS needing external melting curves.
    input_dir : str
        Directory containing input files.
    layer_mixtures : dict or None, optional
        Per-layer LayerMixture objects.
    temperature_function : callable or None, optional
        External temperature function ``f(r, P) -> T``. When provided,
        bypasses internal temperature mode dispatch and adiabat blending.
    temperature_arrays : tuple[ndarray, ndarray] or None, optional
        r-indexed T profile ``(r_arr, T_arr)``; with ``use_jax`` it gives T
        everywhere, as described in ``main``.
    initial_density : numpy.ndarray or None, optional
        Density seed from a previous solve. Interpolated onto the current
        radial grid to accelerate Picard convergence.
    initial_radii : numpy.ndarray or None, optional
        Radial grid corresponding to ``initial_density``.
    adiabat_seed : dict or None, optional
        Checked seed arrays of ``main`` (``_adiabat_seed``); main passes them only when the
        solve computes the adiabat itself. ``config_params['_secant_tail']`` turns on the secant
        tail described in ``main``.

    Returns
    -------
    dict
        Model results including convergence status. ``accepted_on`` is 'strict',
        'mass_only', 'max_iter' (the outer loop stopped at ``max_iterations_outer``),
        'timeout' (the wall clock stopped the outer or the inner loop) or 'oscillation',
        and None when the solve was not accepted. ``mass_error_at_accept`` is the
        relative mass error of the returned profile. ``best_mass_error`` is the mass error of
        the best pass, the smallest among the passes with a pressure solve on the newest
        adiabat blend step (None before such a pass); when no accept test of the stop would take
        the newest best pass, the best pass of the earlier steps takes its place if it has a
        smaller mass error and the stop returns it (a restore or a wall-clock stop, an
        iteration cap only below 3 %), with its blend, a warning and its own mass error in
        ``best_mass_error``. ``stopped_on_wall_clock`` is True
        when the wall clock stopped the solve, also when it was not accepted.
        ``density`` is rho_EOS(P, T) at the returned nodes, at the target surface pressure on
        the padded nodes (P = 0 past a surface stop), and ``density_from_eos`` is
        True, unless the solve was not accepted and the returned pass has no pressure
        solve: the wall clock stopped the solve before its first pass, or before the
        first pressure solve of the first pass or of the pass at ``max_iterations_outer``;
        a pass without a pressure solve is never the best pass. The result then has the
        radius of that pass, a pressure and density that are zero except at most at the
        centre node, and an enclosed mass of zero. An outer wall-clock stop after at least
        one pass, accepted or not, a ``max_iter`` accept and an accepted solve cut in that
        way return the best pass, with its gravity and its density and pressure convergence
        flags. ``cmb_mass`` and ``core_mantle_mass`` are the layer boundaries of every pass,
        ``core_mass_fraction`` and ``core_mass_fraction + mantle_mass_fraction`` times
        ``planet_mass``.
    """
    # Initialize convergence flags
    converged = False
    converged_pressure = False
    converged_density = False
    converged_mass = False

    # Unpack physics parameters (required)
    planet_mass = config_params['planet_mass']
    core_mass_fraction = config_params['core_mass_fraction']
    mantle_mass_fraction = config_params['mantle_mass_fraction']
    temperature_mode = config_params['temperature_mode']
    surface_temperature = config_params['surface_temperature']
    center_temperature = config_params['center_temperature']
    cmb_temperature = config_params.get('cmb_temperature', None)
    temp_profile_file = config_params['temp_profile_file']
    layer_eos_config = config_params['layer_eos_config']
    num_layers = config_params['num_layers']
    target_surface_pressure = config_params['target_surface_pressure']

    # Unpack numerical solver parameters (optional, with mass-adaptive defaults)
    defaults = _default_solver_params(planet_mass)
    max_iterations_outer = config_params.get(
        'max_iterations_outer', defaults['max_iterations_outer']
    )
    tolerance_outer = config_params.get('tolerance_outer', defaults['tolerance_outer'])
    max_iterations_inner = config_params.get(
        'max_iterations_inner', defaults['max_iterations_inner']
    )
    tolerance_inner = config_params.get('tolerance_inner', defaults['tolerance_inner'])
    relative_tolerance = config_params.get('relative_tolerance', defaults['relative_tolerance'])
    absolute_tolerance = config_params.get('absolute_tolerance', defaults['absolute_tolerance'])
    maximum_step = config_params.get('maximum_step', defaults['maximum_step'])
    adaptive_radial_fraction = config_params.get(
        'adaptive_radial_fraction', defaults['adaptive_radial_fraction']
    )
    max_center_pressure_guess = config_params.get(
        'max_center_pressure_guess', defaults['max_center_pressure_guess']
    )
    pressure_tolerance = config_params.get('pressure_tolerance', defaults['pressure_tolerance'])
    max_iterations_pressure = config_params.get(
        'max_iterations_pressure', defaults['max_iterations_pressure']
    )
    # Optional initial radius guess from a previous failed attempt
    initial_radius_guess = config_params.get('_initial_radius_guess', None)
    # A Newton probe is one of many solves per structure, so its progress lines go to DEBUG
    progress = logging.DEBUG if config_params.get('_newton_probe') else logging.INFO

    mushy_zone_factors, condensed_rho_min, condensed_rho_scale, binodal_T_scale = _eos_params(
        config_params
    )
    # JAX fast path: when True, solve_structure dispatches to the diffrax-
    # based implementation (jax_eos/wrapper.py) inside the Picard loop.
    # Supported configs: 2-layer single-component.
    # Unsupported configs fall back to the numpy path automatically.
    use_jax = bool(config_params.get('use_jax', False))
    arrays_give_T = use_jax and temperature_arrays is not None
    # Anderson acceleration for the density Picard loop: when True,
    # replaces the damped fixed-point update (density = alpha * new + (1-alpha) * old)
    # with a Walker & Ni 2011 Type-II Anderson step that least-squares-combines
    # previous residuals. Falls back to damped Picard on numerical failure or
    # when history is shorter than one step.
    use_anderson = bool(config_params.get('use_anderson', False))
    anderson_m_max = int(config_params.get('anderson_m_max', 5))

    # Parse layer mixtures if not provided externally (PROTEUS/CALLIOPE)
    if layer_mixtures is None:
        layer_mixtures = parse_all_layer_mixtures(layer_eos_config)

    # Check if any component in any layer uses T-dependent EOS
    uses_Tdep = any_component_is_tdep(layer_mixtures)

    # Enforce per-EOS mass limits for T-dependent tables
    mass_in_earth = planet_mass / earth_mass
    all_comps = set()
    for mix in layer_mixtures.values():
        all_comps.update(mix.components)
    tdep_comps = all_comps & TDEP_EOS_NAMES
    if tdep_comps:
        for eos_name in tdep_comps:
            if eos_name == 'WolfBower2018:MgSiO3':
                max_mass = WOLFBOWER2018_MAX_MASS_EARTH
                reason = (
                    'Deep-mantle pressures far exceed the 1 TPa table boundary '
                    'at higher masses, making clamped densities unreliable. '
                    'Use RTPress100TPa:MgSiO3 for higher masses.'
                )
            elif eos_name == 'RTPress100TPa:MgSiO3':
                max_mass = RTPRESS100TPA_MAX_MASS_EARTH
                reason = (
                    'The RTPress100TPa melt table extends to 100 TPa but '
                    'the solid table is limited to 1 TPa.'
                )
            elif eos_name in _PALEOS_2PHASE_NAMES:
                max_mass = PALEOS_MAX_MASS_EARTH
                reason = (
                    'The PALEOS MgSiO3 tables extend to 100 TPa for both '
                    'solid and liquid phases.'
                )
            elif eos_name == 'Chabrier:H':
                max_mass = PALEOS_UNIFIED_MAX_MASS_EARTH
                reason = (
                    'The Chabrier H table extends to 10^22 Pa but '
                    'has only been validated up to ~50 M_earth.'
                )
            elif eos_name in _PALEOS_UNIFIED_NAMES or eos_name in IRON_SIDES:
                max_mass = PALEOS_UNIFIED_MAX_MASS_EARTH
                reason = 'The unified PALEOS tables extend to 100 TPa (P: 1 bar to 100 TPa).'
            else:
                continue
            if mass_in_earth > max_mass:
                raise ValueError(
                    f'{eos_name} EOS is limited to planets <= '
                    f'{max_mass} M_earth (requested {mass_in_earth:.2f} M_earth). '
                    f'{reason}'
                )

    # Setup initial guesses
    if initial_radius_guess is not None:
        radius_guess = initial_radius_guess
    else:
        radius_guess = (
            1000 * (7030 - 1840 * core_mass_fraction) * (planet_mass / earth_mass) ** 0.282
        )
    # The layer boundaries of every pass and of the returned profile
    cmb_mass = core_mass_fraction * planet_mass
    core_mantle_mass = (core_mass_fraction + mantle_mass_fraction) * planet_mass
    # Inner core: a given mass, or the liquidus rule on the profile of the previous pass
    two_layer = 'inner_core' in layer_mixtures
    core_liq = (config_params.get('core_liquidus') or None) if two_layer else None
    if isinstance(core_liq, str):
        if is_alloy_mixture(layer_mixtures['core']):
            logger.warning(
                'core_liquidus %s is a pure-iron curve; an alloy outer core can melt below it, '
                'so the inner core can come out too large: pass the alloy liquidus as a '
                'callable',
                core_liq,
            )
        core_liq = get_melting_curve_function(core_liq)
    if core_liq is not None and not (
        uses_Tdep or arrays_give_T or temperature_function is not None
    ):
        raise ValueError(
            'core_liquidus needs a core temperature: no layer has a T-dependent EOS and no '
            'temperature function is given; use inner_core_mass_fraction'
        )
    icb_frac = config_params.get('inner_core_mass_fraction')
    icb_mass = float(icb_frac) * cmb_mass if two_layer and icb_frac is not None else 0.0

    logger.log(
        progress,
        f'Starting structure model for a {planet_mass / earth_mass} Earth masses planet '
        f"with EOS config {layer_eos_config} and temperature mode '{temperature_mode}'.",
    )

    start_time = time.time()

    # The cache of this process, which persists across coupling steps
    interpolation_cache = _interpolation_cache
    if arrays_give_T:
        temperature_function = temperature_from_arrays(temperature_arrays)
    elif temperature_function is not None:
        temperature_function = temperature_of_caller(temperature_function)

    # Load solidus and liquidus functions if the caller provided them.
    # Unified PALEOS tables don't need external melting curves, so
    # melting_curves_functions may be None even when uses_Tdep is True.
    if melting_curves_functions is not None:
        solidus_func, liquidus_func = melting_curves_functions
    else:
        solidus_func, liquidus_func = None, None

    # --- Adiabatic temperature mode (standalone Zalmoxis) ----------------
    #
    # When temperature_mode='adiabatic', Zalmoxis computes a self-consistent
    # T(r) from EOS adiabat gradient tables. The transition from the initial
    # linear-T guess to the full adiabat is GRADUAL via a blending parameter:
    #
    #   blend = 0.0   (iteration 0: pure linear T)
    #   blend = 0.5   (first post-convergence iteration: half adiabat)
    #   blend = 1.0   (second post-convergence iteration: full adiabat)
    #
    # This blending prevents the solver from diverging when the temperature
    # profile changes abruptly from linear to adiabatic.
    #
    # In the PROTEUS-SPIDER coupling, temperature_mode is typically
    # 'adiabatic' in the config, but the blend never activates because
    # the initial linear-T structure converges and the mass break fires
    # with blend=0. This is correct: SPIDER provides its own T(r).
    # -------------------------------------------------------------------

    # Storage for the previous iteration's converged profiles.
    # Used by adiabatic mode to compute T(r) from the last P(r) and M(r).
    prev_radii = None
    prev_pressure = None
    prev_mass_enclosed = None
    _temperature_func = None

    def _T_at(f, r, p, m):
        # T [K] of the T function f at a node of enclosed mass m: its core table in the core
        core = getattr(f, 'core', None)
        return core(r, p) if core is not None and is_core(m, cmb_mass) else f(r, p)

    def _node_T(r, p, m):
        # node T [K]: the core table at core nodes, the T function elsewhere
        t = np.array([_T_at(_temperature_func, *x) for x in zip(r, p, m)])
        if core_temperature_arrays is not None:
            core = is_core(m, cmb_mass)
            t[core] = core_temperature(p[core], core_temperature_arrays)
        return t

    def _core_nabla(P, T):
        # nabla_ad of the outer core, as the adiabat reads it
        return get_mixed_nabla_ad(
            P,
            T,
            layer_mixtures['core'],
            material_dictionaries,
            interpolation_cache,
            solidus_func,
            liquidus_func,
            mushy_zone_factors,
            condensed_rho_min,
            condensed_rho_scale,
            binodal_T_scale,
        )

    def _cmb_T(r, m):
        # T rule of the CMB point of the ICB readers on the profile (r, m) of this pass
        return _cmb_point_rule(
            core_temperature_arrays, _temperature_func, r, m, cmb_mass, _core_nabla, ramp_asked
        )

    # Adiabat blending state.
    _using_adiabat = False
    _adiabat_computed = False  # the gradient table was read for the T profile
    _adiabat_blend = 0.0
    _table_blend = 0.0  # the blend of the pass whose pressure built the T(P) table
    _pass_err = _table_err = math.inf  # mass error of the last pass, of the table's pass
    _ADIABAT_BLEND_STEP = 0.25
    # the internal adiabat makes T: accept only blend 1 on a table of a blend-1 pass
    ramp_asked = _adiabat_asked(
        config_params, layer_mixtures, temperature_function, temperature_arrays
    )
    seeded = adiabat_seed is not None
    if seeded:  # the first pass reads the adiabat of the seed structure at blend 1
        prev_radii, prev_pressure, prev_mass_enclosed = (adiabat_seed[k] for k in _SEED_KEYS)
        _using_adiabat, _adiabat_blend = True, 1.0
    _seed_table = seeded  # the T table of the next pass comes from the seed
    secant_tail = bool(config_params.get('_secant_tail', False))
    _secant_prev = None  # (radius, mass) of the last pass on a full-adiabat table
    _secant_err = None  # mass error of the pass whose radius came from a secant step

    def _adiabat(radii, pressure, mass_enclosed, top=None, icb=None):
        # 'adiabatic_from_cmb' anchors at the CMB and integrates outward, 'adiabatic' and a
        # given outer-node T ``top`` inward; ``icb`` replaces the inner-core mass
        return compute_adiabatic_temperature(
            radii,
            pressure,
            mass_enclosed,
            surface_temperature if top is None else top,
            cmb_mass,
            core_mantle_mass,
            layer_mixtures,
            material_dictionaries,
            interpolation_cache,
            solidus_func,
            liquidus_func,
            mushy_zone_factors,
            condensed_rho_min,
            condensed_rho_scale,
            binodal_T_scale,
            anchor='cmb'
            if top is None and temperature_mode == 'adiabatic_from_cmb'
            else 'surface',
            cmb_temperature=cmb_temperature,
            icb_mass=icb_mass if icb is None else icb,
        )

    def _top_shell(q, T_top, m):
        return _shell_adiabat(_adiabat, q, T_top, m)

    def _icb_misses(r, m, p, t):
        # (miss, bound) of the ICB tests: the superheat miss [K] of the liquid branch on an
        # adiabat, else the distance [kg] to the liquidus root; the adiabat ICB lag [kg]; and S
        tol = tolerance_outer * cmb_mass
        liquid = getattr(_temperature_func, 'liquid', None)
        if liquid is None:
            root, lag = icb_misses(
                m, p, t, cmb_mass, core_liq, icb_mass, icb_adiabat, _cmb_T(r, m)
            )
            return (root, tol), (lag, tol), None
        liquid_t = [_T_at(liquid, *x) for x in zip(r, p, m)]
        s, heat = icb_superheat(m, p, liquid_t, cmb_mass, core_liq, icb_mass, _cmb_T(r, m))
        lag = 0.0 if icb_adiabat is None else abs(icb_adiabat - icb_mass)
        return (heat, _ICB_SUPERHEAT_TOL), (lag, tol), s

    # For adiabatic mode, cap the initial center_temperature guess to
    # prevent the linear-T initial profile from being far above the
    # actual adiabat. A typical rocky planet adiabat at 1 M_earth has
    # T_center ~ 3 * T_surface. If center_temperature >> this, the
    # blend from linear to adiabat causes a huge density perturbation
    # that destabilizes convergence. This is conservative (adiabats
    # can be steeper for massive planets), so we use 5 * T_surface.
    if temperature_mode in ('adiabatic', 'adiabatic_from_cmb'):
        max_reasonable_T_center = max(5.0 * surface_temperature, 3000.0)
        if center_temperature > max_reasonable_T_center:
            center_temperature = max_reasonable_T_center
            logger.debug(
                'Adiabatic mode: capped center_temperature initial guess '
                'to %.0f K (5x surface or 3000 K).',
                center_temperature,
            )

    # Wall-clock timeout: bail out with best solution if solver takes
    # too long (prevents indefinite hangs with volatile-extended mantles).
    wall_timeout = config_params.get('wall_timeout', 300.0)  # seconds
    wall_start = time.time()

    # Outer-loop oscillation tracking (local to this call, not function-level).
    best_mass_error = float('inf')
    best_profiles = None
    best_blend = None  # the adiabat and table blends of the best pass
    earlier_best = None  # (mass error, profiles) of the best pass of the earlier blend steps
    oscillation_count = 0
    _prev_mass_error = None  # signed mass error of the previous outer pass
    stop_label = None  # 'timeout' (wall clock) or 'oscillation' once a loop stops early
    mass_limit = tolerance_outer  # the mass test behind converged_mass
    restore_best = False  # an outer stop returns the best pass
    rho_eos = None  # rho_EOS(P, T) at the nodes of the current pressure profile
    icb_adiabat = None  # the inner-core mass that the adiabat of the current pass took

    # Initialize arrays to safe defaults. These are overwritten on the
    # first outer iteration, but must exist in case the wall-clock timeout
    # fires at iteration 0 (before the arrays are assigned in the loop).
    radii = np.linspace(0, radius_guess, num_layers)
    density = np.zeros(num_layers)
    mass_enclosed = np.zeros(num_layers)
    gravity = np.zeros(num_layers)
    pressure = np.zeros(num_layers)
    temperatures = np.full(num_layers, surface_temperature)

    # Solve the interior structure
    for outer_iter in range(max_iterations_outer):
        # Reset per-iteration convergence flags (prevent stale True from
        # a previous outer iteration masking failure in the current one).
        converged_pressure = False
        converged_density = False
        icb_adiabat = None

        # Wall-clock timeout check
        if time.time() - wall_start > wall_timeout:
            logger.warning(
                'Wall-clock timeout (%.0fs) reached at outer iter %d. '
                'Returning best solution (mass error %.4f%%).',
                wall_timeout,
                outer_iter,
                best_mass_error * 100 if np.isfinite(best_mass_error) else float('inf'),
            )
            stop_label = 'timeout'
            if best_profiles is not None:
                converged_mass = best_mass_error < 3 * tolerance_outer
                mass_limit = 3 * tolerance_outer
                restore_best = True
            break

        radii = np.linspace(0, radius_guess, num_layers)
        rho_eos = None

        mass_enclosed = np.zeros(num_layers)
        gravity = np.zeros(num_layers)
        pressure = np.zeros(num_layers)

        # Density seeding: interpolate previous density onto current grid.
        # Only seed on the first outer iteration; subsequent iterations use
        # the Picard-updated density from the previous outer iteration.
        if (
            outer_iter == 0
            and initial_density is not None
            and initial_radii is not None
            and len(initial_density) > 1
            and np.any(initial_density > 0)
        ):
            # Linear interpolation onto new grid, clamped to [0, max_old]
            valid = initial_density > 0
            if np.sum(valid) > 1:
                density = np.interp(
                    radii,
                    initial_radii[valid],
                    initial_density[valid],
                    left=initial_density[valid][0],
                    right=0.0,
                )
                # Zero out shells beyond the old surface radius
                density[radii > initial_radii[valid][-1] * 1.05] = 0.0
                logger.info(
                    'Density seeded from previous solve: '
                    'rho_mean=%.0f kg/m^3, %d/%d shells seeded.',
                    np.mean(density[density > 0]),
                    np.sum(density > 0),
                    num_layers,
                )
            else:
                density = np.zeros(num_layers)
        else:
            density = np.zeros(num_layers)

        if temperature_function is not None:
            # External T(r,P) or T(r) profile (e.g. from SPIDER/Aragog in memory).
            # Skip internal mode dispatch and adiabat blending entirely.
            _temperature_func = temperature_function
        elif uses_Tdep:
            # Build the radial temperature profile. For 'adiabatic' and
            # 'adiabatic_from_cmb' this is the linear initial guess; the
            # actual adiabat is computed and blended in below once the
            # first outer iteration has converged. For 'isothermal',
            # 'linear', and 'prescribed' it is the final T(r) used by
            # the density solve. cmb_temperature is forwarded for the
            # 'adiabatic_from_cmb' anchor.
            _linear_tf = calculate_temperature_profile(
                radii,
                temperature_mode,
                surface_temperature,
                center_temperature,
                input_dir,
                temp_profile_file,
                cmb_temperature=cmb_temperature,
            )

            if _using_adiabat and prev_pressure is not None:
                # Bump blend toward full adiabat; the table is built on the previous pass
                _table_blend = _SEED_TABLE_BLEND if _seed_table else _adiabat_blend
                _table_err = math.inf if _seed_table else _pass_err
                _seed_table = False
                _adiabat_blend = min(1.0, _adiabat_blend + _ADIABAT_BLEND_STEP)
                logger.debug(
                    'Outer iter %d: adiabat blend = %.2f',
                    outer_iter,
                    _adiabat_blend,
                )

                # Recompute the adiabat on the previous pass's converged structure
                _adiabat_computed = True
                icb_adiabat = icb_mass
                adiabat_T = _adiabat(prev_radii, prev_pressure, prev_mass_enclosed)

                # T(P) tables of the previous pass: the Brent search reads the T of its own P,
                # not of a fixed radius (no low-P, high-T queries into PALEOS NaN gaps)
                def _table_t(lp, ts, low=False, _b=_adiabat_blend, _ltf=_linear_tf):
                    # T(r, P) of a T(P) table, blended with the linear guess below blend 1
                    t_adi = _table_lookup(lp, ts, low)

                    def t_of(r, P):
                        if _b >= 1.0:
                            return surface_temperature if P <= 0 else t_adi(P)
                        T_lin = _ltf(r)
                        return T_lin if P <= 0 else (1.0 - _b) * T_lin + _b * t_adi(P)

                    if _b >= 1.0:  # below it, T depends on r and P and the pass runs on numpy
                        t_of.axis = 'pressure'
                    return t_of

                def _layered(T):
                    # the mantle table, with .core the core table that the core nodes read and
                    # .full set on the full adiabat (blend 1)
                    mantle, core = _layer_tables(
                        prev_pressure,
                        T,
                        prev_mass_enclosed,
                        cmb_mass,
                        _top_shell,
                        temperature_mode == 'adiabatic_from_cmb',
                        core_mantle_mass if 'ice_layer' in layer_mixtures else None,
                    )
                    f = _table_t(*mantle)
                    f.full = _adiabat_blend >= 1.0
                    if core is not None:
                        f.core = _table_t(*core, low=True)
                    return f

                _temperature_func = _layered(adiabat_T)
                # T(r, P) of the outer-core liquid continued below the ICB to the centre
                if core_liq is not None:
                    liquid = _temperature_func
                    if icb_mass > 0.0:
                        liquid_T = _adiabat(
                            prev_radii, prev_pressure, prev_mass_enclosed, icb=0.0
                        )
                        liquid = _layered(liquid_T)
                        up = np.asarray(prev_mass_enclosed) > icb_mass  # 1 adiabat there
                        nodes = zip(prev_radii[up], prev_pressure[up], prev_mass_enclosed[up])
                        dev = [
                            abs(_T_at(liquid, *x) / _T_at(_temperature_func, *x) - 1)
                            for x in nodes
                        ]
                        dev = float(np.max(dev, initial=0.0))  # NaN stays NaN
                        logger.debug(
                            'Liquid branch above the ICB: relative difference %.3g', dev
                        )
                        if not dev <= _LIQUID_BRANCH_RTOL:
                            raise RuntimeError(
                                f'the liquid branch differs from the T table above the ICB by '
                                f'{dev:.3g} (relative); both take one adiabat there'
                            )
                    _temperature_func.liquid = liquid

                # Pre-compute temperatures array for the density update loop
                # (uses the converged pressure from the previous iteration)
                temperatures = _node_T(radii, prev_pressure, prev_mass_enclosed)
            else:

                def _temperature_func(r, P, _tf=_linear_tf):
                    return _tf(r)

                _temperature_func.axis = 'radius'
                temperatures = _linear_tf(radii)
        else:
            # T-independent EOS path: density does not depend on T, so the
            # solver does not need a _temperature_func. We still emit T(r)
            # in the output, honouring the configured temperature_mode so
            # the user sees the requested profile rather than a hardcoded
            # 300 K placeholder. Adiabatic modes fall back to the linear
            # initial guess returned by calculate_temperature_profile, since
            # there is no T-dependent EOS to integrate an adiabat against.
            _temperature_func = None
            _output_tf = calculate_temperature_profile(
                radii,
                temperature_mode,
                surface_temperature,
                center_temperature,
                input_dir,
                temp_profile_file,
                cmb_temperature=cmb_temperature,
            )
            temperatures = np.asarray(_output_tf(radii), dtype=float)

        if core_liq is not None and prev_pressure is not None:
            t_of = getattr(_temperature_func, 'liquid', _temperature_func)
            t_prev = (
                _node_T(prev_radii, prev_pressure, prev_mass_enclosed)
                if core_temperature_arrays is not None
                else [
                    _T_at(t_of, *x) for x in zip(prev_radii, prev_pressure, prev_mass_enclosed)
                ]
            )
            m23 = hasattr(_temperature_func, 'liquid')  # the root mass of the superheat test
            icb_mass = icb_from_profile(
                prev_mass_enclosed,
                prev_pressure,
                t_prev,
                cmb_mass,
                core_liq,
                m23=m23,
                cmb_point_rule=_cmb_T(prev_radii, prev_mass_enclosed),
            )[0]
        pressure[0] = earth_center_pressure

        # A pass that blends T(r) with the adiabat T(P) has no 1-D table for the JAX path.
        pass_on_jax = use_jax and getattr(_temperature_func, 'full', True)

        # Adaptive Picard blending: start at 0.5, reduce if mass oscillates
        _picard_alpha = 0.5
        _prev_brent_solution = None  # Persist Brent bracket across outer iterations
        _frozen_sigma = {}  # Reserved for suppression-weight freezing

        # Inner-loop density oscillation tracking
        _inner_alpha = 0.5  # Separate damping for density Picard
        _inner_prev_diff = None  # Previous density change direction
        _inner_osc_count = 0  # Consecutive oscillation count
        _inner_best_diff = float('inf')
        _inner_best_density = None
        # Stuck-bail counter: how many inner iters since the best
        # max-residual last improved by at least _STUCK_REL_IMPROVE
        # (5%). On hot fully-molten profiles the existing 15-oscillation
        # early-bail at line ~1156 doesn't fire because best_diff stays
        # > 0.1, AND a strict "any improvement" stuck counter doesn't
        # work either because Picard makes slow incremental progress
        # (each iter trims best_diff by < 1%). The relative-improvement
        # criterion counts a marginal step toward best_diff as "stuck"
        # so the outer mass-radius loop can iterate to recover.
        _inner_stuck_count = 0
        _inner_last_breakthrough_diff = float('inf')
        _STUCK_BAIL_LIMIT = 15
        _STUCK_REL_IMPROVE = 0.05  # need 5% drop to reset counter

        # Anderson acceleration history (only used when use_anderson=True).
        # Cleared on (a) shape change (n_valid changes between iters) and
        # (b) inner-loop oscillation (signals that current residual landscape
        # is not locally linear; damped Picard is safer until things settle).
        _anderson_x_hist = []
        _anderson_f_hist = []

        for inner_iter in range(max_iterations_inner):
            # Wall-clock timeout check (inner loop)
            if time.time() - wall_start > wall_timeout:
                stop_label = 'timeout'
                if _inner_best_density is not None:
                    density[:] = _inner_best_density
                    converged_density = _inner_best_diff < max(100 * tolerance_inner, 0.1)
                logger.warning(
                    'Wall-clock timeout in inner loop (outer=%d, inner=%d).',
                    outer_iter,
                    inner_iter,
                )
                break

            old_density = density.copy()

            # Central pressure estimate: use cached hint if available,
            # otherwise fall back to scaling law
            if p_center_hint is not None and p_center_hint > 0:
                pressure_guess = p_center_hint
            else:
                pressure_guess = (
                    earth_center_pressure
                    * (planet_mass / earth_mass) ** 2
                    * (radius_guess / earth_radius) ** (-4)
                )
            # Cap the central pressure guess for WolfBower2018 (1 TPa table)
            # but not for RTPress100TPa (100 TPa melt table)
            uses_WB2018 = 'WolfBower2018:MgSiO3' in all_comps
            if uses_WB2018:
                pressure_guess = min(pressure_guess, max_center_pressure_guess)

            # Mutable state to capture the last ODE solution from inside
            # the residual function (brentq doesn't return intermediate
            # results, only the root)
            _state = {'mass_enclosed': None, 'gravity': None, 'pressure': None, 'n_evals': 0}
            _evals = {}  # f(P_c) [Pa] of each evaluated central pressure of this solve

            def _pressure_residual(p_center):
                """Surface pressure residual f(P_c) = P_surface(P_c) - P_target.

                When the ODE integration terminates early (pressure hit zero
                before reaching the planet surface), P_center is too low and
                the residual is negative.
                """
                y0 = [0, 0, p_center]
                m, g, p = solve_structure(
                    layer_mixtures,
                    cmb_mass,
                    core_mantle_mass,
                    radii,
                    adaptive_radial_fraction,
                    relative_tolerance,
                    absolute_tolerance,
                    maximum_step,
                    material_dictionaries,
                    interpolation_cache,
                    y0,
                    solidus_func,
                    liquidus_func,
                    _temperature_func,
                    mushy_zone_factors,
                    condensed_rho_min,
                    condensed_rho_scale,
                    binodal_T_scale,
                    use_jax=pass_on_jax,
                    temperature_arrays=temperature_arrays,
                    core_temperature_arrays=core_temperature_arrays,
                    volatile_profile=volatile_profile,
                    surface_pressure=target_surface_pressure,
                    icb_mass=icb_mass,
                )
                if config_params.get('debug_profile_dir') and logger.isEnabledFor(
                    logging.DEBUG
                ):
                    create_pressure_density_files(
                        outer_iter,
                        inner_iter,
                        _state['n_evals'],
                        radii,
                        p,
                        density,
                        config_params['debug_profile_dir'],
                    )
                _require_finite(
                    radii,
                    (m, g, p),
                    f'solve at P_c = {p_center:.3e} Pa not finite',
                    outer_iter,
                    inner_iter,
                )
                _state['mass_enclosed'] = m
                _state['gravity'] = g
                _state['pressure'] = p
                _state['n_evals'] += 1

                # Early termination: pressure reached zero before the
                # surface (padded with zeros) → P_center is too low
                f = -target_surface_pressure if p[-1] <= 0 else p[-1] - target_surface_pressure
                _evals[float(p_center)] = f
                return f

            # Bracket: use previous solution to narrow the search.
            # If the narrow bracket from the previous solve does not
            # straddle the root (e.g. when Aragog hands a hot-shifted T(r)
            # that pushes the new root outside [0.5, 2.0] x P_prev),
            # widen progressively before falling back. Each widened
            # attempt costs one extra _pressure_residual call (= one
            # solve_structure).
            if _prev_brent_solution is not None and _prev_brent_solution > 0:
                bracket_attempts = [
                    (max(1e6, 0.5 * _prev_brent_solution), 2.0 * _prev_brent_solution),
                    (max(1e6, 0.1 * _prev_brent_solution), 10.0 * _prev_brent_solution),
                    (max(1e6, 0.01 * _prev_brent_solution), 100.0 * _prev_brent_solution),
                ]
            else:
                bracket_attempts = [
                    (max(1e6, 0.1 * pressure_guess), 10.0 * pressure_guess),
                    (max(1e6, 0.01 * pressure_guess), 100.0 * pressure_guess),
                ]
            if uses_WB2018:
                bracket_attempts = [
                    (lo, min(hi, max_center_pressure_guess)) for lo, hi in bracket_attempts
                ]

            try:
                # Pre-validate that the bracket straddles the root.
                # This gives a clearer error than brentq's generic ValueError,
                # and the except handler below gracefully falls back to the
                # last evaluated solution.
                p_low = p_high = None
                for _bi, (_pl, _ph) in enumerate(bracket_attempts):
                    _fl = _pressure_residual(_pl)
                    _fh = _pressure_residual(_ph)
                    if _fl * _fh <= 0:
                        p_low, p_high = _pl, _ph
                        if (
                            _bi > 0
                        ):  # pragma: no cover - bracket widening succeeded after first attempt; defensive
                            logger.debug(
                                'Bracket widened to [%.2e, %.2e] Pa on attempt %d',
                                _pl,
                                _ph,
                                _bi + 1,
                            )
                        break
                if p_low is None:  # pragma: no cover - bracket widening exhausted; defensive
                    _last_pl, _last_ph = bracket_attempts[-1]
                    raise ValueError(
                        f'Brent bracket does not straddle the root after '
                        f'{len(bracket_attempts)} widening attempts: '
                        f'final f({_last_pl:.2e})={_fl:.2e}, '
                        f'f({_last_ph:.2e})={_fh:.2e}.'
                    )
                p_solution, root_info = brentq(
                    _pressure_residual,
                    p_low,
                    p_high,
                    xtol=1e6,
                    rtol=1e-10,
                    maxiter=max_iterations_pressure,
                    full_output=True,
                )
                p_solution, root_info = _refine_pressure_root(
                    p_solution,
                    root_info,
                    _evals,
                    _pressure_residual,
                    target_surface_pressure,
                    max_iterations_pressure,
                )
                _prev_brent_solution = p_solution  # Persist for next iteration
                # Re-run solve_structure at the exact root to get clean profiles
                # (brentq may have evaluated _state at a slightly different P)
                y0_root = [0, 0, p_solution]
                mass_enclosed, gravity, pressure = solve_structure(
                    layer_mixtures,
                    cmb_mass,
                    core_mantle_mass,
                    radii,
                    adaptive_radial_fraction,
                    relative_tolerance,
                    absolute_tolerance,
                    maximum_step,
                    material_dictionaries,
                    interpolation_cache,
                    y0_root,
                    solidus_func,
                    liquidus_func,
                    _temperature_func,
                    mushy_zone_factors,
                    condensed_rho_min,
                    condensed_rho_scale,
                    binodal_T_scale,
                    use_jax=pass_on_jax,
                    temperature_arrays=temperature_arrays,
                    core_temperature_arrays=core_temperature_arrays,
                    volatile_profile=volatile_profile,
                    surface_pressure=target_surface_pressure,
                    icb_mass=icb_mass,
                )
                _require_finite(
                    radii,
                    (mass_enclosed, gravity, pressure),
                    f'solve at the Brent root P_c = {p_solution:.3e} Pa not finite',
                    outer_iter,
                    inner_iter,
                )

                surface_residual = abs(pressure[-1] - target_surface_pressure)
                # Allow zero pressure at the surface: the terminal event
                # pads truncated points with P=0, so check >= 0
                if (
                    root_info.converged
                    and surface_residual < pressure_tolerance
                    and np.min(pressure) >= 0
                ):
                    converged_pressure = True
                    logger.debug(
                        'Surface pressure converged after %d evaluations (Brent method).',
                        root_info.function_calls,
                    )
                else:  # pragma: no cover - Brent non-convergence diagnostic; defensive
                    converged_pressure = False
                    logger.debug(
                        'Brent method: converged=%s, residual=%.2e Pa, min_P=%.2e Pa.',
                        root_info.converged,
                        surface_residual,
                        np.min(pressure),
                    )
            except ValueError:  # pragma: no cover - bracket-invalid recovery; defensive
                # f(p_low) and f(p_high) have the same sign: bracket invalid.
                # Use the last evaluated solution if available.
                logger.debug(
                    'Could not bracket pressure root in [%.2e, %.2e] Pa.',
                    p_low,
                    p_high,
                )
                if _state['mass_enclosed'] is not None:
                    mass_enclosed = _state['mass_enclosed']
                    gravity = _state['gravity']
                    pressure = _state['pressure']
                else:
                    logger.debug(
                        'No valid ODE solutions obtained during bracket search. '
                        'Keeping previous profiles.'
                    )
                converged_pressure = False

            # Update density grid using vectorized EOS lookups.
            # Partition shells by layer (all shells in a layer share one EOS),
            # then batch-call calculate_mixed_density_batch per layer.
            n_valid = min(num_layers, len(mass_enclosed))
            new_density = np.full(num_layers, np.nan)

            # Zero-pressure shells get zero density
            p_valid = pressure[:n_valid] > 0

            # Compute temperatures for valid shells
            if _temperature_func is not None:
                valid = np.flatnonzero(p_valid)
                T_arr = _node_T(radii[valid], pressure[valid], mass_enclosed[valid])
            else:
                T_arr = np.full(int(np.sum(p_valid)), 300.0)

            # Partition shells by layer using mass boundaries
            valid_indices = np.where(p_valid[:n_valid])[0]
            m_valid = mass_enclosed[valid_indices]
            rtol = 1e-12
            in_core = m_valid < cmb_mass * (1.0 - rtol)
            in_ice = ('ice_layer' in layer_mixtures) & (
                m_valid >= core_mantle_mass * (1.0 - rtol)
            )
            in_mantle = ~in_core & ~in_ice
            in_inner = in_core & two_layer & (m_valid < icb_mass * (1.0 - rtol))
            in_core = in_core & ~in_inner

            for layer_name, mask in [
                ('inner_core', in_inner),
                ('core', in_core),
                ('mantle', in_mantle),
                ('ice_layer', in_ice),
            ]:
                if not np.any(mask) or layer_name not in layer_mixtures:
                    continue
                idx = valid_indices[mask]
                mix = layer_mixtures[layer_name]
                T_batch = (
                    T_arr[np.where(mask)[0]]
                    if len(T_arr) == len(valid_indices)
                    else T_arr[mask]
                )
                # Phi-aware blend only applies inside the mantle.
                vp_for_batch = volatile_profile if layer_name == 'mantle' else None
                rho_batch = calculate_mixed_density_batch(
                    pressure[idx],
                    T_batch,
                    mix,
                    material_dictionaries,
                    solidus_func,
                    liquidus_func,
                    interpolation_cache,
                    mushy_zone_factors,
                    condensed_rho_min,
                    condensed_rho_scale,
                    binodal_T_scale,
                    volatile_profile=vp_for_batch,
                )
                new_density[idx] = rho_batch

            # A non-finite density at a node with P > 0 is an EOS failure the solve stepped over.
            bad = p_valid & ~np.isfinite(new_density[:n_valid])
            if bad.any():
                i = int(np.argmax(bad))
                raise StructureSolveError(
                    f'Structure solve failed at R = {radii[-1]:.6e} m (outer iteration '
                    f'{outer_iter}, inner {inner_iter}): density not finite at r = '
                    f'{radii[i]:.4e} m, P = {pressure[i]:.3e} Pa.'
                )
            new_density[:n_valid][~p_valid] = 0.0
            rho_eos = new_density

            # Adaptive Picard blend: use inner-loop alpha for density damping
            alpha = min(_picard_alpha, _inner_alpha)

            # Anderson acceleration attempt (opt-in via use_anderson).
            # Residual f_k = g(x_k) - x_k = new_density - old_density.
            # Clear history on shape change (n_valid differs from last iter).
            x_next_anderson = None
            if use_anderson:  # pragma: no cover - exercised only by slow-tier TestFullSolveAnderson; _anderson_mix helper itself is covered by unit tests in TestAndersonMixHelper
                if _anderson_x_hist and len(_anderson_x_hist[-1]) != n_valid:
                    _anderson_x_hist.clear()
                    _anderson_f_hist.clear()
                f_k = new_density[:n_valid] - old_density[:n_valid]
                x_next_anderson = _anderson_mix(
                    _anderson_x_hist,
                    _anderson_f_hist,
                    old_density[:n_valid],
                    f_k,
                    m_max=anderson_m_max,
                    beta=1.0,
                )
                _anderson_x_hist.append(old_density[:n_valid].copy())
                _anderson_f_hist.append(f_k.copy())
                if len(_anderson_x_hist) > anderson_m_max:
                    _anderson_x_hist.pop(0)
                    _anderson_f_hist.pop(0)

            if x_next_anderson is not None:
                density[:n_valid] = x_next_anderson
            else:
                density[:n_valid] = (
                    alpha * new_density[:n_valid] + (1.0 - alpha) * old_density[:n_valid]
                )

            # Check density convergence
            relative_diff_inner = _inner_density_diff(density, old_density, pressure)

            # Inner-loop oscillation detection: track mean density change direction
            mean_change = np.mean(density[:n_valid] - old_density[:n_valid])
            if _inner_prev_diff is not None and mean_change * _inner_prev_diff < 0:
                _inner_osc_count += 1
                _inner_alpha = max(0.1, _inner_alpha * 0.6)
                if _inner_osc_count % 5 == 0:
                    logger.debug(
                        'Inner iter %d: density oscillation #%d, alpha=%.2f, diff=%.2e',
                        inner_iter,
                        _inner_osc_count,
                        _inner_alpha,
                        relative_diff_inner,
                    )
                # Oscillation = local residual landscape not well-approximated
                # by the affine model Anderson assumes. Drop history and let
                # damped Picard take over until things settle.
                if use_anderson:
                    _anderson_x_hist.clear()
                    _anderson_f_hist.clear()
            else:
                _inner_osc_count = max(0, _inner_osc_count - 1)
                _inner_alpha = min(0.5, _inner_alpha * 1.05)
            _inner_prev_diff = mean_change

            # Track best density for bailout. Reset stuck counter only
            # on a "breakthrough" improvement (5% relative drop from the
            # last breakthrough). Marginal trim improvements still update
            # best_diff but do NOT reset the stuck counter — this is what
            # lets the bail fire on hot profiles where Picard slowly
            # creeps toward 0.1 over 100 iters but never breaks through.
            if relative_diff_inner < _inner_best_diff:
                _inner_best_diff = relative_diff_inner
                _inner_best_density = density.copy()
            if relative_diff_inner < (1.0 - _STUCK_REL_IMPROVE) * _inner_last_breakthrough_diff:
                _inner_last_breakthrough_diff = relative_diff_inner
                _inner_stuck_count = 0
            else:
                _inner_stuck_count += 1

            if relative_diff_inner < tolerance_inner:
                logger.debug(
                    'Inner loop converged after %d iterations.',
                    inner_iter + 1,
                )
                converged_density = True
                break

            # Stuck-bail: no improvement in best max-residual for too
            # many iters. Hot fully-molten T(r) profiles (early CHILI
            # coupled iters) drive Picard into a state where best_diff
            # plateaus above 0.1 (so the oscillation-bail below cannot
            # fire) and the loop runs all 100 inner iters per outer.
            # Bailing after no improvement saves the bulk of the wall.
            if _inner_stuck_count >= _STUCK_BAIL_LIMIT and _inner_best_density is not None:
                logger.debug(
                    'Inner loop: stuck-bail after %d iters w/o improvement '
                    '(best diff=%.2e, target=%.2e). Outer loop will iterate.',
                    _inner_stuck_count,
                    _inner_best_diff,
                    tolerance_inner,
                )
                density[:] = _inner_best_density
                converged_density = _inner_best_diff < max(100 * tolerance_inner, 0.1)
                break

            # Bailout: after many oscillations, accept best density.
            # Use absolute floor (0.1) so volatile-extended mantles with external
            # T(r) profiles (from Aragog coupling) can still converge. The outer
            # mass loop corrects residual density error; density self-consistency
            # improves across outer iterations.
            osc_threshold = max(10 * tolerance_inner, 0.1)
            if _inner_osc_count >= 15 and _inner_best_diff < osc_threshold:
                logger.info(
                    'Inner loop: accepting best density after %d oscillations '
                    '(best diff=%.2e, target=%.2e)',
                    _inner_osc_count,
                    _inner_best_diff,
                    tolerance_inner,
                )
                density[:] = _inner_best_density
                converged_density = True
                break

            if (
                inner_iter == max_iterations_inner - 1
            ):  # pragma: no cover - inner max-iter recovery; defensive
                # Absolute floor (0.1) ensures retry with external T(r) profiles
                # (volatile mantles from Aragog coupling) doesn't reject workable
                # solutions. The outer mass loop handles residual density error.
                maxiter_threshold = max(100 * tolerance_inner, 0.1)
                if _inner_best_diff < maxiter_threshold and _inner_best_density is not None:
                    logger.info(
                        'Inner loop: max iterations, using best density '
                        '(diff=%.2e, target=%.2e)',
                        _inner_best_diff,
                        tolerance_inner,
                    )
                    density[:] = _inner_best_density
                    converged_density = True
                else:
                    logger.warning(
                        'Maximum inner iterations (%d) reached. '
                        'Best density diff=%.2e, threshold=%.2e. '
                        'Density not converged.',
                        max_iterations_inner,
                        _inner_best_diff,
                        maxiter_threshold,
                    )

        # Recompute the temperatures array from the converged pressure profile
        # so model_results['temperature'] reflects actual T(P), not the pre-Brent estimate.
        if _temperature_func is not None:
            temperatures = _node_T(radii, pressure, mass_enclosed)

        # Save converged profiles for the next outer iteration's adiabat
        prev_radii = radii.copy()
        prev_pressure = np.asarray(pressure).copy()
        prev_mass_enclosed = np.asarray(mass_enclosed).copy()

        # Update radius guess with damped scaling to prevent oscillation.
        # The cube-root scaling is correct in direction but can overshoot
        # wildly when calculated_mass << planet_mass, catapulting radius
        # to unphysical values and trapping the solver in a cycle.
        calculated_mass = mass_enclosed[-1]
        if calculated_mass <= 0 or not np.isfinite(
            calculated_mass
        ):  # pragma: no cover - non-finite calculated mass; defensive
            radius_guess *= 0.8
            logger.debug(
                'Outer iter %d: calculated_mass=%.2e, shrinking radius_guess to %.0f m.',
                outer_iter,
                calculated_mass,
                radius_guess,
            )
        else:
            scale = (planet_mass / calculated_mass) ** (1.0 / 3.0)
            scale = max(0.5, min(scale, 2.0))
            R_pass, err = radius_guess, abs(calculated_mass - planet_mass) / planet_mass
            full_table = ramp_asked and min(_adiabat_blend, _table_blend) >= 1.0
            if _secant_err is not None and err >= _secant_err:
                secant_tail = False  # a secant step that did not shrink the error ends the tail
            _secant_err = None
            R_cube = radius_guess = R_pass * scale
            if (
                full_table
                and secant_tail
                and _secant_prev
                and err > _SECANT_FLOOR * tolerance_outer
            ):
                radius_guess = _secant_radius(
                    R_pass, calculated_mass, *_secant_prev, planet_mass, R_cube
                )
                _secant_err = err if radius_guess != R_cube else None  # a fallback arms nothing
            _secant_prev = (R_pass, calculated_mass) if full_table else None
            if not (np.isfinite(radius_guess) and radius_guess > 0):
                raise StructureSolveError(
                    f'outer iteration {outer_iter}: radius guess {radius_guess} m is not a '
                    'finite positive radius'
                )

        relative_diff_outer_mass = np.abs((calculated_mass - planet_mass) / planet_mass)
        _pass_err = float(relative_diff_outer_mass)

        # Adaptive Picard alpha: detect mass oscillation
        mass_error_signed = (calculated_mass - planet_mass) / planet_mass
        if _prev_mass_error is not None:
            if mass_error_signed * _prev_mass_error < 0:
                _picard_alpha = max(0.2, _picard_alpha * 0.7)
                logger.debug(
                    'Outer iter %d: mass oscillation detected, reducing Picard alpha to %.2f',
                    outer_iter,
                    _picard_alpha,
                )
            elif relative_diff_outer_mass < abs(_prev_mass_error):
                _picard_alpha = min(0.7, _picard_alpha * 1.1)

        # The best pass: the smallest error on the newest blend step. A pass without a
        # pressure solve never counts; the older best stays until a new-step pass has one.
        if rho_eos is not None and (
            relative_diff_outer_mass < best_mass_error
            or (_adiabat_blend, _table_blend) != best_blend
        ):
            if (_adiabat_blend, _table_blend) != best_blend and best_profiles is not None:
                if earlier_best is None or best_mass_error < earlier_best[0]:
                    earlier_best = (best_mass_error, best_profiles)
            best_mass_error = relative_diff_outer_mass
            best_blend = (_adiabat_blend, _table_blend)
            best_profiles = {
                'radii': radii.copy(),
                'density': density.copy(),
                'gravity': np.asarray(gravity).copy() if gravity is not None else None,
                'pressure': np.asarray(pressure).copy(),
                'mass_enclosed': np.asarray(mass_enclosed).copy(),
                'temperatures': temperatures.copy() if temperatures is not None else None,
                'rho_eos': rho_eos,
                'converged_density': converged_density,
                'converged_pressure': converged_pressure,
                'adiabat_computed': _adiabat_computed,
                'adiabat_blend': _adiabat_blend,
                'icb_mass': icb_mass,
                'icb_adiabat': icb_adiabat,
                'temperature_func': _temperature_func,
                'adiabat_table_blend': _table_blend,
            }
            oscillation_count = 0
        elif (
            _prev_mass_error is not None
            and mass_error_signed * _prev_mass_error < 0
            and abs(mass_error_signed) >= 0.99 * abs(_prev_mass_error)
        ):  # a sign change that shrinks the error by more than 1 % is progress, not a stall
            oscillation_count += 1
        _prev_mass_error = mass_error_signed

        # The internal adiabat blend is below 1: both stops wait for the end of the ramp
        ramp_incomplete = ramp_asked and min(_adiabat_blend, _table_blend) < 1.0
        # Bailout: if oscillating for 10+ iterations, accept best solution
        if (
            oscillation_count >= 10
            and best_mass_error < min(3 * tolerance_outer, _TIMEOUT_ACCEPT_MASS_ERR)
            and not ramp_incomplete
            and stop_label is None  # a pass the clock cut ends at the next clock check
        ):
            logger.warning(
                'Accepting best solution after %d oscillations (mass error %.4f%%, '
                'target %.4f%%)',
                oscillation_count,
                best_mass_error * 100,
                tolerance_outer * 100,
            )
            restore_best = True
            converged_mass = True
            mass_limit = 3 * tolerance_outer
            stop_label = 'oscillation'
            break

        # Reset frozen sigma for next outer iteration
        _frozen_sigma = {}

        # MASS CONVERGENCE CHECK
        # When temperature_mode='adiabatic' and the EOS is T-dependent, the
        # mass converging with linear-T triggers the adiabat blend ramp:
        # _adiabat_blend goes 0 -> 0.25 -> 0.5 -> 0.75 -> 1.0 over four
        # successive outer iterations, each recomputing the structure with
        # progressively more adiabat in the T-func. This prevents the
        # T-dependent density field from diverging when switching abruptly
        # from linear to adiabat T.
        # The ramp applies only when the internal adiabat machinery built
        # the T profile: an external temperature_function bypasses the
        # blend entirely (see the external branch in the T-profile setup),
        # so with a callable supplied the blend never reaches 1.0 and the
        # ramp branch would consume every outer iteration without doing
        # work, leaving converged_mass unset on a mass-converged outer.
        # For T-INDEPENDENT EOS (Seager+2007, Analytic, Vinet) the density
        # does not depend on T at all, so the blend ramp does no useful
        # work; the recomputed structure is identical at every blend step.
        # Skip the ramp in that case and break immediately on mass
        # convergence; the T output for T-independent EOS in adiabatic mode
        # falls back to the linear profile (see the T-independent branch
        # around the _temperature_func construction).
        if ramp_incomplete and relative_diff_outer_mass < max(
            _ADIABAT_RAMP_TRIGGER, tolerance_outer
        ):
            if not _using_adiabat:
                _using_adiabat = True
                logger.log(
                    progress,
                    f'Outer iter {outer_iter}: mass converged with linear T, '
                    f'activating adiabat blend.',
                )
            continue  # the blend ramps up over the next passes
        icb_moving = core_liq is not None and any(
            d > b for d, b in _icb_misses(radii, mass_enclosed, pressure, temperatures)[:2]
        )
        table_settled = not _adiabat_computed or _table_err < tolerance_outer
        if relative_diff_outer_mass < tolerance_outer and not icb_moving and table_settled:
            logger.log(
                progress,
                f'Outer loop (total mass) converged after {outer_iter + 1} iterations.',
            )
            converged_mass = True
            break

        if outer_iter == max_iterations_outer - 1:
            logger.debug(
                'Maximum outer iterations (%d) reached. Total mass may not be fully converged.',
                max_iterations_outer,
            )

    def _best_pass():
        # the inner core and T profile of that pass
        nonlocal icb_mass, icb_adiabat, _temperature_func
        icb_mass, icb_adiabat, _temperature_func = (
            best_profiles['icb_mass'],
            best_profiles['icb_adiabat'],
            best_profiles['temperature_func'],
        )
        # fresh copies: the saved profiles can be read-only views of JAX buffers
        T = best_profiles['temperatures']
        return (
            *(np.array(best_profiles[k]) for k in ('radii', 'density', 'gravity', 'pressure')),
            np.array(best_profiles['mass_enclosed']),
            *(best_profiles[k] for k in ('rho_eos', 'converged_density', 'converged_pressure')),
            best_profiles['adiabat_computed'],
            best_profiles['adiabat_blend'],
            best_profiles['adiabat_table_blend'],
            temperatures if T is None else np.array(T),
        )

    # When no accept test below takes the newest best pass, a better earlier pass replaces it if
    # the stop returns it: a restore or a clock stop does, an iteration cap only by the 3 % test.
    newest_ok = best_mass_error < _TIMEOUT_ACCEPT_MASS_ERR or (
        converged_mass
        and best_profiles is not None
        and (
            best_mass_error < tolerance_outer
            or (best_profiles['converged_density'] and best_profiles['converged_pressure'])
        )
    )
    if (
        earlier_best is not None
        and not newest_ok
        and earlier_best[0] < best_mass_error
        and (
            restore_best
            or stop_label == 'timeout'
            or earlier_best[0] < _TIMEOUT_ACCEPT_MASS_ERR
        )
    ):
        logger.warning(
            'No pass of adiabat blend %.2f on a table of blend %.2f passes an accept test of '
            'this stop (mass error %.4f%%); returning the best pass of blend %.2f on a table '
            'of blend %.2f (mass error %.4f%%).',
            *best_blend,
            best_mass_error * 100,
            earlier_best[1]['adiabat_blend'],
            earlier_best[1]['adiabat_table_blend'],
            earlier_best[0] * 100,
        )
        best_mass_error, best_profiles = earlier_best
        if stop_label == 'timeout':
            converged_mass = best_mass_error < 3 * tolerance_outer
            restore_best = True

    # An outer stop returns the best pass, so the accept tests read that pass.
    restored = restore_best and best_profiles is not None
    if restored:
        (
            radii, density, gravity, pressure, mass_enclosed, rho_eos,
            converged_density, converged_pressure, _adiabat_computed, _adiabat_blend,
            _table_blend, temperatures,
        ) = _best_pass()  # fmt: skip

    accepted_on = accept_mass_limit = None
    if converged_mass and converged_density and converged_pressure:
        converged = True
        accepted_on, accept_mass_limit = stop_label or 'strict', mass_limit
    elif converged_mass and best_mass_error < tolerance_outer:
        # Density/pressure Picard can stall on EOS table noise (e.g. PALEOS at high
        # T) while the integrated mass and radius are within tolerance.
        logger.info(
            'Accepting solution: mass converged (%.4f%%), '
            'density_converged=%s, pressure_converged=%s.',
            best_mass_error * 100,
            converged_density,
            converged_pressure,
        )
        converged = True
        accepted_on, accept_mass_limit = stop_label or 'mass_only', tolerance_outer
    elif best_mass_error < _TIMEOUT_ACCEPT_MASS_ERR and best_profiles is not None:
        # Wall clock or iteration cap within the loose-accept ceiling: the radius is
        # within 1 % and the caller's outer mass-radius loop corrects the residual.
        converged = True
        converged_mass = True
        restore_best = True  # return the pass that the test read
        accepted_on, accept_mass_limit = stop_label or 'max_iter', _TIMEOUT_ACCEPT_MASS_ERR
        blends = best_profiles['adiabat_blend'], best_profiles['adiabat_table_blend']
        short = ramp_asked and min(blends) < 1.0  # refused below
        trial = config_params.get('_newton_probe')  # _newton_verdict warns for the returned one
        _log_loose_accept(
            logging.DEBUG if short or trial else logging.WARNING,
            accepted_on,
            best_mass_error,
            accept_mass_limit,
            dict(converged_density=converged_density, converged_pressure=converged_pressure),
        )

    # A max_iter accept, or an accepted cut before the first pressure solve of the last pass,
    # also returns the best pass; an unaccepted cut returns the cut pass, so a retry starts from
    # its radius.
    if (
        not restored
        and best_profiles is not None
        and (restore_best or (rho_eos is None and converged))
    ):
        (
            radii, density, gravity, pressure, mass_enclosed, rho_eos,
            converged_density, converged_pressure, _adiabat_computed, _adiabat_blend,
            _table_blend, temperatures,
        ) = _best_pass()  # fmt: skip

    if converged and ramp_asked and min(_adiabat_blend, _table_blend) < 1.0:
        logger.log(
            logging.DEBUG if config_params.get('_newton_probe') else logging.WARNING,
            'No accept of a pass at adiabat blend %.2f on a table of blend %.2f: '
            'temperature_mode=%r asks for the full adiabat; the solve returns with '
            'converged=False.',
            _adiabat_blend,
            _table_blend,
            temperature_mode,
        )
        converged, converged_mass, accepted_on, accept_mass_limit = _REFUSED.values()
    icb_converged, superheat = True, None  # the ICB tests of the returned pass
    if core_liq is not None and np.all(np.isfinite(pressure)) and pressure[0] > 0:
        (miss, bound), (lag, tol), superheat = _icb_misses(
            radii, mass_enclosed, pressure, temperatures
        )
        icb_converged = miss <= bound and lag <= tol
        _check_full_adiabat_accept(converged, ramp_asked, _temperature_func)
        if converged and not icb_converged:  # an accept path that skipped the ICB test
            logger.warning(
                'Not converged: the inner-core boundary misses %s%s (accepted_on=%s).',
                f'the liquidus of its liquid by {miss:.3g} K'
                if superheat is not None
                else f'the liquidus root of the returned profile by {miss / cmb_mass:.3g} of '
                'the core mass',
                f' and lies {lag / cmb_mass:.3g} off the ICB of its adiabat'
                if lag > tol
                else '',
                accepted_on,
            )
            converged, converged_mass, accepted_on, accept_mass_limit = _REFUSED.values()

    # Return rho_EOS(P, T) at the returned nodes, not the damped Picard iterate.
    density_from_eos = rho_eos is not None
    if density_from_eos:
        density = rho_eos.copy()

    end_time = time.time()
    total_time = end_time - start_time

    pressure = np.asarray(pressure)
    pad = pressure <= 0  # padded nodes past a surface stop
    density[pad] = 0.0
    if density_from_eos and pad.any():
        temperatures = np.asarray(temperatures, dtype=float)
        k = int(np.argmax(pad))
        m_stop = float(mass_enclosed[k])
        eos_args = (
            material_dictionaries,
            solidus_func,
            liquidus_func,
            interpolation_cache,
            mushy_zone_factors,
            condensed_rho_min,
            condensed_rho_scale,
            binodal_T_scale,
        )
        # a CMB-anchored adiabat at blend 1: continued to the target surface pressure
        if (
            k > 0
            and _adiabat_computed
            and _adiabat_blend >= 1.0
            and temperature_mode == 'adiabatic_from_cmb'
        ):
            temperatures[pad] = _adiabat_to_surface(
                float(pressure[k - 1]),
                temperatures[k - 1],
                target_surface_pressure,
                get_layer_mixture(m_stop, cmb_mass, core_mantle_mass, layer_mixtures),
                eos_args,
            )
        density[pad] = _surface_density(
            temperatures[pad],
            m_stop,
            target_surface_pressure,
            cmb_mass,
            core_mantle_mass,
            layer_mixtures,
            eos_args,
            volatile_profile,
        )

    self_consistency = core_lag = None  # largest |T - adiabat(P)| of mantle, core [K]
    if _adiabat_computed and _adiabat_blend >= 1.0:
        adiabat = _adiabat(radii, pressure, mass_enclosed)
        self_consistency, core_lag = _layer_lags(
            temperatures, adiabat, mass_enclosed, pressure, cmb_mass
        )
        if temperature_mode == 'adiabatic_from_cmb':
            core_lag = None  # no core adiabat below a CMB anchor

    model_results = {
        'layer_eos_config': layer_eos_config,
        'radii': radii,
        'density': density,
        'gravity': gravity,
        'pressure': pressure,
        'temperature': temperatures,
        'mass_enclosed': mass_enclosed,
        'cmb_mass': cmb_mass,
        'core_mantle_mass': core_mantle_mass,
        'total_time': total_time,
        'converged': converged,
        'converged_pressure': converged_pressure,
        'converged_density': converged_density,
        'converged_mass': converged_mass,
        'best_mass_error': float(best_mass_error) if np.isfinite(best_mass_error) else None,
        'accepted_on': accepted_on,
        'mass_error_at_accept': _mass_error(mass_enclosed, planet_mass),
        'stopped_on_wall_clock': stop_label == 'timeout',
        'accept_mass_limit': accept_mass_limit,
        'density_from_eos': density_from_eos,
        'icb_converged': bool(icb_converged),
        'icb_superheat': superheat,
        'icb_adiabat': icb_adiabat if two_layer else None,
        'p_center': pressure[0] if len(pressure) > 0 else None,
        'padded': bool(pad.size and pad[-1]),
        'adiabat_computed': _adiabat_computed,
        'adiabat_blend': _adiabat_blend,
        'adiabat_table_blend': _table_blend,
        'adiabat_self_consistency': self_consistency,
        'adiabat_self_consistency_core': core_lag,
        'adiabat_seeded': seeded,
    }
    m_end = mass_enclosed[-1] if len(mass_enclosed) else 0.0
    reached = m_end >= cmb_mass * (1.0 - 1e-12) and np.all(np.isfinite(pressure))
    model_results['core'] = (
        None
        if not reached
        else _core_result(
            model_results,
            layer_mixtures,
            core_liq,
            icb_mass,
            _temperature_func,
            core_temperature_arrays,
            _cmb_T(model_results['radii'], mass_enclosed),
            interpolation_cache=interpolation_cache,
            material_dictionaries=material_dictionaries,
            solidus_func=solidus_func,
            liquidus_func=liquidus_func,
            mushy_zone_factors=mushy_zone_factors,
            condensed_rho_min=condensed_rho_min,
            condensed_rho_scale=condensed_rho_scale,
            binodal_T_scale=binodal_T_scale,
        )
    )
    return model_results


def _core_result(
    res, layer_mixtures, core_liq, icb_mass, temperature_func, core_table, cmb_rule, **eos_args
):
    """``core_profile.core_arrays`` of a finished solve: the core nodes, a CMB node and the ICB.

    ``core_table`` is the core temperature table of ``main`` or None; ``cmb_rule`` the T rule
    of the CMB point of the ICB readers (``_cmb_point_rule``); ``eos_args`` are the EOS keyword
    arguments of ``coupled_odes``.
    """
    m, p, t = (
        np.asarray(res[k], dtype=float) for k in ('mass_enclosed', 'pressure', 'temperature')
    )
    cmb_mass = res['cmb_mass']
    solid_above = 0.0
    if core_liq is not None:  # the solid above the ICB of the solved layers
        solid_above = icb_from_profile(
            m, p, t, cmb_mass, core_liq, icb_mass, cmb_point_rule=cmb_rule
        )[2]

    def t_at(r, pres):
        if core_table is not None:
            return float(core_temperature(pres, core_table))
        if temperature_func is not None:  # the core side: the core table of a layered T
            return getattr(temperature_func, 'core', temperature_func)(r, pres)
        return float(np.interp(r, res['radii'], t))

    def rhs(r, y):
        return coupled_odes(
            r,
            y,
            cmb_mass,
            res['core_mantle_mass'],
            layer_mixtures,
            temperature=t_at(r, y[2]),
            icb_mass=icb_mass,
            **eos_args,
        )

    return core_arrays(res, layer_mixtures, rhs, t_at, icb_mass, solid_above)


def solve_miscible_interior(
    config_params,
    material_dictionaries,
    melting_curves_functions,
    input_dir,
    layer_mixtures=None,
    volatile_profile=None,
    temperature_function=None,
    temperature_arrays=None,
    core_temperature_arrays=None,
    h2_mass_targets=None,
    max_iterations=10,
    mass_tolerance=0.01,
):
    """Run Zalmoxis with mass-conservation iteration for binodal-controlled species.

    Wraps ``main()`` in an outer loop that adjusts the interior mass fractions
    (``volatile_profile.x_interior``) for each binodal-controlled species until
    the radially integrated mass of each species matches the target.

    Parameters
    ----------
    config_params : dict
        Configuration parameters for the model.
    material_dictionaries : dict
        EOS registry dict keyed by EOS identifier string.
    melting_curves_functions : tuple or None
        (solidus_func, liquidus_func) for EOS needing external melting curves.
    input_dir : str
        Directory containing input files.
    layer_mixtures : dict or None, optional
        Per-layer LayerMixture objects.
    volatile_profile : VolatileProfile or None, optional
        Must have ``global_miscibility = True`` and ``x_interior`` set with
        initial guesses.
    h2_mass_targets : dict or None
        Target masses for binodal-controlled species in kg, keyed by EOS name.
        Example: ``{"Chabrier:H": 1.5e22, "PALEOS:H2O": 3e23}``.
        If None or empty, runs ``main()`` once without iteration.
    max_iterations : int
        Maximum iterations for the mass conservation loop.
    mass_tolerance : float
        Relative mass tolerance for convergence. Default 0.01 (1%).

    Returns
    -------
    dict
        Model results from ``main()`` plus additional keys:

        - ``solvus_radius``: radius where binodal is crossed [m], or None
        - ``solvus_temperature``: temperature at solvus [K], or None
        - ``solvus_pressure``: pressure at solvus [Pa], or None
        - ``x_interior_converged``: converged interior mass fractions dict
        - ``h2_mass_integrated``: integrated masses of binodal species [kg]
        - ``miscibility_converged``: True if mass conservation converged
        - ``miscibility_iterations``: number of iterations used
    """
    # No iteration needed if no targets
    if (
        volatile_profile is None
        or not volatile_profile.global_miscibility
        or not h2_mass_targets
    ):
        result = main(
            config_params,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures,
            volatile_profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
            core_temperature_arrays=core_temperature_arrays,
        )
        result['solvus_radius'] = None
        result['solvus_temperature'] = None
        result['solvus_pressure'] = None
        result['x_interior_converged'] = {}
        result['h2_mass_integrated'] = {}
        result['miscibility_converged'] = True
        result['miscibility_iterations'] = 0
        return result

    species_list = list(h2_mass_targets.keys())
    misc_converged = False
    result = None
    iteration = 0
    integrated_masses: dict[str, float] = {}
    solvus_info = {'radius': None, 'temperature': None, 'pressure': None}

    for iteration in range(max_iterations):
        # Run Zalmoxis structure solve
        result = main(
            config_params,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures,
            volatile_profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
            core_temperature_arrays=core_temperature_arrays,
        )

        if not result.get('converged', False):
            logger.warning(
                'Miscibility iteration %d: Zalmoxis did not converge. '
                'Skipping mass conservation check.',
                iteration,
            )
            break

        radii = result['radii']
        density = result['density']
        pressure = result['pressure']
        temperature = result['temperature']

        # Integrate mass of each binodal-controlled species
        # M_species = integral(w_species(r) * rho(r) * 4*pi*r^2 dr)
        # over shells where species is above the binodal
        integrated_masses = {}
        solvus_info = {'radius': None, 'temperature': None, 'pressure': None}

        for species in species_list:
            x_int = volatile_profile.x_interior.get(species, 0.0)
            m_species = 0.0
            solvus_found = False

            for i in range(len(radii) - 1):
                r_mid = 0.5 * (radii[i] + radii[i + 1])
                dr = radii[i + 1] - radii[i]
                rho_mid = 0.5 * (density[i] + density[i + 1])
                P_mid = 0.5 * (pressure[i] + pressure[i + 1])
                T_mid = 0.5 * (temperature[i] + temperature[i + 1])

                if rho_mid <= 0 or P_mid <= 0 or dr <= 0:
                    continue

                # Check if this shell is above the binodal
                if volatile_profile._is_above_binodal(species, P_mid, T_mid):
                    shell_mass = rho_mid * 4.0 * np.pi * r_mid**2 * dr
                    m_species += x_int * shell_mass
                elif not solvus_found:
                    # First shell below binodal (scanning outward from center):
                    # this is the solvus crossing
                    solvus_found = True
                    if species == 'Chabrier:H':
                        solvus_info['radius'] = r_mid
                        solvus_info['temperature'] = T_mid
                        solvus_info['pressure'] = P_mid

            integrated_masses[species] = m_species

        # Check convergence
        all_converged = True
        for species in species_list:
            target = h2_mass_targets[species]
            if target <= 0:
                continue
            integrated = integrated_masses.get(species, 0.0)
            rel_error = abs(integrated - target) / target
            logger.info(
                'Miscibility iter %d: %s integrated=%.3e kg, target=%.3e kg, rel_error=%.4f',
                iteration,
                species,
                integrated,
                target,
                rel_error,
            )
            if rel_error > mass_tolerance:
                all_converged = False
                # Update x_interior using secant-like scaling:
                # new_x = old_x * (target / integrated)
                old_x = volatile_profile.x_interior.get(species, 0.01)
                if integrated > 0:
                    new_x = old_x * (target / integrated)
                else:
                    # No mass integrated: double the guess
                    new_x = old_x * 2.0
                # Clamp to physical range
                new_x = max(1e-6, min(0.5, new_x))
                volatile_profile.x_interior[species] = new_x
                logger.info(
                    'Miscibility iter %d: %s x_interior %.6f -> %.6f',
                    iteration,
                    species,
                    old_x,
                    new_x,
                )

        if all_converged:
            misc_converged = True
            logger.info('Miscibility converged after %d iterations.', iteration + 1)
            break

    if not misc_converged:
        logger.warning(
            'Miscibility mass conservation did not converge after %d '
            'iterations. Proceeding with current x_interior values.',
            max_iterations,
        )

    # Add solvus and convergence info to results
    result['solvus_radius'] = solvus_info['radius']
    result['solvus_temperature'] = solvus_info['temperature']
    result['solvus_pressure'] = solvus_info['pressure']
    result['x_interior_converged'] = dict(volatile_profile.x_interior)
    result['h2_mass_integrated'] = integrated_masses
    result['miscibility_converged'] = misc_converged
    result['miscibility_iterations'] = iteration + 1

    return result


def _mantle_mass_weighted_phi(
    result, cmb_mass_value, solidus_func, liquidus_func, mantle_top_mass=None
):
    """Compute the mass-weighted mean melt fraction over the mantle.

    Integrates ``phi(P, T) * dM`` across mantle shells using midpoint
    shell values for ``rho``, ``P``, and ``T``. The mantle is the shell
    range ``cmb_mass <= m < mantle_top_mass``. Returns
    ``(phi_avg, mantle_mass)``; when no mantle shells contribute,
    ``mantle_mass`` is ``0.0``.

    Parameters
    ----------
    mantle_top_mass : float or None, optional
        Outer mass boundary of the mantle. When provided (a 3-layer
        config with an ``ice_layer``), shells with ``m_mid >=
        mantle_top_mass`` are excluded so ice shells do not enter
        ``phi_avg`` while the strong-partition ``w_liquid = X / phi_avg``
        is applied to the mantle alone. When ``None`` (2-layer config),
        the integral has no upper bound; note that
        ``core_mantle_mass == cmb_mass`` there, so an unconditional upper
        bound would empty the mantle.

    Notes
    -----
    The integral samples ``phi`` at shell midpoints, whereas the density
    blend in the structure solve samples ``phi`` at shell nodes. The two
    differ only at the discretization level; the end-to-end mantle
    mass-conservation residual this leaves is bounded by the validation
    grid (max ``7.1e-5`` relative), well below the outer-loop tolerance,
    so the midpoint quadrature is kept for consistency with the
    structure integration rather than reconciled node by node.
    """
    radii = result['radii']
    density = result['density']
    pressure = result['pressure']
    temperature = result['temperature']
    mass_enclosed = result['mass_enclosed']

    phi_integrated = 0.0
    mantle_mass = 0.0
    for i in range(len(radii) - 1):
        m_mid = 0.5 * (mass_enclosed[i] + mass_enclosed[i + 1])
        if m_mid < cmb_mass_value:
            continue
        if mantle_top_mass is not None and m_mid >= mantle_top_mass:
            continue
        r_mid = 0.5 * (radii[i] + radii[i + 1])
        dr = radii[i + 1] - radii[i]
        rho_mid = 0.5 * (density[i] + density[i + 1])
        P_mid = 0.5 * (pressure[i] + pressure[i + 1])
        T_mid = 0.5 * (temperature[i] + temperature[i + 1])
        if rho_mid <= 0 or P_mid <= 0 or dr <= 0:
            continue
        phi_i = compute_melt_fraction(P_mid, T_mid, solidus_func, liquidus_func)
        shell_mass = rho_mid * 4.0 * np.pi * r_mid**2 * dr
        phi_integrated += phi_i * shell_mass
        mantle_mass += shell_mass

    if mantle_mass <= 0:
        return 0.0, 0.0
    return phi_integrated / mantle_mass, mantle_mass


def solve_strong_partition(
    config_params,
    material_dictionaries,
    melting_curves_functions,
    input_dir,
    layer_mixtures=None,
    temperature_function=None,
    temperature_arrays=None,
    max_iterations=10,
    phi_tolerance=1e-3,
    initial_phi_avg=0.5,
    relaxation=1.0,
):
    """Run Zalmoxis with the strong-partition rule and a self-consistent phi_avg.

    Wraps ``main()`` in an outer loop that builds the mantle
    ``VolatileProfile`` from ``apply_partition_rule('strong', ...)`` and
    iterates the mass-weighted mantle melt fraction ``phi_avg`` until it
    matches the one extracted from the resulting structure. The mantle
    bulk volatile inventory ``X_bulk`` is read from the fractions already
    encoded in the mantle EOS string (e.g.,
    ``'PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15'`` becomes ``X_H2O = 0.15``).

    Parameters
    ----------
    config_params : dict
        Configuration parameters for the model.
    material_dictionaries : dict
        EOS registry dict keyed by EOS identifier string.
    melting_curves_functions : tuple or None
        ``(solidus_func, liquidus_func)`` used both by the structure solve
        and by the mass-weighted phi integral.
    input_dir : str
        Directory containing input files.
    layer_mixtures : dict or None, optional
        Per-layer ``LayerMixture`` objects. If ``None``, parsed from
        ``config_params['layer_eos_config']``.
    temperature_function : callable or None, optional
        External T(r, P) callable forwarded to ``main()``.
    temperature_arrays : tuple or None, optional
        Explicit r-indexed T profile forwarded to ``main()`` (JAX path).
    max_iterations : int
        Maximum number of phi_avg outer iterations.
    phi_tolerance : float
        Absolute convergence tolerance on phi_avg.
    initial_phi_avg : float
        Initial guess for phi_avg (default 0.5).
    relaxation : float
        Under-relaxation factor for the phi_avg update, in ``(0, 1]``.
        The update is ``phi_avg += relaxation * (phi_avg_new - phi_avg)``;
        ``1.0`` (default) is the plain fixed-point step. Values below 1
        damp the oscillation that can otherwise flip the rule between the
        strong and uniform paths when ``phi_avg`` sits near the floor
        ``1.01 * sum(X_bulk)``. The convergence test uses the un-relaxed
        residual ``|phi_avg_new - phi_avg|``.

    Returns
    -------
    dict
        Result dict from ``main()`` augmented with:

        - ``'phi_avg_converged'``: the phi_avg used to build the returned
          structure (the mass-weighted mantle phi at convergence; on an
          unconverged exit, the last value actually fed to the profile, not
          the dangling look-ahead update).
        - ``'X_bulk_mantle'``: bulk mantle volatile mass fractions.
        - ``'strong_partition_iterations'``: outer iterations used.
        - ``'strong_partition_converged'``: ``True`` on convergence.
        - ``'strong_partition_fallback_to_uniform'``: ``True`` when the
          final ``phi_avg`` is below the floor, so the strong rule
          collapsed to the uniform spread (the run is effectively
          ``uniform``, not ``strong``).
    """
    if max_iterations < 1:
        raise ValueError(
            f'solve_strong_partition requires max_iterations >= 1, got {max_iterations}.'
        )
    if not 0.0 < relaxation <= 1.0:
        raise ValueError(
            f'solve_strong_partition requires 0 < relaxation <= 1, got {relaxation}.'
        )

    if layer_mixtures is None:
        layer_mixtures = parse_all_layer_mixtures(config_params['layer_eos_config'])

    mantle_mixture = layer_mixtures.get('mantle')
    if mantle_mixture is None:
        raise ValueError('solve_strong_partition requires a mantle layer in layer_mixtures.')

    has_ice_layer = 'ice_layer' in layer_mixtures

    X_bulk, _primary = split_mantle_volatile_inventory(mantle_mixture)

    # No volatiles in the mantle: fall through to a single main() call.
    # partition_rule = "strong" with a pure-silicate mantle is a no-op.
    if not X_bulk:
        logger.info(
            "partition_rule='strong' but mantle has no volatile species; "
            'running a single main() pass.'
        )
        result = main(
            config_params,
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
        )
        result['phi_avg_converged'] = None
        result['X_bulk_mantle'] = {}
        result['strong_partition_iterations'] = 0
        result['strong_partition_converged'] = bool(result.get('converged', False))
        result['strong_partition_fallback_to_uniform'] = False
        return result

    solidus_func, liquidus_func = (
        melting_curves_functions if melting_curves_functions else (None, None)
    )
    if solidus_func is None or liquidus_func is None:
        logger.warning(
            "partition_rule='strong' without melting curves: compute_melt_fraction "
            'defaults phi to 0.5 for every shell, so phi_avg degenerates to 0.5 and '
            'w_liquid = X_bulk / 0.5 = 2 * X_bulk. Provide solidus/liquidus functions '
            'for a meaningful strong-partition solve.'
        )

    phi_avg = float(initial_phi_avg)
    phi_avg_built = phi_avg
    sp_converged = False
    result = None
    iteration = 0

    for iteration in range(max_iterations):
        # phi_avg_built is the value that builds the structure returned this
        # iteration; phi_avg may be advanced past it by the look-ahead update
        # below. Report phi_avg_built so the returned structure, phi_avg, and
        # the fallback flag stay mutually consistent on the non-converged exit.
        phi_avg_built = phi_avg
        profile, _, _ = build_partition_profile(mantle_mixture, 'strong', phi_avg_built)
        result = main(
            {**config_params, '_trial_profile': True},
            material_dictionaries,
            melting_curves_functions,
            input_dir,
            layer_mixtures,
            volatile_profile=profile,
            temperature_function=temperature_function,
            temperature_arrays=temperature_arrays,
        )

        if not result.get('converged', False):
            logger.warning(
                'Strong-partition iter %d: Zalmoxis did not converge. '
                'Returning current state without further phi_avg iteration.',
                iteration,
            )
            break

        # With an ice_layer, the mantle is bounded above by
        # core_mantle_mass; exclude ice shells from phi_avg so the
        # strong-partition w_liquid = X / phi_avg stays mass-consistent
        # with the mantle-only blend. In 2-layer configs there is no ice
        # and core_mantle_mass == cmb_mass, so pass None (no upper bound).
        mantle_top_mass = result['core_mantle_mass'] if has_ice_layer else None
        phi_avg_new, mantle_mass = _mantle_mass_weighted_phi(
            result, result['cmb_mass'], solidus_func, liquidus_func, mantle_top_mass
        )
        if mantle_mass <= 0:
            logger.warning(
                'Strong-partition iter %d: no mantle mass integrated; '
                'cannot evaluate phi_avg. Stopping.',
                iteration,
            )
            break

        delta = abs(phi_avg_new - phi_avg_built)
        logger.info(
            'Strong-partition iter %d: phi_avg %.6f -> %.6f (|delta|=%.2e)',
            iteration,
            phi_avg_built,
            phi_avg_new,
            delta,
        )
        # Convergence is on the un-relaxed residual. The look-ahead update
        # only seeds the next iteration; it is never reported, so the
        # returned structure (built with phi_avg_built) stays consistent
        # with phi_avg_converged even when the loop exits unconverged.
        if delta < phi_tolerance:
            sp_converged = True
            break
        phi_avg = phi_avg_built + relaxation * (phi_avg_new - phi_avg_built)

    if not sp_converged:
        logger.warning(
            'Strong-partition phi_avg did not converge after %d iterations '
            '(|delta|>%.2e). Proceeding with phi_avg=%.6f (the value used to '
            'build the returned structure).',
            max_iterations,
            phi_tolerance,
            phi_avg_built,
        )

    check_volatile_profile(profile)
    # Below the floor the strong rule collapses to the uniform spread
    # (see apply_partition_rule); surface that the run is effectively
    # uniform rather than reporting a converged strong solve.
    fell_back = bool(phi_avg_built < strong_partition_phi_floor(X_bulk))
    if fell_back:
        logger.warning(
            'Strong-partition fell back to the uniform spread: phi_avg=%.6f '
            'is below the floor %.6f (1.01*sum(X_bulk)). The result is uniform, '
            'not strong-partitioned.',
            phi_avg_built,
            strong_partition_phi_floor(X_bulk),
        )

    result['phi_avg_converged'] = phi_avg_built
    result['X_bulk_mantle'] = dict(X_bulk)
    result['strong_partition_iterations'] = iteration + 1
    result['strong_partition_converged'] = bool(sp_converged and not fell_back)
    result['strong_partition_fallback_to_uniform'] = fell_back
    return result
