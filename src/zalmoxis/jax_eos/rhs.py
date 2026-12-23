"""JAX-native coupled_odes RHS for the 2-layer (core + mantle) planet.

Port of ``zalmoxis.structure_model.coupled_odes`` for a two-layer planet:
a PALEOS:iron (paleos_unified) core and a silicate mantle, either
PALEOS-2phase:MgSiO3 (Tdep) or PALEOS:MgSiO3 (paleos_unified). The mantle
can hold dissolved volatiles (``volatiles``), whose volumes add to that of
the silicate as in ``mixing.calculate_mixed_density``. Returns
[dM/dr, dg/dr, dP/dr].

Layer dispatch is the only data-dependent branch. In numpy:

    if mass < cmb_mass:
        rho = paleos_unified(P, T, core_table, mzf_core)
    else:
        rho = tdep(P, T, T_sol, T_liq, solid_table, liquid_table)

In JAX this becomes: evaluate BOTH density functions, select the right
one with jnp.where. Both evaluations are cheap compiled kernels, so the
wasted work is small and the branching is trace-friendly.

Temperature lookup supports two axis conventions, selected by the
``T_axis_is_radius`` static flag:

  * ``False`` (default) — ``T_axis_grid`` is ``log10(P)`` and T comes
    from ``jnp.interp(log10(pressure), T_axis_grid, T_values)``. This
    matches Zalmoxis' internal adiabat path, where T along a column
    tracks P strongly and weakly depends on r. The wrapper builds the
    table via ``_tabulate_adiabat`` at a fixed ``r_mid`` across a
    log-uniform P grid.
  * ``True`` — ``T_axis_grid`` is a radial grid and T comes from
    ``jnp.interp(radius, T_axis_grid, T_values)``. Needed for callers
    whose temperature profile is genuinely r-indexed and P-ignored
    (e.g. PROTEUS' ``update_structure_from_interior``, where the
    closure interpolates SPIDER/Aragog's T(r) staggered grid). The
    P-indexed tabulation collapses to a constant for such callers,
    which wrecks the ODE (see
    ``tools/benchmarks/bench_coupled_tempfunc.py`` for the
    reproducer).

The two modes live in the same jitted function; JAX emits a separate
compiled variant per flag value.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from ..mixing import add_dissolved_h2
from ..structure_model import core_temperature
from .paleos import get_paleos_unified_density_jax
from .tdep import get_tdep_density_jax


def _melt_fraction_jax(temperature, T_sol, T_liq):
    """Lever-rule melt fraction of ``mixing.compute_melt_fraction``: 0.5 without valid curves, and
    a step at the solidus where the liquidus is not above it. It is not the smoothstep that the
    2-phase silicate density uses between its sub-tables."""
    melt_valid = jnp.isfinite(T_sol) & jnp.isfinite(T_liq)
    safe_dT = jnp.where(T_liq > T_sol, T_liq - T_sol, 1.0)
    phi_linear = jnp.clip((temperature - T_sol) / safe_dT, 0.0, 1.0)
    phi_step = jnp.where(temperature > T_sol, 1.0, 0.0)
    return jnp.where(melt_valid, jnp.where(T_liq > T_sol, phi_linear, phi_step), 0.5)


def _wet_density_jax(
    rho_sil, pressure, temperature, phi, volatiles, sil_rho_min, sil_rho_scale
):
    """Density of silicate with volatiles, as ``mixing.calculate_mixed_density`` with a profile.

    Parameters
    ----------
    rho_sil : jnp.ndarray
        Silicate density [kg/m^3].
    pressure, temperature : jnp.ndarray
        Local state [Pa], [K].
    phi : jnp.ndarray
        Melt fraction of ``_melt_fraction_jax``.
    volatiles : tuple of dict
        One entry per volatile, from ``wrapper._volatile_args``.
    sil_rho_min, sil_rho_scale : float
        Centre and width of the vapour weight of the silicate [kg/m^3].

    Returns
    -------
    jnp.ndarray
        Mixture density [kg/m^3]. A component at fraction 0 is skipped; an invalid density of a
        component with a fraction above 0 gives NaN (None in numpy).
    """

    def term(w, rho, rho_min, rho_scale, full_weight):
        # (weighted fraction, its volume, valid); safe substitutes keep unused lanes NaN-free
        ok = jnp.isfinite(rho) & (rho > 0.0)
        rho = jnp.where(ok, rho, 1.0)
        arg = jnp.clip(-(rho - rho_min) / rho_scale, -500.0, 500.0)
        sigma = jnp.where(full_weight, 1.0, 1.0 / (1.0 + jnp.exp(arg)))
        w_eff = jnp.where(w > 0.0, w * sigma, 0.0)
        return w_eff, w_eff / rho, ok | (w <= 0.0)

    fractions = [phi * v['w_liquid'] + (1.0 - phi) * v['w_solid'] for v in volatiles]
    w_sil = jnp.maximum(0.0, 1.0 - sum(fractions))
    w_rest, v_rest, valid = term(w_sil, rho_sil, sil_rho_min, sil_rho_scale, False)
    w_h2 = v_h2 = 0.0
    for w, v in zip(fractions, volatiles):
        rho = get_paleos_unified_density_jax(
            jnp.maximum(pressure, v['p_floor']), temperature, **v['table']
        )
        w_i, v_i, ok = term(w, rho, v['rho_min'], v['rho_scale'], v['dissolved'])
        h2 = jnp.where(v['dissolved'], 1.0, 0.0)
        w_h2, v_h2 = w_h2 + h2 * w_i, v_h2 + h2 * v_i
        w_rest, v_rest = w_rest + (1.0 - h2) * w_i, v_rest + (1.0 - h2) * v_i
        valid = valid & ok
    w_sum, volume = add_dissolved_h2(w_h2, v_h2, w_rest, v_rest, xp=jnp)
    return jnp.where(valid & (w_sum > 0.0) & (volume > 0.0), w_sum / volume, jnp.nan)


@partial(jax.jit, static_argnames=('T_axis_is_radius', 'mantle_is_unified'))
def coupled_odes_jax(
    radius: jnp.ndarray,
    y: jnp.ndarray,  # shape (3,): [mass, gravity, pressure]
    cmb_mass: float,
    # --- temperature lookup (see module docstring for axis conventions) ---
    T_axis_grid: jnp.ndarray,  # monotone increasing: log10(P) OR radius
    T_values: jnp.ndarray,  # matching T values on the axis grid
    # --- core (paleos_unified) table ---
    mushy_zone_factor_core: jnp.ndarray,
    core_density_grid: jnp.ndarray,
    core_unique_log_p: jnp.ndarray,
    core_unique_log_t: jnp.ndarray,
    core_logp_min: float,
    core_logt_min: float,
    core_dlog_p: float,
    core_dlog_t: float,
    core_n_p: int,
    core_n_t: int,
    core_p_min: float,
    core_p_max: float,
    core_lt_min_per_p: jnp.ndarray,
    core_lt_max_per_p: jnp.ndarray,
    core_liquidus_log_p: jnp.ndarray,
    core_liquidus_log_t: jnp.ndarray,
    core_liquidus_min_log_p: float,
    core_liquidus_max_log_p: float,
    core_has_liquidus_f: jnp.ndarray,
    # --- mantle Tdep (solid + liquid sub-tables + melting curves) ---
    # Unused (and omittable) when mantle_is_unified=True; the static flag
    # keeps the untraced branch off the compiled graph.
    sol_density_grid: jnp.ndarray = None,  # type: ignore[assignment]
    sol_unique_log_p: jnp.ndarray = None,  # type: ignore[assignment]
    sol_unique_log_t: jnp.ndarray = None,  # type: ignore[assignment]
    sol_logp_min: float = 0.0,
    sol_logt_min: float = 0.0,
    sol_dlog_p: float = 0.0,
    sol_dlog_t: float = 0.0,
    sol_n_p: int = 0,
    sol_n_t: int = 0,
    sol_p_min: float = 0.0,
    sol_p_max: float = 0.0,
    sol_lt_min_per_p: jnp.ndarray = None,  # type: ignore[assignment]
    sol_lt_max_per_p: jnp.ndarray = None,  # type: ignore[assignment]
    liq_density_grid: jnp.ndarray = None,  # type: ignore[assignment]
    liq_unique_log_p: jnp.ndarray = None,  # type: ignore[assignment]
    liq_unique_log_t: jnp.ndarray = None,  # type: ignore[assignment]
    liq_logp_min: float = 0.0,
    liq_logt_min: float = 0.0,
    liq_dlog_p: float = 0.0,
    liq_dlog_t: float = 0.0,
    liq_n_p: int = 0,
    liq_n_t: int = 0,
    liq_p_min: float = 0.0,
    liq_p_max: float = 0.0,
    liq_lt_min_per_p: jnp.ndarray = None,  # type: ignore[assignment]
    liq_lt_max_per_p: jnp.ndarray = None,  # type: ignore[assignment]
    # --- mantle unified (single PALEOS table, mantle_is_unified=True) ---
    # Same table anatomy as the core; consumed by
    # get_paleos_unified_density_jax with the mantle's mushy zone factor
    # (the unified path derives its solidus internally from the table's
    # own liquidus, mirroring eos/paleos.get_paleos_unified_density; the
    # external melting-curve tables below are NOT consulted for density,
    # only for the wet blend's phi).
    mushy_zone_factor_mantle: jnp.ndarray = None,  # type: ignore[assignment]
    mun_density_grid: jnp.ndarray = None,  # type: ignore[assignment]
    mun_unique_log_p: jnp.ndarray = None,  # type: ignore[assignment]
    mun_unique_log_t: jnp.ndarray = None,  # type: ignore[assignment]
    mun_logp_min: float = 0.0,
    mun_logt_min: float = 0.0,
    mun_dlog_p: float = 0.0,
    mun_dlog_t: float = 0.0,
    mun_n_p: int = 0,
    mun_n_t: int = 0,
    mun_p_min: float = 0.0,
    mun_p_max: float = 0.0,
    mun_lt_min_per_p: jnp.ndarray = None,  # type: ignore[assignment]
    mun_lt_max_per_p: jnp.ndarray = None,  # type: ignore[assignment]
    mun_liquidus_log_p: jnp.ndarray = None,  # type: ignore[assignment]
    mun_liquidus_log_t: jnp.ndarray = None,  # type: ignore[assignment]
    mun_liquidus_min_log_p: float = 0.0,
    mun_liquidus_max_log_p: float = 0.0,
    mun_has_liquidus_f: jnp.ndarray = None,  # type: ignore[assignment]
    # Mantle liquidus and solidus tabulated on a UNIFORM log10(P [Pa])
    # axis as ``log10(T)`` values. The wrapper samples
    # ``log10(liquidus_func(P))`` and ``log10(solidus_func(P))`` on the
    # same regular grid (log_p_min + i * dlog_p, i = 0..N-1) and passes
    # the index parameters here so the RHS does an O(1) regular-grid
    # lookup (no binary search) — matches the pre-fix Stix14 inlined
    # power law in cost while keeping full liquidus generality. The
    # pattern mirrors paleos.get_paleos_unified_density_jax which uses
    # the same (log_p_min, dlog_p, n) trick. Linear interp on
    # (log_P, log_T) is bit-exact for any single power law T = A*P^B
    # and ≤1e-7 off the piecewise PALEOS-liquidus at the kink.
    # Tabulating BOTH curves (vs T_sol = T_liq * mzf) supports
    # independently-defined solidus/liquidus pairs.
    melt_log_p_min: float = 8.0,  # log10(P_min)
    melt_dlog_p: float = 0.0,  # log10(P) sample spacing
    melt_n: int = 0,  # number of samples
    log_T_liq_table: jnp.ndarray = None,  # type: ignore[assignment]
    log_T_sol_table: jnp.ndarray = None,  # type: ignore[assignment]
    # physical constant G (SI)
    G: float = 6.6743e-11,
    # --- wet mantle: one dict per volatile of the VolatileProfile, from wrapper._volatile_args;
    # the empty tuple is the dry mantle (a separate trace) ---
    volatiles: tuple = (),
    sil_rho_min: float = 322.0,  # vapour-weight sigmoid centre of the silicate [kg/m^3]
    sil_rho_scale: float = 50.0,  # sigmoid width of the silicate [kg/m^3]
    # Temperature-axis convention (static, selects P- vs r-indexed branch).
    # Kept at the end of the signature so older callers that rely on the
    # positional order of the EOS-cache args are not affected.
    T_axis_is_radius: bool = False,
    # Mantle-representation flag (static). False: PALEOS-2phase solid +
    # melted sub-tables through the Tdep kernel (the original path).
    # True: single unified PALEOS table through the same kernel the core
    # uses.
    mantle_is_unified: bool = False,
    # Core temperature table (core_T_P [Pa], core_T_values [K]): the core density reads T(P)
    # of the table instead of the T profile; None (a separate trace) keeps the T profile.
    core_T_P: jnp.ndarray | None = None,
    core_T_values: jnp.ndarray | None = None,
):
    """Return dy/dr = [dM/dr, dg/dr, dP/dr] at (radius, y)."""
    mass, gravity, pressure = y[0], y[1], y[2]

    # Temperature at this (r, P), on radius or on log10(max(P, 1)): continuous
    # across P = 0, since a jump there stalls the steps that cross the surface.
    if T_axis_is_radius:
        temperature = jnp.interp(radius, T_axis_grid, T_values)
    else:
        temperature = jnp.interp(jnp.log10(jnp.maximum(pressure, 1.0)), T_axis_grid, T_values)

    # Melting curves at this pressure: O(1) regular-grid lookup on
    # log_T tables (see arg comments above for the rationale). Compute
    # the float index, clip into [0, N-2], and linearly interp the two
    # bracketing samples. This avoids the O(log N) binary search
    # jnp.interp would do, matching the cost of the pre-fix Stix14
    # inlined power law.
    log_p_for_melt = jnp.log10(jnp.maximum(pressure, 1.0))
    melt_idx_f = (log_p_for_melt - melt_log_p_min) / melt_dlog_p
    melt_i = jnp.clip(jnp.floor(melt_idx_f).astype(jnp.int32), 0, melt_n - 2)
    melt_frac = melt_idx_f - melt_i.astype(log_p_for_melt.dtype)
    log_T_liq_lo = log_T_liq_table[melt_i]
    log_T_liq_hi = log_T_liq_table[melt_i + 1]
    log_T_sol_lo = log_T_sol_table[melt_i]
    log_T_sol_hi = log_T_sol_table[melt_i + 1]
    log_T_liq = (1.0 - melt_frac) * log_T_liq_lo + melt_frac * log_T_liq_hi
    log_T_sol = (1.0 - melt_frac) * log_T_sol_lo + melt_frac * log_T_sol_hi
    T_liq = 10.0**log_T_liq  # no switch at P <= 0: a jump there stalls the surface steps
    T_sol = 10.0**log_T_sol

    # Core density (paleos_unified)
    t_core = (
        temperature
        if core_T_P is None
        else core_temperature(pressure, (core_T_P, core_T_values), xp=jnp)
    )
    rho_core = get_paleos_unified_density_jax(
        pressure,
        t_core,
        mushy_zone_factor_core,
        core_density_grid,
        core_unique_log_p,
        core_unique_log_t,
        core_logp_min,
        core_logt_min,
        core_dlog_p,
        core_dlog_t,
        core_n_p,
        core_n_t,
        core_p_min,
        core_p_max,
        core_lt_min_per_p,
        core_lt_max_per_p,
        core_liquidus_log_p,
        core_liquidus_log_t,
        core_liquidus_min_log_p,
        core_liquidus_max_log_p,
        core_has_liquidus_f,
    )

    # Mantle density: unified single table (same kernel as the core, its
    # solidus derived internally from the table's own liquidus and the
    # mantle mushy zone factor) or Tdep 2-phase (solid + melted
    # sub-tables blended through the external melting-curve tables). The
    # static flag keeps only the selected branch in the compiled graph.
    if mantle_is_unified:
        rho_mantle = get_paleos_unified_density_jax(
            pressure,
            temperature,
            mushy_zone_factor_mantle,
            mun_density_grid,
            mun_unique_log_p,
            mun_unique_log_t,
            mun_logp_min,
            mun_logt_min,
            mun_dlog_p,
            mun_dlog_t,
            mun_n_p,
            mun_n_t,
            mun_p_min,
            mun_p_max,
            mun_lt_min_per_p,
            mun_lt_max_per_p,
            mun_liquidus_log_p,
            mun_liquidus_log_t,
            mun_liquidus_min_log_p,
            mun_liquidus_max_log_p,
            mun_has_liquidus_f,
        )
    else:
        rho_mantle = get_tdep_density_jax(
            pressure,
            temperature,
            T_sol,
            T_liq,
            sol_density_grid,
            sol_unique_log_p,
            sol_unique_log_t,
            sol_logp_min,
            sol_logt_min,
            sol_dlog_p,
            sol_dlog_t,
            sol_n_p,
            sol_n_t,
            sol_p_min,
            sol_p_max,
            sol_lt_min_per_p,
            sol_lt_max_per_p,
            liq_density_grid,
            liq_unique_log_p,
            liq_unique_log_t,
            liq_logp_min,
            liq_logt_min,
            liq_dlog_p,
            liq_dlog_t,
            liq_n_p,
            liq_n_t,
            liq_p_min,
            liq_p_max,
            liq_lt_min_per_p,
            liq_lt_max_per_p,
        )

    if volatiles:
        phi = _melt_fraction_jax(temperature, T_sol, T_liq)
        rho_mantle = _wet_density_jax(
            rho_mantle, pressure, temperature, phi, volatiles, sil_rho_min, sil_rho_scale
        )

    # Layer selection
    rho = jnp.where(mass < cmb_mass, rho_core, rho_mantle)

    # As in structure_model.coupled_odes, a non-finite density at P > 0 gives NaN
    # derivatives, which stop the solve; at P <= 0 it gives zeros, and the
    # pressure-zero event (not a freeze on P) ends the integration.
    rho_finite = jnp.isfinite(rho)
    rho_safe = jnp.where(rho_finite, rho, 1.0)

    # Standard structure ODEs
    dMdr = 4.0 * jnp.pi * radius**2 * rho_safe
    # At r=0, dgdr singular; use analytic limit dg/dr = 4 pi G rho / 3
    dgdr_gen = 4.0 * jnp.pi * G * rho_safe - 2.0 * gravity / jnp.where(radius > 0, radius, 1.0)
    dgdr_r0 = (4.0 / 3.0) * jnp.pi * G * rho_safe
    dgdr = jnp.where(radius > 0, dgdr_gen, dgdr_r0)
    dPdr = -rho_safe * gravity

    failed = jnp.where(pressure > 0.0, jnp.nan, 0.0) * jnp.ones(3, dtype=dMdr.dtype)
    return jnp.where(rho_finite, jnp.stack([dMdr, dgdr, dPdr]), failed)
