"""Gravitational energy and initial thermal state computation.

Computes the self-consistent initial temperature profile of a rocky
planet from its structure, following White & Li (2025, JGRP). The
initial CMB temperature is (White & Li Eq. 2):

    T_CMB = T_eq + Delta_T_G + Delta_T_D + Delta_T_ad

where Delta_T_G = f_a * U_u / (M * C) is the bulk heating from
accretion, Delta_T_D = f_d * (U_d - U_u) / (M * C) is the bulk
heating from core-mantle differentiation, and Delta_T_ad is the
adiabatic temperature increase from the surface to the CMB depth.
U_u and U_d are the gravitational binding energies of the mixed and
of the layered planet, both of incompressible iron and silicate
(White & Li, section 2.1), so the energy of compression is no heat of
differentiation. f_a, f_d are heat retention efficiencies, and C is
the mean heat capacity at the final temperature profile.

The gravitational heating terms give the average temperature rise of
the whole planet. The adiabatic term corrects from the average to the
actual CMB temperature, which is hotter than the average because
adiabatic compression raises temperature at depth.

The post-accretion surface temperature T_surf_accr = T_eq + DT_G + DT_D
is the temperature at the top of the convecting mantle adiabat,
before atmospheric equilibration. PROTEUS uses this as the initial
condition; the atmosphere module then equilibrates the surface.

Boujibar et al. (2020) use a related but different framework: their
accretional energy is the surface gravitational potential GM/R per
unit mass (their Eq. 18), they adopt f = 0.04, and they ignore
differentiation (f_d = 0). Their Table 3 polynomial gives the T_CMB
at which the core starts crystallizing (a melting-curve intersection),
not the initial post-accretion temperature.

References
----------
White, N. I. & Li, J. (2025). JGRP, 130, e2024JE008550.
Boujibar, A., Driscoll, P. & Fei, Y. (2020). JGRP, 125, e2019JE006124.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from .constants import G

logger = logging.getLogger('fwl.' + __name__)

# Densities [kg/m^3] of iron and MgSiO3 at zero pressure behind Fig. 1 of White & Li (2025).
# The paper gives no value; these 2 reproduce its data file for M_earth = 5.9724e24 kg.
RHO_IRON_WL25 = 7758.75
RHO_SILICATE_WL25 = 4164.59

# Largest accepted relative miss between the heat capacity of the heat balance and the tables
HEAT_CAPACITY_RTOL = 0.01


def gravitational_binding_energy(radii, mass_enclosed):
    """Gravitational binding energy of a spherically symmetric body.

    Computes U = integral_0^M (G m / r) dm via trapezoidal integration
    on the Zalmoxis radial grid. The integrand is G * m(r) / r, and the
    integration variable is the enclosed mass m(r).

    Parameters
    ----------
    radii : array-like
        Radial grid from center to surface [m]. Shape (N,).
    mass_enclosed : array-like
        Enclosed mass at each radial point [kg]. Shape (N,).

    Returns
    -------
    float
        Gravitational binding energy [J], always positive.
    """
    radii = np.asarray(radii, dtype=float)
    mass_enclosed = np.asarray(mass_enclosed, dtype=float)

    if len(radii) != len(mass_enclosed):
        raise ValueError(
            f'radii and mass_enclosed must have the same length, '
            f'got {len(radii)} and {len(mass_enclosed)}.'
        )

    # Skip index 0 where r=0 (0/0 indeterminate limit)
    r = radii[1:]
    m = mass_enclosed[1:]

    # Integrand: G * m / r
    integrand = G * m / r

    # Trapezoidal integration over enclosed mass.
    # numpy 2.0 renamed `trapz` to `trapezoid` and removed the old name in
    # 2.x; the legacy `getattr(np, 'trapezoid', np.trapz)` fallback breaks
    # on numpy 2.x because the default arg is evaluated eagerly and
    # `np.trapz` no longer exists. Branch on availability instead.
    if hasattr(np, 'trapezoid'):
        U = np.trapezoid(integrand, m)
    else:
        U = np.trapz(integrand, m)  # numpy < 2.0

    return float(abs(U))


def gravitational_binding_energy_uniform(total_mass, total_radius):
    """Gravitational binding energy of a uniform-density sphere.

    U = 3 G M^2 / (5 R)

    Parameters
    ----------
    total_mass : float
        Total mass [kg].
    total_radius : float
        Total radius [m].

    Returns
    -------
    float
        Gravitational binding energy [J], always positive.
    """
    return 3.0 * G * total_mass**2 / (5.0 * total_radius)


def incompressible_binding_energies(
    total_mass, core_mass_fraction, rho_iron=RHO_IRON_WL25, rho_silicate=RHO_SILICATE_WL25
):
    """Binding energies of a mixed and of a layered planet of incompressible iron and silicate.

    Both follow from U = integral G m / r dm (White & Li 2025, Eq. 1). The mixed planet is a
    uniform sphere with the summed volume of the 2 materials. In the layered planet the mantle
    encloses m(r) = b + a r^3, with a = 4 pi rho_silicate / 3 and
    b = 4 pi (rho_iron - rho_silicate) R_core^3 / 3.

    Parameters
    ----------
    total_mass : float
        Total mass [kg].
    core_mass_fraction : float
        Mass fraction of iron [1], 0 to 1.
    rho_iron, rho_silicate : float
        Densities of the 2 materials [kg/m^3].

    Returns
    -------
    tuple of float
        Binding energy of the mixed and of the layered planet [J], both positive.

    Raises
    ------
    ValueError
        If ``core_mass_fraction`` is not in 0 to 1, or the mass or a density is not finite and
        positive.
    """
    if not 0.0 <= core_mass_fraction <= 1.0:
        raise ValueError(f'core_mass_fraction must be in 0 to 1, got {core_mass_fraction}')
    if not all(0.0 < x < np.inf for x in (total_mass, rho_iron, rho_silicate)):
        raise ValueError(
            'The mass and the densities must be finite and above 0, got '
            f'{total_mass} kg, {rho_iron} and {rho_silicate} kg/m^3'
        )
    a_iron, a_silicate = 4.0 / 3.0 * np.pi * rho_iron, 4.0 / 3.0 * np.pi * rho_silicate
    r3_core = core_mass_fraction * total_mass / a_iron
    r3_top = r3_core + (1.0 - core_mass_fraction) * total_mass / a_silicate
    r_core, r_top = np.cbrt(r3_core), np.cbrt(r3_top)

    mixed = gravitational_binding_energy_uniform(total_mass, r_top)
    b = (a_iron - a_silicate) * r3_core
    core = 0.6 * G * a_iron**2 * r_core**5
    mantle = (
        3.0
        * G
        * a_silicate
        * (b * (r_top**2 - r_core**2) / 2.0 + a_silicate * (r_top**5 - r_core**5) / 5.0)
    )
    return float(mixed), float(core + mantle)


def differentiation_energy(U_differentiated, U_undifferentiated):
    """Energy released by differentiation (core formation).

    Delta_E = U_differentiated - U_undifferentiated. Positive when the
    differentiated body is more gravitationally bound (denser core sinks
    to center, releasing potential energy).

    Parameters
    ----------
    U_differentiated : float
        Binding energy of the layered body [J].
    U_undifferentiated : float
        Binding energy of the mixed body [J].

    Returns
    -------
    float
        Differentiation energy [J].
    """
    return U_differentiated - U_undifferentiated


def retained_heat(
    total_mass, core_mass_fraction, f_accretion=0.04, f_differentiation=0.50
) -> tuple[float, float]:
    """Heat of accretion and of core formation that a planet keeps, per unit mass.

    The planet keeps the share ``f_accretion`` of the binding energy of its mixed state and the
    share ``f_differentiation`` of the energy that core formation adds (White & Li 2025,
    section 2.1), both of incompressible materials (``incompressible_binding_energies``).

    Parameters
    ----------
    total_mass : float
        Mass of rock and iron [kg].
    core_mass_fraction : float
        Mass fraction of iron [1], 0 to 1.
    f_accretion, f_differentiation : float
        Retained shares of the 2 energies [1], 0 to 1.

    Returns
    -------
    tuple of float
        Heat of accretion and heat of core formation [J/kg of planet], both not negative.

    Raises
    ------
    ValueError
        If a share or ``core_mass_fraction`` is not in 0 to 1, or the mass is not finite and
        positive.
    """
    if not (0.0 <= f_accretion <= 1.0 and 0.0 <= f_differentiation <= 1.0):
        raise ValueError(
            'The shares of the retained heat must be in 0 to 1, got '
            f'f_accretion = {f_accretion} and f_differentiation = {f_differentiation}'
        )
    mixed, layered = incompressible_binding_energies(total_mass, core_mass_fraction)
    # Rounding can leave the difference of equal energies below 0
    released = max(differentiation_energy(layered, mixed), 0.0)
    return f_accretion * mixed / total_mass, f_differentiation * released / total_mass


def _isobar(eos_file, pressure):
    """Rows of a PALEOS table at ``pressure`` [Pa]: T [K], h = u + P / rho [J/kg], s [J/kg/K]."""
    from .eos_export import load_paleos_all_properties

    table = load_paleos_all_properties(eos_file)
    offset = np.abs(table['unique_log_p'] - np.log10(pressure))
    row = int(np.argmin(offset))
    if offset[row] > 1e-6:
        raise ValueError(f'{eos_file} has no row at {pressure:.4g} Pa')
    h, s = table['u'][row] + pressure / table['rho'][row], table['s'][row]
    valid = np.isfinite(h) & np.isfinite(s)
    return 10.0 ** table['unique_log_t'][valid], h[valid], s[valid]


def isobaric_heat_curve(
    iron_file,
    solid_file,
    liquid_file,
    solidus_func,
    liquidus_func,
    core_mass_fraction,
    pressure=1.0e5,
):
    """Enthalpy of a planet of rock and iron at 1 pressure, with the heat of melting of both.

    The rock is solid below the solidus and liquid above the liquidus, with the enthalpy
    h = u + P / rho of its 2 tables. Between them it is the mixture of the 2 phases at the same
    temperature, with a melt fraction linear in temperature. The iron takes the integral of T ds
    (dh = T ds at constant pressure): the enthalpy of the PALEOS iron table jumps at melting by
    1.45 MJ/kg, T ds by 0.50 MJ/kg.

    Parameters
    ----------
    iron_file, solid_file, liquid_file : str
        PALEOS tables of iron, solid MgSiO3 and liquid MgSiO3 with a row at ``pressure``.
    solidus_func, liquidus_func : callable
        f(P [Pa]) -> T [K], the melting curves of the rock.
    core_mass_fraction : float
        Mass fraction of iron [1], 0 to 1.
    pressure : float
        Pressure [Pa] at which the material takes up the heat. Default 1 bar.

    Returns
    -------
    tuple of numpy.ndarray
        Temperature [K] and enthalpy [J/kg of planet, arbitrary zero], both rising. The enthalpy
        is linear between the points.

    Raises
    ------
    ValueError
        If ``core_mass_fraction`` is not in 0 to 1, a table has no row at ``pressure``, a melting
        temperature is not in both tables of the rock, or the enthalpy does not rise.
    """
    if not 0.0 <= core_mass_fraction <= 1.0:
        raise ValueError(f'core_mass_fraction must be in 0 to 1, got {core_mass_fraction}')
    T_iron, _, s_iron = _isobar(iron_file, pressure)
    h_iron = cumulative_trapezoid(T_iron, s_iron, initial=0.0)  # integral of T ds

    T_solid, h_solid, _ = _isobar(solid_file, pressure)
    T_liquid, h_liquid, _ = _isobar(liquid_file, pressure)
    solidus, liquidus = float(solidus_func(pressure)), float(liquidus_func(pressure))
    if not (
        max(T_solid[0], T_liquid[0]) <= solidus <= liquidus <= min(T_solid[-1], T_liquid[-1])
    ):
        raise ValueError(
            f'The solidus {solidus:.0f} K and the liquidus {liquidus:.0f} K at {pressure:.4g} Pa '
            f'are not in both tables: solid {T_solid[0]:.0f} to {T_solid[-1]:.0f} K, liquid '
            f'{T_liquid[0]:.0f} to {T_liquid[-1]:.0f} K'
        )
    # Equal curves melt the rock over a finite interval, so that the enthalpy stays a function of T
    solidus = min(solidus, liquidus * (1.0 - 1e-9))

    T = np.unique(np.r_[T_iron, T_solid, T_liquid, solidus, liquidus])
    T = T[(T >= max(T_iron[0], T_solid[0])) & (T <= min(T_iron[-1], T_liquid[-1]))]
    melt = np.clip((T - solidus) / (liquidus - solidus), 0.0, 1.0)
    # The weight of a phase is 0 at each temperature outside of its table
    rock = (1.0 - melt) * np.interp(T, T_solid, h_solid) + melt * np.interp(
        T, T_liquid, h_liquid
    )
    enthalpy = (
        core_mass_fraction * np.interp(T, T_iron, h_iron) + (1.0 - core_mass_fraction) * rock
    )
    if not np.all(np.diff(enthalpy) > 0.0):
        raise ValueError(f'The enthalpy at {pressure:.4g} Pa does not rise with temperature')
    return T, enthalpy


def warmed_temperature(T_start, heat, curve, T_end=np.inf):
    """Temperature of a planet at ``T_start`` after it has taken up ``heat``.

    Parameters
    ----------
    T_start : float
        Temperature before the heating [K]. A value below the curve counts as its lowest one.
    heat : float
        Heat [J/kg of planet], not negative.
    curve : tuple of numpy.ndarray
        Temperature [K] and enthalpy [J/kg] of ``isobaric_heat_curve``.
    T_end : float
        Highest temperature to accept [K]; the end of the curve when that is lower.

    Returns
    -------
    float
        Temperature [K], not below ``T_start``.

    Raises
    ------
    ValueError
        If ``T_start`` is not finite and positive, ``heat`` is negative or not finite,
        ``T_end`` is NaN, or the start or the result is above ``T_end``. The message for the
        result gives its temperature, past the curve with its last slope.
    """
    if not (np.isfinite(T_start) and T_start > 0.0):
        raise ValueError(f'The start temperature must be finite and above 0 K, got {T_start}')
    if not 0.0 <= heat < np.inf:
        raise ValueError(f'The heat must be finite and not negative, got {heat} J/kg')
    T, enthalpy = curve
    T_start, T_end = max(T_start, T[0]), min(T_end, T[-1])
    end = f'above the end of the tables at {T_end:.0f} K'
    if not T_start <= T_end:
        raise ValueError(f'The start temperature of {T_start:.0f} K is {end}')
    target = np.interp(T_start, T, enthalpy) + heat
    if target > np.interp(T_end, T, enthalpy):
        slope = (T[-1] - T[-2]) / (enthalpy[-1] - enthalpy[-2])  # K per J/kg, past the curve
        T_hot = np.interp(target, enthalpy, T) + max(target - enthalpy[-1], 0.0) * slope
        raise ValueError(f'{heat / 1e6:.3g} MJ/kg heat the planet to {T_hot:.0f} K, {end}')
    return float(max(T_start, np.interp(target, enthalpy, T)))  # round-off can go below


def _gruneisen_adiabat_step(P_curr, P_next, T, gamma=1.3, K0=250e9, Kprime=4.0):
    """Single step of the Gruneisen adiabat: dT/dP = gamma * T / K(P).

    For linear K(P) = K0 + P * K', the exact solution is:
        T_next = T * (K(P_next) / K(P_curr))^(gamma / K')

    The 2 equations are Eq. 6-7 of White & Li (2025). The main text of the paper gives no
    values for the mantle; gamma = 1.3, K0 = 250 GPa and K' = 4 are choices of this code. They
    give ~2-5 K/GPa for silicate mantle conditions.

    Default K0 = 250 GPa is a bulk lower-mantle average (perovskite
    K0=261 GPa from Boujibar et al. (2020) Table 1, post-perovskite K0=324 GPa from
    Sakai+2016, weighted toward the dominant perovskite phase).

    Parameters
    ----------
    P_curr, P_next : float
        Current and next pressure [Pa].
    T : float
        Current temperature [K].
    gamma : float
        Gruneisen parameter. Default 1.3 (typical silicate).
    K0 : float
        Bulk modulus at zero pressure [Pa]. Default 250 GPa.
    Kprime : float
        Pressure derivative of bulk modulus. Default 4.0.

    Returns
    -------
    float
        Temperature at P_next [K].
    """
    # Exact analytical solution for linear K(P) = K0 + P*K'
    K_curr = K0 + P_curr * Kprime
    K_next = K0 + P_next * Kprime
    return T * (K_next / K_curr) ** (gamma / Kprime)


def _integrate_adiabat(pressure_profile, T_anchor, nabla_ad_func):
    """Integrate the adiabatic gradient along a pressure profile.

    When nabla_ad_func is provided (e.g. from PALEOS), uses the
    log-stepping formula T_new = T * (P_new/P_old)^nabla_ad.

    When nabla_ad_func is None, uses the Gruneisen parameter
    formulation dT/dP = gamma * T / K(P) of White & Li (2025) Eq. 6-7
    with the silicate parameters of this code (gamma=1.3, K0=250 GPa,
    K'=4). This gives ~2-5 K/GPa, unlike constant
    nabla_ad = 0.3 which diverges over large pressure ranges.

    Parameters
    ----------
    pressure_profile : array-like
        Pressure values along the profile [Pa], in the direction of
        integration.
    T_anchor : float
        Temperature [K] at the starting end of the profile.
    nabla_ad_func : callable or None
        f(P [Pa], T [K]) -> nabla_ad (dimensionless). If None, uses
        Gruneisen parameter formulation.

    Returns
    -------
    ndarray
        Temperature [K] at each pressure of the profile; the first is ``T_anchor``.
    """
    P = np.asarray(pressure_profile, dtype=float)
    T = T_anchor
    profile = [T]

    if nabla_ad_func is not None:
        # PALEOS or user-provided nabla_ad: log-stepping with Gruneisen cap.
        # When nabla_ad_func returns its fallback (e.g. 0.3 outside table),
        # the log-stepping T*(P2/P1)^0.3 can diverge over large dP. Cap each
        # step so it never exceeds the Gruneisen prediction by more than 50%.
        for i in range(len(P) - 1):
            P_curr = max(float(P[i]), 1e3)
            P_next = max(float(P[i + 1]), 1e3)
            nad = nabla_ad_func(P_curr, T)
            T_nabla = T * (P_next / P_curr) ** nad
            T_grun = _gruneisen_adiabat_step(P_curr, P_next, T)
            # Use nabla_ad result unless it exceeds Gruneisen by >50%
            if abs(T_nabla - T) > 1.5 * abs(T_grun - T) + 1.0:
                T = T_grun
            else:
                T = T_nabla
            profile.append(T)
    else:
        # Gruneisen parameter fallback (White+Li 2025 Eq. 6-7)
        for i in range(len(P) - 1):
            T = _gruneisen_adiabat_step(float(P[i]), float(P[i + 1]), T)
            profile.append(T)

    return np.array(profile)


def _balance_heat(T_start, heat, mean_heat_capacity):
    """Temperature at which a planet has taken up a heat, for a heat capacity that depends on it.

    Solves dT * C(T_start + dT) = heat for the warming dT with a bracketed root; a warming
    below the rounding of T_start leaves T_start. The repeated evaluation
    T = T_start + heat / C(T) does not settle where C rises steeply, as it does on melting.

    Parameters
    ----------
    T_start : float
        Temperature before the heating [K].
    heat : float
        Retained heat per unit mass [J/kg].
    mean_heat_capacity : callable
        f(T [K]) -> mean heat capacity of the planet [J kg^-1 K^-1] with the surface at T.

    Returns
    -------
    tuple of float
        Temperature [K] and the heat capacity heat / (T - T_start) [J kg^-1 K^-1].

    Raises
    ------
    RuntimeError
        If no temperature balances the heat: C falls so fast that no bracket exists, or it jumps
        at the balance by more than ``HEAT_CAPACITY_RTOL``.
    """
    warming = heat / mean_heat_capacity(T_start)
    if T_start + warming == T_start:
        return T_start, mean_heat_capacity(T_start)

    def missing(dT):
        return heat - dT * mean_heat_capacity(T_start + dT)

    for _ in range(20):
        if missing(warming) <= 0.0:
            break
        warming *= 2.0
    else:
        raise RuntimeError(
            f'No temperature up to {T_start + warming:.3g} K takes up {heat:.3g} J/kg: the mean '
            'heat capacity falls too fast with temperature.'
        )
    warming = brentq(missing, 0.0, warming, xtol=1e-12 * warming)
    T = T_start + warming
    balance, table = heat / warming, mean_heat_capacity(T)
    if not abs(balance / table - 1.0) <= HEAT_CAPACITY_RTOL:
        raise RuntimeError(
            f'The mean heat capacity jumps at {T:.1f} K: {table:.1f} J/kg/K from its tables, '
            f'{balance:.1f} J/kg/K needed to take up {heat:.3g} J/kg.'
        )
    return T, balance


def initial_thermal_state(
    model_results: dict,
    core_mass_fraction: float,
    T_radiative_eq: float = 255.0,
    f_accretion: float = 0.04,
    f_differentiation: float = 0.50,
    C_iron: float = 450.0,
    C_silicate: float = 1250.0,
    iron_melting_func: callable | None = None,
    nabla_ad_func: callable | None = None,
    nabla_ad_iron_func: callable | None = None,
    cp_iron_func: callable | None = None,
    cp_silicate_func: callable | None = None,
) -> dict:
    """Compute the initial thermal state and temperature profile.

    Follows White & Li (2025) Eq. 2:
        T_CMB = T_eq + Delta_T_G + Delta_T_D + Delta_T_ad

    where Delta_T_G and Delta_T_D are the average bulk heating from
    accretion and differentiation, and Delta_T_ad is the adiabatic
    temperature increase from the surface to the CMB depth. The 2
    energies are those of incompressible materials
    (``incompressible_binding_energies``); the structure gives only the
    mass, the pressures and the depth of the CMB. The mean heat capacity
    C is taken at the returned profile, so the retained heat per unit
    mass is C * (Delta_T_G + Delta_T_D).

    Also computes the full adiabatic T(r) profile for initializing
    interior evolution solvers (SPIDER, Aragog). The profile is:
    - Core (r < R_CMB): adiabat inward from T_CMB using iron nabla_ad
      (or isothermal if nabla_ad_iron_func is None)
    - Mantle (r > R_CMB): adiabat inward from T_surf_accr using silicate
      nabla_ad (PALEOS or Gruneisen fallback)
    T_surf_accr = T_profile[-1] is the post-accretion surface
    temperature (top of the mantle adiabat), used as the initial
    condition for PROTEUS before atmospheric equilibration.

    Parameters
    ----------
    model_results : dict
        Output from ``zalmoxis.solver.main()``. Must contain keys
        'radii', 'mass_enclosed', 'pressure', 'cmb_mass'.
    core_mass_fraction : float
        Core mass fraction (0 to 1).
    T_radiative_eq : float
        Radiative equilibrium temperature [K] (starting point before
        gravitational heating), finite and above 0. Default 255 K.
    f_accretion : float
        Fraction of accretional gravitational energy retained as heat.
        Default 0.04 (White & Li 2025).
    f_differentiation : float
        Fraction of differentiation energy retained as heat.
        Default 0.50 (White & Li 2025).
    C_iron : float
        Specific heat capacity of iron [J kg^-1 K^-1]. Default 450
        (Dulong-Petit, White & Li 2025). Used as constant fallback
        when ``cp_iron_func`` is None.
    C_silicate : float
        Specific heat capacity of silicate [J kg^-1 K^-1]. Default 1250
        (Dulong-Petit, White & Li 2025). Used as constant fallback
        when ``cp_silicate_func`` is None.
    iron_melting_func : callable or None
        Function f(P [Pa]) -> T_melt [K] for the iron melting curve.
        If None, uses ``iron_melting_anzellini13`` from
        ``zalmoxis.melting_curves``.
    nabla_ad_func : callable or None
        Function f(P [Pa], T [K]) -> nabla_ad for the mantle (silicate).
        If None, uses Gruneisen fallback (gamma=1.3, K0=250 GPa, K'=4).
    nabla_ad_iron_func : callable or None
        Function f(P [Pa], T [K]) -> nabla_ad for the core (iron).
        If None, the core is set to isothermal at T_CMB.
    cp_iron_func : callable or None
        Function f(P [Pa], T [K]) -> C_p [J kg^-1 K^-1] for iron.
        If provided, the mass-weighted average over the core shells
        replaces the constant ``C_iron``.
    cp_silicate_func : callable or None
        Function f(P [Pa], T [K]) -> C_p [J kg^-1 K^-1] for silicate.
        If provided, the mass-weighted average over the mantle shells
        replaces the constant ``C_silicate``.

    Returns
    -------
    dict
        Keys:
        - 'T_cmb' : float, CMB temperature [K]
        - 'T_surf_accr' : float, post-accretion surface temperature [K]
          (= T_eq + DT_G + DT_D = top of mantle adiabat). This is the
          initial condition for PROTEUS; the atmosphere module then
          equilibrates the surface with the interior.
        - 'T_profile' : ndarray, T(r) at each Zalmoxis grid point [K]
        - 'radii' : ndarray, radial grid [m] (from model_results)
        - 'pressure' : ndarray, pressure profile [Pa]
        - 'U_differentiated' : float, binding energy of the layered
          incompressible planet [J]
        - 'U_undifferentiated' : float, binding energy of the mixed
          incompressible planet [J]
        - 'Delta_T_accretion' : float, temperature rise from accretion [K]
        - 'Delta_T_differentiation' : float, temperature rise from differentiation [K]
        - 'Delta_T_adiabat' : float, adiabatic T increase surface->CMB [K]
        - 'C_avg' : float, mean specific heat of the planet, CMF * C_iron_avg
          + (1 - CMF) * C_silicate_avg (White & Li Eq. 4) [J kg^-1 K^-1]
        - 'C_iron_avg' : float, average iron C_p [J kg^-1 K^-1]
        - 'C_silicate_avg' : float, average silicate C_p [J kg^-1 K^-1]
        - 'core_state' : str, 'liquid', 'solid', 'partial', or 'none'

    Raises
    ------
    ValueError
        If ``T_radiative_eq`` is not finite and positive, ``core_mass_fraction`` is not in
        0 to 1, or a retained share is not in 0 to 1.
    RuntimeError
        If no temperature balances the retained heat (``_balance_heat``).
    """
    if not (np.isfinite(T_radiative_eq) and T_radiative_eq > 0.0):
        raise ValueError(f'T_radiative_eq must be finite and above 0 K, got {T_radiative_eq}')

    # Import default iron melting curve if none provided
    if iron_melting_func is None:
        from zalmoxis.melting_curves import iron_melting_anzellini13

        iron_melting_func = iron_melting_anzellini13

    if nabla_ad_func is None:
        warnings.warn(
            'No nabla_ad_func provided; using Gruneisen adiabat fallback '
            "(gamma=1.3, K0=250 GPa, K'=4). Accurate at ~1 M_Earth; "
            'use PALEOS nabla_ad for super-Earths.',
            stacklevel=2,
        )

    # Extract structure profiles
    radii = np.asarray(model_results['radii'], dtype=float)
    mass_enclosed = np.asarray(model_results['mass_enclosed'], dtype=float)
    pressure = np.asarray(model_results['pressure'], dtype=float)

    total_mass = float(mass_enclosed[-1])

    U_u, U_d = incompressible_binding_energies(total_mass, core_mass_fraction)
    heat_G, heat_D = retained_heat(
        total_mass, core_mass_fraction, f_accretion, f_differentiation
    )

    # Find CMB index (closest mass_enclosed to cmb_mass)
    cmb_mass = float(model_results['cmb_mass'])
    cmb_index = int(np.argmin(np.abs(mass_enclosed - cmb_mass)))

    if not np.all(np.diff(pressure) <= 0.0):
        logger.warning('The pressure falls with depth: no mantle node is below T_surf_accr.')

    def temperature_profile(T_surf):
        """T(r) [K] of the mantle adiabat from ``T_surf`` inward and of the core below it."""
        T = np.empty_like(pressure)
        mantle = _integrate_adiabat(pressure[cmb_index:][::-1], T_surf, nabla_ad_func)[::-1]
        # An unphysical pressure that falls inward would cool the mantle with depth
        T[cmb_index:] = np.maximum(mantle, T_surf)
        T[:cmb_index] = T[cmb_index]
        if nabla_ad_iron_func is not None:
            for i in range(cmb_index, 0, -1):
                P_curr = max(float(pressure[i]), 1e3)
                P_next = max(float(pressure[i - 1]), 1e3)
                T[i - 1] = T[i] * (P_next / P_curr) ** nabla_ad_iron_func(P_curr, T[i])
        return T

    shell_mass = np.diff(mass_enclosed)

    def layer_heat_capacity(T, shells, cp_func, constant):
        """Mean heat capacity [J/kg/K] over the mass of ``shells`` with the profile ``T``."""
        mass = shell_mass[shells]
        if cp_func is None or mass.sum() <= 0.0:
            return constant
        cp = [
            cp_func(max(float(P_i), 1e3), float(T_i))
            for P_i, T_i in zip(pressure[:-1][shells], T[:-1][shells])
        ]
        return float(np.dot(cp, mass) / mass.sum())

    def heat_capacities(T_surf):
        """Mean heat capacities [J/kg/K] of iron and of silicate with the surface at ``T_surf``."""
        T = temperature_profile(T_surf)
        return (
            layer_heat_capacity(T, slice(None, cmb_index), cp_iron_func, C_iron),
            layer_heat_capacity(T, slice(cmb_index, None), cp_silicate_func, C_silicate),
        )

    def mean_heat_capacity(T_surf):
        iron, silicate = heat_capacities(T_surf)
        return core_mass_fraction * iron + (1.0 - core_mass_fraction) * silicate

    # Surface temperature after accretion, at the top of the mantle adiabat: the bulk heating
    # warms the planet from T_eq (White & Li Eq. 3, 5). The atmosphere module of PROTEUS then
    # equilibrates the surface with the interior.
    T_surf_accr, C_avg = _balance_heat(T_radiative_eq, heat_G + heat_D, mean_heat_capacity)
    C_iron_avg, C_sil_avg = heat_capacities(T_surf_accr)
    Delta_T_G, Delta_T_D = heat_G / C_avg, heat_D / C_avg
    T_profile = temperature_profile(T_surf_accr)
    T_cmb = float(T_profile[cmb_index])
    Delta_T_ad = T_cmb - T_surf_accr

    # ── Core state detection ─────────────────────────────────────────
    if core_mass_fraction <= 0:
        core_state = 'none'
    else:
        P_cmb = float(pressure[cmb_index])
        T_melt_cmb = iron_melting_func(P_cmb)

        if T_cmb > 1.05 * T_melt_cmb:
            core_state = 'liquid'
        elif T_cmb < 0.95 * T_melt_cmb:
            core_state = 'solid'
        else:
            core_state = 'partial'

    logger.info(
        f'Initial thermal state: T_CMB={T_cmb:.0f} K (DT_G={Delta_T_G:.0f}, '
        f'DT_D={Delta_T_D:.0f}, DT_ad={Delta_T_ad:.0f}), '
        f'T_surf_accr={T_surf_accr:.0f} K, C_Fe={C_iron_avg:.0f}, C_sil={C_sil_avg:.0f}, '
        f'C_avg={C_avg:.0f} J/kg/K, '
        f'core_state={core_state}, U_d={U_d:.3e} J, U_u={U_u:.3e} J'
    )

    return {
        'T_cmb': T_cmb,
        'T_surf_accr': T_surf_accr,
        'T_profile': T_profile,
        'radii': radii,
        'pressure': pressure,
        'U_differentiated': U_d,
        'U_undifferentiated': U_u,
        'Delta_T_accretion': Delta_T_G,
        'Delta_T_differentiation': Delta_T_D,
        'Delta_T_adiabat': Delta_T_ad,
        'C_avg': C_avg,
        'C_iron_avg': C_iron_avg,
        'C_silicate_avg': C_sil_avg,
        'core_state': core_state,
    }
