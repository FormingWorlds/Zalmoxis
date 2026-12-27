"""Hydrogen phase boundaries for silicate melt and water.

The weights in the mixture density approach one on the hot side of each
boundary. A weight describes miscibility at the prescribed composition.
It does not partition the bulk hydrogen between two fluids.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.constants import R as R_GAS
from scipy.optimize import brentq
from scipy.special import expit, logit

from .constants import MOLAR_MASS

MU_H2 = 2 * MOLAR_MASS['H']  # kg/mol
MU_MGSIO3 = 100.39e-3  # kg/mol

# A and B in J/mol, tau in K, silicate units per MgSiO3 formula unit.
_SILICATE = {
    'gilmore2026': (75000.0, 424000.0, 4400.0, 2),  # Gilmore & Stixrude (2026), Eqs. 1 and 8
    'rogers2025': (-6260.0, 786000.0, 4670.0, 1),  # Rogers et al. (2025), Eq. 7
}


def _coexistence(gap, crest, a, b, tau):
    """Solve for two log mole ratios and their common temperature at zero pressure.

    Notes
    -----
    With x the H2 mole fraction, write G/(RT) as ideal mixing plus q f(x),
    f = a x + c x² - d x³ (J/mol), q = (1 - T/tau)/(RT) (mol/J).
    Fix the positive gap in log(x/(1-x)) between the phases. Equal slopes
    of G give q = gap / (f'(x_poor) - f'(x_rich)). Substitution in the
    equality of tangent intercepts gives one scalar equation. Log ratios
    retain the chemical potentials when a mole fraction rounds to unity.
    """
    c, d = b - 2 * a, b - a

    def residual(u):
        """Return the scaled intercept difference in J/mol."""
        x, y = expit(u), expit(u + gap)
        log_ratio = np.logaddexp(0.0, u + gap) - np.logaddexp(0.0, u)
        return (
            log_ratio * (3 * d * (x + y) - 2 * c) / gap
            + c * (x + y)
            - 2 * d * (x * x + x * y + y * y)
        )

    poor = brentq(residual, crest - gap, crest, xtol=1e-14)
    rich = poor + gap
    x, y = expit(poor), expit(rich)
    q = gap / ((y - x) * (3 * d * (x + y) - 2 * c))
    temperature = 1 / (1 / tau + R_GAS * q)

    def potentials(u):
        """Return both partial molar Gibbs energies in units of RT."""
        x, z = expit(u), expit(-u)
        f = x * z * (a * z + b * x)
        slope = (z - x) * (a * z + b * x) + d * x * z
        if not 1 + x * z * q * (2 * c - 6 * d * x) > 0:
            raise RuntimeError('Unstable fluid on the silicate binodal')
        return np.array(
            [
                q * (f - x * slope) - np.logaddexp(0.0, u),
                q * (f + z * slope) - np.logaddexp(0.0, -u),
            ]
        )

    if not np.max(abs(potentials(poor) - potentials(rich))) < 1e-10:
        raise RuntimeError('Unequal chemical potentials on the silicate binodal')
    return poor, rich, temperature


@cache
def _silicate_curve(law):
    """Tabulate the zero-pressure boundary in K against log mole ratio.

    The critical point solves G'' = G''' = 0. The grid resolves both the
    maximum and the dilute tails. The negative A of Rogers et al. gives
    a finite poor endpoint at zero K from f'(x) = -f(x)/(1-x).
    """
    a, b, tau, _ = _SILICATE[law]
    c, d = b - 2 * a, b - a

    def critical(x):
        """Eliminate temperature between the two critical conditions."""
        return (2 * x - 1) * (2 * c - 6 * d * x) + 6 * d * x * (1 - x)

    x = brentq(critical, 0.5, 1)
    crest = logit(x)
    top = 1 / (1 / tau - R_GAS / (x * (1 - x) * (2 * c - 6 * d * x)))
    poor, rich, temp = np.array(
        [_coexistence(gap, crest, a, b, tau) for gap in np.geomspace(0.04, 6000, 2048)]
    ).T
    if a < 0:
        poor = np.append(poor, logit(-a / (2 * d)))
    axis = np.r_[poor[::-1], crest, rich]
    if not (np.all(np.diff(axis) > 0) and np.all(np.diff(np.r_[top, temp, 0]) < 0)):
        raise RuntimeError('Invalid order of silicate coexistence states')
    values = np.r_[temp[::-1], top, temp]
    return axis, np.r_[0.0, values] if a < 0 else values


def _check_inputs(pressure, fraction):
    """Require a non-negative pressure and a fraction in [0, 1]."""
    if isinstance(pressure, (bool, np.bool_)) or not (
        math.isfinite(pressure) and pressure >= 0
    ):
        raise ValueError('Pressure must be finite and non-negative')
    if isinstance(fraction, (bool, np.bool_)) or not 0 <= fraction <= 1:
        raise ValueError('Fraction must be in [0, 1]')


def h2_silicate_binodal_temperature(w_H2, P_GPa, law='gilmore2026'):
    """Return the H2 and MgSiO3 separation temperature in K.

    Parameters
    ----------
    w_H2 : float
        Hydrogen mass fraction in the binary mixture, in [0, 1].
    P_GPa : float
        Non-negative pressure in GPa.
    law : {'gilmore2026', 'rogers2025'}
        Gilmore & Stixrude (2026), Eq. 8, counts MgO and SiO2 separately.
        Rogers et al. (2025), Eq. 7, counts MgSiO3 as one unit.

    Returns
    -------
    float
        Temperature in K, zero for pure components. The default law holds
        the 10 GPa value at higher pressure. The comparison law uses the
        printed pressure dependence and vanishes at 35 GPa.
    """
    _check_inputs(P_GPa, w_H2)
    if law not in _SILICATE:
        raise ValueError(f'Unknown hydrogen and silicate law: {law}')
    if w_H2 == 0 or w_H2 == 1:
        return 0.0
    pressure = min(P_GPa, 10.0) if law == 'gilmore2026' else P_GPa
    ratio = logit(w_H2) + math.log(MU_MGSIO3 / (MU_H2 * _SILICATE[law][3]))
    axis, temperatures = _silicate_curve(law)
    # The excess energy divided by RT depends on (1 - P/35)/T alone.
    return float(np.interp(ratio, axis, temperatures, left=0.0)) * max(0.0, 1 - pressure / 35.0)


def _weight(temperature, boundary, width):
    """Return the miscible weight for a temperature, boundary and width in K."""
    if isinstance(temperature, (bool, np.bool_)) or not (
        math.isfinite(temperature) and temperature > 0
    ):
        raise ValueError('Temperature must be finite and positive')
    if isinstance(width, (bool, np.bool_)) or not (math.isfinite(width) and width >= 0):
        raise ValueError('Transition width must be finite and non-negative')
    if boundary == 0:
        return 1.0
    if width == 0:
        return float(temperature >= boundary)
    return float(expit((float(temperature) - boundary) / float(width)))


def h2_silicate_weight(P_Pa, T_K, w_H2, w_sil, T_scale=50.0, law='gilmore2026'):
    """Return the miscible weight of H2 in silicate in [0, 1].

    Parameters
    ----------
    P_Pa, T_K : float
        Non-negative pressure in Pa and positive temperature in K.
    w_H2, w_sil : float
        Local mass fractions in [0, 1]. Only their ratio enters the boundary.
    T_scale : float
        Logistic width in K, zero for a sharp boundary.
    law : str
        Parameter set of :func:`h2_silicate_binodal_temperature`.
    """
    _check_inputs(P_Pa, w_H2)
    _check_inputs(P_Pa, w_sil)
    w = w_H2 / (w_H2 + w_sil) if w_H2 else 0.0
    boundary = h2_silicate_binodal_temperature(w, P_Pa * 1e-9, law)
    return _weight(T_K, boundary, T_scale)


def mass_to_mole_fraction(w_1, w_2, mu_1, mu_2):
    """Convert mass fractions to mole fraction of component 1.

    Parameters
    ----------
    w_1 : float
        Mass fraction of component 1.
    w_2 : float
        Mass fraction of component 2.
    mu_1 : float
        Molar mass of component 1 (kg/mol).
    mu_2 : float
        Molar mass of component 2 (kg/mol).

    Returns
    -------
    float
        Mole fraction of component 1.
    """
    n1 = w_1 / mu_1
    n2 = w_2 / mu_2
    total = n1 + n2
    if total <= 0:
        return 0.0
    return n1 / total


# Parameters from Table 1 (median values of posterior)
_G25_W_H = -599.08  # J/mol, enthalpy of mixing
_G25_WV1 = -26.12  # J/(mol GPa), volume of mixing (linear in P)
_G25_WV2 = 981.78  # J/(mol GPa K^2), volume of mixing (T-dependent)
_G25_W_S = -16.08  # J/(mol K), entropy of mixing
_G25_LAMBDA1 = 2.62  # asymmetry parameter (constant)
_G25_LAMBDA2 = -0.68  # asymmetry parameter (T-dependent)
_G25_T0 = 1000.0  # K, reference temperature


def _gupta2025_W_V(T):
    """T-dependent volume of mixing parameter (Eq. A5).

    W_V = W_{V,1} + W_{V,2} / (T/T_0)^2

    Parameters
    ----------
    T : float
        Temperature in K.

    Returns
    -------
    float
        W_V in J/(mol GPa).
    """
    ratio = T / _G25_T0
    return _G25_WV1 + _G25_WV2 / (ratio * ratio)


def _gupta2025_lambda(T):
    """T-dependent asymmetry parameter (Eq. A6).

    lambda = lambda_1 + lambda_2 / (T/T_0)

    Note: first power of (T/T_0), not squared. W_V (Eq. A5) uses the
    square; lambda does not. See Gupta, Stixrude & Schlichting (2025),
    ApJL 982, L35, Eq. A6.

    Parameters
    ----------
    T : float
        Temperature in K.

    Returns
    -------
    float
        Asymmetry parameter (dimensionless).
    """
    ratio = T / _G25_T0
    return _G25_LAMBDA1 + _G25_LAMBDA2 / ratio


def _gupta2025_W(T, P_GPa):
    """Margules interaction parameter W (Eq. A4).

    W = W_H - T * W_S + P * W_V(T)

    Parameters
    ----------
    T : float
        Temperature in K.
    P_GPa : float
        Pressure in GPa.

    Returns
    -------
    float
        W in J/mol.
    """
    return _G25_W_H - T * _G25_W_S + P_GPa * _gupta2025_W_V(T)


def gupta2025_gibbs_mixing(x_H2, T, P_GPa):
    """Gibbs free energy of H2-H2O mixing per mole (Eq. A2).

    G_mix = RT [y ln(y) + (1-y) ln(1-y)] + W * y * (1-y)

    where y = x / (x + lambda * (1-x)) is the transformed composition
    (Eq. A3) accounting for asymmetric mixing.

    Parameters
    ----------
    x_H2 : float
        H2 mole fraction.
    T : float
        Temperature in K.
    P_GPa : float
        Pressure in GPa.

    Returns
    -------
    float
        Gibbs free energy of mixing in J/mol.
    """
    if x_H2 <= 0 or x_H2 >= 1:
        return 0.0

    lam = _gupta2025_lambda(T)
    # Transformed composition (Eq. A3)
    denom = x_H2 + lam * (1.0 - x_H2)
    if denom <= 0:  # pragma: no cover - x_H2 in (0,1) and lam>0 keeps denom positive; defensive
        return 0.0
    y = x_H2 / denom

    if y <= 0 or y >= 1:  # pragma: no cover - transformed composition out of range; defensive
        return 0.0

    W = _gupta2025_W(T, P_GPa)

    # Ideal mixing + asymmetric Margules
    G = R_GAS * T * (y * np.log(y) + (1.0 - y) * np.log(1.0 - y)) + W * y * (1.0 - y)
    return G


def gupta2025_critical_pressure(T):
    """Critical pressure at temperature T (Eq. A8).

    P_c = [2RT - (W_H - T * W_S)] / W_V(T)

    Above this pressure, the system is in a single phase for all compositions.

    Parameters
    ----------
    T : float
        Temperature in K.

    Returns
    -------
    float
        Critical pressure in GPa. May be negative (system is always
        single-phase at this T for all P > 0).
    """
    W_V = _gupta2025_W_V(T)
    if abs(W_V) < 1e-30:  # pragma: no cover - W_V near-zero singularity; defensive
        return np.inf
    numerator = 2.0 * R_GAS * T - (_G25_W_H - T * _G25_W_S)
    return numerator / W_V


def _gupta2025_critical_temperature_brentq(P_GPa, T_bounds=(300.0, 6000.0)):
    """Critical temperature via root finding (internal, use the fast version).

    Parameters
    ----------
    P_GPa : float
        Pressure in GPa.
    T_bounds : tuple of float
        Search interval for temperature in K.

    Returns
    -------
    float or None
        Critical temperature in K, or None if no root exists in bounds.
    """

    def residual(T):
        return gupta2025_critical_pressure(T) - P_GPa

    f_lo = residual(T_bounds[0])
    f_hi = residual(T_bounds[1])

    if f_lo * f_hi > 0:
        return None

    try:
        return brentq(residual, T_bounds[0], T_bounds[1], xtol=1.0, rtol=1e-8)
    except ValueError:  # pragma: no cover - brentq converged-flag failure; defensive
        return None


# ── Precomputed T_crit(P) lookup table ───────────────────────────────
# gupta2025_critical_temperature is called per ODE step (~150,000 times
# per structure solve). The brentq root finder is too expensive for this.
# Precompute T_crit on a log-spaced pressure grid at import time and
# interpolate in the hot path. The table build costs ~2000 brentq calls
# once; each subsequent lookup is a single np.interp.
_G25_TCRIT_LOG_P = np.linspace(-3.0, 3.5, 2000)  # log10(P/GPa): 1 MPa to ~3 TPa
_G25_TCRIT_VALS = np.full(2000, np.nan)
for _i, _logp in enumerate(_G25_TCRIT_LOG_P):
    _tc = _gupta2025_critical_temperature_brentq(10.0**_logp)
    if _tc is not None:
        _G25_TCRIT_VALS[_i] = _tc
# Fill NaN edges with boundary values for safe extrapolation
_valid = np.isfinite(_G25_TCRIT_VALS)
if np.any(_valid):
    _first = np.argmax(_valid)
    _last = len(_valid) - 1 - np.argmax(_valid[::-1])
    _G25_TCRIT_VALS[:_first] = _G25_TCRIT_VALS[_first]
    _G25_TCRIT_VALS[_last + 1 :] = _G25_TCRIT_VALS[_last]
else:  # pragma: no cover - import-time table failure; only fires if all brentq solves fail
    import warnings

    warnings.warn(
        'Gupta+2025 T_crit(P) table: all brentq solves failed. '
        'H2-H2O binodal suppression will be disabled (H2 treated as '
        'always miscible with H2O). Check binodal parameter values.',
        stacklevel=1,
    )


def gupta2025_critical_temperature(P_GPa, T_bounds=(300.0, 6000.0)):
    """Critical temperature at given pressure (inverse of P_c(T)).

    Uses a precomputed interpolation table for speed. Falls back to
    brentq for pressures outside the table range.

    Parameters
    ----------
    P_GPa : float
        Pressure in GPa.
    T_bounds : tuple of float
        Search interval for brentq fallback. Default (300, 6000).

    Returns
    -------
    float or None
        Critical temperature in K, or None if no root exists.
    """
    if P_GPa <= 0:
        return None
    log_p = math.log10(P_GPa)
    if _G25_TCRIT_LOG_P[0] <= log_p <= _G25_TCRIT_LOG_P[-1]:
        T_c = float(np.interp(log_p, _G25_TCRIT_LOG_P, _G25_TCRIT_VALS))
        if np.isfinite(T_c):
            return T_c
    # Fallback for out-of-range pressures
    return _gupta2025_critical_temperature_brentq(P_GPa, T_bounds)


def gupta2025_coexistence_compositions(T, P_GPa):
    """Coexisting H2 mole fractions from common-tangent construction (Eq. A7).

    At temperatures below the critical curve, the system separates into
    two phases: an H2-rich phase and an H2O-rich phase. This function
    finds the compositions of both phases.

    Parameters
    ----------
    T : float
        Temperature in K.
    P_GPa : float
        Pressure in GPa.

    Returns
    -------
    tuple of (float, float) or None
        (x_H2O_rich, x_H2_rich) mole fractions of H2 in each phase,
        or None if the system is single-phase (above critical curve).
    """
    P_c = gupta2025_critical_pressure(T)
    if P_GPa >= P_c:
        # Above critical pressure: single phase
        return None

    # Compute Gibbs energy on a fine grid to locate the two minima
    # of the common tangent
    n_pts = 500
    x_arr = np.linspace(0.001, 0.999, n_pts)
    G_arr = np.array([gupta2025_gibbs_mixing(x, T, P_GPa) for x in x_arr])

    # Find local minima of G
    minima = []
    for i in range(1, n_pts - 1):
        if G_arr[i] < G_arr[i - 1] and G_arr[i] < G_arr[i + 1]:
            minima.append(i)

    if len(minima) < 2:
        # No two-phase region
        return None

    # Refine: find the common tangent between first and last minimum
    i1, i2 = minima[0], minima[-1]
    x1, x2 = x_arr[i1], x_arr[i2]

    # Common tangent condition: the line from (x1, G1) to (x2, G2)
    # must be tangent to G(x) at both endpoints. Use Brent on:
    # f(x1, x2) = dG/dx(x1) - (G(x2)-G(x1))/(x2-x1) = 0
    # and similarly for x2.

    def _dG_dx(x):
        """Numerical derivative of G_mix at x."""
        dx = 1e-6
        return (
            gupta2025_gibbs_mixing(x + dx, T, P_GPa) - gupta2025_gibbs_mixing(x - dx, T, P_GPa)
        ) / (2 * dx)

    def _tangent_residual(x_pair):
        """Residual for common tangent: slope at x1 = slope at x2 = chord slope."""
        xa, xb = x_pair
        if (
            xa >= xb or xa <= 0 or xb >= 1
        ):  # pragma: no cover - fsolve out-of-bounds guard; defensive
            return [1e10, 1e10]
        Ga = gupta2025_gibbs_mixing(xa, T, P_GPa)
        Gb = gupta2025_gibbs_mixing(xb, T, P_GPa)
        chord = (Gb - Ga) / (xb - xa)
        return [_dG_dx(xa) - chord, _dG_dx(xb) - chord]

    # Simple iterative refinement from the grid minima
    from scipy.optimize import fsolve

    try:
        sol = fsolve(_tangent_residual, [x1, x2], full_output=True)
        x_sol = sol[0]
        if x_sol[0] < x_sol[1] and 0 < x_sol[0] < 1 and 0 < x_sol[1] < 1:
            return (float(x_sol[0]), float(x_sol[1]))
    except (
        Exception
    ):  # pragma: no cover - fsolve numerical failure; falls through to grid-minima
        pass

    # Fallback: return grid minima
    if 0 < x1 < x2 < 1:
        return (float(x1), float(x2))

    return None  # pragma: no cover - degenerate grid minima ordering; defensive


def gupta2025_suppression_weight(P_Pa, T_K, w_H2, w_H2O, T_scale=50.0):
    """Sigmoid suppression weight for H2-H2O miscibility.

    Returns ~1 when the system is above the critical curve (H2 miscible
    with H2O) and ~0 when below (immiscible, H2 should be suppressed).

    Parameters
    ----------
    P_Pa : float
        Pressure in Pa.
    T_K : float
        Temperature in K.
    w_H2 : float
        Mass fraction of H2.
    w_H2O : float
        Mass fraction of H2O.
    T_scale : float
        Sigmoid width in K. Default 50 K.

    Returns
    -------
    float
        Weight in [0, 1].
    """
    if w_H2 <= 0 or w_H2O <= 0:
        return 1.0

    # The Gupta+2025 model is parameterized for T >= 300 K.
    # At lower T, the W_V and lambda terms diverge (1/T^2 dependence),
    # producing unphysical critical temperatures. Return 0 (immiscible)
    # as a safe default: at T < 300 K, H2 and H2O are certainly phase-
    # separated.
    if T_K < 300.0:
        return 0.0

    P_GPa = P_Pa * 1e-9

    # The critical temperature at this pressure (fast interpolated lookup)
    T_crit = gupta2025_critical_temperature(P_GPa)

    if T_crit is None:
        # Could not find a critical temperature: assume miscible
        return 1.0

    # Floor at the H2O critical temperature (647 K). Below this, H2O
    # condenses to liquid/ice and the Margules Gibbs model (fitted to
    # supercritical DFT-MD data) is not valid. H2 and condensed H2O
    # are always immiscible, so the floor ensures correct suppression
    # for cold sub-Neptune models with condensed water layers.
    T_crit = max(T_crit, 647.0)

    if T_scale <= 0:
        return 1.0 if T_K >= T_crit else 0.0

    arg = (T_K - T_crit) / T_scale
    arg = max(min(arg, 500.0), -500.0)
    return 1.0 / (1.0 + math.exp(-arg))
