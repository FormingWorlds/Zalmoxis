"""Hydrogen shared between silicate melt and a hydrogen-rich fluid at one interface.

The functions take the pressure and the temperature of the interface as arguments, and the
masses in contact there. They read no planet, so the interface can lie at the surface of the
mantle or further out. All compositions are for H2 and MgSiO3 alone.

Notes
-----
Range of the result:

- 2 to 10 GPa, below the critical temperature: common tangent of the Gibbs energy. Its
  parameters come from simulations at 1.41 to 10.42 GPa and 2500 to 8000 K.
- Above 10 GPa: the law is held at 10 GPa.
- Below 2 GPa: the tangent at 2 GPa, carried to lower pressure with the fugacity of the gas.
- At and above the critical temperature of 2 GPa, 3489 K: one fluid from 2 GPa up. Below 2 GPa
  the contents continue without a jump. The only simulation with two fluids there, at 1.65 GPa,
  disagrees.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import numpy as np
from scipy.constants import R as R_GAS
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit, logit

from .binodal import _SILICATE, _SILICATE_P0, MU_H2, MU_MGSIO3, _check_inputs, _coexistence

logger = logging.getLogger(__name__)

P_JOIN = 2.0  # GPa: the simulations carry the pressure above, the gas fugacity below
P_HOLD = 10.0  # GPa: end of the simulations, the law is held above
V_H2_MELT = 1.06e-5  # m3/mol, H2 dissolved in basalt, Hirschmann et al. (2012)
# ln(fugacity/P) of H2 = sum of c P^m (1000 K / T)^n with P in GPa: fit of the CALLIOPE module
# h2_melt to Chabrier & Debras (2021), 1400 to 5000 K and 0.005 to 3.2 GPa
_LN_PHI = (
    (1, 0, -0.14474),
    (1, 1, 1.66607),
    (1, 2, 0.14289),
    (2, 1, 0.01431),
    (2, 2, -0.1261),
)
_MELTING_ENTROPY = 7.5  # R per MgSiO3, Marcum, Stixrude & Young (2026), Eq. 18


class SilicateLaw(NamedTuple):
    """Gibbs energy of mixing of H2 and silicate melt, Gilmore & Stixrude (2026), Eq. 8.

    G = R T [x ln x + (1-x) ln(1-x)] + x (1-x) [a (1-x) + b x] (1 - T/tau - P/p0), with ``a``
    and ``b`` in J/mol, ``tau`` in K and ``p0`` in GPa. ``x`` is the mole fraction of H2 and
    ``units`` the number of silicate units per MgSiO3, 2 when MgO and SiO2 count separately.
    """

    a: float
    b: float
    tau: float
    units: int
    p0: float = _SILICATE_P0


GILMORE2026 = SilicateLaw(*_SILICATE['gilmore2026'])


@dataclass(frozen=True)
class FluidPair:
    """Hydrogen content of the melt and of the fluid at one pressure and temperature.

    Attributes
    ----------
    one_fluid : bool
        True where melt and hydrogen mix in every proportion; the contents are then None.
    x_melt, x_fluid : float or None
        Mole fraction of H2 on the basis of the law.
    w_melt, w_fluid : float or None
        Mass fraction of H2.
    extended : bool
        True at and above the critical temperature of 2 GPa, where the contents below 2 GPa
        extend the law. The only simulation with two fluids there, at 1.65 GPa, disagrees.
    """

    one_fluid: bool
    extended: bool
    x_melt: float | None = None
    x_fluid: float | None = None
    w_melt: float | None = None
    w_fluid: float | None = None


@dataclass(frozen=True)
class Saturation:
    """Hydrogen of a closed amount of melt and fluid.

    Attributes
    ----------
    status : str
        ``'saturated'`` (melt and fluid), ``'undersaturated'`` (melt alone), ``'no_melt'``
        (fluid alone) or ``'one_fluid'`` (no split exists).
    pressure, temperature : float
        State of the interface in Pa and K.
    dissolved : float or None
        H2 in the melt in kg, None for one fluid.
    fluid_mass : float or None
        Mass of the fluid with its silicate in kg, None for one fluid.
    fluids : FluidPair
        Contents at saturation.
    """

    status: str
    pressure: float
    temperature: float
    dissolved: float | None
    fluid_mass: float | None
    fluids: FluidPair


def _interaction(P_GPa, T_K, law):
    """Return (1 - T/tau - P/p0)/(R T) in mol/J, with the pressure held between 2 and 10 GPa."""
    p = np.clip(P_GPa, P_JOIN, P_HOLD)
    return (1.0 - T_K / law.tau - p / law.p0) / (R_GAS * T_K)


def _excess(x, k, law):
    """Return ln(activity/x) of H2 at the mole fraction ``x`` and the interaction ``k``."""
    return k * (1.0 - x) ** 2 * (law.a + 2.0 * (law.b - law.a) * x)


@cache
def _critical_point(law):
    """Return the interaction in mol/J and the mole fraction at the critical point.

    Both the slope of ln(activity) and its derivative vanish there. With c = b - 2 a and
    d = b - a this gives 9 d x^2 - (6 d + 2 c) x + c = 0, of which the larger root is stable.
    """
    if not 4 * law.b > 5 * law.a:
        raise ValueError(f'The law must have 4 b > 5 a, got {law}')
    c, d = law.b - 2 * law.a, law.b - law.a
    x = (3 * d + c + math.sqrt((3 * d + c) ** 2 - 9 * c * d)) / (9 * d)
    return 1 / (x * (1 - x) * (6 * d * x - 2 * c)), x


def critical_temperature(P_Pa, law=GILMORE2026):
    """Return the temperature in K from which H2 and silicate melt are one fluid.

    Parameters
    ----------
    P_Pa : float
        Non-negative pressure in Pa, held between 2 and 10 GPa.
    law : SilicateLaw
        Parameters of the Gibbs energy.
    """
    _check_inputs(P_Pa)
    p = min(max(P_Pa * 1e-9, P_JOIN), P_HOLD)
    return (1 - p / law.p0) / (1 / law.tau + R_GAS * _critical_point(law)[0])


@cache
def _two_fluids(law):
    """Return splines of ln[x/(1-x)] of melt and fluid against sqrt(k/k_crit - 1).

    Both are smooth in this variable through the critical point. The table ends near 100 K,
    where the fluid is pure H2 to rounding.
    """
    k_crit, x_crit = _critical_point(law)
    crest = logit(x_crit)
    gaps = np.geomspace(0.04, 600.0, 700)
    poor, rich, temp = np.array(
        [_coexistence(gap, crest, law.a, law.b, law.tau) for gap in gaps]
    ).T
    k = (1 / temp - 1 / law.tau) / R_GAS
    s = np.r_[0.0, np.sqrt(k / k_crit - 1)]
    if not np.all(np.diff(s) > 0):
        raise RuntimeError('Invalid order of silicate coexistence states')
    return s[-1], CubicSpline(s, np.r_[crest, poor]), CubicSpline(s, np.r_[crest, rich])


def _end(k, law, side):
    """Return ln[x/(1-x)] of the melt (side 1) or the fluid (side 2) for k above critical."""
    table = _two_fluids(law)
    s = np.sqrt(np.maximum(k / _critical_point(law)[0] - 1, 0.0))
    return table[side](np.minimum(s, table[0]))


def _flattest_fraction(k, law):
    """Return the mole fraction where ln(activity) of H2 rises least, at most 1.

    With t = 1/x the condition is t^3 + p t - q = 0, which has one real root for p > 0.
    """
    c, d = law.b - 2 * law.a, 3 * (law.b - law.a)
    p, q = 2 * k * (c + d), 4 * k * d
    if k <= 0:
        return 1.0
    root = 2 * math.sqrt(p / 3) * math.sinh(math.asinh(1.5 * q / p * math.sqrt(3 / p)) / 3)
    return min(1 / root, 1.0)


def _ln_phi(P_GPa, T_K):
    """Return ln(fugacity/P) of molecular H2."""
    return sum(c * P_GPa**m * (1e3 / T_K) ** n for m, n, c in _LN_PHI)


def _ln_gas_activity(P_GPa, T_K, h2_share):
    """Return ln of the H2 activity of the gas against pure H2, at 2 GPa for lower pressures.

    Below 2 GPa the fugacity of the gas and the volume of the dissolved H2 carry the
    pressure, as in the CALLIOPE module h2_melt. The gases mix ideally.
    """
    ln_a = math.log(h2_share)
    if P_GPa >= P_JOIN:
        return ln_a
    volume = V_H2_MELT * (P_JOIN - P_GPa) * 1e9 / (R_GAS * T_K)
    fugacity = _ln_phi(P_GPa, T_K) - _ln_phi(P_JOIN, T_K)
    return min(ln_a + math.log(P_GPa / P_JOIN) + fugacity + volume, 0.0)


def _melt_fraction_of_h2(ln_r, k, law):
    """Return the mole fraction of H2 in melt under a gas with the H2 activity exp(ln_r).

    Dilute H2 gets the activity r of the gas and pure H2 the largest activity of the melt:
    a = r/(1 + r (1/a_max - 1)). ``a_max`` is that of the melt beside the fluid. Without two
    fluids it is the activity where ln(a) rises least, which joins at the critical point.
    """
    if k > _critical_point(law)[0]:
        x_max = float(expit(_end(k, law, 1)))
    else:
        x_max = _flattest_fraction(k, law)
    if ln_r == 0:
        return x_max
    ln_max = math.log(x_max) + _excess(x_max, k, law)
    ln_a = ln_r - math.log1p(math.exp(ln_r) * math.expm1(-ln_max))

    def residual(u):
        """Return the activity difference at the mole fraction exp(u)."""
        return u + _excess(math.exp(u), k, law) - ln_a

    low = ln_a - abs(k) * (abs(law.a) + 2 * abs(law.b - law.a)) - 1.0
    high = math.log(x_max)
    if residual(high) <= 0:
        return x_max
    return math.exp(brentq(residual, low, high, xtol=1e-14, rtol=1e-15))


def _mass_fraction(x, law):
    """Convert the mole fraction of H2 on the basis of ``law`` to a mass fraction."""
    return x * MU_H2 / (x * MU_H2 + (1 - x) * MU_MGSIO3 / law.units)


def fluid_hydrogen(P_Pa, T_K, law=GILMORE2026):
    """Return the H2 mass fraction of the hydrogen-rich fluid for arrays of states.

    Parameters
    ----------
    P_Pa, T_K : float or numpy.ndarray
        Pressure in Pa and temperature in K, positive.
    law : SilicateLaw
        Parameters of the Gibbs energy.

    Returns
    -------
    numpy.ndarray
        Mass fraction; the critical one where the law has no second fluid, an assumption.
    """
    k = _interaction(np.asarray(P_Pa) * 1e-9, np.asarray(T_K, float), law)
    return _mass_fraction(expit(_end(k, law, 2)), law)


def coexisting_fluids(P_Pa, T_K, h2_share=1.0, law=GILMORE2026):
    """Return the H2 content of silicate melt and of the fluid in equilibrium with it.

    Parameters
    ----------
    P_Pa : float
        Pressure of the interface in Pa, non-negative.
    T_K : float
        Temperature of the interface in K, at least 100.
    h2_share : float
        Mole fraction of H2 in the gas, in [0, 1]; the other gases do not dissolve. It acts
        on the melt only.
    law : SilicateLaw
        Parameters of the Gibbs energy.

    Returns
    -------
    FluidPair
        One fluid at 2 GPa or more from the critical temperature up, and below 2 GPa where
        the melt would hold more H2 than the critical mixture.

    Raises
    ------
    ValueError
        If a pressure, a temperature or a share is outside its range or not a number.
    """
    _check_inputs(P_Pa, h2_share)
    if isinstance(T_K, (bool, np.bool_)) or not (math.isfinite(T_K) and T_K >= 100):
        raise ValueError('Temperature must be finite and at least 100 K')
    P_GPa, T_K = float(P_Pa) * 1e-9, float(T_K)
    k = float(_interaction(P_GPa, T_K, law))
    k_crit, x_crit = _critical_point(law)
    split = k > k_crit * (1 + 1e-13)
    extended = T_K >= critical_temperature(P_JOIN * 1e9, law)
    if not split and P_GPa >= P_JOIN:
        return FluidPair(True, extended)
    if h2_share == 0 or P_GPa == 0:
        x_melt = 0.0
    else:
        x_melt = _melt_fraction_of_h2(_ln_gas_activity(P_GPa, T_K, h2_share), k, law)
    if x_melt > x_crit:
        return FluidPair(True, extended)
    x_fluid = float(expit(_end(k, law, 2)))
    contents = (float(_mass_fraction(x, law)) for x in (x_melt, x_fluid))
    return FluidPair(False, extended, x_melt, x_fluid, *contents)


def saturate_melt(P_Pa, T_K, melt_mass, hydrogen_mass, law=GILMORE2026):
    """Share hydrogen between silicate melt and a fluid that are in contact.

    Parameters
    ----------
    P_Pa, T_K : float
        Pressure in Pa and temperature in K of the interface.
    melt_mass : float
        Molten silicate in contact with the hydrogen in kg, without H2. The part that enters
        the fluid counts here too.
    hydrogen_mass : float
        All H2 of melt and fluid in kg.
    law : SilicateLaw
        Parameters of the Gibbs energy.

    Returns
    -------
    Saturation
        Dissolved H2 and mass of the fluid in kg, and a status. Melt and fluid keep both
        masses: with the bulk fraction w, the fluid holds (w - w_melt)/(w_fluid - w_melt).

    Raises
    ------
    ValueError
        If an input is outside its range, or both masses are zero.
    """
    for mass in (melt_mass, hydrogen_mass):
        if isinstance(mass, (bool, np.bool_)) or not (math.isfinite(mass) and mass >= 0):
            raise ValueError('Mass must be finite and non-negative')
    total = melt_mass + hydrogen_mass
    if total == 0:
        raise ValueError('Melt and hydrogen are both absent')
    fluids = coexisting_fluids(P_Pa, T_K, law=law)
    state = P_Pa * 1e-9, T_K
    if fluids.one_fluid:
        logger.warning('Melt and hydrogen are one fluid at %.4g GPa and %.0f K', *state)
        return Saturation('one_fluid', P_Pa, T_K, None, None, fluids)
    if fluids.extended:
        logger.warning(
            'Hydrogen at %.4g GPa and %.0f K: the content of the melt extends the simulations '
            'above the critical temperature',
            *state,
        )
    bulk = hydrogen_mass / total
    if bulk <= fluids.w_melt:
        return Saturation('undersaturated', P_Pa, T_K, hydrogen_mass, 0.0, fluids)
    if bulk >= fluids.w_fluid:
        return Saturation('no_melt', P_Pa, T_K, 0.0, total, fluids)
    fluid = total * (bulk - fluids.w_melt) / (fluids.w_fluid - fluids.w_melt)
    return Saturation('saturated', P_Pa, T_K, (total - fluid) * fluids.w_melt, fluid, fluids)


def liquidus_factor(w_h2, P_Pa, T_K, law=GILMORE2026):
    """Return the liquidus of melt with H2 over the dry one at the same pressure.

    Parameters
    ----------
    w_h2 : float
        Mass fraction of H2 in the melt, in [0, 1).
    P_Pa, T_K : float or numpy.ndarray
        Pressure in Pa and temperature in K at which the activity is taken.
    law : SilicateLaw
        Parameters of the Gibbs energy.

    Returns
    -------
    float or numpy.ndarray
        Factor in (0, 1]: 1/(1 - ln(a)/7.5) from Marcum et al. (2026), Eqs. 17 and 18.
        ``a`` is the activity of MgSiO3, that of one silicate unit to the power ``units``.
    """
    ratio = w_h2 / MU_H2 / (law.units * (1 - w_h2) / MU_MGSIO3)  # H2 per silicate unit
    x = ratio / (1 + ratio)
    k = _interaction(np.asarray(P_Pa) * 1e-9, T_K, law)
    excess = k * x**2 * (law.b + 2 * (law.a - law.b) * (1 - x))
    ln_a = law.units * np.minimum(excess - np.log1p(ratio), 0.0)
    return 1 / (1 - ln_a / _MELTING_ENTROPY)
