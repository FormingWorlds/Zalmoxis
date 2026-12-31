"""Melting curve functions for the mantle EOS phase routing.

Provides analytic solidus and liquidus curves from:

- Monteux et al. (2016, EPSL 448, 140-149): piecewise Simon-Glatzel fits
  (Eqs. 10-13). Valid up to ~400-500 GPa.
- Stixrude (2014, Phil. Trans. R. Soc. A 372, 20130076): Simon-like power
  laws fitted to Lindemann melting theory and experiments (Eqs. 1.9-1.10).
  Valid over the full super-Earth pressure range.

Available identifiers
---------------------
Solidus:
    ``'Monteux16-solidus'``
        Monteux+2016 Eqs. 10/12, piecewise (P <= 20 GPa / P > 20 GPa).
    ``'Stixrude14-solidus'``
        Stixrude (2014) Eq. 1.9 + cryoscopic Eq. 1.10 with x0=0.79.
    ``'Monteux600-solidus-tabulated'``
        Tabulated: ``melting_curves_Monteux-600/solidus.dat``.

Liquidus:
    ``'Monteux16-liquidus-A-chondritic'``
        Monteux+2016 Eqs. 11/13 A-chondritic.
    ``'Monteux16-liquidus-F-peridotitic'``
        Monteux+2016 Eqs. 11/13 F-peridotitic.
    ``'Stixrude14-liquidus'``
        Stixrude (2014) Eq. 1.9: pure MgSiO3 Simon-like power law.
    ``'PALEOS-liquidus'``
        Liquidus of a PALEOS MgSiO3 mantle, the curve that
        :func:`zalmoxis.eos.mantle_melting_curve.set_mantle_melting_curve` selects. Default:
        Belonoshko+2005 (P < 2.55 GPa) / Fei+2021 (P >= 2.55 GPa). The unified PALEOS lookups
        do not use it; they take each table's own extracted liquidus.
    ``'Monteux600-liquidus-tabulated'``
        Tabulated: ``melting_curves_Monteux-600/liquidus.dat``.

Iron melting:
    ``'Anzellini13-iron'``
        Anzellini et al. (2013) composite Simon-Glatzel law.
    ``'Sinmyo19-iron'``
        Sinmyo et al. (2019) single Simon-Glatzel law.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np
from scipy.interpolate import interp1d

from . import get_zalmoxis_root
from .eos.interpolation import require_eos_file
from .eos.mantle_melt_water import dilution_entropy, get_mantle_melt_water, melting_entropy
from .eos.mantle_melting_curve import check_mantle_melting_curve, get_mantle_melting_curve

logger = logging.getLogger('fwl.' + __name__)

# ── Valid identifiers ──────────────────────────────────────────────────

VALID_SOLIDUS = {'Monteux16-solidus', 'Stixrude14-solidus', 'Monteux600-solidus-tabulated'}
VALID_LIQUIDUS = {
    'Monteux16-liquidus-A-chondritic',
    'Monteux16-liquidus-F-peridotitic',
    'Stixrude14-liquidus',
    'PALEOS-liquidus',
    'Monteux600-liquidus-tabulated',
}
VALID_IRON_MELTING = {
    'Anzellini13-iron',
    'Sinmyo19-iron',
}


# ── Monteux+2016 analytic curves (Eqs. 10-13) ─────────────────────────

# Transition pressure between low-P and high-P parameterizations [Pa]
_P_TRANSITION = 20.0e9  # 20 GPa


def _solidus_low(P):
    """Solidus for P <= 20 GPa (Herzberg & Zhang 1996, Eq. 10)."""
    return 1661.2 * (P / 1.336e9 + 1.0) ** (1.0 / 7.437)


def _solidus_high(P):
    """Solidus for P > 20 GPa (Andrault et al. 2011 A-chondritic, Eq. 12)."""
    return 2081.8 * (P / 101.69e9 + 1.0) ** (1.0 / 1.226)


def monteux16_solidus(P):
    """Monteux+2016 solidus temperature.

    Piecewise: Eq. 10 (P <= 20 GPa) and Eq. 12 (P > 20 GPa).
    Both composition models share the same solidus.

    Parameters
    ----------
    P : float or array-like
        Pressure in Pa (must be >= 0).

    Returns
    -------
    float or ndarray
        Solidus temperature in K.
    """
    P_arr = np.atleast_1d(np.asarray(P, dtype=float))
    T = np.empty_like(P_arr)
    lo = P_arr <= _P_TRANSITION
    hi = ~lo
    T[lo] = _solidus_low(P_arr[lo])
    T[hi] = _solidus_high(P_arr[hi])
    return float(T[0]) if np.ndim(P) == 0 else T


def _liquidus_low(P):
    """Liquidus for P <= 20 GPa (Herzberg & Zhang 1996, Eq. 11)."""
    return 1982.1 * (P / 6.594e9 + 1.0) ** (1.0 / 5.374)


def _liquidus_high_F(P):
    """Liquidus for P > 20 GPa, F-peridotitic (Fiquet et al. 2010, Eq. 13)."""
    return 78.74 * (P / 4.054e6 + 1.0) ** (1.0 / 2.44)


def _liquidus_high_A(P):
    """Liquidus for P > 20 GPa, A-chondritic (Andrault et al. 2011, Eq. 13)."""
    return 2006.8 * (P / 34.65e9 + 1.0) ** (1.0 / 1.844)


def monteux16_liquidus(P, model='A-chondritic'):
    """Monteux+2016 liquidus temperature.

    Piecewise: Eq. 11 (P <= 20 GPa) and Eq. 13 (P > 20 GPa).

    Parameters
    ----------
    P : float or array-like
        Pressure in Pa (must be >= 0).
    model : str
        ``'A-chondritic'`` or ``'F-peridotitic'``.

    Returns
    -------
    float or ndarray
        Liquidus temperature in K.
    """
    P_arr = np.atleast_1d(np.asarray(P, dtype=float))
    T = np.empty_like(P_arr)
    lo = P_arr <= _P_TRANSITION
    hi = ~lo
    T[lo] = _liquidus_low(P_arr[lo])

    if model == 'A-chondritic':
        T[hi] = _liquidus_high_A(P_arr[hi])
    elif model == 'F-peridotitic':
        T[hi] = _liquidus_high_F(P_arr[hi])
    else:
        raise ValueError(f"Unknown model '{model}'. Use 'A-chondritic' or 'F-peridotitic'.")

    return float(T[0]) if np.ndim(P) == 0 else T


# ── Stixrude (2014) melting curves (Eqs. 1.9-1.10) ────────────────────

# Reference pressure and temperature for the silicate liquidus (Eq. 1.9)
_STIX14_T_REF = 5400.0  # K, MgSiO3 liquidus at P_ref
_STIX14_P_REF = 140.0e9  # Pa (140 GPa)
_STIX14_EXPONENT = 0.480

# Cryoscopic depression factor for Earth-like mantle solidus (Eq. 1.10)
# x0 = 0.79 (mole fraction of pure MgSiO3 in Earth-like mantle)
# depression = (1 - ln(x0))^{-1} = (1 - ln(0.79))^{-1}
_STIX14_X0_ROCK = 0.79
_STIX14_CRYO_FACTOR = 1.0 / (1.0 - np.log(_STIX14_X0_ROCK))  # ~0.809


def stixrude14_liquidus(P):
    """Silicate (MgSiO3) liquidus from Stixrude (2014) Eq. 1.9.

    Simon-like power law fitted to Lindemann melting theory:
    T_rock = 5400 K * (P / 140 GPa)^0.480

    Defined for all P > 0. At P = 0, returns 0 K (extrapolation).

    Parameters
    ----------
    P : float or array-like
        Pressure in Pa (must be >= 0).

    Returns
    -------
    float or ndarray
        Liquidus temperature in K.
    """
    # Scalar fast path. Skip np.atleast_1d / np.asarray / np.where
    # dispatch overhead for scalar P. The solver's RHS calls this per
    # cell and per step (millions of calls per solve); the array branch
    # below is dispatched only when P is array-like. Scalar math is
    # identical to the array np.where branch for P > 0 and the P == 0
    # branch for P == 0.
    if isinstance(P, (int, float, np.floating, np.integer)):
        return _STIX14_T_REF * (P / _STIX14_P_REF) ** _STIX14_EXPONENT if P > 0 else 0.0
    P_arr = np.atleast_1d(np.asarray(P, dtype=float))
    # Guard P=0: the power law gives 0 K at P=0
    T = np.where(
        P_arr > 0,
        _STIX14_T_REF * (P_arr / _STIX14_P_REF) ** _STIX14_EXPONENT,
        0.0,
    )
    return float(T[0]) if np.ndim(P) == 0 else T


def stixrude14_solidus(P):
    """Silicate solidus from Stixrude (2014) Eqs. 1.9 + 1.10.

    The solidus is the pure-substance liquidus (Eq. 1.9) depressed by
    the cryoscopic equation (Eq. 1.10) with x0 = 0.79 (mole fraction
    of pure MgSiO3 in an Earth-like mantle composition):

    T_solidus = T_liquidus * (1 - ln(x0))^{-1}

    With x0 = 0.79 this gives ~4370 K at 140 GPa, approximately
    consistent with the experimentally measured solidus of an Earth-like
    mantle composition (~4100 K at 140 GPa, Fiquet et al. 2010). The
    ~270 K offset is within the uncertainty of the cryoscopic model.

    Parameters
    ----------
    P : float or array-like
        Pressure in Pa (must be >= 0).

    Returns
    -------
    float or ndarray
        Solidus temperature in K.
    """
    return stixrude14_liquidus(P) * _STIX14_CRYO_FACTOR


# ── PALEOS MgSiO3 melting curve (Belonoshko+05 / Fei+21) ─────────────
# Piecewise Simon-Glatzel fit of the PALEOS tables: Belonoshko et al. (2005, PRL 94, 195701)
# Eq. 2 below P0, Fei et al. (2021, Nat. Commun. 12, 876) p. 5 above; P0 is set for continuity.

_PALEOS_P0_GPA = 2.551686137257537  # GPa, crossover pressure


def paleos_liquidus(P):
    """PALEOS MgSiO3 liquidus from Belonoshko+2005 / Fei+2021.

    Piecewise Simon-Glatzel fit:

    - P < 2.55 GPa: T = 1831 * (1 + P/4.6)^0.33  (Belonoshko+2005)
    - P >= 2.55 GPa: T = 6000 * (P/140)^0.26      (Fei+2021)

    It is the ``'PALEOS-liquidus'`` melting curve unless another one is selected
    (:func:`mantle_liquidus`). The unified PALEOS lookups do not use it; they take
    each table's own extracted liquidus.

    Parameters
    ----------
    P : float or array-like
        Pressure in Pa (must be >= 0).

    Returns
    -------
    float or ndarray
        Liquidus temperature in K.
    """
    # Scalar fast path: in the numpy density Picard loop this function is
    # called once per cell per inner iteration on scalar P; the np.atleast_1d
    # / np.asarray / np.where / float() machinery dominates the trivial
    # piecewise-power-law math. Branching on scalar P first keeps the
    # per-call overhead negligible relative to a real CHILI solve.
    if isinstance(P, (int, float)) or (hasattr(P, 'ndim') and P.ndim == 0):
        Pf = float(P)
        if Pf <= 0.0:
            return 0.0
        P_GPa = Pf * 1e-9
        if P_GPa < _PALEOS_P0_GPA:
            return 1831.0 * (1.0 + P_GPa / 4.6) ** 0.33
        return 6000.0 * (P_GPa / 140.0) ** 0.26

    P_arr = np.atleast_1d(np.asarray(P, dtype=float))
    P_GPa = P_arr * 1e-9
    T = np.where(
        P_GPa < _PALEOS_P0_GPA,
        1831.0 * (1.0 + P_GPa / 4.6) ** 0.33,
        6000.0 * (P_GPa / 140.0) ** 0.26,
    )
    # Guard P=0: avoid 0^0.26 = NaN
    T = np.where(P_arr > 0, T, 0.0)
    return T


# ── MgSiO3 liquidus from equal Gibbs energies ─────────────────────────
# Low pressure: T = shift + 1831 K (1 + P/a)^(1/c), a fit to 13 measured melting points below
# 17 GPa; the shift gives the value of paleos_liquidus at 1 bar.
_EQ_LOW_A_GPA = 2.6125606
_EQ_LOW_C = 5.4778399
_EQ_LOW_SHIFT = 0.00034135  # K
# Above the joint: ln(T / T150) = a1 x + a2 x^2 + a3 x^3 + a4 x^4 with x = ln(P / 150 GPa)
_EQ_COEFFS = (0.273855, -0.0362974, 0.0167075, -0.000749866)
_EQ_JOINT_GPA = 21.6393084037  # crossing of the 2 laws
_EQ_REF_GPA = 150.0  # paleos_liquidus holds from here on
_EQ_REF_T = paleos_liquidus(_EQ_REF_GPA * 1e9)  # 6108.6 K


def _equilibrium_low(P_GPa):
    """Liquidus [K] below the joint: Simon-Glatzel law of the measured points."""
    return _EQ_LOW_SHIFT + 1831.0 * (1.0 + P_GPa / _EQ_LOW_A_GPA) ** (1.0 / _EQ_LOW_C)


def _equilibrium_high(P_GPa):
    """Liquidus [K] from the joint to 150 GPa: one Gibbs energy of the 2 phases."""
    x = np.log(P_GPa / _EQ_REF_GPA)
    a1, a2, a3, a4 = _EQ_COEFFS
    return _EQ_REF_T * np.exp(x * (a1 + x * (a2 + x * (a3 + x * a4))))


def equilibrium_liquidus(P):
    """MgSiO3 liquidus at which the melt and the solid of the tables have one Gibbs energy.

    - P < 21.64 GPa: a fit to measured melting points (Boyd et al. 1964, Presnall and Gasparik
      1990, Shen and Lazor 1995). It does not follow from the tables, whose solid is
      bridgmanite from 12 GPa on, where nature has other phases.
    - 21.64 to 150 GPa: the temperature at which G(melt) - G(bridgmanite) is 2.2984 MJ/kg,
      its value at 150 GPa and 6108.6 K; the 2 tables have different zeros of the energy.
      The polynomial is within 0.31 K of that temperature. Melt: ``melt_heat = 'twostate'``;
      bridgmanite: ``brg_entropy = 'debye893'``.
    - P > 150 GPa: :func:`paleos_liquidus`.

    Parameters
    ----------
    P : float or array-like
        Pressure [Pa].

    Returns
    -------
    float or ndarray
        Liquidus temperature [K]; 0 for P <= 0, as in :func:`paleos_liquidus`, NaN for NaN.
    """
    # Scalar path: the solvers call the curve once per cell, so it takes 1 branch only.
    if np.ndim(P) == 0:
        P = float(P)
        P_GPa = P * 1e-9
        if not (P > 0.0 and P_GPa <= _EQ_REF_GPA):
            return paleos_liquidus(P)
        law = _equilibrium_low if P_GPa < _EQ_JOINT_GPA else _equilibrium_high
        return float(law(P_GPa))

    P_arr = np.atleast_1d(np.asarray(P, dtype=float))
    P_GPa = P_arr * 1e-9
    T = np.where(np.isnan(P_GPa), np.nan, 0.0)
    low = (P_arr > 0.0) & (P_GPa < _EQ_JOINT_GPA)
    high = (P_GPa >= _EQ_JOINT_GPA) & (P_GPa <= _EQ_REF_GPA)
    above = P_GPa > _EQ_REF_GPA
    T[low] = _equilibrium_low(P_GPa[low])
    T[high] = _equilibrium_high(P_GPa[high])
    T[above] = paleos_liquidus(P_arr[above])
    return T


@lru_cache(maxsize=None)
def _wet_liquidus(wt_pct):
    """The liquidus of a melt with ``wt_pct`` of water [wt%], one function for each content, as
    the caches of the solvers know a curve by its function."""
    dilution = dilution_entropy(wt_pct)

    def wet_liquidus(P):
        """Liquidus [K] of a pressure [Pa]: the dry one over 1 + lambda / dS."""
        T = equilibrium_liquidus(P) / (1.0 + dilution / melting_entropy(P))
        return float(T) if np.ndim(P) == 0 else T

    return wet_liquidus


def mantle_liquidus():
    """The liquidus function of a PALEOS MgSiO3 mantle that the process has selected.

    Every reader takes the curve from here or from the identifier ``'PALEOS-liquidus'``.

    Returns
    -------
    callable
        :func:`paleos_liquidus` or :func:`equilibrium_liquidus`, pressure [Pa] to
        temperature [K]. With water in the melt (:mod:`zalmoxis.eos.mantle_melt_water`) the
        second one, lowered by its dilution of the melt.

    Raises
    ------
    ValueError
        When the selected curve does not belong to the selected melt, bridgmanite and water
        (:func:`zalmoxis.eos.mantle_melting_curve.check_mantle_melting_curve`).
    """
    check_mantle_melting_curve()
    if water := get_mantle_melt_water():
        return _wet_liquidus(water)
    curves = {'paleos': paleos_liquidus, 'equilibrium': equilibrium_liquidus}
    return curves[get_mantle_melting_curve()]


def check_wet_solidus(T_solidus, T_liquidus):
    """Refuse a solidus that does not belong to the liquidus of a melt with water.

    Parameters
    ----------
    T_solidus, T_liquidus : array_like
        Melting curves at the same pressures [K].

    Raises
    ------
    ValueError
        Unless the solidus is the same share, at most 1, of the liquidus at each pressure.
    """
    share = np.asarray(T_solidus) / np.asarray(T_liquidus)
    if not (np.ptp(share) < 1e-6 and share.max() < 1.0 + 1e-6):  # also for NaN
        raise ValueError(
            f'the solidus with {get_mantle_melt_water():g} wt% of water in the melt must be the '
            'same share of the liquidus at each pressure, at most 1'
        )


def check_liquidus(liquidus_func, solidus_func=None):
    """Refuse a liquidus of the caller that is not the selected one, when that is ``'equilibrium'``.

    Parameters
    ----------
    liquidus_func : callable or None
        Temperature [K] of a pressure [Pa]; None where no layer needs a melting curve.
    solidus_func : callable or None
        Solidus [K] of a pressure [Pa] that is used with it. Read only with water in the melt.

    Raises
    ------
    ValueError
        When the liquidus is more than 0.01 K off at 25 GPa, or with water in the melt also at
        1 bar or 135 GPa; for a reason of :func:`check_wet_solidus` or :func:`mantle_liquidus`.
    """
    selected = mantle_liquidus()
    if selected is paleos_liquidus or liquidus_func is None:
        return
    wet = get_mantle_melt_water() > 0
    pressures = (1e5, 25e9, 135e9) if wet else (25e9,)
    found = [float(np.ravel(liquidus_func(P))[0]) for P in pressures]
    for P, T in zip(pressures, found):
        if not abs(T - selected(P)) < 0.01:
            raise ValueError(
                f"mantle_melting_curve = 'equilibrium' needs the liquidus of mantle_liquidus(): "
                f'the given one gives {T:.2f} K at {P / 1e9:g} GPa, not {selected(P):.2f} K'
            )
    if wet and solidus_func is not None:
        check_wet_solidus([float(np.ravel(solidus_func(P))[0]) for P in pressures], found)


# ── Iron melting curves ────────────────────────────────────────────────


def iron_melting_anzellini13(P):
    """Iron melting temperature from Anzellini et al. (2013).

    Composite Simon-Glatzel law matching the PALEOS iron phase diagram:

    - Below 98.5 GPa (gamma-Fe / liquid): Eq. 2 from Anzellini+2013
    - Above 98.5 GPa (epsilon-Fe / liquid): Eq. 3 from Anzellini+2013

    Note: the gamma-Fe branch is parameterized relative to (P0=5.2 GPa,
    T0=1991 K). Below P0, the formula extrapolates to lower temperatures
    (non-physical: melting should increase with P). For P < 1 GPa, this
    function clamps to the 1 atm melting point of pure iron (1811 K).
    The epsilon-Fe branch (P > 98.5 GPa) is the relevant one for
    planetary cores.

    Parameters
    ----------
    P : float or array-like
        Pressure [Pa].

    Returns
    -------
    float or ndarray
        Melting temperature [K].

    References
    ----------
    Anzellini, S. et al. (2013). Science, 340, 464-466.
    """
    P_arr = np.atleast_1d(np.asarray(P, dtype=float))
    P_GPa = P_arr / 1e9

    P0_GPa = 5.2  # Reference pressure [GPa]
    T0 = 1991.0  # Reference temperature [K]
    Pt_GPa = 98.5  # Triple point pressure [GPa]
    Tt = 3712.0  # Triple point temperature [K]
    T_1atm = 1811.0  # 1 atm melting point of pure iron [K]

    T = np.where(
        P_GPa < Pt_GPa,
        T0 * ((P_GPa - P0_GPa) / 27.39 + 1.0) ** (1.0 / 2.38),
        Tt * ((P_GPa - Pt_GPa) / 161.2 + 1.0) ** (1.0 / 1.72),
    )
    # Clamp to 1 atm melting point for low pressures where the
    # Simon-Glatzel extrapolation is non-physical
    T = np.maximum(T, T_1atm)
    return float(T[0]) if np.ndim(P) == 0 else T


def iron_melting_sinmyo19(P):
    """Iron melting temperature from Sinmyo et al. (2019).

    Single Simon-Glatzel law valid to ~290 GPa:
    T = T* * (P / a + 1)^b

    Parameters
    ----------
    P : float or array-like
        Pressure [Pa].

    Returns
    -------
    float or ndarray
        Melting temperature [K].

    References
    ----------
    Sinmyo, R. et al. (2019). EPSL, 510, 45-52.
    """
    P_arr = np.atleast_1d(np.asarray(P, dtype=float))

    T_star = 1811.0  # Reference temperature [K]
    a = 134.69e9  # Reference pressure [Pa]
    b = 0.93  # Exponent [-]

    T = T_star * (P_arr / a + 1.0) ** b
    return float(T[0]) if np.ndim(P) == 0 else T


# ── Tabulated melting curves ───────────────────────────────────────────


def _load_tabulated_curve(filepath):
    """Load a tabulated melting curve from a text file.

    Parameters
    ----------
    filepath : str
        Path to file with two columns: P [Pa], T [K].

    Returns
    -------
    callable
        Interpolation function f(P) -> T. Returns NaN outside the table range.
    """
    require_eos_file(filepath)
    data = np.loadtxt(filepath, comments='#')
    pressures = data[:, 0]
    temperatures = data[:, 1]
    return interp1d(
        pressures, temperatures, kind='linear', bounds_error=False, fill_value=np.nan
    )


# ── Dispatcher ─────────────────────────────────────────────────────────


def get_melting_curve_function(curve_id):
    """Return a callable melting curve f(P [Pa]) -> T [K] for the given identifier.

    Parameters
    ----------
    curve_id : str
        Melting curve identifier. See module docstring for valid values.

    Returns
    -------
    callable
        Function accepting pressure in Pa (scalar or array) and returning
        temperature in K.

    Raises
    ------
    ValueError
        If ``curve_id`` is not recognized.
    """
    if curve_id == 'Monteux16-solidus':
        return monteux16_solidus

    elif curve_id == 'Monteux16-liquidus-A-chondritic':

        def _liq(P):
            return monteux16_liquidus(P, model='A-chondritic')

        return _liq

    elif curve_id == 'Monteux16-liquidus-F-peridotitic':

        def _liq(P):
            return monteux16_liquidus(P, model='F-peridotitic')

        return _liq

    elif curve_id == 'Stixrude14-solidus':
        return stixrude14_solidus

    elif curve_id == 'Stixrude14-liquidus':
        return stixrude14_liquidus

    elif curve_id == 'PALEOS-liquidus':
        return mantle_liquidus()

    elif curve_id == 'Monteux600-solidus-tabulated':
        return _load_tabulated_curve(
            os.path.join(
                get_zalmoxis_root(), 'data', 'melting_curves_Monteux-600', 'solidus.dat'
            )
        )

    elif curve_id == 'Monteux600-liquidus-tabulated':
        return _load_tabulated_curve(
            os.path.join(
                get_zalmoxis_root(), 'data', 'melting_curves_Monteux-600', 'liquidus.dat'
            )
        )

    elif curve_id == 'Anzellini13-iron':
        return iron_melting_anzellini13

    elif curve_id == 'Sinmyo19-iron':
        return iron_melting_sinmyo19

    else:
        all_valid = sorted(VALID_SOLIDUS | VALID_LIQUIDUS | VALID_IRON_MELTING)
        raise ValueError(f"Unknown melting curve '{curve_id}'. Valid values: {all_valid}")


def get_solidus_liquidus_functions(
    solidus_id='Stixrude14-solidus',
    liquidus_id='Stixrude14-liquidus',
):
    """Load solidus and liquidus functions by config identifier.

    Parameters
    ----------
    solidus_id : str
        Solidus curve identifier.
    liquidus_id : str
        Liquidus curve identifier.

    Returns
    -------
    tuple of callable
        ``(solidus_func, liquidus_func)``
    """
    return get_melting_curve_function(solidus_id), get_melting_curve_function(liquidus_id)


def derive_solidus_from_liquidus(liquidus_func, mushy_zone_factor):
    """Derive a solidus curve as a fixed fraction of a liquidus curve.

    Parameters
    ----------
    liquidus_func : callable
        Liquidus temperature as a function of pressure, ``T = liquidus_func(P)``.
    mushy_zone_factor : float
        Solidus-to-liquidus temperature ratio, in [0.7, 1.0]. 1.0 collapses
        the mushy zone to zero width.

    Returns
    -------
    callable
        Solidus temperature as a function of pressure, ``T = solidus_func(P)``.
    """

    def solidus_func(P):
        return liquidus_func(P) * mushy_zone_factor

    return solidus_func
