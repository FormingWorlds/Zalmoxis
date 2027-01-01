"""Water in the melt of a PALEOS MgSiO3 mantle: how far it lowers the melting curve.

Water dissolves in the melt and not in the crystals. The diluted melt has a lower chemical
potential, so it is in balance with the crystals at a lower temperature. With all water as OH in
an ideal mixture (Hirschmann et al. 2009, Eq. 13 and 14, https://doi.org/10.1016/j.pepi.2009.04.001)

    T_wet(P) = T_dry(P) / (1 + lambda / dS(P)),    lambda = -(R / M) ln(1 - x_OH),

with the entropy of melting dS and the mass M of 1 mol of silicate. ``lambda`` is also the entropy
that 1 kg of silicate gains by the dilution: the melt of the tables gets it, so that the heat of
melting belongs to the lower curve.

The water content is one constant for the whole process and all pressures. 0, the default, leaves
every curve and table as it is. Any other value needs ``mantle_melting_curve = 'equilibrium'``.
"""

from __future__ import annotations

import logging
import math
from numbers import Real

import numpy as np
from scipy.constants import R

logger = logging.getLogger('fwl.' + __name__)

MIN_WT_PCT = 0.01  # smallest content that a check of the written tables can tell from 0
WARN_WT_PCT = 15.0  # wettest MgSiO3 melt with a measured liquidus (Novella et al. 2017)
HOT_WT_PCT = 24.0  # above it the curve is too hot (Kawamoto 2004, in Hirschmann et al. 2009)
MAX_WT_PCT = 40.0  # limit of the tests of the curve and of the tables

_M_SILICATE = 59.0e-3  # kg/mol, mean oxide of a silicate melt (Hirschmann et al. 2009, p. 63)
_M_WATER = 18.015e-3  # kg/mol

# Entropy of melting [J/(kg K)] at the dry liquidus, linear in ln(1 + P / 10 GPa) between the
# nodes: a least-squares fit to the tables of melt_heat = 'twostate' and brg_entropy = 'debye893'.
_P_NODES = np.array([0.0, 3.0, 10.0, 25.0, 60.0, 135.0, 300.0, 800.0, 1700.0])  # GPa
_X_NODES = np.log1p(_P_NODES / 10.0)
_DS_NODES = np.array([424.0, 442.0, 481.3, 503.1, 639.7, 710.8, 709.3, 629.0, 529.4])

_selected = 0.0


def known_errors(wt_pct):
    """Sentences on the errors of the curve and of the tables with ``wt_pct`` [wt%] of water in the
    melt, as a list of str: none up to ``WARN_WT_PCT``, and 2 more above ``HOT_WT_PCT``."""
    errors = []
    if wt_pct > WARN_WT_PCT:
        errors.append(f'no liquidus of MgSiO3 is measured above {WARN_WT_PCT:g} wt%')
    if wt_pct > HOT_WT_PCT:
        errors += [
            'the law puts the melting temperature too high, by 164 K in the mean and 225 K at '
            f'most, in 10 measurements between {HOT_WT_PCT:g} and {MAX_WT_PCT:g} wt% and 14 to '
            '24 GPa (Kawamoto 2004)',
            'the heat of melting of the tables falls too little with water: below 800 GPa it is '
            '2 to 10 % too high relative to dry rock',
        ]
    return errors


def set_mantle_melt_water(wt_pct):
    """Select the water in the melt of the mantle, for each curve and table read after the call.

    A liquidus function that was read before the call keeps its water.

    Parameters
    ----------
    wt_pct : float
        Mass of water per mass of melt with its water [wt%]: 0, or 0.01 to 40. Each sentence of
        :func:`known_errors` for this value is logged as a warning.

    Raises
    ------
    ValueError
        For any other value; the selected content stays as it was.
    """
    global _selected
    number = isinstance(wt_pct, Real) and not isinstance(wt_pct, bool)
    if not (number and (wt_pct == 0 or MIN_WT_PCT <= wt_pct <= MAX_WT_PCT)):  # also for NaN
        raise ValueError(
            f'mantle_melt_water must be 0 or {MIN_WT_PCT:g} to {MAX_WT_PCT:g} wt%, not {wt_pct!r}'
        )
    _selected = abs(float(wt_pct))  # -0.0 is 0.0
    for error in known_errors(_selected):
        logger.warning('mantle_melt_water = %g wt%%: %s', _selected, error)


def get_mantle_melt_water():
    """Return the selected water in the melt [wt%], 0 unless it was set."""
    return _selected


def dilution_entropy(wt_pct=None):
    """Entropy that the silicate of the melt gains by its dilution with OH.

    Parameters
    ----------
    wt_pct : float, optional
        Water in the melt [wt% of the melt with its water]; by default the selected one.

    Returns
    -------
    float
        ``lambda`` = -(R / M) ln(1 - x_OH) [J/(kg K)], per kg of silicate. Each H2O gives 2 OH.
    """
    wt_pct = _selected if wt_pct is None else wt_pct
    hydroxyl, silicate = 2.0 * wt_pct / _M_WATER, (100.0 - wt_pct) / _M_SILICATE
    return R / _M_SILICATE * math.log1p(hydroxyl / silicate)


def melting_entropy(P):
    """Entropy of melting of the tables along the dry liquidus.

    Parameters
    ----------
    P : float or ndarray
        Pressure [Pa].

    Returns
    -------
    float or ndarray
        Entropy of the melt minus that of the solid [J/(kg K)], constant above 1700 GPa.
    """
    x = np.log1p(np.maximum(P, 0.0) / 1e10)
    return np.interp(x, _X_NODES, _DS_NODES)
