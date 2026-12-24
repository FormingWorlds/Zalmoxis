"""Entropy of bridgmanite and post-perovskite in the PALEOS MgSiO3 tables.

PALEOS takes bridgmanite from Wolf et al. (2015, https://doi.org/10.1002/2015JB012108) with a
Debye temperature of 1000 K; their volume data constrain it to 991 +- 77 K (p. 7470). This
gives an entropy of 44.7 J/(mol K) at 298 K, where Akaogi et al. (2008,
https://doi.org/10.1007/s00269-008-0222-x, Table 3) measured 57.93 +- 0.32.

This module adds the difference of 2 Debye functions to the 2 phases: 893 K, the value of
Stixrude and Lithgow-Bertelloni (2024, https://doi.org/10.1093/gji/ggae126, Table C1), minus
1000 K. One free energy f(T), without its zero-point part, gives the shifts of s, cp, cv and u.
Density and expansivity do not change, and nabla_ad = alpha P / (rho cp) follows the new cp.

The option holds for the whole process, so every reader of the tables uses one entropy.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import R
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

from .registry_guard import StaleTableError

BRG_ENTROPY_OPTIONS = ('debye893', 'paleos')

_THETA_PALEOS, _THETA = 1000.0, 893.0  # Debye temperatures [K]
_R_5_ATOMS = 5.0 * R / 0.100387  # J/(kg K), with the MgSiO3 molar mass of PALEOS

# (P [Pa], T [K], s [J/(kg K)], shifted) in PALEOS v2 (Zenodo 25242964): pyroxene, bridgmanite
# at 2 states and post-perovskite, away from the phase boundaries, so a coarser grid agrees.
_REFERENCE = (
    (10**9.5, 10**3.0, 1930.33, False),
    (10**10.5, 10**3.0, 1527.32, True),
    (10**11.0, 10**3.3, 2136.55, True),
    (10**11.3, 10**3.4, 2205.87, True),
)
# A full change of the Debye temperature in PALEOS differs from the shift by up to 7 J/(kg K).
_REFERENCE_TOL = 10.0

_selected = BRG_ENTROPY_OPTIONS[0]


def set_brg_entropy(option):
    """Select the bridgmanite entropy of this process: ``'debye893'`` or ``'paleos'``."""
    global _selected
    if not (isinstance(option, str) and option in BRG_ENTROPY_OPTIONS):
        raise ValueError(f'brg_entropy must be one of {BRG_ENTROPY_OPTIONS}, not {option!r}')
    _selected = option


def get_brg_entropy():
    """Return the selected bridgmanite entropy, ``'debye893'`` unless it was set."""
    return _selected


def as_in_file():
    """Whether the tables are read with the bridgmanite entropy that the files hold."""
    return _selected == 'paleos'


def _debye(theta, T):
    """Entropy s, heat capacity c [J/(kg K)] and thermal energy u [J/kg] of a Debye solid of
    MgSiO3 with Debye temperature ``theta`` [K] at ``T`` [K].

    They follow from f = n R T [3 ln(1 - exp(-x)) - D3(x)] with x = theta / T, 5 atoms per
    formula (n R per kg) and x D3' = 3 x / (exp(x) - 1) - 3 D3: s = -df/dT, u = f + T s and
    c = du/dT.
    """
    x = theta / T
    d3 = 3.0 / x**3 * quad(lambda y: y**3 / np.expm1(y), 0.0, x)[0]
    s = _R_5_ATOMS * (4.0 * d3 - 3.0 * np.log(-np.expm1(-x)))
    c = _R_5_ATOMS * (12.0 * d3 - 9.0 * x / np.expm1(x))
    return np.array([s, c, 3.0 * _R_5_ATOMS * T * d3])


def debye_shift(T):
    """Shift of bridgmanite and post-perovskite from a Debye temperature of 1000 K to 893 K.

    Parameters
    ----------
    T : array_like
        Temperatures [K].

    Returns
    -------
    ndarray, shape (3, n)
        Shifts of s, of cp and cv [J/(kg K)] and of u [J/kg].
    """
    return np.array([_debye(_THETA, t) - _debye(_THETA_PALEOS, t) for t in np.ravel(T)]).T


def brg_cells(phase):
    """Boolean mask of the bridgmanite and post-perovskite labels in ``phase``."""
    return np.isin(phase, ('solid-brg', 'solid-ppv'))


def needs_shift(log_p, log_t, s, name):
    """Whether the bridgmanite entropy of a table is the one of PALEOS v2.

    Parameters
    ----------
    log_p, log_t : ndarray
        Table axes [log10 Pa, log10 K].
    s : ndarray, shape (n_p, n_t)
        Entropy of the table [J/(kg K)].
    name : str
        Table name for the error message.

    Returns
    -------
    bool
        False for a table that already has the higher entropy.

    Raises
    ------
    StaleTableError
        When the entropies at the 4 reference states are neither all those of PALEOS v2 nor
        all those with the shift.
    """
    read = RegularGridInterpolator((log_p, log_t), s, bounds_error=False, fill_value=np.nan)
    P, T, s_paleos, moves = map(np.array, zip(*_REFERENCE))
    found = read(np.log10(np.column_stack([P, T])))
    s_new = s_paleos + np.where(moves, debye_shift(T)[0], 0.0)
    if (np.abs(found - s_paleos) < _REFERENCE_TOL).all():
        return True
    if (np.abs(found - s_new) < _REFERENCE_TOL).all():
        return False
    raise StaleTableError(
        f'{name}: the solid entropies at {np.round(P / 1e9, 1)} GPa and {np.round(T)} K are '
        f'{np.round(found, 1)} J/(kg K), neither those of PALEOS v2, {s_paleos}, nor those with '
        f'the higher bridgmanite entropy, {np.round(s_new, 1)}; the option '
        "brg_entropy = 'paleos' reads this table as it is"
    )


def shift_table(table, name):
    """Return ``table`` with the shift on s, cp, cv, u and nabla_ad.

    Parameters
    ----------
    table : dict
        Table with the keys of :func:`zalmoxis.eos_export.load_paleos_all_properties`.
    name : str
        Table name for the error message.

    Returns
    -------
    dict
        A copy with new read-only arrays for the 5 properties, or ``table`` itself when it has
        no bridgmanite or already holds the higher entropy.
    """
    cells = brg_cells(table['phase'])
    log_p, log_t = table['unique_log_p'], table['unique_log_t']
    if not (cells.any() and needs_shift(log_p, log_t, table['s'], name)):
        return table
    ds, dc, du = (np.broadcast_to(d, cells.shape)[cells] for d in debye_shift(10**log_t))
    out = table | {k: table[k].copy() for k in ('s', 'cp', 'cv', 'u', 'nabla_ad')}
    for prop, shift in (('s', ds), ('cp', dc), ('cv', dc), ('u', du)):
        out[prop][cells] += shift
    out['nabla_ad'][cells] *= table['cp'][cells] / out['cp'][cells]
    for value in out.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return out


def nabla_ad_factor(cached, name):
    """Factor on nabla_ad at the nodes of a structure table: cp / (cp + shift) in the shifted
    cells, NaN there without a cp, and 1 elsewhere.

    ``cached`` is an entry of :func:`zalmoxis.eos.interpolation.load_paleos_table` or
    :func:`~zalmoxis.eos.interpolation.load_paleos_unified_table`; ``name`` is its name for
    the error message. None when no cell is shifted.
    """
    cells, log_t = cached['brg_cells'], cached['unique_log_t']
    if not (cells.any() and needs_shift(cached['unique_log_p'], log_t, cached['s_grid'], name)):
        return None
    cp, dc = cached['cp_grid'], debye_shift(10**log_t)[1]
    return np.divide(cp, cp + dc, out=np.ones_like(cp), where=cells)
