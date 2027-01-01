"""MgSiO3 melt from a free energy with a bounded heat capacity, in place of the PALEOS melt.

PALEOS takes the melt from Luo and Deng (2025, J. Geophys. Res. Planets, 10.1029/2024JE008678),
who fit simulations with the free energy of Wolf and Bower (2018, Phys. Earth Planet. Inter. 278,
59). Its isobaric heat capacity at 1 bar and 1831 K is 6.5 k per atom, where the oxide values of
Lange and Navrotsky (1992) and Stebbins et al. (1984) add to 4.25 and 4.32.

With the option ``'twostate'`` this module calculates the melt from the same free energy plus a
2-level term, with constants fitted to the same simulations and to the measured heat capacity.
The 2-level term is a choice of this code and in none of the papers. All 7 columns of a liquid
table follow from the one F(V, T); a state without a dense liquid has no value. The files stay
as they are, and the default ``'paleos'`` reads them without a change.

The option holds for the whole process, so every reader of the tables uses one melt. With water in
the melt (:mod:`zalmoxis.eos.mantle_melt_water`) its entropy includes that of the dilution, and
the melt has states colder than those of the file, as its liquidus is colder.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from scipy.constants import e, k
from scipy.special import expit

from .mantle_melt_water import dilution_entropy, get_mantle_melt_water, melting_entropy
from .paleos_overlay import _R_5_ATOMS
from .registry_guard import StaleTableError

logger = logging.getLogger('fwl.' + __name__)

MELT_HEAT_OPTIONS = ('paleos', 'twostate')

# Units of the free energy: volume in A^3 per atom, energy in eV per atom, temperature in K.
_KB = k / e  # eV/K
_GPA = e * 1e21  # 1 eV/A^3 in GPa
_M_ATOM = k / _R_5_ATOMS  # mean atomic mass [kg]
_PER_KG = e / _M_ATOM  # 1 eV per atom in J/kg
_T0 = 3000.0  # reference isotherm [K]
COLDEST_SIMULATED_T = 2200.0  # [K], of the 60 states of Luo and Deng (2025)

# Names as in Table 1 of Luo and Deng (2025); c0 [k per atom], xc, D0 [K] and xd belong to the
# 2-level term. The fit uses their 60 simulated states and the density and heat capacity at 1 bar.
TWOSTATE = {
    'V0': 13.724831249465892,  # A^3 per atom
    'K0': 18.03008845945696,  # GPa
    'Kp': 6.497827499481022,
    'E0': -6.444884199633001,  # eV per atom
    'g0': 0.13349662508916668,
    'gp': -2.243480135841668,
    'b0': 0.8825811196523833,  # b0 to b4 in eV per atom
    'b1': 0.2164227040843082,
    'b2': 0.9290580224082879,
    'b3': -1.5875527626731814,
    'b4': 1.1296585794159402,
    'm': 0.6,
    'c0': 4.043350378235989,
    'xc': 0.5212165342920834,
    'D0': 13888.418073280422,
    'xd': -0.6360092238143107,
}

# Zeros of s and u at 1 bar and 1831 K: the PALEOS v2 solid plus an entropy of melting of
# 41.99 J/(mol K), and the energy that gives melt and solid one Gibbs energy there.
_ANCHOR = (1e5, 1831.0, 3202.0077, 4.396970e6)  # Pa, K, J/(kg K), J/kg

# (P [Pa], T [K], s of the PALEOS v2 liquid (Zenodo 25242964), s of 'twostate' [J/(kg K)])
_REFERENCE = (
    (1e5, 10**3.3, 3430.58, 3349.75),
    (1e5, 10**3.6, 5110.68, 4667.26),
    (10**10.5, 10**3.6, 4538.20, 4123.09),
    (10**11.7, 10**3.9, 4569.18, 4107.35),
)
_REFERENCE_TOL = 10.0  # J/(kg K)

_COLUMNS = ('rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad')
_SOLIDS = {'solid-lpcen', 'solid-hpcen', 'solid-en', 'solid-brg', 'solid-ppv'}

_selected = MELT_HEAT_OPTIONS[0]


class MeltStateError(StaleTableError):
    """The calculated melt breaks a thermodynamic bound.

    A StaleTableError, so the readers, which turn other errors into None, stop.
    """


def set_melt_heat(option):
    """Select the MgSiO3 melt of this process, for each table that is read after the call.

    Parameters
    ----------
    option : str
        ``'paleos'``, the melt of the files, or ``'twostate'``, the calculated melt.

    Raises
    ------
    ValueError
        For any other value; the selected melt stays as it was.
    """
    global _selected
    if not (isinstance(option, str) and option in MELT_HEAT_OPTIONS):
        raise ValueError(f'melt_heat must be one of {MELT_HEAT_OPTIONS}, not {option!r}')
    _selected = option


def get_melt_heat():
    """Return the selected MgSiO3 melt, ``'paleos'`` unless it was set."""
    return _selected


def _ions(V, T, p):
    """Pressure, entropy, energy, heat capacity and dS/dV of the melt without the 2-level term.

    The equation numbers are those of Wolf and Bower (2018). Eq. 6 of Luo and Deng (2025) gives
    the same pressure when the last term, at T0, takes f'(T0).

    Parameters
    ----------
    V, T : ndarray
        Volume [A^3 per atom] and temperature [K].
    p : dict
        Constants with the keys of ``TWOSTATE``.

    Returns
    -------
    tuple of ndarray
        P [GPa], S [eV/K], E [eV], cv [eV/K] and dS/dV at constant T [eV/K/A^3], per atom.
    """
    x = V / p['V0']
    b = np.polynomial.Polynomial([p[f'b{n}'] for n in range(5)])  # Eq. 10, in x - 1
    b_V, db_dV = b(x - 1.0), b.deriv()(x - 1.0) / p['V0']
    # Eqs. A.2 to A.4: the adiabat T_s(V) through (V0, T0) and its Grueneisen parameter
    f = 0.5 * (x ** (-2.0 / 3.0) - 1.0)
    a1 = 6.0 * p['g0']
    a2 = -12.0 * p['g0'] + 36.0 * p['g0'] ** 2 - 18.0 * p['gp']
    square = 1.0 + a1 * f + 0.5 * a2 * f**2
    T_s = _T0 * np.sqrt(square)
    gamma_s = (2.0 * f + 1.0) * (a1 + a2 * f) / (6.0 * square)

    def slope(t):
        """d/dT of the thermal function (T / T0)^m - 1 of Eq. 9 [1/K]."""
        return p['m'] / _T0 * (t / _T0) ** (p['m'] - 1.0)

    slope_s = slope(T_s)

    def entropy(t):
        """S and dS/dV at temperature ``t``, zero on the adiabat (Eqs. 12 and A.6)."""
        change = (slope(t) - slope_s) / (p['m'] - 1.0)
        dS_dV = gamma_s * (b_V * slope_s + 1.5 * _KB) / V + db_dV * change
        return b_V * change + 1.5 * _KB * np.log(t / T_s), dS_dV

    S, dS_dV = entropy(T)
    S0, dS0_dV = entropy(_T0)
    thermal = (T / _T0) ** p['m'] - 1.0
    # Eq. 6: the Vinet isotherm at T0
    y, eta = np.cbrt(x), 1.5 * (p['Kp'] - 1.0)
    vinet = np.exp(eta * (1.0 - y))
    P0 = 3.0 * p['K0'] * y**-2 * (1.0 - y) * vinet
    F0 = 9.0 * p['K0'] / _GPA * p['V0'] / eta**2 * (1.0 + (eta * (1.0 - y) - 1.0) * vinet)
    # Eqs. 11, 13 and 14: from the isotherm to T
    E = p['E0'] + F0 + _T0 * S0 + b_V * thermal + 1.5 * _KB * (T - _T0)
    P = P0 + _GPA * (T * dS_dV - _T0 * dS0_dV - db_dV * thermal)
    return P, S, E, b_V * slope(T) + 1.5 * _KB, dS_dV


def _two_level(V, T, p):
    """The terms of :func:`_ions` for F = -c T ln(1 + exp(-D / T)), c = c0 (V / V0)^xc k states
    per atom at a gap D = D0 (V / V0)^xd [K].

    Its heat capacity c y^2 n (1 - n), with y = D / T and the occupation n = 1 / (exp(y) + 1), is
    at most 0.44 c and goes to 0 for T to 0 and for T to infinity.
    """
    x = V / p['V0']
    c, D = p['c0'] * x ** p['xc'] * _KB, p['D0'] * x ** p['xd']
    y = D / T
    n = expit(-y)
    log_z = np.logaddexp(0.0, -y)
    F, E = -c * T * log_z, c * D * n
    S, cv = c * (log_z + y * n), c * y**2 * n * (1.0 - n)
    P = -_GPA * (p['xc'] * F + p['xd'] * E) / V
    return P, S, E, cv, (p['xc'] * S - p['xd'] * cv) / V


def _melt(V, T, p):
    """P [GPa], S [eV/K], E [eV], cv [eV/K] and dP/dT at constant V [GPa/K] of the melt, per
    atom, at V [A^3 per atom] and T [K]; dP/dT is dS/dV by the Maxwell relation."""
    P, S, E, cv, dS_dV = (a + b for a, b in zip(_ions(V, T, p), _two_level(V, T, p)))
    return P, S, E, cv, _GPA * dS_dV


def _bulk_modulus(V, T, p):
    """Isothermal bulk modulus [GPa], a central difference of P with a step of 1e-4 V."""
    return -(_melt(1.0001 * V, T, p)[0] - _melt(0.9999 * V, T, p)[0]) / 2e-4


def _dense_volume(P, T, p):
    """Volume [A^3 per atom] of the dense liquid at each pressure ``P`` [GPa] and one ``T`` [K].

    The dense branch goes from the smallest volume to the first minimum of P(V), the end of the
    liquid. The volume at ``P`` is NaN when this branch does not reach ``P``. The minimum is
    taken at the last node of a volume grid, with steps of 0.09 %, before P first rises with V.
    """
    ln_V = np.linspace(np.log(0.25), np.log(45.0), 6000)
    P_V = _melt(np.exp(ln_V), T, p)[0]
    rising = np.diff(P_V) >= 0.0
    end = np.argmax(rising) + 1 if rising.any() else len(P_V)
    V = np.exp(np.interp(P, P_V[:end][::-1], ln_V[:end][::-1], left=np.nan, right=np.nan))
    for _ in range(8):  # Newton steps in ln V, at most 0.2 % each
        step = (_melt(V, T, p)[0] - P) / _bulk_modulus(V, T, p)
        V = V * np.exp(np.clip(step, -2e-3, 2e-3))
    found = np.abs(_melt(V, T, p)[0] - P) < 1e-6 * np.maximum(np.abs(P), 0.01)
    return np.where(found & (_bulk_modulus(V, T, p) > 0.0), V, np.nan)


@lru_cache(maxsize=8)
def _at_anchor(constants):
    """S [eV/K] and E [eV] per atom of the melt at the anchor, for the items of ``p``."""
    p = dict(constants)
    P_a, T_a, *_ = _ANCHOR
    _, S, E, *_ = _melt(_dense_volume(np.array([P_a / 1e9]), T_a, p), T_a, p)
    return S[0], E[0]


def melt_state(P, T, p=TWOSTATE):
    """The columns of a PALEOS table for the melt at pressures ``P`` and one temperature.

    Parameters
    ----------
    P : array_like
        Pressures [Pa].
    T : float
        Temperature [K], up to 1e5 K, the end of the tables.
    p : dict
        Constants of the free energy, with the keys of ``TWOSTATE``.

    Returns
    -------
    dict
        ``rho`` [kg/m^3], ``u`` [J/kg], ``s``, ``cp``, ``cv`` [J/(kg K)], ``alpha`` [1/K] and
        ``nabla_ad``, in the shape of ``P``, each NaN where the melt has no dense liquid.
    """
    P, T = np.asarray(P, float), np.float64(T)  # a Python float raises at T <= 0
    p = {name: float(value) for name, value in p.items()}
    *_, s_a, u_a = _ANCHOR
    with np.errstate(all='ignore'):
        S_a, E_a = _at_anchor(tuple(p.items()))
        V = _dense_volume(P / 1e9, T, p)
        _, S, E, cv, dP_dT = _melt(V, T, p)
        K_T = _bulk_modulus(V, T, p)
        alpha = dP_dT / K_T
        cp = (cv + T * V * alpha**2 * K_T / _GPA) * _PER_KG
        rho = _M_ATOM / (V * 1e-30)
        return {
            'rho': rho,
            'u': u_a + (E - E_a) * _PER_KG,
            's': s_a + (S - S_a) * _PER_KG,
            'cp': cp,
            'cv': cv * _PER_KG,
            'alpha': alpha,
            'nabla_ad': alpha * P / (rho * cp),
        }


@lru_cache(maxsize=2)
def twostate_grids(log_p, log_t, cells):
    """The columns of :func:`melt_state` on the nodes of a table, calculated once per grid.

    Parameters
    ----------
    log_p, log_t : bytes
        Axes of the table, log10 Pa and log10 K, as the bytes of float arrays.
    cells : bytes
        The states that the file holds, as the bytes of a boolean (n_p, n_t) array. No other
        state gets a value.

    Returns
    -------
    dict
        Read-only (n_p, n_t) arrays, NaN without a state or without a dense liquid.

    Raises
    ------
    MeltStateError
        When a calculated state breaks cp > cv > 0 or alpha > 0.
    """
    P, T = 10.0 ** np.frombuffer(log_p), 10.0 ** np.frombuffer(log_t)
    held = np.frombuffer(cells, bool).reshape(P.size, T.size)
    grids = {name: np.full(held.shape, np.nan) for name in _COLUMNS}
    for it, column in enumerate(held.T):
        for name, values in melt_state(P[column], T[it]).items():
            grids[name][column, it] = values
    calculated = np.isfinite(grids['rho'])
    bounds = (grids['cp'] > grids['cv']) & (grids['cv'] > 0) & (grids['alpha'] > 0)
    broken = calculated & ~bounds
    if broken.any():
        ip, it = np.argwhere(broken)[0]
        raise MeltStateError(
            f'{broken.sum()} states of the melt break cp > cv > 0 or alpha > 0, the first at '
            f'{P[ip]:.4g} Pa and {T[it]:.0f} K'
        )
    for grid in grids.values():
        grid.setflags(write=False)
    return grids


def _is_twostate(log_p, log_t, s, name):
    """Whether a liquid table holds the ``'twostate'`` melt already, by its entropy ``s``
    [J/(kg K)] at the 4 reference states; False for the PALEOS v2 melt.

    A reference state must be a node of the table. Raises StaleTableError for any other
    entropies, a missing node included.
    """
    P, T, s_file, s_new = np.array(_REFERENCE).T
    at_p, at_t = np.log10(P), np.log10(T)
    ip = np.abs(log_p[:, None] - at_p).argmin(axis=0)
    it = np.abs(log_t[:, None] - at_t).argmin(axis=0)
    node = (np.abs(log_p[ip] - at_p) < 1e-6) & (np.abs(log_t[it] - at_t) < 1e-6)
    found = np.where(node, s[ip, it], np.nan)
    if (np.abs(found - s_file) < _REFERENCE_TOL).all():
        return False
    if (np.abs(found - s_new) < _REFERENCE_TOL).all():
        return True
    raise StaleTableError(
        f'{name}: the melt entropies at {np.round(P / 1e9, 4)} GPa and {np.round(T)} K are '
        f'{np.round(found, 1)} J/(kg K), neither those of PALEOS v2, {s_file}, nor those of the '
        f"'twostate' melt, {s_new}; nan is a state that is no node of the table. The option "
        "melt_heat = 'paleos' reads this table as it is"
    )


def _with_colder_melt(log_p, log_t, held, dilution):
    """States of a melt with water: those of the file, ``held``, and colder ones.

    At each pressure the melt of the file ends at a share of the dry liquidus. A melt diluted by
    ``dilution`` [J/(kg K)] ends at the same share of its own liquidus, which is colder by the
    factor 1 + lambda / dS. The axis of the file, ``log_t``, is the limit.
    """
    fall = np.log10(1.0 + dilution / melting_entropy(10.0**log_p))
    coldest = np.where(held.any(axis=1), log_t[held.argmax(axis=1)], np.inf)
    return held | ((log_t >= (coldest - fall)[:, None]) & (log_t < coldest[:, None]))


def melt_grids(log_p, log_t, s, labels, name):
    """The columns that replace those of a table in the selected option, or None to keep them.

    Parameters
    ----------
    log_p, log_t : ndarray
        Table axes [log10 Pa, log10 K].
    s : ndarray, shape (n_p, n_t)
        Entropy of the table [J/(kg K)], NaN where the file holds no state.
    labels : array_like of str
        Phase labels of the table.
    name : str
        Table name for the messages.

    Returns
    -------
    dict or None
        The grids of :func:`twostate_grids`, with the entropy of the water in the melt and the
        colder states of a wet melt, for a table of MgSiO3 melt alone with the option
        ``'twostate'``. None for a table with another phase, for one that already holds this melt
        when the melt has no water, and with the option ``'paleos'``.

    Raises
    ------
    StaleTableError
        When the melt of the table is neither PALEOS v2 nor ``'twostate'``.
    """
    if _selected == 'paleos':
        return None
    phases = set(np.unique(labels)) - {'', 'out-of-range'}
    if phases != {'liquid'}:
        return None
    if _is_twostate(log_p, log_t, s, name) and not get_mantle_melt_water():
        return None
    held, dilution = np.isfinite(s), dilution_entropy()
    if dilution:
        held = _with_colder_melt(log_p, log_t, held, dilution)
    grids = twostate_grids(log_p.tobytes(), log_t.tobytes(), held.tobytes())
    ip, it = np.nonzero(held & np.isnan(grids['rho']))
    if ip.size:
        P, T = 10.0 ** log_p[ip] / 1e9, 10.0 ** log_t[it]
        logger.info(
            '%s: the melt has no dense liquid at %d of %d states, %.3g to %.3g GPa and %.0f to '
            '%.0f K; they have no value',
            name,
            ip.size,
            held.sum(),
            P.min(),
            P.max(),
            T.min(),
            T.max(),
        )
    if dilution:
        return grids | {'s': grids['s'] + dilution}
    return grids


def refuse_unified_melt(table, column, name):
    """Refuse the unified MgSiO3 table with ``'twostate'``: its melting curve belongs to the
    PALEOS melt. With ``'paleos'`` every table passes.

    Parameters
    ----------
    table : dict or ndarray
        The table; ``table[column]`` are its phase labels.
    column : str
        Name of the phase labels in ``table``.
    name : str
        Path of the file, for the message.

    Raises
    ------
    StaleTableError
        When the option is ``'twostate'`` and the labels hold solid MgSiO3 and melt.
    """
    if _selected == 'paleos':
        return
    phases = set(np.unique(table[column]))
    if 'liquid' in phases and phases & _SOLIDS:
        raise StaleTableError(
            f"{name} holds the PALEOS melt; melt_heat = '{_selected}' needs the 2-phase tables, "
            'the mantle EOS PALEOS-2phase:MgSiO3 and both files in an export'
        )
