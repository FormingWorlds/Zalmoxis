"""Entropy of bridgmanite and post-perovskite as Zalmoxis reads the PALEOS MgSiO3 tables."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import R
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

from tests._plot_checks import assert_text_clear, legend_below
from tests.test_eos_export_melt_window_real import _tables
from zalmoxis.eos.interpolation import read_table_columns
from zalmoxis.eos_export import load_paleos_all_properties
from zalmoxis.melting_curves import paleos_liquidus

pytestmark = [pytest.mark.slow, pytest.mark.timeout(600)]

_M = 0.100387  # molar mass of MgSiO3 in PALEOS [kg/mol]
_SLB = Path(__file__).parent / 'validation/data/slb_mgsio3_entropy.csv'
_COLUMNS = {'rho': 2, 'u': 3, 's': 4, 'cp': 5, 'cv': 6, 'alpha': 7, 'nabla_ad': 8}


@pytest.fixture(scope='module')
def solid():
    """The solid table as Zalmoxis reads it, and the properties as the file holds them."""
    path = _tables()['solid']
    table = load_paleos_all_properties(path)
    rows = read_table_columns(path, range(9))
    ip = np.searchsorted(table['unique_log_p'], np.log10(rows[:, 0]))
    it = np.searchsorted(table['unique_log_t'], np.log10(rows[:, 1]))
    raw = {name: np.full(table['s'].shape, np.nan) for name in _COLUMNS}
    for name, k in _COLUMNS.items():
        raw[name][ip, it] = rows[:, k]
    return table, raw


def _read(table, grid, phase, P, T):
    """Bilinear value of ``grid`` in log P, log T at (P [Pa], T [K]), with every node that has
    a weight labelled ``phase``."""
    k, w = [], []
    for x, axis in ((np.log10(P), 'unique_log_p'), (np.log10(T), 'unique_log_t')):
        i = np.searchsorted(table[axis], x + 1e-9) - 1
        f = (x - table[axis][i]) / (table[axis][i + 1] - table[axis][i])
        k.append([i, i + 1] if f > 1e-6 else [i])
        w.append([1.0 - f, f] if f > 1e-6 else [1.0])
    nodes = np.ix_(*k)
    assert (table['phase'][nodes] == f'solid-{phase}').all(), f'{P / 1e9} GPa, {T} K'
    return float(w[0] @ grid[nodes] @ np.array(w[1]))


def _at_boundary(table, grid, phase, T, P=12e9):
    """``grid`` at the pyroxene to bridgmanite boundary (P [Pa], T [K]), on the line in
    log P through the 2 nearest nodes of ``phase``: below 12 GPa for pyroxene, above for
    bridgmanite."""
    lp = table['unique_log_p']
    k = np.searchsorted(lp, np.log10(P))
    near = lp[[k, k + 1]] if phase == 'brg' else lp[[k - 2, k - 1]]
    a, b = (_read(table, grid, phase, 10.0**x, T) for x in near)
    return a + (np.log10(P) - near[0]) / (near[1] - near[0]) * (b - a)


def _slb():
    """Rows of the Stixrude and Lithgow-Bertelloni sets, as (set, phase, P, T, S, v) in SI."""
    lines = [line for line in _SLB.read_text().splitlines() if not line.startswith('#')]
    return [
        (r['set'], r['phase'], float(r['P_GPa']) * 1e9)
        + tuple(float(r[k]) for k in ('T_K', 'S_J_kg_K', 'v_m3_kg'))
        for r in csv.DictReader(lines)
    ]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_bridgmanite_and_post_perovskite_entropy_match_the_2024_mineral_data(
    solid, validation_plot
):
    """The entropy of bridgmanite from 12.1 to 100 GPa and 1000 to 2500 K agrees with the data
    set of Stixrude and Lithgow-Bertelloni (2024) within 20 J/(kg K), and that of
    post-perovskite at 135 GPa to 3000 K and 140 GPa at 3500 K within 40 J/(kg K).

    The entropy in the PALEOS file is lower than the data set by more than 85 J/(kg K) at each
    point.

    Reference: Stixrude and Lithgow-Bertelloni 2024, GJI 237, 1699,
    https://doi.org/10.1093/gji/ggae126, computed with BurnMan 3.2.0.
    See ``docs/Validation/bridgmanite_entropy.md``.
    """
    table, raw = solid
    limits = {'brg': 20.0, 'ppv': 40.0}  # J/(kg K)
    rows = []
    for tag, phase, P, T, S, _ in _slb():
        if tag != 'SLB_2024' or phase == 'hpcen' or P <= 12e9:
            continue
        new, old = (_read(table, t['s'], phase, P, T) - S for t in (table, raw))
        rows.append((phase, P / 1e9, T, new, old))
        assert abs(new) < limits[phase], rows[-1]
        assert old < -85.0, rows[-1]
    assert len(rows) == 34

    def figure():
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(1, 2, figsize=(7, 4.4), sharey=True)
        ink = plt.rcParams['text.color']
        for ax, phase in ((a, 'brg'), (b, 'ppv')):
            x = {T: [r for r in rows if r[0] == phase and r[2] == T] for T in (1000, 2500)}
            for sign in (-1, 1):
                ax.axhline(sign * limits[phase], color=ink, alpha=0.5, lw=0.8)
            if phase == 'brg':
                for i, (T, r) in enumerate(x.items()):
                    P = [q[1] for q in r]
                    ax.plot(
                        P, [q[3] for q in r], 'o-', color=f'C{i}', label=f'bridgmanite, {T} K'
                    )
                    ax.plot(P, [q[4] for q in r], 'o:', color=f'C{i}', mfc='none')
                ax.set_xlabel('Pressure [GPa]')
            else:
                r = [q for q in rows if q[0] == phase]
                T = [q[2] for q in r]
                ax.plot(T, [q[3] for q in r], 's-', color='C2', label='post-perovskite')
                ax.plot(T, [q[4] for q in r], 's:', color='C2', mfc='none')
                ax.set_xlabel('Temperature [K]')
        a.set_ylabel(r'$s - s_\mathrm{ref}$ [J kg$^{-1}$ K$^{-1}$]')
        b.plot([], [], color=ink, label='Zalmoxis')
        b.plot([], [], ':', color=ink, label='PALEOS file')
        b.plot([], [], color=ink, alpha=0.5, lw=0.8, label='limit')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'brg_entropy_difference')


# Akaogi et al. (2008): S(298.15 K) [J/(mol K)], Table 3 p. 292; Cp of Table 5 p. 294.
_S298 = 57.9


def _cp_akaogi(T):
    return 148.7 - 621.0 * T**-0.5 - 4.303e6 * T**-2 + 4.691e8 * T**-3


def _at_1_bar(table, raw, alpha_over_rho, T):
    """Entropy [J/(mol K)] of metastable bridgmanite at 1 bar and T [K], as Zalmoxis reads it
    and as the file holds it. ``alpha_over_rho`` [m3/(kg K)] is the ratio of the 2 table grids.

    The entropy at the lowest bridgmanite node, 12.02 GPa, plus the integral of alpha / rho over
    pressure from 1 bar. Below that node 1 / (alpha / rho) is a parabola in P, fitted to the
    nodes from 12.02 to 40 GPa.
    """
    lp = table['unique_log_p']
    nodes = lp[(lp > np.log10(12e9)) & (lp < np.log10(40e9))]
    P = 10.0**nodes
    v_alpha = [_read(table, alpha_over_rho, 'brg', p, T) for p in P]
    fit = np.polynomial.Polynomial.fit(P, 1.0 / np.array(v_alpha), 2)
    volume_term = quad(lambda p: 1.0 / fit(p), 1e5, P[0])[0]
    return [_M * (_read(table, t['s'], 'brg', P[0], T) + volume_term) for t in (table, raw)]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_bridgmanite_entropy_at_1_bar_matches_the_calorimetry(solid, validation_plot):
    """The entropy of bridgmanite at 298.15 K and 1 bar agrees with the calorimetry of Akaogi
    et al. (2008), 57.9 J/(mol K), within 5 J/(mol K).

    The entropy in the PALEOS file gives 44.7 J/(mol K), the Debye function at 1000 K, which
    also checks the step from 12 GPa to 1 bar. The curve to 2000 K, with the heat capacity
    fit of the same paper, is shown and not limited: the fit holds to about 1000 K (p. 295).

    Reference: Akaogi et al. 2008, Phys. Chem. Minerals 35, 287, Tables 3 and 5,
    https://doi.org/10.1007/s00269-008-0222-x. See ``docs/Validation/bridgmanite_entropy.md``.
    """
    table, raw = solid
    T = np.array([298.15, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000])
    measured = np.array([_S298 + quad(lambda t: _cp_akaogi(t) / t, T[0], x)[0] for x in T])
    ratio = table['alpha'] / table['rho']
    new, old = np.array([_at_1_bar(table, raw, ratio, x) for x in T]).T
    assert old[0] == pytest.approx(44.70, abs=0.05)
    assert abs(new[0] - _S298) < 5.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ink = plt.rcParams['text.color']
        ax.plot(T, (new - measured) / _M, 'o-', color='C1', label='Zalmoxis')
        ax.plot(T, (old - measured) / _M, 'o:', color='C1', mfc='none', label='PALEOS file')
        ax.axhline(0.0, color=ink, lw=0.8, label='Akaogi et al. (2008)')
        ax.errorbar(T[0], 0.0, 5.0 / _M, fmt='none', color=ink, capsize=4, label='limit')
        ax.set_xlabel('Temperature [K]')
        ax.set_ylabel(r'$s - s_\mathrm{measured}$ [J kg$^{-1}$ K$^{-1}$]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(figure, 'brg_entropy_1_bar')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_boundary_slope_at_12_gpa_lies_in_the_range_of_3_mineral_data_sets(
    solid, validation_plot
):
    """The ratio of the entropy step to the volume step from pyroxene to bridgmanite at 12 GPa,
    the slope dP/dT of an equilibrium boundary, is 0.2 to 1.7 MPa/K from 1000 to 2500 K.

    The 3 sets of Stixrude and Lithgow-Bertelloni (2011, 2022, 2024) give 0.46 to 1.64 MPa/K;
    the entropy in the PALEOS file gives more than 3 MPa/K.

    Reference: https://doi.org/10.1111/j.1365-246X.2010.04890.x,
    https://doi.org/10.1093/gji/ggab394, https://doi.org/10.1093/gji/ggae126, computed with
    BurnMan 3.2.0. See ``docs/Validation/bridgmanite_entropy.md``.
    """
    table, raw = solid
    T = (1000.0, 1500.0, 2000.0, 2500.0)
    step = {}
    for name, t in (('Zalmoxis', table), ('PALEOS file', raw)):
        ds, dv = (
            np.array(
                [
                    _at_boundary(table, g, 'brg', x) - _at_boundary(table, g, 'hpcen', x)
                    for x in T
                ]
            )
            for g in (t['s'], 1.0 / t['rho'])
        )
        step[name] = ds, ds / dv / 1e6
    minerals = _slb()
    for year in ('2011', '2022', '2024'):
        S = {(q, x): (s, v) for tag, q, P, x, s, v in minerals if year in tag and P == 12e9}
        ds, dv = np.array([np.subtract(S['brg', x], S['hpcen', x]) for x in T]).T
        step[f'SLB {year}'] = ds, ds / dv / 1e6
        assert ((step[f'SLB {year}'][1] > 0.2) & (step[f'SLB {year}'][1] < 1.7)).all()
    slope = step['Zalmoxis'][1]
    assert ((slope > 0.2) & (slope < 1.7)).all(), slope
    assert (step['PALEOS file'][1] > 3.0).all()

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.6))
        ink = plt.rcParams['text.color']
        style = {'Zalmoxis': ('o-', 'C1'), 'PALEOS file': ('o:', 'C1')}
        for k, ax in enumerate(axes):
            for i, (name, values) in enumerate(step.items()):
                fmt, color = style.get(name, ('--', f'C{i}'))
                ax.plot(T, values[k], fmt, color=color, label=name if k else None)
            ax.set_xlabel('Temperature [K]')
        for y in (0.2, 1.7):
            axes[1].axhline(y, color=ink, alpha=0.5, lw=0.8, label='limits' if y < 1 else None)
        axes[0].set_ylabel(r'$\Delta s$ at 12 GPa [J kg$^{-1}$ K$^{-1}$]')
        axes[1].set_ylabel(r'$\Delta s / \Delta v$ [MPa K$^{-1}$]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'brg_entropy_step')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_heat_of_melting_at_25_gpa_follows_clausius_clapeyron(solid, validation_plot):
    """The heat of melting at 25 GPa, T_m (s_liquid - s_solid) of the 2 tables, agrees with
    T_m dv / (dT_m/dP) of the PALEOS melting curve and densities within 5 %.

    The entropy of the solid in the PALEOS file gives a heat of melting more than 15 % too high.
    Above about 40 GPa both forms exceed Clausius-Clapeyron, and the plot shows this.

    Reference: the Clausius-Clapeyron relation, with the liquidus of Fei et al. 2021,
    https://doi.org/10.1038/s41467-021-21170-y. See ``docs/Validation/bridgmanite_entropy.md``.
    """
    table, raw = solid
    liquid = load_paleos_all_properties(_tables()['liquid'])
    axes = liquid['unique_log_p'], liquid['unique_log_t']
    s_l, rho_l = (RegularGridInterpolator(axes, liquid[k]) for k in ('s', 'rho'))

    def heats(P):
        """Heat of melting [MJ/kg] from the shifted and the file entropy, and from the curve."""
        T = float(paleos_liquidus(P))
        slope = (paleos_liquidus(1.001 * P) - paleos_liquidus(0.999 * P)) / (0.002 * P)
        x = np.log10([P, T])
        v = 1.0 / rho_l(x)[0] - 1.0 / _read(table, table['rho'], 'brg', P, T)
        s = [_read(table, t['s'], 'brg', P, T) for t in (table, raw)]
        return [T * (s_l(x)[0] - s[0]) / 1e6, T * (s_l(x)[0] - s[1]) / 1e6, T * v / slope / 1e6]

    new, old, curve = heats(25e9)
    assert new == pytest.approx(curve, rel=0.05)
    assert old > 1.15 * curve

    def figure():
        import matplotlib.pyplot as plt

        P = np.array([13, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 135]) * 1e9
        L = np.array([heats(p) for p in P]).T
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ink = plt.rcParams['text.color']
        ax.plot(P / 1e9, L[2], color=ink, label='Clausius-Clapeyron')
        ax.plot(P / 1e9, L[0], 'o-', color='C1', label='Zalmoxis')
        ax.plot(P / 1e9, L[1], 'o:', color='C1', mfc='none', label='PALEOS file')
        ax.errorbar(25, curve, 0.05 * curve, fmt='none', color=ink, capsize=4, label='limit')
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'Heat of melting [MJ kg$^{-1}$]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(figure, 'brg_heat_of_melting')


def _f_debye(theta, T):
    """Free energy [J/kg] of a Debye solid of MgSiO3 without its zero-point part."""
    x = theta / T
    d3 = 3.0 / x**3 * quad(lambda y: y**3 / np.expm1(y), 0.0, x, epsabs=0, epsrel=1e-13)[0]
    return 5.0 * R / _M * T * (3.0 * np.log(-np.expm1(-x)) - d3)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_entropy_heat_capacity_and_energy_shift_follow_one_free_energy(solid, validation_plot):
    """The changes of s, cp, cv and u against the file are the derivatives of one free energy
    f(T) within 1e-5, from 100 K up: s = -df/dT, c = -T d2f/dT2, u = f + T s, with f the
    difference of the Debye functions at 893 K and 1000 K. Density and expansivity keep every
    bit, and so does every cell of another phase; nabla_ad = alpha P / (rho cp) follows cp.

    Reference: the Debye free energy, differentiated numerically here.
    See ``docs/Validation/bridgmanite_entropy.md``.
    """
    table, raw = solid
    cells = np.isin(table['phase'], ('solid-brg', 'solid-ppv')) & np.isfinite(raw['s'])
    for name in ('rho', 'alpha'):
        np.testing.assert_array_equal(table[name], raw[name])
    for name in _COLUMNS:
        np.testing.assert_array_equal(table[name][~cells], raw[name][~cells])

    T = 10.0 ** table['unique_log_t']
    columns = np.flatnonzero(cells.any(axis=0))[::40]
    assert T[columns[0]] < 101.0
    h = 0.02
    shifts = []
    for j in columns:
        # derivatives from 5 values of f at steps of h * T
        f = np.array(
            [
                _f_debye(893.0, x) - _f_debye(1000.0, x)
                for x in T[j] * (1 + h * np.arange(-2, 3))
            ]
        )
        d1 = f @ [1, -8, 0, 8, -1] / (12 * h * T[j])
        d2 = f @ [-1, 16, -30, 16, -1] / (12 * (h * T[j]) ** 2)
        want = {'s': -d1, 'cp': -T[j] * d2, 'cv': -T[j] * d2, 'u': f[2] - T[j] * d1}
        at = cells[:, j]
        change = {name: table[name][at, j] - raw[name][at, j] for name in want}
        for name, value in want.items():
            np.testing.assert_allclose(change[name], value, rtol=1e-5, err_msg=name)
        found = [change[name].mean() for name in ('s', 'cp')]
        shifts.append((T[j], want['s'], want['cp'], *found))
    assert len(shifts) > 5
    product = [t['nabla_ad'][cells] * t['cp'][cells] for t in (table, raw)]
    np.testing.assert_allclose(*product, rtol=1e-12)

    def figure():
        import matplotlib.pyplot as plt

        x, *want, s_found, c_found = np.array(shifts).T
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.4))
        for ax, line, dots in zip(axes, want, (s_found, c_found)):
            ax.plot(x, line, color='C0', label='derivative of f(T)' if ax is axes[0] else None)
            ax.plot(x, dots, 'o', color='C1', label='Zalmoxis' if ax is axes[0] else None)
            ax.set(xscale='log', xlabel='Temperature [K]')
        axes[0].set_ylabel(r'Change of $s$ [J kg$^{-1}$ K$^{-1}$]')
        axes[1].set_ylabel(r'Change of $c_p$, $c_v$ [J kg$^{-1}$ K$^{-1}$]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(figure, 'brg_entropy_free_energy')
