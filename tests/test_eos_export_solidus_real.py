"""The written solidus read back from the written solid table, real PALEOS MgSiO3."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from tests._plot_checks import assert_text_clear, legend_below
from tests.test_eos_export import _read_spider_1d, _read_spider_2d
from tests.test_eos_export_melt_window_real import _tables
from tests.test_eos_export_solidus import _reader
from zalmoxis import eos_export
from zalmoxis.eos.paleos_overlay import set_brg_entropy
from zalmoxis.melting_curves import (
    _PALEOS_P0_GPA,
    derive_solidus_from_liquidus,
    paleos_liquidus,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_MASSES = (0.7, 1.0, 2.0, 3.0, 5.0, 10.0)  # planet mass [Earth masses]
_LIMIT_K = 5.0


def _errors(tables, folder, mass):
    """(P [Pa], |T - T_sol| [K] at the written solidus, the same for the fitted solidus, and the
    smallest liquidus minus solidus in entropy [J/(kg K)] and in temperature [K]).

    The tables are built as PROTEUS builds them for ``mass``. The written solidus is read
    from the files with linear interpolation, as SPIDER and Aragog read them; the solidus
    fitted through 20 anchors is converted to a temperature with the PALEOS solid table.
    """
    solidus = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
    kw = dict(P_range=(1e5, 150e9 * mass + 200e9), n_P=1350, output_dir=folder)
    kw |= dict(solid_eos_file=tables['solid'], liquid_eos_file=tables['liquid'])
    fitted = eos_export.generate_spider_phase_boundaries(
        solidus, paleos_liquidus, tables['unified'], **kw
    )
    out = eos_export.generate_spider_eos_tables(
        tables['unified'], solidus, paleos_liquidus, n_S=280, **kw
    )
    P_curve, S_curve, P_table, read_T = _reader(folder)
    P_liq, S_liq = fitted['P_Pa'], fitted['S_liquidus']
    ends = kw['P_range']
    np.testing.assert_allclose(P_curve[[0, -1]], ends, rtol=1e-12)
    assert np.isin(P_table, P_curve).all() and P_table.size == 1350
    padded = RegularGridInterpolator((out['S_solid'], P_table), ~out['valid']['solid'])
    P = np.r_[np.geomspace(*ends, 20001), np.linspace(*ends, 20001), P_curve, P_liq]
    P = np.unique(P.clip(*ends))
    S_s, S_m = np.interp(P, P_curve, S_curve), np.interp(P, P_liq, S_liq)
    assert padded((S_s, P)).max() == 0.0
    T_s = read_T((S_s, P))
    T_m = RegularGridInterpolator((out['S_melt'], P_table), out['melt']['temperature'])
    gaps = np.min(S_m - S_s), np.min(T_m((S_m, P)) - T_s)
    written = np.abs(T_s - solidus(P))

    eos = eos_export.load_paleos_all_properties(tables['solid'])
    s_interp = eos_export._build_interpolator(
        eos['unique_log_p'], eos['unique_log_t'], eos['s']
    )
    T = 10 ** eos['unique_log_t']
    old = np.empty(P.size)
    for i, p in enumerate(P):
        target = solidus(p)
        near = T[(T > 0.6 * target) & (T < 1.25 * target)]
        S = s_interp((np.log10(p), np.log10(near)))
        S_fit = np.interp(p, fitted['P_Pa'], fitted['S_solidus'])
        old[i] = abs(np.interp(S_fit, S, near) - target)
    return P, written, old, gaps


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('brg_entropy, fit_misses', [('debye893', _LIMIT_K), ('paleos', 120.0)])
def test_solidus_reads_back_the_melting_curve_for_six_planet_masses(
    tmp_path, request, brg_entropy, fit_misses
):
    """At 40000 pressures from 1 bar to the top of the tables, the bilinear read of the solid
    P-S table at the written solidus gives 0.8 times the PALEOS liquidus within 5 K, for 0.7,
    1, 2, 3, 5 and 10 Earth masses at the resolution of PROTEUS (1350 x 280), with the
    bridgmanite entropy of either option. The written liquidus lies above the written solidus,
    in entropy and in the temperature of the tables, at each of these pressures and at every
    point of both curves.

    The solidus fitted through 20 anchors and held at its running maximum misses it by over
    5 K at the pyroxene to bridgmanite boundary at 12 GPa for each mass, and by over 120 K with
    the entropy of the PALEOS files. With both options it misses it by over 500 K at the top of
    the 10 Earth-mass table.

    Reference: 0.8 times the PALEOS liquidus, the solidus that the tables are built for
    (Attia et al. 2026, A&A, https://doi.org/10.1051/0004-6361/202660790).
    See ``docs/Validation/equation_of_state.md``.
    """
    set_brg_entropy(brg_entropy)
    tables = _tables()
    results = {}
    for mass in _MASSES:
        P, written, old, gaps = _errors(tables, tmp_path / f'{mass}', mass)
        assert min(gaps) > 0.0, f'{mass} Earth masses: the written curves cross'
        assert written.max() < _LIMIT_K, f'{mass} Earth masses: {written.max():.2f} K'
        near = (P > 10e9) & (P < 14e9)
        assert np.max(old[near]) > fit_misses
        results[mass] = P, written, old
    assert results[10.0][2][-1] > 500.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 5))
        ink = plt.rcParams['text.color']
        for i, (mass, (P, written, old)) in enumerate(results.items()):
            edges = np.geomspace(1e8, P[-1], 21)
            bins = np.digitize(P, edges[1:-1])
            for err, ls in ((written, '-'), (old, ':')):
                top = [np.max(err[bins == b]) for b in range(20)]
                ax.plot(np.sqrt(edges[1:] * edges[:-1]) / 1e9, top, ls, color=f'C{i}')
            ax.plot([], [], color=f'C{i}', label=rf'{mass:g} $M_\oplus$')
        ax.plot([], [], color=ink, label='written solidus')
        ax.plot([], [], ':', color=ink, label='fit, 20 anchors')
        ax.axhline(_LIMIT_K, color=ink, alpha=0.5, lw=0.8, label='limit')
        ax.set(xscale='log', yscale='log', xlabel='Pressure [GPa]')
        ax.set_ylabel(r'$|T - T_\mathrm{sol}|$ [K]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    if brg_entropy == 'debye893':
        request.getfixturevalue('validation_plot')(figure, 'eos_export_solidus_masses')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_exact_liquidus_reads_back_the_melting_curve_for_six_planet_masses(tmp_path, request):
    """At 40000 pressures from 1 bar to the top of the tables, the bilinear read of the written
    melt P-S table at the exact liquidus gives the PALEOS liquidus within 5 K, for 0.7, 1, 2, 3, 5 and 10
    Earth masses at the resolution of PROTEUS (1350 x 280). The exact liquidus lies above the
    written solidus at each of these pressures, in entropy and in the temperature of the tables.

    The flat liquidus, held at its running maximum, misses the melting curve by over 100 K at
    the top of the 1 Earth-mass table and by over 1000 K at that of 10 Earth masses.

    Reference: the PALEOS liquidus, Belonoshko et al. (2005) below 2.55 GPa and the lower bound
    of Fei et al. (2021) above, as in Attia et al. (2026, A&A,
    https://doi.org/10.1051/0004-6361/202660790).
    See ``docs/Validation/equation_of_state.md``.
    """
    tables, results = _tables(), {}
    solidus = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
    for mass in _MASSES:
        ends = 1e5, 150e9 * mass + 200e9
        kw = dict(P_range=ends, n_P=1350, output_dir=tmp_path / f'{mass}')
        kw |= dict(solid_eos_file=tables['solid'], liquid_eos_file=tables['liquid'])
        curves = solidus, paleos_liquidus
        flat, _ = (
            eos_export.generate_spider_phase_boundaries(
                *curves, tables['unified'], liquidus_curve=form, **kw
            )
            for form in eos_export.LIQUIDUS_CURVES  # the exact one last, which stays on disk
        )
        out = eos_export.generate_spider_eos_tables(
            tables['unified'], *curves, n_S=280, liquidus_curve='exact', **kw
        )
        P_sol, S_sol, P_table, read_solid = _reader(kw['output_dir'])
        kink = _PALEOS_P0_GPA * 1e9  # the slope of the liquidus changes here
        P = np.r_[np.geomspace(*ends, 20001), np.linspace(*ends, 20001), kink]
        P = np.unique(P.clip(P_table[0], P_table[-1]))
        rows, _, S_scale, T_scale, _ = _read_spider_2d(
            kw['output_dir'] / 'temperature_melt.dat'
        )
        axes = rows[::1350, 1] * S_scale, P_table
        read_melt = RegularGridInterpolator(axes, rows[:, 2].reshape(280, 1350) * T_scale)
        P_liq, S_liq = _read_spider_1d(kw['output_dir'] / 'liquidus_P-S.dat')[:2]
        np.testing.assert_allclose(P_liq, np.geomspace(*ends, 1350), rtol=1e-9)
        S, S_flat = np.interp(P, P_liq, S_liq), np.interp(P, flat['P_Pa'], flat['S_liquidus'])
        assert S.min() > axes[0][0] - 1e-3  # rounding in the file at 1 bar, the lowest node
        S, S_flat = S.clip(axes[0][0]), S_flat.clip(axes[0][0])
        assert RegularGridInterpolator(axes, ~out['valid']['melt'])((S, P)).max() == 0.0
        T, S_s = read_melt((S, P)), np.interp(P, P_sol, S_sol)
        assert (S > S_s).all() and (T > read_solid((S_s, P))).all()
        T_liq = paleos_liquidus(P)
        error, flat_error = np.abs(T - T_liq), np.abs(read_melt((S_flat, P)) - T_liq)
        assert error.max() < _LIMIT_K, f'{mass} Earth masses: {error.max():.2f} K'
        results[mass] = P, error, flat_error
    assert results[1.0][2][-1] > 100.0
    assert results[10.0][2][-1] > 1000.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 5))
        ink = plt.rcParams['text.color']
        for i, (mass, (P, exact, flat)) in enumerate(results.items()):
            edges = np.geomspace(1e8, P[-1], 13)
            bins = np.digitize(P, edges[1:-1])
            centres_GPa = np.sqrt(edges[1:] * edges[:-1]) / 1e9
            for err, ls in ((exact, '-'), (flat, ':')):
                top = [np.max(err[bins == b]) for b in range(centres_GPa.size)]
                ax.plot(centres_GPa, top, ls, color=f'C{i}')
            ax.plot([], [], color=f'C{i}', label=rf'{mass:g} $M_\oplus$')
        ax.plot([], [], color=ink, label='exact')
        ax.plot([], [], ':', color=ink, label='flat')
        ax.axhline(_LIMIT_K, color=ink, alpha=0.5, lw=0.8, label='limit')
        ax.set(xscale='log', yscale='log', xlabel='Pressure [GPa]')
        ax.set_ylabel(r'$|T - T_\mathrm{liq}|$ [K]')
        ax.yaxis.set_minor_locator(plt.NullLocator())  # fewer objects in the file
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    request.getfixturevalue('validation_plot')(figure, 'eos_export_liquidus_masses')
