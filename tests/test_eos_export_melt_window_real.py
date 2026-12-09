"""The SPIDER melt table at the liquidus curve on the real PALEOS MgSiO3 tables."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from tests._plot_checks import assert_text_clear, legend_below
from zalmoxis import eos_export, get_zalmoxis_root
from zalmoxis.melting_curves import derive_solidus_from_liquidus, paleos_liquidus

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_NAMES = {
    'solid': 'EOS_PALEOS_MgSiO3/paleos_mgsio3_tables_pt_proteus_solid.dat',
    'liquid': 'EOS_PALEOS_MgSiO3/paleos_mgsio3_tables_pt_proteus_liquid.dat',
    'unified': 'EOS_PALEOS_MgSiO3_unified/paleos_mgsio3_eos_table_pt.dat',
}
# (label, base table, P_max [Pa]) as PROTEUS builds them for 1 M_E on the unified table and
# for 3 M_E on the two-phase tables; both read every property from the solid and liquid tables.
_CASES = [('350 GPa', 'unified', 3.5e11), ('650 GPa', 'solid', 6.5e11)]


def _tables():
    roots = []
    try:
        roots.append(Path(get_zalmoxis_root()) / 'data')
    except RuntimeError:
        pass
    if os.environ.get('FWL_DATA'):
        roots.append(Path(os.environ['FWL_DATA']) / 'zalmoxis_eos')
    root = next((r for r in roots if all((r / n).is_file() for n in _NAMES.values())), None)
    if root is None:
        pytest.skip(f'Real PALEOS MgSiO3 tables missing under {roots}')
    return {k: str(root / n) for k, n in _NAMES.items()}


def _liquid_branch(s_interp, P):
    """Fine (T, S) samples of the liquid branch whose entropy rises through the liquidus."""
    T_liq = paleos_liquidus(P)
    T = np.geomspace(0.6 * T_liq, 2.0 * T_liq, 6000)
    S = s_interp(np.column_stack([np.full(T.size, np.log10(P)), np.log10(T)]))
    iq = np.searchsorted(T, T_liq)
    drop = ~(np.diff(S) > 0)
    lo = np.flatnonzero(drop[:iq])
    hi = np.flatnonzero(drop[iq:])
    lo = lo[-1] + 1 if lo.size else 0
    hi = iq + hi[0] if hi.size else T.size - 1
    return T[lo : hi + 1], S[lo : hi + 1]


def _T_eos(s_interp, P, S, branch):
    """Liquid temperature [K] at (P, S) on ``branch``, by a root solve of the PALEOS entropy."""
    T, Sb = branch
    i = np.searchsorted(Sb, S) - 1
    assert 0 <= i < Sb.size - 1
    return brentq(lambda t: float(s_interp((np.log10(P), np.log10(t)))) - S, T[i], T[i + 1])


def _boundary_rows(tables, base, P_max, s_interp):
    """Per table column: melt T at the liquidus curve minus the liquid EOS, the cell slope ratio
    minus 1, and the melt T at the curve minus the PALEOS liquidus."""
    kw = dict(
        P_range=(1.0e5, P_max),
        n_P=1350,
        solid_eos_file=tables['solid'],
        liquid_eos_file=tables['liquid'],
    )
    sol = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
    curve = eos_export.generate_spider_phase_boundaries(
        sol, paleos_liquidus, tables[base], **kw
    )
    out = eos_export.generate_spider_eos_tables(
        tables[base], sol, paleos_liquidus, n_S=280, **kw
    )
    P, S, T = out['P_Pa'], out['S_melt'], out['melt']['temperature']
    S_c = np.interp(P, curve['P_Pa'], curve['S_liquidus'])
    rows = []
    for ip, p in enumerate(P):
        branch = _liquid_branch(s_interp, p)
        k = np.searchsorted(S, S_c[ip], side='right') - 1
        T_tab = np.interp(S_c[ip], S, T[:, ip])
        S_mid = 0.5 * (S[k] + S[k + 1])
        eos_slope = _T_eos(s_interp, p, S_mid + 0.5, branch) - _T_eos(
            s_interp, p, S_mid - 0.5, branch
        )
        rows.append(
            (
                T_tab - _T_eos(s_interp, p, S_c[ip], branch),
                (T[k + 1, ip] - T[k, ip]) / (S[k + 1] - S[k]) / eos_slope - 1.0,
                T_tab - paleos_liquidus(p),
            )
        )
    return P, np.array(rows)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_melt_table_at_the_liquidus_curve_matches_the_liquid_eos(
    validation_plot, caplog, monkeypatch
):
    """At every column of the 1350 x 280 SPIDER melt tables (to 350 and 650 GPa), linear
    interpolation in entropy at the liquidus curve gives the PALEOS liquid temperature within
    0.2 K, and the cell slope dT/dS is within 2 % of the liquid EOS slope.

    Reference: the PALEOS MgSiO3 liquid table (Attia et al. 2026, A&A,
    https://doi.org/10.1051/0004-6361/202660790), inverted by a root solve on its branch that
    rises through the liquidus. The 0.2 K tolerance is above the largest error of the same
    interpolation at cell midpoints above the liquidus (0.16 K). Discrimination: with the melt
    window from the liquidus (the pass above the liquidus alone) the error reaches over 40 K
    and the slope is flat.
    The offset of the table temperature at the curve to the PALEOS liquidus is plotted, not
    asserted: it comes from the smoothing of the curve. See
    ``docs/Validation/equation_of_state.md``.
    """
    tables = _tables()
    liq = eos_export.load_paleos_all_properties(tables['liquid'])
    s_interp = eos_export._build_interpolator(
        liq['unique_log_p'], liq['unique_log_t'], liq['s']
    )
    results = {}
    for label, base, P_max in _CASES:
        caplog.clear()
        with caplog.at_level('WARNING', logger=eos_export.logger.name):
            P, after = _boundary_rows(tables, base, P_max, s_interp)
        assert not [r for r in caplog.records if 'below the melt window' in r.getMessage()]
        with monkeypatch.context() as m:  # the pass above the liquidus alone
            m.setattr(eos_export, '_merge_gap', lambda *a: 0)
            m.setattr(eos_export, '_check_liquidus_cells', lambda *a: None)
            m.setattr(eos_export, '_check_solidus_cells', lambda *a: None)
            _, before = _boundary_rows(tables, base, P_max, s_interp)
        assert np.abs(after[:, 0]).max() < 0.2
        assert np.abs(after[:, 1]).max() < 0.02
        assert np.abs(before[:, 0]).max() > 40.0
        assert before[:, 1].min() == pytest.approx(-1.0, abs=1e-9)
        results[label] = (P, before, after)

    def error_figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ink = plt.rcParams['text.color']
        for i, (label, (P, before, after)) in enumerate(results.items()):
            ax.plot([], [], color=f'C{i}', label=label)  # legend: colour is the build
            for rows, ls in ((before, ':'), (after, '-')):
                err = np.abs(rows[:, 0]).reshape(-1, 45).max(axis=1)  # max over 45 columns
                ax.plot(P[22::45] / 1e9, np.log10(np.maximum(err, 1e-4)), ls, color=f'C{i}')
        ax.plot([], [], ':', color=ink, label='from liquidus')  # line style is the window
        ax.plot([], [], '-', color=ink, label='from solidus')
        ax.axhline(np.log10(0.2), color=ink, alpha=0.5, lw=0.8, label='0.2 K')
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'$\log_{10}\,|\Delta T|$ [K]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    def offset_figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (label, (P, _, after)) in enumerate(results.items()):
            ax.plot(P[::15] / 1e9, after[::15, 2], color=f'C{i}', label=label)
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'$T - T_\mathrm{liq}$ [K]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(error_figure, 'eos_export_melt_table_liquidus')
    validation_plot(offset_figure, 'eos_export_melt_table_liquidus_offset')
