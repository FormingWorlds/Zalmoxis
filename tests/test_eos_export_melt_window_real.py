"""The SPIDER melt and solid tables at the written phase-boundary curves, real PALEOS MgSiO3."""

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
_SOLID_CAP = {'350 GPa': 2.5, '650 GPa': 7.5}
# Columns where the melt temperature at the written liquidus is at or below
# the solid temperature at the written solidus for a solidus factor of 1.
_GAP_WARNING = {
    label: f'{n} columns have the melt temperature at the written liquidus not above the solid '
    f'temperature at the written solidus, first at P = {P} Pa'
    for label, n, P in (('350 GPa', 5, '3.632e+09'), ('650 GPa', 9, '1.446e+09'))
}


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


def _T_solid(s_interp, P, S, T_guess):
    """Solid temperature [K] at (P, S): a root solve of the PALEOS solid entropy in the first
    finite rising bracket of 800 samples within 25 % of ``T_guess``; NaN without one."""
    T = np.geomspace(0.8 * T_guess, 1.25 * T_guess, 800)
    Sb = s_interp(np.column_stack([np.full(T.size, np.log10(P)), np.log10(T)]))
    i = np.flatnonzero((Sb[:-1] <= S) & (S < Sb[1:]))
    if not i.size:
        return np.nan
    f = lambda t: float(s_interp((np.log10(P), np.log10(t)))) - S  # noqa: E731
    return brentq(f, T[i[0]], T[i[0] + 1])


def _boundary_rows(tables, base, P_max, l_interp, s_interp, factor):
    """Per table column, at the written liquidus (melt) and solidus (solid) curves: table T
    minus the phase EOS; for the melt also the cell slope ratio minus 1 and T minus the PALEOS
    liquidus; for the solid also the largest midpoint error of the 7 valid cells nearest the
    curve, the resolution of the table there. Also, per phase, the number of intervals between
    2 columns whose bilinear read at the curve uses a padded node, and the tables."""
    kw = dict(
        P_range=(1.0e5, P_max),
        n_P=1350,
        solid_eos_file=tables['solid'],
        liquid_eos_file=tables['liquid'],
    )
    sol = derive_solidus_from_liquidus(paleos_liquidus, factor)
    curve = eos_export.generate_spider_phase_boundaries(
        sol, paleos_liquidus, tables[base], **kw
    )
    out = eos_export.generate_spider_eos_tables(
        tables[base], sol, paleos_liquidus, n_S=280, **kw
    )
    P, S_c = out['P_Pa'], out['S_curve']
    S_liq = np.interp(P, curve['P_Pa'], curve['S_liquidus'])
    np.testing.assert_allclose(S_c['melt'], S_liq, rtol=1e-12)
    S, T = out['S_melt'], out['melt']['temperature']
    melt = []
    for ip, p in enumerate(P):
        branch = _liquid_branch(l_interp, p)
        k = np.searchsorted(S, S_c['melt'][ip], side='right') - 1
        assert k >= 0  # a negative k would wrap to the top node
        T_tab = np.interp(S_c['melt'][ip], S, T[:, ip])
        S_mid = 0.5 * (S[k] + S[k + 1])
        eos_slope = _T_eos(l_interp, p, S_mid + 0.5, branch) - _T_eos(
            l_interp, p, S_mid - 0.5, branch
        )
        melt.append(
            (
                T_tab - _T_eos(l_interp, p, S_c['melt'][ip], branch),
                (T[k + 1, ip] - T[k, ip]) / (S[k + 1] - S[k]) / eos_slope - 1.0,
                T_tab - paleos_liquidus(p),
            )
        )
    S, T, v = out['S_solid'], out['solid']['temperature'], out['valid']['solid']
    solid = []
    for ip, p in enumerate(P):
        k = np.searchsorted(S, S_c['solid'][ip], side='right') - 1
        assert k >= 0
        T_tab = np.interp(S_c['solid'][ip], S, T[:, ip])
        mids = [np.nan]
        for j in range(max(k - 3, 0), min(k + 4, S.size - 1)):
            if v[j, ip] and v[j + 1, ip]:
                T_m = 0.5 * (T[j, ip] + T[j + 1, ip])
                mids.append(abs(T_m - _T_solid(s_interp, p, 0.5 * (S[j] + S[j + 1]), T_m)))
        T_eos = _T_solid(s_interp, p, S_c['solid'][ip], T_tab)
        solid.append((T_tab - T_eos, np.nanmax(mids) if len(mids) > 1 else 0.0))
    pads = {}
    knots = {
        'melt': (curve['P_Pa'], curve['S_liquidus']),
        'solid': (out['P_solidus_Pa'], out['S_solidus']),
    }
    for ph, (P_k, S_k) in knots.items():
        S, v = out[f'S_{ph}'], out['valid'][ph]
        x = np.union1d(P, P_k)  # every point of the curve in each pressure interval
        c, at = np.interp(x, P_k, S_k), np.searchsorted(x, P)
        ends = [(c[a : b + 1].min(), c[a : b + 1].max()) for a, b in zip(at[:-1], at[1:])]
        c_lo, c_hi = np.transpose(ends)
        lo = np.maximum(np.searchsorted(S, c_lo, side='right') - 1, 0)
        hi = np.minimum(np.searchsorted(S, c_hi, side='right'), S.size - 1)
        ok = (hi > 0) & (lo < S.size - 1)  # the span overlaps the axis, clipped to its ends
        pads[ph] = sum(not v[lo[i] : hi[i] + 1, i : i + 2].all() for i in np.flatnonzero(ok))
    return P, np.array(melt), np.array(solid), pads, out


def _solid_phase_changes(table, out):
    """Find columns where the solidus cell samples a phase change on a PALEOS isobar.

    Use the native pressure and temperature nodes that bracket the two exported
    temperatures. Phase labels are discrete, so compare them at fixed pressure.
    """
    lp, lt = table['unique_log_p'], table['unique_log_t']
    changes = np.zeros(len(out['P_Pa']), dtype=bool)
    cells = np.searchsorted(out['S_solid'], out['S_curve']['solid'], side='right') - 1
    for i, (p, k) in enumerate(zip(np.log10(out['P_Pa']), cells, strict=True)):
        lo, hi = np.log10(out['solid']['temperature'][k : k + 2, i])
        first = np.searchsorted(lt, lo, side='right') - 1
        last = np.searchsorted(lt, hi)
        assert 0 <= first <= last < len(lt)
        for j in range(np.searchsorted(lp, p, side='right') - 1, np.searchsorted(lp, p) + 1):
            ids = table['phase'][j, first : last + 1]
            assert all(ids)
            changes[i] |= np.any(ids != ids[0])
    return changes


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_tables_at_the_written_curves_match_the_phase_eos(validation_plot, caplog, monkeypatch):
    """At every column of the 1350 x 280 SPIDER tables (to 350 and 650 GPa), linear
    interpolation in entropy at the written liquidus gives the PALEOS liquid temperature within
    0.2 K with a cell slope dT/dS within 2 % of the liquid EOS slope, for a solidus at 0.8 and
    at 1.0 times the liquidus. At the written solidus (factor 0.8) the solid table gives the
    PALEOS solid temperature within twice the largest midpoint error of the 7 nearest cells
    plus 0.5 K. The 350 GPa table also requires errors below 2.5 K where the solidus
    cell samples no phase change. The 650 GPa limit is 7.5 K throughout. At factor 0.8
    no bilinear read between 2 columns at either curve uses a padded node, and every node of
    the first pass alone stays valid with all 5 properties unchanged. A solidus equal to the
    liquidus leaves no solid window: one warning counts the padded solid columns.

    Reference: the PALEOS MgSiO3 liquid and solid tables (Attia et al. 2026, A&A,
    https://doi.org/10.1051/0004-6361/202660790), inverted by root solves.
    A change of phase bends the temperature curve across an entropy cell. At the
    post-perovskite to bridgmanite transition near 147 GPa the PALEOS v2 error is 4.5 K
    at 280 and at 560 entropy levels and 2.9 K at 1120. At 9.08 GPa the cell samples
    high-pressure clinoenstatite and orthoenstatite.
    With the first pass alone, without nodes beyond the phase boundaries, the melt error reaches
    over 40 K with a flat slope, the solid error exceeds its bound in over 80 % of the
    columns, and over 25 % of the reads between columns use a padded node in each phase.
    The offset of the melt temperature at the curve to the PALEOS liquidus is plotted, not
    asserted: it comes from the smoothing of the curve. See
    ``docs/Validation/equation_of_state.md``.
    """
    tables = _tables()
    l_interp, s_interp = (
        eos_export._build_interpolator(t['unique_log_p'], t['unique_log_t'], t['s'])
        for t in map(eos_export.load_paleos_all_properties, (tables['liquid'], tables['solid']))
    )
    results = {}
    for label, base, P_max in _CASES:
        rows = {}
        for factor in (0.8, 1.0):
            caplog.clear()
            with caplog.at_level('WARNING', logger=eos_export.logger.name):
                P, melt, solid, pads, out = _boundary_rows(
                    tables, base, P_max, l_interp, s_interp, factor
                )
            msg = caplog.messages
            assert not [m for m in msg if 'below the melt window' in m or 'hold no state' in m]
            gap = [m for m in msg if 'not above the solid temperature' in m]
            assert gap == ([] if factor == 0.8 else [_GAP_WARNING[label]])
            padded = [m for m in msg if 'above the solid window' in m]
            assert np.abs(melt[:, 0]).max() < 0.2
            assert np.abs(melt[:, 1]).max() < 0.02
            assert np.isfinite(solid).all()
            assert pads['melt'] == 0
            if factor == 0.8:
                assert not padded and pads['solid'] == 0
                assert (np.abs(solid[:, 0]) <= 2.0 * solid[:, 1] + 0.5).all()
                errors = np.abs(solid[:, 0])
                if label == '350 GPa':
                    table = eos_export.load_paleos_all_properties(tables['solid'])
                    changes = _solid_phase_changes(table, out)
                    np.testing.assert_array_equal(
                        np.flatnonzero(changes),
                        [35, *range(558, 563), *range(564, 575)],
                    )
                    assert errors[changes].max() < 12.5
                    errors = errors[~changes]
                assert errors.max() < _SOLID_CAP[label]
                on = out
            else:
                assert len(padded) == 1 and int(padded[0].split()[0]) >= 0.9 * P.size
            rows[factor] = (melt, solid)
        with monkeypatch.context() as m:  # the first pass only: the windows add no node
            m.setattr(eos_export, '_merge_gap', lambda *a: 0)
            m.setattr(eos_export, '_check_curve_cells', lambda *a: None)
            _, melt, solid, pads, off = _boundary_rows(
                tables, base, P_max, l_interp, s_interp, 0.8
            )
        for ph in ('melt', 'solid'):  # the windows only add nodes; the first pass is kept
            v = off['valid'][ph]
            assert not (v & ~on['valid'][ph]).any()
            assert len(on[ph]) == 5
            for prop, grid in on[ph].items():
                np.testing.assert_array_equal(grid[v], off[ph][prop][v])
        assert np.abs(melt[:, 0]).max() > 40.0
        assert melt[:, 1].min() == pytest.approx(-1.0, abs=1e-9)
        assert (np.abs(solid[:, 0]) > 2.0 * solid[:, 1] + 0.5).mean() > 0.8
        assert min(pads.values()) > 0.25 * P.size
        rows['off'] = (melt, solid)
        results[label] = (P, rows)

    def error_figure(phase, tol):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ink = plt.rcParams['text.color']
        col = {'melt': 0, 'solid': 1}[phase]
        for i, (label, (P, rows)) in enumerate(results.items()):
            ax.plot([], [], color=f'C{i}', label=label)  # legend: colour is the layout
            for key, ls in (('off', ':'), (0.8, '-'), (1.0, '--')):
                err = np.abs(rows[key][col][:, 0]).reshape(-1, 90).max(axis=1)  # 15 bins
                ax.plot(P[45::90] / 1e9, np.log10(np.maximum(err, 1e-4)), ls, color=f'C{i}')
        for key, ls in (('off', ':'), (0.8, '-'), (1.0, '--')):  # line style is the build
            txt = 'pass 1' if key == 'off' else f'solidus {key}'
            ax.plot([], [], ls, color=ink, label=txt)
        if tol is not None:
            ax.axhline(np.log10(tol), color=ink, alpha=0.5, lw=0.8, label=f'{tol} K')
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'$\log_{10}\,|\Delta T|$ [K]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    def offset_figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (label, (P, rows)) in enumerate(results.items()):
            ax.plot(P[::15] / 1e9, rows[0.8][0][::15, 2], color=f'C{i}', label=label)
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'$T - T_\mathrm{liq}$ [K]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(lambda: error_figure('melt', 0.2), 'eos_export_melt_table_liquidus')
    validation_plot(lambda: error_figure('solid', None), 'eos_export_solid_table_solidus')
    validation_plot(offset_figure, 'eos_export_melt_table_liquidus_offset')
