"""The solid P-S table and the PALEOS solid MgSiO3 states below 300 K, real tables."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from tests._plot_checks import assert_text_clear, legend_below
from tests.test_eos_export_melt_window_real import _tables
from zalmoxis import eos_export
from zalmoxis.melting_curves import derive_solidus_from_liquidus, paleos_liquidus

# one worker, so that the fixture builds the tables once
pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.xdist_group('cold_solid'),
]

_DATA = Path(__file__).parent / 'validation' / 'data'
_KG_PER_MOL = 0.100389  # MgSiO3, from Krupka et al. (1985)
_DPDT = -4e5  # slope [Pa/K] of the clinoenstatite boundary, Sokolova et al. (2022), p. 8


def _build(tables, solid):
    """P-S tables to 350 GPa as PROTEUS builds them for 1 M_E, with ``solid`` as solid table."""
    return eos_export.generate_spider_eos_tables(
        eos_file=tables['unified'],
        solidus_func=derive_solidus_from_liquidus(paleos_liquidus, 0.8),
        liquidus_func=paleos_liquidus,
        P_range=(1e5, 3.5e11),
        n_P=1350,
        n_S=280,
        solid_eos_file=solid,
        liquid_eos_file=tables['liquid'],
    )


@pytest.fixture(scope='module')
def builds(tmp_path_factory):
    """(solid P-T table, P-S tables from it, P-S tables from its states above 297 K)."""
    tables = _tables()
    cut = tmp_path_factory.mktemp('cut') / 'solid_from_297K.dat'
    with open(tables['solid']) as src, open(cut, 'w') as dst:
        dst.writelines(ln for ln in src if ln[0] == '#' or float(ln.split()[1]) > 297.0)
    solid = eos_export.load_paleos_all_properties(tables['solid'])
    return solid, _build(tables, tables['solid']), _build(tables, str(cut))


def _column(build, i, prop):
    """(S, property) at the valid solid nodes of pressure column ``i``."""
    ok = build['valid']['solid'][:, i]
    return build['S_solid'][ok], build['solid'][prop][ok, i]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_cold_nodes_return_the_solid_eos_and_keep_the_warm_table(builds, validation_plot):
    """From the coldest node of each of the 1350 pressure columns up to 400 K, linear
    interpolation in entropy of the solid table to 350 GPa gives the PALEOS solid temperature
    within 0.16 K below 11.8 GPa, 2.2 K to 113 GPa and 3 K above. The cells that span the
    clinoenstatite transition (6.6 to 7.2 GPa) are allowed 0.26 K. These limits are the largest
    errors of a cell of this entropy step wherever its nodes fall. The coldest node is below
    105 K at 1 bar and below 140 K everywhere. The table from the states above 297 K alone has
    the same 280 upper nodes and the same values, bit for bit, at every cell from 300 K up, and
    the same melt table and curves; its coldest node misses the 150 K state by over 100 K.

    Reference: the PALEOS MgSiO3 solid table (Attia et al. 2026, A&A,
    https://doi.org/10.1051/0004-6361/202660790), read at its own temperature nodes.
    See ``docs/Validation/equation_of_state.md``.
    """
    eos, cold, warm = builds
    n_add = cold['S_solid'].size - warm['S_solid'].size
    assert warm['S_solid'].size == 280 and n_add == 5
    np.testing.assert_array_equal(cold['S_solid'][n_add:], warm['S_solid'])
    kept = warm['valid']['solid'] & (warm['solid']['temperature'] >= 300.0)
    assert kept.sum() > 100_000
    assert cold['valid']['solid'][n_add:][kept].all()
    for prop, grid in warm['solid'].items():
        np.testing.assert_array_equal(cold['solid'][prop][n_add:][kept], grid[kept])
        np.testing.assert_array_equal(cold['melt'][prop], warm['melt'][prop])
    for phase, curve in warm['S_curve'].items():
        np.testing.assert_array_equal(cold['S_curve'][phase], curve)

    P = cold['P_Pa']
    s_interp = eos_export._build_interpolator(
        eos['unique_log_p'], eos['unique_log_t'], eos['s']
    )
    log_t = eos['unique_log_t'][eos['unique_log_t'] < np.log10(400.0)]
    T = 10.0**log_t
    coldest, error = np.empty(P.size), np.empty(P.size)
    S_eos = np.empty((P.size, T.size))
    for i, p in enumerate(P):
        S_eos[i] = s_interp((np.log10(p), log_t))
        S_node, T_node = _column(cold, i, 'temperature')
        coldest[i] = T_node[0]
        inside = S_eos[i] >= S_node[0]
        error[i] = np.abs(np.interp(S_eos[i, inside], S_node, T_node) - T[inside]).max()
    tol = np.select([(P > 6.6e9) & (P < 7.2e9), P < 11.8e9, P < 113e9], [0.26, 0.16, 2.2], 3.0)
    assert (error < tol).all(), P[error >= tol]
    # every column starts at the first node of the axis at or above S(P, 100 K)
    first = np.searchsorted(cold['S_solid'], S_eos[:, 0])
    np.testing.assert_array_equal(cold['valid']['solid'].argmax(axis=0), first)
    assert coldest.min() > 100.0
    assert coldest[0] < 105.0 and coldest.max() < 140.0
    assert _column(warm, 0, 'temperature')[1][0] > 250.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 5))
        ink = plt.rcParams['text.color']
        for color, p in zip(('C0', 'C1', 'C2', 'C3'), (1e5, 5e9, 5e10, 3e11)):
            i = np.abs(P - p).argmin()
            (S_c, T_c), (S_w, T_w) = (_column(b, i, 'temperature') for b in (cold, warm))
            c, w = T_c < 400.0, T_w < 400.0
            # below its coldest node a table holds the value of that node
            ax.plot(np.r_[S_c[0], S_w[w]], np.r_[T_w[0], T_w[w]], '--', color=color)
            ax.plot(
                S_c[c], T_c[c], color=color, label='1 bar' if p == 1e5 else f'{p / 1e9:.0f} GPa'
            )
            ax.plot(S_eos[i, ::8], T[::8], 'o', color=color, ms=4)
        ax.plot([], [], 'o', color=ink, ms=4, label='PALEOS solid')
        ax.plot([], [], color=ink, label='table from 100 K')
        ax.plot([], [], '--', color=ink, label='table from 297 K')
        ax.set_xlabel(r'$S$ [J kg$^{-1}$ K$^{-1}$]')
        ax.set_ylabel('Temperature [K]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'eos_export_solid_table_cold')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_cold_pyroxene_heat_capacity_matches_calorimetry(builds, validation_plot):
    """The heat capacity that the solid P-S table gives for MgSiO3 at 1 bar is within 2 % of
    the calorimetry from 150 to 300 K, and the entropy from 110 K up within 0.5 J/mol/K.
    At 110 K the heat capacity is 5 to 8 % high. The table from the states above 297 K alone
    holds one heat capacity below them, 91 % above the 150 K value.

    Reference: Krupka et al. (1985), American Mineralogist 70, 249-260, Table 12
    (orthoenstatite; the table holds low-pressure clinoenstatite here).
    See ``docs/Validation/equation_of_state.md``.
    """
    _, cold, warm = builds
    T_ref, cp_ref, S_ref = np.loadtxt(_DATA / 'krupka1985_enstatite_cp.csv', delimiter=',').T
    S_node, T_node = _column(cold, 0, 'temperature')
    cp_node = _column(cold, 0, 'cp')[1] * _KG_PER_MOL
    assert T_node[0] < T_ref[1]
    cp = np.interp(T_ref[1:], T_node, cp_node)
    deviation = 100.0 * (cp / cp_ref[1:] - 1.0)
    from_150 = T_ref[1:] >= 150.0
    assert from_150.sum() >= 15
    assert np.abs(deviation[from_150]).max() < 2.0
    assert 5.0 < deviation[0] < 8.0
    dS = np.interp(T_ref[1:], T_node, S_node * _KG_PER_MOL) - S_ref[1:]
    assert np.abs(dS - dS[-1]).max() < 0.5
    first = warm['valid']['solid'][:, 0].argmax()
    padded = warm['solid']['cp'][: first + 1, 0]
    assert first > 0 and np.ptp(padded) == 0.0
    excess = padded[0] * _KG_PER_MOL / cp_ref[T_ref == 150.0].item() - 1.0
    assert excess == pytest.approx(0.910, abs=0.005)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(T_ref, cp_ref, 'o', color='C1', ms=5, label='Krupka et al. (1985)')
        T_line = np.linspace(T_node[0], 300.0, 200)
        ax.plot(T_line, np.interp(T_line, T_node, cp_node), color='C0', label='solid table')
        ax.set_xlabel('Temperature [K]')
        ax.set_ylabel(r'$C_P$ [J mol$^{-1}$ K$^{-1}$]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(figure, 'eos_export_cold_enstatite_cp')


def _clinoenstatite_step(eos):
    """Entropy step [J/kg/K] from low- to high-pressure clinoenstatite, per temperature node.

    Each side is a line through the entropy at 2 nodes, 3 pressure nodes apart, extended to the
    boundary of Sokolova et al. (2022), 6.94 GPa - 0.0004 GPa/K T. Returns the temperatures up
    to 1000 K [K], the step, and the step of Clausius-Clapeyron, dP/dT times the volume step.
    """
    P, T = 10.0 ** eos['unique_log_p'], 10.0 ** eos['unique_log_t']
    rows = []
    for k in np.flatnonzero(T <= 1000.0):
        phase = eos['phase'][:, k]
        (j,) = np.flatnonzero((phase[:-1] == 'solid-lpcen') & (phase[1:] == 'solid-hpcen'))
        P_b = 6.94e9 + _DPDT * T[k]
        assert P[j] < P_b < P[j + 1]

        def side(values, a, b):
            return values[a] + (P_b - P[a]) * (values[b] - values[a]) / (P[b] - P[a])

        low, high = (j, j - 3), (j + 1, j + 4)
        s, v = eos['s'][:, k], 1.0 / eos['rho'][:, k]
        dV = side(v, *high) - side(v, *low)
        rows.append((T[k], side(s, *high) - side(s, *low), _DPDT * dV))
    return np.array(rows).T


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_clinoenstatite_step_follows_clausius_clapeyron(validation_plot):
    """At every temperature node from 100 to 1000 K the entropy of the PALEOS solid table
    rises from low- to high-pressure clinoenstatite by 0 to 5 J/kg/K, within 2.5 J/kg/K of
    Clausius-Clapeyron on the boundary of Sokolova et al. (2022). The steps of 46 to 47 J/kg/K
    of PALEOS v1 are outside both limits.

    Reference: Sokolova et al. (2022), https://doi.org/10.1007/s00269-022-01212-7, p. 8: slope
    -0.0004 GPa/K through the triple point at 1100 K and 6.5 GPa.
    See ``docs/Validation/equation_of_state.md``.
    """
    T, step, expected = _clinoenstatite_step(
        eos_export.load_paleos_all_properties(_tables()['solid'])
    )
    assert T[0] == pytest.approx(100.0, abs=0.01) and T[-1] > 980.0
    assert step.min() > 0.0 and step.max() < 5.0
    assert np.abs(step - expected).max() < 2.5
    T_v1, step_v1 = np.loadtxt(_DATA / 'clinoenstatite_step_v1.csv', delimiter=',').T
    assert step_v1.min() > 40.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ink = plt.rcParams['text.color']
        ax.plot(T, step, color='C0', label='PALEOS v2')
        ax.plot(T_v1, step_v1, ':', color='C1', label='PALEOS v1')
        ax.plot(T, expected, '--', color='C2', label='Clausius-Clapeyron')
        ax.axhline(5.0, color=ink, alpha=0.5, lw=0.8, label='limit')
        ax.set_yscale('log')
        ax.set_xlabel('Temperature [K]')
        ax.set_ylabel(r'Entropy step [J kg$^{-1}$ K$^{-1}$]')
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(figure, 'eos_export_clinoenstatite_step')


@pytest.mark.physics_invariant
def test_a_cold_adiabat_crosses_the_clinoenstatite_transition_at_the_table_start(caplog):
    """From 100 K at 6.82 GPa the entropy above the clinoenstatite transition is higher than at
    the surface at every temperature. The adiabat stays at 100 K up to 7 GPa, with an entropy
    up to 0.639 J/kg/K above that of the surface, and 1 warning states this."""
    with caplog.at_level(logging.WARNING, logger=eos_export.logger.name):
        out = eos_export.compute_entropy_adiabat(
            _tables()['unified'], T_surface=100.0, P_surface=6.82e9, P_cmb=7e9, n_points=50
        )
    np.testing.assert_allclose(out['T'], 100.0, rtol=1e-9)
    excess = out['S_profile'] - out['S_target']
    assert excess.min() >= 0.0
    assert excess.max() == pytest.approx(0.639, abs=1e-3)
    (record,) = caplog.records
    assert 'up to 0.639 J/kg/K above S_target' in record.getMessage()
