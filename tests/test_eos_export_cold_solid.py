"""Solid P-S tables below 300 K, on synthetic PALEOS tables.

The solid entropy axis has ``n_S`` nodes from 300 K up, and nodes of the same step below them
down to the coldest state of the solid table. The nodes from 300 K up, and the cells they
invert, do not depend on the states below 300 K.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from zalmoxis import eos_export

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_P = np.logspace(6.0, 10.0, 4)
_DLOGT = 0.05
_COLD = 6  # nodes below 300 K
# 150.4 K to 3000 K; node _COLD is 300 K
_T = 10.0 ** (np.log10(300.0) + np.arange(-_COLD, 21) * _DLOGT)
_PROPS = ('rho', 'temperature', 'cp', 'alpha', 'nabla_ad')


def _props(P, T):
    """rho [kg/m^3], u [J/kg], s, cp, cv [J/kg/K], alpha [1/K] and nabla_ad of a synthetic
    solid at P [Pa] and T [K]."""
    lt = np.log10(T)
    return [
        4000.0 + 1.0e-7 * P - 20.0 * lt,
        1.0e3 * T,
        1000.0 * np.log(T / 300.0) + 2.0 * np.log10(P) + 2000.0,
        900.0 + 100.0 * lt,
        800.0 + 100.0 * lt,
        1.0e-5 * (1.0 + lt),
        0.2 + 0.01 * lt,
    ]


def _write(path: Path, k_lo=0, edit=None, phase='solid-lpcen'):
    """Write a 10-column table from temperature node ``k_lo`` up; ``edit(i, k, vals)`` changes
    the values of row i, node k in place, or leaves the cell out by returning False."""
    lines = ['# synthetic table\n']
    for i, P in enumerate(_P):
        for k, T in enumerate(_T[k_lo:], start=k_lo):
            vals = _props(P, T)
            if edit is not None and edit(i, k, vals) is False:
                continue
            row = ' '.join(f'{v:.8e}' for v in (P, T, *vals))
            lines.append(f'{row} {phase}\n')
    path.write_text(''.join(lines))
    return path


def _generate(tmp_path, k_lo=0, edit=None, twophase=True, **kw):
    """Tables of a solid that starts at node ``k_lo``.

    ``eos_file`` starts at 300 K with the two-phase tables, so that the axis from 300 K up is
    the same number for every ``k_lo``; without them it is the solid table itself.
    """
    solid = _write(tmp_path / 'solid.dat', k_lo, edit)

    def liquid_properties(i, k, vals):  # noqa: ARG001
        vals[0] *= 0.95
        vals[2] *= 1.08

    phases = {}
    if twophase:
        phases['solid_eos_file'] = solid
        phases['liquid_eos_file'] = _write(
            tmp_path / 'liquid.dat', _COLD, liquid_properties, 'liquid'
        )
    args = dict(
        eos_file=_write(tmp_path / 'base.dat', _COLD) if twophase else solid,
        solidus_func=lambda P: 1500.0,
        liquidus_func=lambda P: 1800.0,
        P_range=(1.0e6, 1.0e10),
        n_P=6,
        n_S=40,
    )
    return eos_export.generate_spider_eos_tables(**(args | phases | kw))


@pytest.fixture(autouse=True)
def _fresh_table_cache():
    eos_export._parse_paleos_table.cache_clear()
    yield
    eos_export._parse_paleos_table.cache_clear()


class TestNodesBelow300K:
    """A solid table that starts below 300 K adds entropy nodes below the axis from 300 K."""

    def test_old_nodes_and_cells_keep_their_bits(self, tmp_path):
        """The nodes from 300 K up, every solid cell they invert, and the melt table are
        bit-equal to those of a solid table that starts at 300 K."""
        base, out = _generate(tmp_path, _COLD), _generate(tmp_path)
        n_add = out['S_solid'].size - base['S_solid'].size
        assert n_add > 0
        assert base['S_solid'].size == 40
        assert np.array_equal(out['S_solid'][n_add:], base['S_solid'])
        valid = base['valid']['solid']
        assert valid.sum() > 100 and out['valid']['solid'][n_add:][valid].all()
        for prop in _PROPS:
            assert np.array_equal(out['solid'][prop][n_add:][valid], base['solid'][prop][valid])
            assert np.array_equal(out['melt'][prop], base['melt'][prop])
        assert np.array_equal(out['S_melt'], base['S_melt'])
        assert np.array_equal(out['valid']['melt'], base['valid']['melt'])

    def test_added_nodes_have_the_same_step(self, tmp_path):
        """The added nodes continue the axis: one step for all nodes, to round-off."""
        S = _generate(tmp_path)['S_solid']
        assert S.size > 40
        np.testing.assert_allclose(np.diff(S), (S[-1] - S[-40]) / 39, rtol=1e-9)

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('twophase', [True, False])
    def test_the_coldest_valid_cell_is_near_the_table_start(self, tmp_path, twophase):
        """The coldest valid cell lies within one node step (here a factor exp(dS/c_S)) of the
        table start at 150 K, with the two-phase tables and with the unified table alone."""
        out = _generate(tmp_path, twophase=twophase)
        T, S = out['solid']['temperature'][out['valid']['solid']], out['S_solid']
        assert _T[0] <= T.min() < _T[0] * np.exp((S[1] - S[0]) / 1000.0)
        assert T.min() < 200.0

    def test_each_added_node_holds_a_valid_cell(self, tmp_path):
        """No node lies below the lowest entropy that a column can invert."""
        out = _generate(tmp_path)
        n_add = out['S_solid'].size - 40
        assert n_add > 0
        assert out['valid']['solid'][:n_add].any(axis=1).all()

    @pytest.mark.physics_invariant
    def test_cold_cells_invert_the_solid_table(self, tmp_path):
        """Below 300 K, S(P, T) of each valid cell is its node, T rises with S, and the other
        properties are those of the solid table at that temperature."""
        out = _generate(tmp_path)
        T, valid, P = out['solid']['temperature'], out['valid']['solid'], out['P_Pa']
        cold = valid & (T < 299.0)
        assert cold.sum() >= 10
        S = np.broadcast_to(out['S_solid'][:, None], T.shape)
        s_back = 1000.0 * np.log(T / 300.0) + 2.0 * np.log10(P)[None, :] + 2000.0
        np.testing.assert_allclose(s_back[cold], S[cold], atol=0.05)
        for ip in range(P.size):
            assert np.all(np.diff(T[valid[:, ip], ip]) > 0)
        for ip in (0, P.size - 1):  # on table rows, where there is no error of a read in P
            c = cold[:, ip]
            assert c.any()
            expect = np.array([_props(P[ip], t) for t in T[c, ip]])
            got = {prop: out['solid'][prop][c, ip] for prop in _PROPS}
            np.testing.assert_allclose(got['rho'], expect[:, 0], rtol=1e-6)
            np.testing.assert_allclose(got['cp'], expect[:, 3], rtol=1e-6)
            np.testing.assert_allclose(got['alpha'], expect[:, 5], rtol=1e-6)
            nabla = expect[:, 6] * T[c, ip] / P[ip]
            np.testing.assert_allclose(got['nabla_ad'], nabla, rtol=1e-6)

    @pytest.mark.parametrize('k_lo', [_COLD, _COLD + 2])
    def test_a_table_from_300_k_or_above_gains_no_node(self, tmp_path, k_lo):
        """A solid table that starts at 300 K (node 6) or at 378 K (node 8) keeps 40 nodes,
        the lowest at the entropy of the table start."""
        out = _generate(tmp_path, k_lo, twophase=False)
        assert out['S_solid'].size == 40
        S_start = min(_props(P, _T[k_lo])[2] for P in _P)
        assert out['S_solid'][0] == pytest.approx(S_start, abs=1e-3)

    def test_a_step_wider_than_the_cold_range_adds_no_node(self, tmp_path):
        """With 4 nodes the step exceeds the entropy between 150 and 300 K: the axis keeps its
        4 nodes, and the cells between them below 300 K still hold cold states."""
        out = _generate(tmp_path, n_S=4)
        base = _generate(tmp_path, _COLD, n_S=4)
        assert np.array_equal(out['S_solid'], base['S_solid'])
        gained = out['valid']['solid'] & ~base['valid']['solid']
        assert gained.any() and np.all(out['solid']['temperature'][gained] < 300.0)
        assert not (base['valid']['solid'] & ~out['valid']['solid']).any()

    def test_one_node_has_no_step_and_stays_alone(self, tmp_path):
        """With ``n_S = 1`` there is no step to continue: the axis is that of a cut table."""
        out = _generate(tmp_path, twophase=False, n_S=1)
        assert out['S_solid'].tolist() == [pytest.approx(2012.0, abs=1e-3)]
        assert out['solid']['temperature'][0, 0] == pytest.approx(300.0, abs=0.1)

    @pytest.mark.physics_invariant
    def test_the_lowest_node_follows_the_column_with_the_lowest_entropy(self, tmp_path):
        """The third pressure row holds 300 J/kg/K less below 300 K, so the lowest entropy is
        in a middle column; the added nodes reach down to it."""

        def lower_third_row(i, k, vals):
            if i == 2 and k < _COLD:
                vals[2] -= 300.0

        out = _generate(tmp_path, edit=lower_third_row)
        P, S = out['P_Pa'][1], out['S_solid']
        offset = np.interp(np.log10(P), np.log10(_P[2:]), [300.0, 0.0])
        S_lo = _props(P, _T[0])[2] - offset
        assert S_lo - 1e-3 <= S[0] < S_lo + S[1] - S[0]

    def test_columns_without_cold_states_read_their_coldest_cell(self, tmp_path):
        """Where the solid rows start at 300 K the added cells are not valid and repeat the
        coldest cell of the column."""

        def only_two_rows(i, k, vals):  # noqa: ARG001
            return i < 2 or k >= _COLD

        out = _generate(tmp_path, edit=only_two_rows, P_range=(_P[0], _P[-1]))
        n_add = out['S_solid'].size - 40
        T, valid = out['solid']['temperature'], out['valid']['solid']
        high = np.flatnonzero(out['P_Pa'] > _P[2])
        assert n_add > 0 and high.size > 0
        for ip in high:
            assert not valid[:n_add, ip].any()
            assert np.all(T[:n_add, ip] == T[np.flatnonzero(valid[:, ip])[0], ip])

    @pytest.mark.physics_invariant
    def test_a_solidus_below_300_k_bounds_the_cold_cells(self, tmp_path):
        """With a solidus of 250 K the cold states end at the solidus, not at 300 K."""
        out = _generate(
            tmp_path, twophase=False, solidus_func=lambda P: 250.0 if P < 3e9 else 1500.0
        )
        cold = out['P_Pa'] < 3e9
        T = np.where(out['valid']['solid'], out['solid']['temperature'], np.nan)[:, cold]
        assert np.nanmax(T) <= 250.0 and np.nanmin(T) < 200.0

    def test_files_and_log_carry_the_added_nodes(self, tmp_path, caplog):
        """The solid files hold the longer axis, the melt files the 40 nodes of ``n_S``, and
        the log names the number of added nodes and of filled cells."""
        with caplog.at_level(logging.INFO, logger='fwl.zalmoxis.eos_export'):
            out = _generate(tmp_path, output_dir=tmp_path / 'tables')
        n_add = out['S_solid'].size - 40
        for phase, n_S in (('solid', 40 + n_add), ('melt', 40)):
            head = (tmp_path / 'tables' / f'temperature_{phase}.dat').read_text()
            assert head.splitlines()[0] == f'# 5 6 {n_S}'
            mask = np.loadtxt(tmp_path / 'tables' / f'valid_mask_{phase}.dat')
            assert np.array_equal(mask, out['valid'][phase])
        n_cold = int((out['solid']['temperature'] < 300.0)[out['valid']['solid']].sum())
        assert f'{n_add} solid entropy nodes added below 300 K' in caplog.text
        assert f'{n_cold} cells below 300 K from the solid table' in caplog.text


class TestColdStatesAreChecked:
    """The entropy inversion needs S that rises with T and a full row of cold states."""

    @pytest.mark.parametrize(
        ('column', 'value'),
        [
            (2, -1.0e3),
            (2, np.nan),
            (0, 0.0),
            (0, -5.0),
            (0, np.inf),
            (3, 0.0),
            (3, -5.0),
            (3, np.nan),
            (3, np.inf),
            (5, np.nan),
            (5, np.inf),
            (5, -np.inf),
            (6, np.nan),
            (6, np.inf),
            (6, -np.inf),
        ],
    )
    def test_a_bad_cold_state_is_an_error(self, tmp_path, column, value):
        """S that falls with T, a density or heat capacity that is not positive and finite, and an
        expansivity or adiabatic gradient that is not finite stop the build with the file and
        the pressure of the row. No file is written."""

        def edit(i, k, vals):
            if (i, k) == (1, 3):
                vals[column] = value

        with pytest.raises(ValueError, match=r'solid\.dat.*P = 2\.154435e\+07 Pa'):
            _generate(tmp_path, edit=edit, output_dir=tmp_path / 'tables')
        assert not any(tmp_path.glob('tables/*'))

    @pytest.mark.parametrize('column', [5, 6])
    @pytest.mark.parametrize('value', [0.0, -1.0e-5])
    def test_an_expansivity_or_gradient_at_or_below_zero_is_kept(self, tmp_path, column, value):
        """An expansivity or an adiabatic gradient of the cold states that is zero or negative is
        a valid value: the table holds it in the cells between these states."""

        def edit(i, k, vals):  # noqa: ARG001
            if k < _COLD:
                vals[column] = value

        out = _generate(tmp_path, edit=edit)
        T, P = out['solid']['temperature'], out['P_Pa']
        cold = out['valid']['solid'] & (T < _T[_COLD - 1])
        assert (cold.sum(axis=0) >= 5).all()
        # the table holds the gradient as dT/dP [K/Pa]
        got = out['solid']['alpha'] if column == 5 else out['solid']['nabla_ad'] * P / T
        np.testing.assert_allclose(got[cold], value, rtol=1e-12, atol=0)

    def test_a_hole_in_a_cold_row_is_an_error(self, tmp_path):
        """A row without its state at 212 K, but with colder and warmer ones, has a hole."""
        with pytest.raises(ValueError, match=r'solid\.dat.*P = 2\.154435e\+07 Pa'):
            _generate(tmp_path, edit=lambda i, k, vals: (i, k) != (1, 3))

    @pytest.mark.parametrize('twophase', [True, False])
    @pytest.mark.parametrize('bad', [{2: np.nan}, {0: np.inf, 2: np.nan, 3: np.inf}])
    def test_a_coldest_state_without_entropy_is_an_error(self, tmp_path, bad, twophase):
        """A row whose coldest state has no entropy does not start one node up, also when its
        density and heat capacity are not finite either. No file is written."""

        def edit(i, k, vals):
            if (i, k) == (1, 0):
                for column, value in bad.items():
                    vals[column] = value

        with pytest.raises(ValueError, match=r'solid\.dat.*P = 2\.154435e\+07 Pa'):
            _generate(tmp_path, edit=edit, twophase=twophase, output_dir=tmp_path / 'tables')
        assert not any(tmp_path.glob('tables/*'))

    def test_the_check_ends_at_the_first_warm_node(self, tmp_path):
        """An entropy that falls at the second node from 300 K up does not stop the build: the
        cold states below it still give one T(S)."""

        def edit(i, k, vals):
            if k == _COLD + 1:
                vals[2] = _props(_P[i], _T[_COLD])[2] - 1.0

        out = _generate(tmp_path, edit=edit)
        cold = out['valid']['solid'] & (out['solid']['temperature'] < 290.0)
        assert (cold.sum(axis=0) >= 10).all()

    @pytest.mark.parametrize(('k', 'excess'), [(3, 0.0), (_COLD - 1, 0.0), (_COLD - 1, 1.0)])
    def test_entropy_must_rise_up_to_the_first_warm_node(self, tmp_path, k, excess):
        """S equal to that of the next node, below 300 K and at the first node from 300 K up, or
        above it, gives no unique T(S)."""

        def edit(i, node, vals):
            if (i, node) == (0, k):
                vals[2] = _props(_P[0], _T[k + 1])[2] + excess

        with pytest.raises(ValueError, match=r'P = 1\.000000e\+06 Pa'):
            _generate(tmp_path, edit=edit)

    @pytest.mark.physics_invariant
    @settings(
        max_examples=25,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(k_lo=st.lists(st.integers(0, _COLD), min_size=len(_P), max_size=len(_P)))
    def test_any_start_temperature_per_row_is_accepted(self, tmp_path, k_lo):
        """Rows can start at different temperatures: the valid cells of every column still have
        T rising with S, none colder than the coldest row start."""
        eos_export._parse_paleos_table.cache_clear()
        out = _generate(tmp_path, edit=lambda i, k, vals: k >= k_lo[i])
        T, valid = out['solid']['temperature'], out['valid']['solid']
        for ip in range(T.shape[1]):
            assert np.all(np.diff(T[valid[:, ip], ip]) > 0)
        assert T[valid].min() >= _T[min(k_lo)] * (1 - 1e-9)


def _entropy_files(tmp_path, k_lo=0):
    """``eos_file`` of a solid that starts at node ``k_lo``."""
    return dict(eos_file=_write(tmp_path / 'solid.dat', k_lo), P_surface=_P[0])


class TestEntropyBelow300K:
    """``compute_surface_entropy`` and ``compute_entropy_adiabat`` read the states below 300 K."""

    @pytest.mark.physics_invariant
    def test_surface_entropy_at_200_k(self, tmp_path):
        """S(1 MPa, 200 K) is the table value, 405.5 J/kg/K below S(1 MPa, 300 K)."""
        files = _entropy_files(tmp_path)
        S_200 = eos_export.compute_surface_entropy(T_surface=200.0, **files)['S_target']
        S_300 = eos_export.compute_surface_entropy(T_surface=300.0, **files)['S_target']
        assert S_300 == pytest.approx(_props(_P[0], 300.0)[2], abs=1e-3)
        assert S_300 - S_200 == pytest.approx(1000.0 * np.log(1.5), abs=1e-3)

    @pytest.mark.physics_invariant
    def test_an_adiabat_from_200_k_conserves_its_entropy(self, tmp_path):
        """An adiabat that starts at 200 K has S(1 MPa, 200 K) at every pressure, and cools
        with depth here, as S of the synthetic solid rises with P at a set T."""
        out = eos_export.compute_entropy_adiabat(
            T_surface=200.0, P_cmb=_P[-1], n_points=20, **_entropy_files(tmp_path)
        )
        S = 1000.0 * np.log(200.0 / 300.0) + 2.0 * np.log10(_P[0]) + 2000.0
        assert out['S_target'] == pytest.approx(S, abs=1e-3)
        np.testing.assert_allclose(out['S_profile'], out['S_target'], rtol=0, atol=1e-3)
        assert out['T'][0] == pytest.approx(200.0, abs=1e-6)
        assert out['T'][-1] == pytest.approx(200.0 * np.exp(-8.0 / 1000.0), abs=1e-3)

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('T_surface', [1.0e-3, 100.0, 'start', 160.0])
    @pytest.mark.parametrize(('k_lo', 'T_floor'), [(0, _T[0]), (_COLD, 300.0)])
    def test_no_temperature_is_below_the_table_start(self, tmp_path, k_lo, T_floor, T_surface):
        """A surface at or below the table start (150.4 K, or 300 K) has the entropy of the table
        start, and the adiabat starts at that temperature. The entropy of the solid rises with P,
        so the coldest adiabat cannot cool with depth and keeps this temperature."""
        files = _entropy_files(tmp_path, k_lo)
        T_surface = T_floor if T_surface == 'start' else T_surface
        T_start = max(T_surface, T_floor)
        S = eos_export.compute_surface_entropy(T_surface=T_surface, **files)['S_target']
        assert S == pytest.approx(_props(_P[0], T_start)[2], abs=1e-3)
        out = eos_export.compute_entropy_adiabat(
            T_surface=T_surface, P_cmb=_P[-1], n_points=5, **files
        )
        assert out['S_target'] == pytest.approx(S, abs=1e-9)
        T = T_start * np.exp(-2.0e-3 * np.log10(out['P'] / _P[0]))  # S(P, T) = S_target
        np.testing.assert_allclose(out['T'], np.maximum(T, T_floor), rtol=1e-6)

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('T_surface', [1.0e-3, 100.0, 250.0, 299.0])
    def test_a_surface_below_the_table_and_above_the_solidus(self, tmp_path, T_surface):
        """With a solidus of 250 K at the surface and a table from 300 K up, a surface below 300 K
        has the entropy of the partial melt at 300 K, and its adiabat starts there."""
        files = _entropy_files(tmp_path, _COLD)
        files |= dict(solidus_func=lambda P: 250.0, liquidus_func=lambda P: 500.0)
        S, S_300 = (
            eos_export.compute_surface_entropy(T_surface=T, **files)['S_target']
            for T in (T_surface, 300.0)
        )
        assert S == pytest.approx(S_300, abs=1e-9)
        # 20 % melt: 0.2 S(500 K) + 0.8 S(300 K), the first node, for the solid at its solidus
        blend = 0.2 * _props(_P[0], 500.0)[2] + 0.8 * _props(_P[0], 300.0)[2]
        assert S == pytest.approx(blend, abs=1e-3)
        out = eos_export.compute_entropy_adiabat(
            T_surface=T_surface, P_cmb=_P[-1], n_points=5, **files
        )
        np.testing.assert_allclose(out['T'], 300.0, rtol=1e-6)

    @pytest.mark.physics_invariant
    def test_the_search_for_a_temperature_stops_at_the_table_start(self, tmp_path):
        """The surface at 205 K has S = 2048 J/kg/K, which the solid at 10 GPa has only at the
        table start. The adiabat ends there, at 150.4 K, not at a lower temperature."""

        def edit(i, k, vals):
            if i == 0 and k in (2, 3):  # 189 K and 212 K
                vals[2] = 2048.0
            if i == len(_P) - 1:
                vals[2] = 2048.0 + 1000.0 * np.log(_T[k] / _T[0])

        solid = _write(tmp_path / 'solid.dat', 0, edit)
        out = eos_export.compute_entropy_adiabat(
            solid, T_surface=205.0, P_surface=_P[0], P_cmb=_P[-1], n_points=2
        )
        assert out['S_target'] == pytest.approx(2048.0, abs=1e-9)
        assert out['T'][-1] == pytest.approx(_T[0], rel=1e-9)

    @pytest.mark.physics_invariant
    def test_a_pressure_with_too_much_entropy_keeps_the_table_start(self, tmp_path, caplog):
        """The solid has 300 J/kg/K more entropy at 21.5 MPa, and 200 more at 464 MPa, than the
        synthetic solid, so that no state there is as low as the surface at 160 K. The adiabat
        takes the table start there, 150.4 K, follows the entropy again at 10 GPa, and 1 warning
        gives the largest difference."""
        added = np.array([0.0, 300.0, 200.0, 0.0])

        def edit(i, k, vals):  # noqa: ARG001
            vals[2] += added[i]

        solid = _write(tmp_path / 'solid.dat', 0, edit)
        with caplog.at_level(logging.DEBUG, logger=eos_export.logger.name):
            out = eos_export.compute_entropy_adiabat(
                solid, T_surface=160.0, P_surface=_P[0], P_cmb=_P[-1], n_points=4
            )
        T = 160.0 * np.exp(-2.0e-3 * np.log10(_P / _P[0]))  # S(P, T) = S_target
        T[1:3] = _T[0]
        np.testing.assert_allclose(out['T'], T, rtol=1e-6)
        S_start = np.array([_props(P, _T[0])[2] for P in _P]) + added
        excess = np.where(added > 0, S_start - _props(_P[0], 160.0)[2], 0.0)
        np.testing.assert_allclose(out['S_profile'] - out['S_target'], excess, atol=1e-3)
        (record,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert '2 of 4 pressures' in record.getMessage()
        assert f'up to {excess.max():.3g} J/kg/K above S_target' in record.getMessage()
        assert abs(float(re.search(r'S_drift=(\S+)', caplog.text)[1])) < 1e-3  # at the CMB

    @pytest.mark.physics_invariant
    def test_a_surface_with_zero_entropy_has_an_adiabat(self, tmp_path, caplog):
        """The zero of the entropy is free: here S(1 MPa) = 0 at the 2 coldest nodes. The adiabat
        from there stays at the table start, as S rises by 2 J/kg/K per decade in P, and the
        warning gives the 8 J/kg/K at 10 GPa."""
        S_0 = _props(_P[0], _T[0])[2]

        def edit(i, k, vals):  # noqa: ARG001
            vals[2] = 0.0 if i == 0 and k < 2 else vals[2] - S_0

        solid = _write(tmp_path / 'solid.dat', 0, edit)
        with caplog.at_level(logging.DEBUG, logger=eos_export.logger.name):
            out = eos_export.compute_entropy_adiabat(
                solid, T_surface=_T[0], P_surface=_P[0], P_cmb=_P[-1], n_points=5
            )
        assert out['S_target'] == 0.0
        np.testing.assert_allclose(out['T'], _T[0], rtol=1e-9)
        np.testing.assert_allclose(out['S_profile'], [0, 2, 4, 6, 8], atol=1e-3)
        (record,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert '4 of 5 pressures' in record.getMessage()
        assert 'up to 8 J/kg/K above S_target' in record.getMessage()
        assert 'S_drift=8 J/kg/K' in caplog.text

    @pytest.mark.parametrize(
        'call', [eos_export.compute_surface_entropy, eos_export.compute_entropy_adiabat]
    )
    @pytest.mark.parametrize('T_surface', [0.0, -5.0, np.nan, np.inf])
    def test_a_surface_temperature_is_finite_and_above_zero(self, tmp_path, call, T_surface):
        """A surface at 0 K, below it, or not finite is an error, not the table start."""
        with pytest.raises(ValueError, match='surface temperature'):
            call(T_surface=T_surface, **_entropy_files(tmp_path))

    @pytest.mark.parametrize(
        'call', [eos_export.compute_surface_entropy, eos_export.compute_entropy_adiabat]
    )
    def test_a_table_from_above_300_k_has_no_entropy_below_its_start(self, tmp_path, call):
        """A table that starts at 378 K gives no entropy at 310 K: the call stops."""
        with pytest.raises(ValueError, match='returned NaN'):
            call(T_surface=310.0, **_entropy_files(tmp_path, _COLD + 2))

    def test_a_surface_hotter_than_every_state_has_no_entropy(self, tmp_path):
        """An adiabat from 3500 K, above the last state at 3000 K, returns with entropy NaN: the
        superheat search of PROTEUS reads this as the hot end of the table."""
        out = eos_export.compute_entropy_adiabat(
            T_surface=3500.0, P_cmb=_P[-1], n_points=3, **_entropy_files(tmp_path)
        )
        assert np.isnan(out['S_target'])
        np.testing.assert_array_equal(out['T'], 3500.0)


@pytest.mark.parametrize(
    'T_lo, T_hi',
    [
        (300.0, 200.0),
        (250.0, 250.0),
        (np.nan, 300.0),
        (200.0, np.nan),
        (0.0, 300.0),
        (-5.0, 300.0),
    ],
)
def test_a_column_window_needs_rising_positive_limits(T_lo, T_hi):
    """Crossed, equal, NaN or non-positive temperature limits give no window, even where the
    entropy is finite at every temperature; rising limits give the entropy range in order."""

    def falling(pt):
        return 2.0e3 - 1.0e3 * pt[1]

    assert eos_export._column_window(9.0, T_lo, T_hi, lambda pt: 1.0e3) is None
    lo, hi = 2.0e3 - 1.0e3 * np.log10(300.0), 2.0e3 - 1.0e3 * np.log10(200.0)
    assert eos_export._column_window(9.0, 200.0, 300.0, falling) == pytest.approx(
        (200, 300, lo, hi)
    )


def test_a_column_window_runs_between_the_first_and_last_finite_entropy():
    """With the entropy NaN below 250 K or above 280 K the window and its range run between the
    first and the last finite probe; one finite probe, or none, gives no window."""

    def finite_between(lo, hi):
        return lambda pt: 1.0e3 * pt[1] if np.log10(lo) <= pt[1] <= np.log10(hi) else np.nan

    T_lo, T_hi, S_lo, S_hi = eos_export._column_window(
        9.0, 200.0, 300.0, finite_between(250, 300)
    )
    assert 250.0 <= T_lo < 252.0 and T_hi == pytest.approx(300.0)
    assert (S_lo, S_hi) == pytest.approx(1.0e3 * np.log10([T_lo, 300.0]))
    T_lo, T_hi, S_lo, S_hi = eos_export._column_window(
        9.0, 200.0, 300.0, finite_between(200, 280)
    )
    assert T_lo == pytest.approx(200.0) and 278.0 < T_hi <= 280.0
    assert (S_lo, S_hi) == pytest.approx(1.0e3 * np.log10([200.0, T_hi]))
    for s in (finite_between(250, 251), lambda pt: np.nan):
        assert eos_export._column_window(9.0, 200.0, 300.0, s) is None
