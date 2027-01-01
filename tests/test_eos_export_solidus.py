"""The written solidus entropy against the written solid temperature table, synthetic tables."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from tests.test_eos_export import (
    _pdep_liquidus,
    _pdep_solidus,
    _read_spider_1d,
    _read_spider_2d,
    _s,
    _s_liq,
)
from zalmoxis import eos_export

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_P_NODES = np.logspace(6.0, 10.0, 81)
_T_NODES = np.logspace(3.0, 4.0, 61)
_P_STEP = 4e9  # pressure of the entropy step [Pa]


def _write(path, s_func, phase):
    """Write a two-phase table with entropy ``s_func(P, T)`` and constant other properties."""
    path.write_text(
        f'# {phase}\n'
        + ''.join(
            f'{P:.12e} {T:.12e} 4000 {1e3 * T:.8e} {s_func(P, T):.12e} 1200 1100 1e-5 0.3 '
            f'{phase}\n'
            for P in _P_NODES
            for T in _T_NODES
        )
    )
    return path


def _step_solid(P, T):
    """Solid entropy [J/(kg K)] that falls by 200 at ``_P_STEP``, as at a phase change."""
    return _s(P, T) - 200.0 * (P >= _P_STEP)


def _build(tmp_path, solidus=_pdep_solidus, solid_entropy=_step_solid):
    """Write both curves and the tables into ``tmp_path / 'ps'`` in the order PROTEUS uses."""
    solid = _write(tmp_path / 'solid.dat', solid_entropy, 'solid')
    liquid = _write(tmp_path / 'liquid.dat', lambda P, T: _s_liq(T), 'liquid')
    opts = dict(P_range=(1e6, 1e10), n_P=60, output_dir=tmp_path / 'ps')
    opts |= dict(solid_eos_file=solid, liquid_eos_file=liquid)
    curves = solidus, _pdep_liquidus
    curve = eos_export.generate_spider_phase_boundaries(*curves, solid, **opts)
    return curve, eos_export.generate_spider_eos_tables(solid, *curves, n_S=80, **opts)


def _reader(folder, phase='solid'):
    """(P, S) of the written solidus, and the pressures and the bilinear T(S, P) of the written
    table of the solid or the melt."""
    P, S = _read_spider_1d(folder / 'solidus_P-S.dat')[:2]
    rows, P_scale, S_scale, T_scale, header = _read_spider_2d(
        folder / f'temperature_{phase}.dat'
    )
    n_P, n_S = map(int, header[0].split()[2:4])
    T = rows[:, 2].reshape(n_S, n_P) * T_scale
    axes = rows[::n_P, 1] * S_scale, rows[:n_P, 0] * P_scale
    return P, S, axes[1], RegularGridInterpolator(axes, T)


@pytest.mark.physics_invariant
def test_written_solidus_reads_the_solidus_temperature_from_the_solid_table(tmp_path):
    """The bilinear read of the written solid table at the written solidus returns the solidus
    temperature: to 1e-6 K at each column of the curve and to 3 K at 20000 pressures between
    them, across an entropy step of -200 J/(kg K) at 4 GPa.

    The curve fitted through 20 anchors and held at its running maximum misses it by over
    100 K at the step.
    """
    curve, _ = _build(tmp_path)
    P, S, P_table, read_T = _reader(tmp_path / 'ps')
    np.testing.assert_allclose(read_T((S, P)), _pdep_solidus(P), rtol=0, atol=1e-6)

    Pq = np.geomspace(1e6, 1e10, 20000).clip(P[0], P[-1])
    error = read_T((np.interp(Pq, P, S), Pq)) - _pdep_solidus(Pq)
    assert np.abs(error).max() < 3.0
    fitted = read_T((np.interp(Pq, curve['P_Pa'], curve['S_solidus']), Pq)) - _pdep_solidus(Pq)
    assert np.abs(fitted).max() > 100.0
    assert np.isin(P_table, P).all() and P.size > P_table.size + 40


@pytest.mark.physics_invariant
def test_written_solidus_falls_where_the_solid_entropy_falls(tmp_path):
    """The written solidus entropy drops across the step by the step of the solid entropy, and
    the returned curve equals the file."""
    _, out = _build(tmp_path)
    P, S = _reader(tmp_path / 'ps')[:2]
    below, above = (np.interp(p, P, S) for p in (3.7e9, 4.8e9))
    expected = _step_solid(4.8e9, _pdep_solidus(4.8e9)) - _step_solid(
        3.7e9, _pdep_solidus(3.7e9)
    )
    assert expected < -180.0
    assert above - below == pytest.approx(expected, abs=5.0)
    np.testing.assert_allclose(out['P_solidus_Pa'], P, rtol=1e-15)
    np.testing.assert_allclose(out['S_solidus'], S, rtol=1e-15)


@pytest.mark.physics_invariant
def test_solid_window_covers_a_solidus_maximum_between_2_columns(tmp_path, caplog):
    """The first 2 of 60 columns lie at 1 and 170 MPa, both with a solidus of 2200 K, and the
    solidus rises to 2350 K between them. The solid window of both columns reaches the
    entropy of that maximum: no read at the written solidus uses a padded node, it returns
    the solidus temperature, and no warning names the solid."""

    def solidus(P):
        return 2200.0 + 150.0 * np.exp(-((np.log10(P / 1e7) / 0.4) ** 2))

    with caplog.at_level('WARNING', logger=eos_export.logger.name):
        _, out = _build(tmp_path, solidus)
    P, S, P_table, read_T = _reader(tmp_path / 'ps')
    assert P_table[1] > 1e8
    assert S.max() > S[np.isin(P, P_table[:2])].max() + 50.0
    np.testing.assert_allclose(read_T((S, P)), solidus(P), rtol=0, atol=1e-6)
    padded = RegularGridInterpolator((out['S_solid'], P_table), ~out['valid']['solid'])
    Pq = np.geomspace(1e6, 1e10, 20000).clip(P[0], P[-1])
    assert padded((np.interp(Pq, P, S), Pq)).max() == 0.0
    assert not [m for m in caplog.messages if 'solid' in m]


@pytest.mark.physics_invariant
def test_solid_window_ends_at_the_node_that_the_solidus_needs(tmp_path):
    """Each column holds solid up to the first entropy node at or above the solidus between its
    2 neighbour columns, or up to the last node below the liquidus. Hotter nodes are padded:
    no read at the solidus uses them, and the solid is metastable there."""
    _, out = _build(tmp_path)
    P, S, P_table, _ = _reader(tmp_path / 'ps')
    nodes, solid = out['S_solid'], out['valid']['solid']
    edges = np.r_[P_table[0], P_table, P_table[-1]]
    needed = [S[(P >= lo) & (P <= hi)].max() for lo, hi in zip(edges[:-2], edges[2:])]
    entropy = [[_step_solid(p, T) for T in _T_NODES] for p in _P_NODES]
    read = RegularGridInterpolator((np.log10(_P_NODES), np.log10(_T_NODES)), entropy)
    liquidus = read(np.log10(np.column_stack([P_table, _pdep_liquidus(P_table)])))
    last = np.minimum(np.searchsorted(nodes, needed), np.searchsorted(nodes, liquidus) - 1)
    top = [np.flatnonzero(column).max() for column in solid.T]
    np.testing.assert_array_equal(top, last)
    assert (np.asarray(top) < nodes.size - 1).any()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope, least', [(40.0, 50.0), (12.2, 1.0)])
def test_solid_window_grows_where_the_solidus_needs_a_hotter_solid(
    tmp_path, caplog, slope, least
):
    """The solid entropy falls by 40 J/(kg K) for each e-fold of pressure, or by 12.2, where the
    window misses only the last node. The first 2 of 60 columns lie at 1 and 170 MPa. Between them the linear read of the table needs a higher
    entropy than the solid has at its solidus. The window of these columns follows, up to the
    liquidus, so the read returns the solidus temperature and uses no padded node."""

    def falling(P, T):
        return 1000.0 * np.log(T / 300.0) - slope * np.log(P / 1e6)

    with caplog.at_level('WARNING', logger=eos_export.logger.name):
        _, out = _build(tmp_path, solid_entropy=falling)
    P, S, P_table, read_T = _reader(tmp_path / 'ps')
    np.testing.assert_allclose(read_T((S, P)), _pdep_solidus(P), rtol=0, atol=1e-6)
    needed = S - np.array([falling(p, _pdep_solidus(p)) for p in P])
    assert needed.max() > least
    padded = RegularGridInterpolator((out['S_solid'], P_table), ~out['valid']['solid'])
    assert padded((S, P)).max() == 0.0
    assert not [m for m in caplog.messages if 'solid' in m]
    assert (out['solid']['temperature'][:, 0] <= _pdep_liquidus(P_table[0]) * (1 + 1e-6)).all()


def test_curve_check_covers_a_node_that_only_a_read_between_2_columns_uses():
    """The curve passes 1.5 at the 3 columns and 3.5 between the first 2, so columns 0 and 1 are
    read up to node 4. An invalid node 4 stops the build only with the curve between the
    columns; at the columns alone no read uses it."""
    P, nodes = np.array([1e6, 2e6, 3e6]), np.arange(6.0)
    entropy = RegularGridInterpolator((np.log10(P), np.arange(1.0, 5.0)), np.full((3, 4), 5.0))
    curve, valid = np.full(3, 1.5), np.ones((6, 3), dtype=bool)
    valid[4, 0] = False
    args = 'solid', P, nodes, valid, curve, lambda p: 1e3, entropy, np.ones_like(valid)
    eos_export._check_curve_cells(*args)
    between = eos_export._curve_reach(P, curve, np.r_[P, 1.5e6], np.r_[curve, 3.5])
    with pytest.raises(ValueError, match='1 solid columns have a node without a PALEOS value'):
        eos_export._check_curve_cells(*args, between)


@pytest.mark.parametrize(
    'P_range, n_P',
    [((1e6, 1e10), 0), ((1e6, 1e10), 1), ((1e9, 1e9), 5), ((1e9, 1e6), 5), ((0.0, 1e9), 5)]
    + [((np.nan, 1e9), 5), ((1e6, np.inf), 5)],
)
def test_a_pressure_axis_without_an_interval_leaves_the_earlier_files(tmp_path, P_range, n_P):
    """Both writers refuse fewer than 2 pressures and a range that does not rise from above
    0 Pa to a finite pressure, before they touch the files of an earlier build."""
    _build(tmp_path)
    before = {p.name: p.read_bytes() for p in (tmp_path / 'ps').iterdir()}
    solid, axis, ps = tmp_path / 'solid.dat', (P_range, n_P), tmp_path / 'ps'
    with pytest.raises(ValueError, match='at least 2 pressures'):
        eos_export.generate_spider_phase_boundaries(
            _pdep_solidus, _pdep_liquidus, solid, *axis, ps
        )
    with pytest.raises(ValueError, match='at least 2 pressures'):
        eos_export.generate_spider_eos_tables(
            solid, _pdep_solidus, _pdep_liquidus, *axis, 40, ps
        )
    assert {p.name: p.read_bytes() for p in (tmp_path / 'ps').iterdir()} == before


@pytest.mark.parametrize('n_S', [1, 0, -3])
def test_an_entropy_axis_without_an_interval_is_refused(tmp_path, n_S):
    """A linear read in entropy needs 2 nodes; with fewer no file is written."""
    solid, ps = _write(tmp_path / 'solid.dat', _step_solid, 'solid'), tmp_path / 'ps'
    with pytest.raises(ValueError, match=f'at least 2 entropies: n_S = {n_S}'):
        eos_export.generate_spider_eos_tables(
            solid, _pdep_solidus, _pdep_liquidus, (1e6, 1e10), 5, n_S, ps
        )
    assert not ps.exists()


def test_one_pressure_with_both_entropies_is_no_curve(tmp_path):
    """A curve needs 2 points for a linear read: with 1 usable pressure no file is written."""
    solid = _write(tmp_path / 'solid.dat', _step_solid, 'solid')
    out = eos_export.generate_spider_phase_boundaries(
        lambda P: np.where(P > 5e9, _pdep_solidus(P), np.nan),
        _pdep_liquidus,
        solid,
        (1e6, 1e10),
        5,
        tmp_path,
    )
    assert out['P_Pa'].size == 0 and out['solidus_path'] is None
    assert not list(tmp_path.glob('*_P-S.dat'))


@pytest.mark.parametrize('n_P, n_S', [(1, 40), (0, 40), (12, 1), (12, 0)])
def test_tables_need_2_pressures_and_2_entropies(tmp_path, n_P, n_S):
    """A linear read needs 2 nodes on each axis: a smaller table stops before any file."""
    solid, ps = tmp_path / 'solid.dat', tmp_path / 'ps'
    with pytest.raises(ValueError, match='at least 2 (pressures|entropies)'):
        eos_export.generate_spider_eos_tables(
            solid, _pdep_solidus, _pdep_liquidus, n_P=n_P, n_S=n_S, output_dir=ps
        )
    assert not ps.exists()


def test_the_smallest_table_has_2_pressures_above_0_and_2_entropies(tmp_path):
    """2 nodes on each axis are enough for a linear read, and any pressure above 0 Pa is one."""
    solid = _write(tmp_path / 'solid.dat', _step_solid, 'solid')
    curves = lambda P: 1500.0, lambda P: 3000.0
    out = eos_export.generate_spider_eos_tables(
        solid, *curves, P_range=(1e6, 2e6), n_P=2, n_S=2
    )
    assert out['solid']['temperature'].shape == out['melt']['temperature'].shape == (2, 2)
    assert np.isfinite(out['solid']['temperature']).all()
    assert eos_export._check_pressure_axis((0.5, 1e9), 2) is None


def test_solidus_takes_the_rising_crossing_nearest_to_the_phase_entropy():
    """A column that passes 2000 K upwards between entropies 0 and 1, downwards between 1 and 2
    and upwards again between 2 and 3 has 2 solidus entropies. The PALEOS entropy selects the
    nearest one, also when the falling crossing at 1.5 is nearer; without a rising crossing the
    PALEOS entropy stays. A temperature equal to a node is read there."""
    T = np.array([1900.0, 2100.0, 1900.0, 2100.0])[:, None] + np.array([0.0, 40.0])
    args = np.array([1e9, 2e9]), np.arange(4.0), T
    P = np.array([1.0e9, 1.0e9, 1.5e9, 1.0e9, 1.0e9, 1.0e9])
    S_eos = np.array([0.2, 2.9, 2.9, 1.4, 1.4, 1.9])
    T_sol = np.array([2000.0, 2000.0, 2000.0, 2200.0, 2000.0, 1900.0])
    S, found = eos_export._solidus_from_table(P, T_sol, S_eos, *args)
    np.testing.assert_allclose(S, [0.5, 2.5, 2.4, 1.4, 0.5, 2.0], rtol=1e-12)
    assert found.tolist() == [True, True, True, False, True, True]


def test_solidus_that_stays_at_a_node_temperature_is_read_at_its_upper_end():
    """Between 2 nodes at the solidus temperature the table does not rise and gives no entropy;
    the solidus is read at the upper node, where the temperature starts to rise."""
    T = np.repeat([[1900.0], [2000.0], [2000.0], [2100.0]], 2, axis=1)
    args = np.array([1e9]), np.array([2000.0]), np.array([1.2])
    S, found = eos_export._solidus_from_table(*args, np.array([1e9, 2e9]), np.arange(4.0), T)
    assert S.tolist() == [2.0] and found.tolist() == [True]


def test_solidus_columns_leave_out_a_pressure_at_a_table_column():
    """7 log-spaced pressures from 1 to 1e6 Pa and 7 table columns: 1e-6 of a table step is
    0.143 Pa. 10 and 100 Pa lie 0.1 Pa above and below a column and are left out; 1000 and
    10000 Pa lie 0.2 Pa from one and stay, as does 1e5 Pa in the last interval."""
    columns = np.array([1.0, 9.9, 100.1, 999.8, 10000.2, 5e4, 1e6])
    found = eos_export._solidus_columns((1.0, 1e6), columns)
    expected = np.sort(np.r_[columns, 1e3, 1e4, 1e5])
    np.testing.assert_allclose(found, expected, rtol=1e-12)
    assert found.size == 10
