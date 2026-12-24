"""The bridgmanite entropy option on synthetic PALEOS tables."""

from __future__ import annotations

import functools
import re
import weakref
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.constants import R
from scipy.interpolate import RegularGridInterpolator

from zalmoxis import eos_export
from zalmoxis.eos import interpolation, paleos, tdep, temperature
from zalmoxis.eos import paleos_overlay as overlay
from zalmoxis.eos.registry_guard import StaleTableError

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_N_R = 5.0 * R / 0.100387  # 5 atoms per MgSiO3 [J/(kg K)]
_LOG_P = np.round(np.arange(9.0, 11.42, 0.1), 10)
_LOG_T = np.round(np.arange(2.9, 3.51, 0.1), 10)
_LOG_T_COLD = np.round(np.arange(2.0, 2.81, 0.1), 10)
_CP = 1200.0
_GRIDS = ('density_grid', 'nabla_ad_grid')
# P [Pa], T [K], s [J/(kg K)] and whether the phase is corrected, from PALEOS v2
_REFERENCE = (
    (10**9.5, 10**3.0, 1930.33, False),
    (10**10.5, 10**3.0, 1527.32, True),
    (10**11.0, 10**3.3, 2136.55, True),
    (10**11.3, 10**3.4, 2205.87, True),
)


def _table(
    tmp_path, name='t.dat', ds=0.0, cold=False, label=None, no_value=None, corrected=False
):
    """Write a table that has the reference entropies of PALEOS v2, plus ``ds`` [J/(kg K)] in
    bridgmanite and post-perovskite.

    s = s_ref + cp ln(T / T_ref) in each phase, with cp = 1200 J/(kg K). ``cold`` adds the
    temperatures down to 100 K, ``label`` replaces the 2 shifted labels, and the column
    ``no_value`` is NaN at 10**10.5 Pa and 10**3 K. ``corrected`` gives the 2 phases the shift of
    s, cp, cv and u and the nabla_ad of the new cp.
    """
    lines = ['# P T rho u s cp cv alpha nabla_ad phase']
    log_t = np.r_[_LOG_T_COLD, _LOG_T] if cold else _LOG_T
    slope = (2136.55 - 1527.32 - _CP * 0.3 * np.log(10)) / 0.5
    shifts = dict(zip(log_t, overlay.debye_shift(10.0**log_t).T))
    for lp in _LOG_P:
        for lt in log_t:
            if lp < 10.07:
                phase, s = 'solid-en', 1930.33 + _CP * (lt - 3.0) * np.log(10)
            elif lp < 11.15:
                phase = 'solid-brg'
                s = 1527.32 + slope * (lp - 10.5) + _CP * (lt - 3.0) * np.log(10) + ds
            else:
                phase, s = 'solid-ppv', 2205.87 + _CP * (lt - 3.4) * np.log(10) + ds
            if label and phase != 'solid-en':
                phase = label
            P, T = 10.0**lp, 10.0**lt
            ds_T, dc, du = shifts[lt] if corrected and phase != 'solid-en' else (0.0, 0.0, 0.0)
            nabla = 2e-5 * P / (4000.0 * (_CP + dc))
            values = [P, T, 4000.0, 1e6 + 1000.0 * T + du, s + ds_T, _CP + dc, 1100.0 + dc]
            values += [2e-5, nabla]
            if no_value is not None and (lp, lt) == (10.5, 3.0):
                values[no_value] = np.nan
            lines.append(' '.join(f'{v:.12e}' for v in values) + f' {phase}')
    path = tmp_path / name
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def _nabla(layout, path, cache, P, T):
    """nabla_ad as the structure solve reads it from ``path`` in one of the 2 table layouts."""
    if layout == 'paleos':
        return tdep._get_paleos_nabla_ad(P, T, {'solid': {'eos_file': path}}, 'solid', cache)
    material = {'eos_file': path, 'format': 'paleos_unified'}
    return paleos._get_paleos_unified_nabla_ad(P, T, material, cache)


@pytest.mark.physics_invariant
def test_shift_has_the_limits_of_2_debye_solids():
    """Far above the Debye temperatures the entropy shift is 3 n R ln(1000 / 893), the heat
    capacity shift is 0, and the energy shift is 3 n R (3 / 8) (1000 - 893) K, because the
    zero-point energy is left out. Far below them s and c go to 0 as T^3 and u as T^4."""
    ds, dc, du = overlay.debye_shift([1e5, 8.0, 4.0])
    assert ds[0] == pytest.approx(3 * _N_R * np.log(1000.0 / 893.0), rel=1e-4)
    assert abs(dc[0]) < 1e-2
    assert du[0] == pytest.approx(3 * _N_R * 0.375 * 107.0, rel=3e-3)
    np.testing.assert_allclose(
        [ds[1] / ds[2], dc[1] / dc[2], du[1] / du[2]], [8, 8, 16], rtol=1e-6
    )


@pytest.mark.physics_invariant
def test_shift_at_the_mantle_solidus_has_the_published_size():
    """The shift is 134.5, 138.7 and 139.6 J/(kg K) at 1000, 1800 and 2534 K; the Debye solid
    at 1000 K has an entropy of 44.7 J/(mol K) at 298.15 K."""
    np.testing.assert_allclose(
        overlay.debye_shift([1000.0, 1800.0, 2534.0])[0], [134.50, 138.67, 139.62], atol=0.01
    )
    assert overlay._debye(1000.0, 298.15)[0] * 0.100387 == pytest.approx(44.7, abs=0.05)


@pytest.mark.physics_invariant
@given(T=st.floats(min_value=20.0, max_value=1e5))
def test_shift_follows_one_free_energy_at_any_temperature(T):
    """The shifts are positive, and c = T ds/dT = du/dT."""
    h = 1e-3 * T
    lo, mid, hi = overlay.debye_shift([T - h, T, T + h]).T
    assert (mid > 0).all()
    scale = _N_R * 1e-4
    assert T * (hi[0] - lo[0]) / (2 * h) == pytest.approx(mid[1], rel=1e-3, abs=scale)
    assert (hi[2] - lo[2]) / (2 * h) == pytest.approx(mid[1], rel=1e-3, abs=scale)


def test_option_is_debye893_until_it_is_set():
    """The default is the higher entropy; both options can be set and read back."""
    assert overlay.get_brg_entropy() == 'debye893'
    assert not overlay.as_in_file()
    overlay.set_brg_entropy('paleos')
    assert overlay.get_brg_entropy() == 'paleos'
    assert overlay.as_in_file()


@given(
    option=st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.floats(),
        st.text().filter(lambda t: t not in overlay.BRG_ENTROPY_OPTIONS),
        st.sampled_from(['DEBYE893', ' paleos', 'debye', np.array(['paleos']), ['paleos']]),
    )
)
def test_an_unknown_option_is_refused_and_changes_nothing(option):
    """Any other value raises ValueError with the 2 names, and the selection stays."""
    before = overlay.get_brg_entropy()
    with pytest.raises(ValueError, match="'debye893', 'paleos'"):
        overlay.set_brg_entropy(option)
    assert overlay.get_brg_entropy() == before


@pytest.mark.physics_invariant
def test_loader_shifts_the_2_phases_and_leaves_the_rest(tmp_path):
    """With the default option s, cp, cv and u of bridgmanite and post-perovskite rise by the
    shift, nabla_ad cp stays, and density, expansivity and pyroxene keep every bit. The option
    'paleos' gives the file, in either order of the 2 options."""
    path = _table(tmp_path)
    new = eos_export.load_paleos_all_properties(path)
    overlay.set_brg_entropy('paleos')
    raw = eos_export.load_paleos_all_properties(path)
    overlay.set_brg_entropy('debye893')
    again = eos_export.load_paleos_all_properties(path)

    cells = new['phase'] != 'solid-en'
    assert 0 < cells.sum() < cells.size
    ds, dc, du = (np.broadcast_to(d, cells.shape) for d in overlay.debye_shift(10**_LOG_T))
    assert ds.min() > 100.0
    for prop, shift in (('s', ds), ('cp', dc), ('cv', dc), ('u', du)):
        np.testing.assert_allclose((new[prop] - raw[prop])[cells], shift[cells], rtol=1e-9)
        assert not new[prop].flags.writeable
    np.testing.assert_allclose(
        new['nabla_ad'] * new['cp'], raw['nabla_ad'] * raw['cp'], rtol=1e-14
    )
    for prop in ('rho', 'alpha'):
        np.testing.assert_array_equal(new[prop], raw[prop])
    for prop in ('s', 'cp', 'cv', 'u', 'nabla_ad'):
        np.testing.assert_array_equal(new[prop][~cells], raw[prop][~cells])
        np.testing.assert_array_equal(new[prop], again[prop])
    assert raw['s'][_LOG_P == 10.5, _LOG_T == 3.0] == pytest.approx(1527.32)


def test_table_that_has_the_higher_entropy_is_not_shifted_again(tmp_path):
    """A table that has the shift in all 5 columns is read as it is, by the export reader and by
    the structure solve, and equals the corrected table of the file entropy."""
    path = _table(tmp_path, 'higher.dat', corrected=True)
    table = eos_export.load_paleos_all_properties(path)
    assert table['s'][_LOG_P == 10.5, _LOG_T == 3.0] == pytest.approx(
        1527.32 + 134.50, abs=0.01
    )
    shifted = eos_export.load_paleos_all_properties(_table(tmp_path))
    overlay.set_brg_entropy('paleos')
    file = eos_export.load_paleos_all_properties(path)
    for prop in ('s', 'cp', 'cv', 'u', 'nabla_ad'):
        np.testing.assert_array_equal(table[prop], file[prop])
        np.testing.assert_allclose(shifted[prop], file[prop], rtol=1e-10, err_msg=prop)
    overlay.set_brg_entropy('debye893')
    cache = {}
    assert _nabla('paleos_unified', path, cache, 10**10.5, 1000.0) == pytest.approx(
        file['nabla_ad'][_LOG_P == 10.5, _LOG_T == 3.0][0], rel=1e-10
    )
    assert interpolation.brg_nabla_ad(cache[path], path) is cache[path]


@given(ds=st.one_of(st.floats(15.0, 120.0), st.floats(155.0, 1e4), st.floats(-1e3, -15.0)))
def test_entropy_that_is_neither_old_nor_new_is_refused(ds):
    """A change of the reference entropies that is neither 0 nor the shift stops the reader."""
    P, T, s, moves = map(np.array, zip(*_REFERENCE))
    log_p, log_t = np.unique(np.log10(P)), np.unique(np.log10(T))
    grid = np.zeros((log_p.size, log_t.size))
    at = np.searchsorted(log_p, np.log10(P)), np.searchsorted(log_t, np.log10(T))
    grid[at] = s
    assert overlay.needs_shift(log_p, log_t, grid, 'x')
    grid[at] = s + np.where(moves, overlay.debye_shift(T)[0], 0.0)
    assert not overlay.needs_shift(log_p, log_t, grid, 'x')
    grid[at] = s + np.where(moves, ds, 0.0)
    with pytest.raises(StaleTableError, match="x: .*neither.*brg_entropy = 'paleos'"):
        overlay.needs_shift(log_p, log_t, grid, 'x')


def test_unknown_entropy_stops_the_loader_and_the_paleos_option_reads_it(tmp_path):
    """The loader raises on a table with an entropy change of 60 J/(kg K); 'paleos' reads it."""
    path = _table(tmp_path, ds=60.0)
    with pytest.raises(StaleTableError, match='neither'):
        eos_export.load_paleos_all_properties(path)
    overlay.set_brg_entropy('paleos')
    s = eos_export.load_paleos_all_properties(path)['s']
    assert s[_LOG_P == 10.5, _LOG_T == 3.0] == pytest.approx(1587.32)


@pytest.mark.parametrize('state', range(4))
@pytest.mark.parametrize('corrected', [False, True])
@pytest.mark.parametrize('change', [60.0, np.nan])
def test_each_reference_state_stops_an_unknown_table(state, corrected, change):
    """A change of 60 J/(kg K) or a missing value at 1 of the 4 reference states, the one in
    pyroxene included, stops a table with the file entropy and one with the higher entropy."""
    P, T, s, moves = map(np.array, zip(*_REFERENCE))
    s = s + corrected * np.where(moves, overlay.debye_shift(T)[0], 0.0)
    log_p, log_t = (  # a node after each reference value, so a linear read uses 1 state
        np.unique(np.r_[x, x + 0.01]) for x in (np.log10(P), np.log10(T))
    )
    at = np.searchsorted(log_p, np.log10(P)), np.searchsorted(log_t, np.log10(T))
    grid = np.zeros((log_p.size, log_t.size))
    grid[at] = s
    assert overlay.needs_shift(log_p, log_t, grid, 'x') is not corrected
    grid[at[0][state], at[1][state]] += change
    read = RegularGridInterpolator((log_p, log_t), grid)(np.log10(np.column_stack([P, T])))
    assert np.flatnonzero(read != s).tolist() == [state]
    with pytest.raises(StaleTableError, match='neither'):
        overlay.needs_shift(log_p, log_t, grid, 'x')


def test_refusal_gives_the_states_and_the_3_sets_of_entropies(tmp_path):
    """The message holds the 4 pressures [GPa] and temperatures [K], and the entropies found, of
    PALEOS v2 and with the shift [J/(kg K)], each at its state and with 1 decimal."""
    with pytest.raises(StaleTableError) as error:
        eos_export.load_paleos_all_properties(_table(tmp_path, ds=60.02))
    lists = re.findall(r'\[([^\]]*)\]', str(error.value))
    found = np.array([[float(x) for x in text.split()] for text in lists])
    P, T, s, moves = map(np.array, zip(*_REFERENCE))
    shifted = s + np.where(moves, overlay.debye_shift(T)[0], 0.0)
    expected = [[3.2, 31.6, 100.0, 199.5], np.round(T), np.round(s + 60.02 * moves, 1), s]
    np.testing.assert_allclose(found, [*expected, np.round(shifted, 1)], rtol=0, atol=1e-9)
    assert found[4, 0] == pytest.approx(1930.3) and found[4, 1] == pytest.approx(1661.8)


@pytest.mark.parametrize('axis', ['pressure', 'temperature'])
def test_table_that_does_not_reach_a_reference_state_is_refused(axis):
    """A table that ends below 1 of the 4 reference states cannot be identified: the check
    raises its own error with a missing entropy there, not the one of the interpolation."""
    P, T, s, _ = map(np.array, zip(*_REFERENCE))
    log_p, log_t = np.unique(np.log10(P)), np.unique(np.log10(T))
    grid = np.zeros((log_p.size, log_t.size))
    grid[np.searchsorted(log_p, np.log10(P)), np.searchsorted(log_t, np.log10(T))] = s
    assert overlay.needs_shift(log_p, log_t, grid, 'x')
    if axis == 'pressure':
        log_p, grid = log_p[:-1], grid[:-1]
    else:
        log_t, grid = log_t[:-1], grid[:, :-1]
    with pytest.raises(StaleTableError, match=r'nan\] J/\(kg K\)') as error:
        overlay.needs_shift(log_p, log_t, grid, 'x')
    assert error.type is StaleTableError


def test_table_without_the_2_phases_is_read_without_a_check(tmp_path):
    """A table with another label in place of the 2 phases is not checked and not changed."""
    path = _table(tmp_path, ds=60.0, label='solid-other')
    table = eos_export.load_paleos_all_properties(path)
    assert table['s'][_LOG_P == 10.5, _LOG_T == 3.0] == pytest.approx(1587.32)
    np.testing.assert_allclose(table['cp'], _CP)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('layout', ['paleos', 'paleos_unified'])
def test_structure_gradient_follows_the_new_heat_capacity(tmp_path, layout):
    """The adiabatic gradient of the structure solve is alpha P / (rho cp) with the shifted cp
    in bridgmanite, the file value in pyroxene, and the file value everywhere with the option
    'paleos'; the cached entry of one process serves both options."""
    path, cache = _table(tmp_path), {}
    dc = overlay.debye_shift([1000.0])[1, 0]
    assert dc > 10.0
    for option, extra in (('debye893', dc), ('paleos', 0.0), ('debye893', dc)):
        overlay.set_brg_entropy(option)
        want = 2e-5 * 10**10.5 / (4000.0 * (_CP + extra))
        assert _nabla(layout, path, cache, 10**10.5, 1000.0) == pytest.approx(want, rel=1e-9)
        assert _nabla(layout, path, cache, 10**9.5, 1000.0) == pytest.approx(
            2e-5 * 10**9.5 / (4000.0 * _CP), rel=1e-9
        )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('layout', ['paleos', 'paleos_unified'])
def test_structure_and_export_read_one_gradient_between_the_nodes(tmp_path, layout):
    """In a cell with pyroxene and bridgmanite nodes the structure solve interpolates the same
    corrected node values as the export tables. The product of the interpolated file gradient
    and an interpolated factor is off by more than 1e-4 there."""
    path, cache = _table(tmp_path), {}
    new = eos_export.load_paleos_all_properties(path)
    overlay.set_brg_entropy('paleos')
    raw = eos_export.load_paleos_all_properties(path)['nabla_ad']
    overlay.set_brg_entropy('debye893')
    points = np.array([[10.05, 3.03], [10.02, 2.95], [10.53, 3.17], [9.44, 3.0]])
    want, file, factor = (
        RegularGridInterpolator((new['unique_log_p'], new['unique_log_t']), grid)(points)
        for grid in (new['nabla_ad'], raw, new['nabla_ad'] / raw)
    )
    found = [_nabla(layout, path, cache, *10**x) for x in points]
    np.testing.assert_allclose(found, want, rtol=1e-9)
    assert abs(file[0] * factor[0] / want[0] - 1.0) > 1e-4


@pytest.mark.physics_invariant
@pytest.mark.parametrize('layout', ['paleos', 'paleos_unified'])
@pytest.mark.parametrize('no_value', [8, 5], ids=['nabla_ad', 'cp'])
def test_missing_node_gives_the_corrected_value_of_the_nearest_node(tmp_path, layout, no_value):
    """Next to a bridgmanite node without a gradient or without a heat capacity the structure
    solve takes the nearest other node, 10**10.6 Pa and 1000 K, with its corrected gradient,
    which is 1 % below the file value."""
    path = _table(tmp_path, no_value=no_value)
    file = 2e-5 * 10**10.6 / (4000.0 * _CP)
    want = file * _CP / (_CP + overlay.debye_shift([1000.0])[1, 0])
    found = _nabla(layout, path, {}, 10**10.54, 10**3.02)
    assert found == pytest.approx(want, rel=1e-9)
    assert abs(found / file - 1.0) > 5e-3


@pytest.mark.parametrize('first, second', [('debye893', 'paleos'), ('paleos', 'debye893')])
def test_disk_cache_holds_the_file_and_not_the_option(tmp_path, first, second):
    """A run with the other option reads its own gradient from the binary cache that the first
    run wrote, on a node, between the nodes and at a missing node; the text table is gone."""
    path = _table(tmp_path, no_value=8)
    points = 10 ** np.array([[10.8, 3.0], [10.05, 3.03], [10.54, 3.02]])

    def read(option, cache):
        overlay.set_brg_entropy(option)
        return [_nabla('paleos_unified', path, cache, *x) for x in points]

    text = {
        o: read(o, {path: interpolation.load_paleos_unified_table(path)})
        for o in (first, second)
    }
    assert np.min(np.abs(np.subtract(*text.values()) / text[first])) > 1e-3
    read(first, {})
    Path(path).unlink()
    assert [p.name for p in tmp_path.iterdir()] == [
        Path(interpolation.cache_path_for(path)).name
    ]
    for option in (second, first):
        interpolation._TABLES.clear()  # as in a new process
        np.testing.assert_array_equal(read(option, {}), text[option])


def test_disk_cache_identity_holds_the_code_that_marks_the_corrected_cells(monkeypatch):
    """The cache holds the mask of the corrected cells: a change of the function that makes the
    mask, or of the loader, makes a new cache."""
    before, code = interpolation.cache_builder(), interpolation._CACHE_LOADER_CODE
    for function in (overlay.brg_cells, interpolation.load_paleos_unified_table):
        identity = interpolation._code_identity(function)
        assert identity in code
        monkeypatch.setattr(
            interpolation, '_CACHE_LOADER_CODE', code.replace(identity, 'other code')
        )
        interpolation.cache_builder.cache_clear()
        assert interpolation.cache_builder() != before
    monkeypatch.undo()
    interpolation.cache_builder.cache_clear()
    assert interpolation.cache_builder() == before


@pytest.mark.parametrize('layout', ['paleos', 'paleos_unified'])
def test_corrected_gradient_is_missing_outside_the_table_like_that_of_the_file(
    tmp_path, layout
):
    """Outside the pressures or temperatures of the table the corrected interpolator gives NaN,
    as the one of the file does; at a node the 2 differ by the change of the heat capacity."""
    path, cache = _table(tmp_path), {}
    _nabla(layout, path, cache, 10**10.5, 1000.0)
    entry = interpolation.brg_nabla_ad(cache[path], path)
    states = [(10.5, 3.0), (12.0, 3.0), (8.0, 3.0), (10.5, 2.0), (10.5, 4.0)]
    file, corrected = (e['nabla_ad_interp'](states) for e in (cache[path], entry))
    assert np.isnan([file[1:], corrected[1:]]).all()
    change = overlay.debye_shift(1000.0)[1, 0]
    assert corrected[0] / file[0] == pytest.approx(_CP / (_CP + change), rel=1e-9)


@pytest.mark.parametrize('layout', ['paleos', 'paleos_unified'])
def test_rows_at_zero_pressure_leave_the_structure_table_unchanged(tmp_path, layout):
    """Rows at P = 0, which has no logarithm, are not read: axes and grids stay the same."""
    path = _table(tmp_path)
    head, first, *rest = Path(path).read_text().splitlines()
    zero = ' '.join(['0.0', *first.split()[1:]])
    padded = tmp_path / 'padded.dat'
    padded.write_text('\n'.join([head, zero, first, *rest]) + '\n')
    tables = []
    for name in (path, str(padded)):
        cache = {}
        _nabla(layout, name, cache, 10**10.5, 1000.0)
        tables.append(cache[name])
    assert tables[1]['p_min'] == pytest.approx(1e9)
    for key in ('unique_log_p', 'unique_log_t', 's_grid', 'cp_grid', 'brg_cells', *_GRIDS):
        np.testing.assert_array_equal(tables[1][key], tables[0][key], err_msg=key)


@pytest.mark.parametrize('layout', ['paleos', 'paleos_unified'])
@pytest.mark.parametrize('ds', [0.0, 138.0], ids=['file', 'higher'])
def test_corrected_gradient_is_made_once_and_freed_with_its_cache(
    tmp_path, monkeypatch, layout, ds
):
    """20 reads with changes of the option build the corrected grid of a table once, or once
    find that the table has the higher entropy and leave its gradient: alpha P / (rho cp) with
    the heat capacity of the file or the corrected one. The corrected grid is read-only, as
    every shared array. The arrays go with the shared table and the last cache that holds it,
    without a cycle that waits for the garbage collector."""
    path, cache, calls = _table(tmp_path, ds=ds), {}, []
    factor = overlay.nabla_ad_factor

    def count_factor(cached, name):
        calls.append(name)
        return factor(cached, name)

    monkeypatch.setattr(interpolation, 'nabla_ad_factor', count_factor)
    change = 0.0 if ds else overlay.debye_shift(1000.0)[1, 0]
    for option in ('debye893', 'paleos') * 10:
        overlay.set_brg_entropy(option)
        cp = _CP + (change if option == 'debye893' else 0.0)
        found = _nabla(layout, path, cache, 10**10.5, 1000.0)
        assert found == pytest.approx(2e-5 * 10**10.5 / (4000.0 * cp), rel=1e-9)
    assert calls == [path]
    overlay.set_brg_entropy('debye893')
    entry = interpolation.brg_nabla_ad(cache[path], path)
    assert interpolation.brg_nabla_ad(entry, path) is entry
    assert not any(entry[k].flags.writeable for k in _GRIDS)
    grids = [weakref.ref(e[k]) for e in (cache[path], entry) for k in _GRIDS]
    del entry
    cache.clear()
    interpolation._TABLES.clear()
    assert [grid() for grid in grids] == [None] * 4


@pytest.mark.physics_invariant
def test_cold_bridgmanite_is_shifted_once_and_joins_the_warm_states(tmp_path):
    """The states below 300 K of one table get the shift of their own temperature, once:
    12.5 J/(kg K) at 100 K and 93 at 316 K. The warm states equal those of a table without the cold ones,
    so no entropy step appears at 300 K, and pyroxene keeps every bit."""
    path, warm = _table(tmp_path, cold=True), _table(tmp_path, 'warm.dat')
    new = [eos_export.load_paleos_all_properties(f) for f in (path, path, warm)]
    overlay.set_brg_entropy('paleos')
    raw = eos_export.load_paleos_all_properties(path)
    T = 10 ** new[0]['unique_log_t']
    assert T[0] == pytest.approx(100.0) and T.size == _LOG_T_COLD.size + 7
    brg, en = _LOG_P == 10.5, _LOG_P < 10.05
    change = (new[0]['s'] - raw['s'])[brg].ravel()
    np.testing.assert_allclose(change, overlay.debye_shift(T)[0], rtol=1e-9)
    np.testing.assert_allclose(change[[0, 5]], [12.528, 93.421], atol=0.001)
    np.testing.assert_array_equal(new[1]['s'], new[0]['s'])
    np.testing.assert_array_equal(new[0]['s'][:, _LOG_T_COLD.size :], new[2]['s'])
    assert not (new[0]['s'] - raw['s'])[en].any()


def test_cold_states_are_checked_with_the_entropy_that_the_tables_get(tmp_path):
    """A row of cold states whose entropy rises by 10 J/(kg K) in the file, from bridgmanite at
    100 K to another phase at 126 K, falls by 2.5 with the shift of the first state: the table
    generator stops there, and builds the tables with the entropy of the file."""
    path = Path(_table(tmp_path, cold=True))
    lines = path.read_text().splitlines()
    k = 1 + np.flatnonzero(_LOG_P == 10.5)[0] * (_LOG_T_COLD.size + _LOG_T.size)
    first, second = lines[k].split(), lines[k + 1].split()
    assert first[-1] == 'solid-brg' and float(first[1]) == pytest.approx(100.0)
    second[4], second[-1] = f'{float(first[4]) + 10.0:.12e}', 'solid-en'
    lines[k + 1] = ' '.join(second)
    path.write_text('\n'.join(lines) + '\n')
    build = functools.partial(
        eos_export.generate_spider_eos_tables,
        path,
        lambda P: 2000.0,
        lambda P: 2500.0,
        P_range=(1e9, 10**11.3),
        n_P=12,
        n_S=40,
    )
    with pytest.raises(ValueError, match=r'below 300 K at P = 3\.162278e\+10 Pa'):
        build()
    overlay.set_brg_entropy('paleos')
    assert build()['valid']['solid'].any()


@pytest.mark.parametrize('selected', ['debye893', 'paleos'])
def test_adiabat_profile_writer_uses_the_file_entropy_and_restores_the_option(
    monkeypatch, tmp_path, selected
):
    """``write`` of the adiabat profile tool solves with the entropy of the PALEOS files, the one
    that the stored profiles and ``T_euler`` hold, and the option of the caller is back after it,
    also when a solve fails."""
    from tools.validation import adiabat_profiles

    seen, T = [], np.array([3000.0, 2000.0])

    def step(name, result):
        def run(*args, **kwargs):
            seen.append((name, overlay.get_brg_entropy()))
            return dict(result) if isinstance(result, dict) else result

        return run

    record = dict.fromkeys(('radii', 'pressure', 'mass_enclosed'), [1.0, 2.0])
    record |= {'T': T, 'accepted_on': 1, 'padded': False}
    monkeypatch.setattr(adiabat_profiles, 'CASES', ('case',))
    monkeypatch.setattr(adiabat_profiles, 'call_kwargs', lambda rec: {})
    monkeypatch.setattr(adiabat_profiles, '_solve', step('solve', record))
    monkeypatch.setattr(adiabat_profiles, 'forward_euler', step('euler', 0.9 * T))
    monkeypatch.setattr(temperature, 'compute_adiabatic_temperature', step('rebuild', T))
    overlay.set_brg_entropy(selected)
    adiabat_profiles.write(tmp_path / 'profiles.npz')
    assert seen == [(name, 'paleos') for name in ('solve', 'rebuild', 'euler')]
    assert overlay.get_brg_entropy() == selected
    np.testing.assert_array_equal(
        adiabat_profiles.load(tmp_path / 'profiles.npz')['case']['T_euler'], 0.9 * T
    )

    monkeypatch.setattr(temperature, 'compute_adiabatic_temperature', step('rebuild', T + 1))
    with pytest.raises(RuntimeError, match='does not give the temperature of the solve'):
        adiabat_profiles.write(tmp_path / 'stopped.npz')
    assert overlay.get_brg_entropy() == selected
