"""Tests of the PALEOS tables held once per process and of their binary cache file.

Every reader (structure solver, density calls with a cache of their own, 2-phase and
adiabat-gradient reads, phase columns) must get the same table object, read once per version
of the file. Installs whose cache formats differ can use one data folder without rebuilding
or removing each other's cache.
"""

from __future__ import annotations

import gc
import hashlib
import os
import signal
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from zalmoxis import eos_export, phase_columns, solver
from zalmoxis.eos import interpolation, paleos, seager, tdep
from zalmoxis.eos.registry_guard import StaleTableError

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

P_AXIS = np.logspace(9, 11, 6)
T_AXIS = np.logspace(3, 3.6, 5)


def _text(rho0=8.0e3, skip=(), label=lambda i, j: 'liquid' if j > 2 else 'solid-lpcen', bad=()):
    """A unified-format table on 6 x 5 nodes: rho rises with P and falls with T.

    ``skip`` holds nodes without a row, ``bad`` nodes whose nabla_ad is NaN.
    """
    rows = ['# P T rho u s cp cv alpha nabla_ad phase']
    for i, p in enumerate(P_AXIS):
        for j, t in enumerate(T_AXIS):
            if (i, j) in skip:
                continue
            rho = rho0 * (1 + p / 1e11) ** 0.3 / (1 + t / 1e5)
            nabla = 'nan' if (i, j) in bad else f'{0.2 + 0.01 * i + 0.003 * j:.6e}'
            rows.append(
                f'{p:.8e} {t:.8e} {rho:.8e} 1.0e+06 {2e3 + t:.6e} 5.0e+02 4.5e+02 2.0e-05 '
                f'{nabla} {label(i, j)}'
            )
    return '\n'.join(rows) + '\n'


@pytest.fixture
def table(tmp_path):
    """Path of a table whose name no registry pins."""
    path = tmp_path / 'own_table.dat'
    path.write_text(_text())
    return str(path)


def _track_reads(monkeypatch, paths, read, *aliases):
    """Record paths through the reader and its imported aliases."""

    def counted(path, *args):
        paths.append(path)
        return read(path, *args)

    for module in (interpolation, *aliases):
        monkeypatch.setattr(module, read.__name__, counted)


@pytest.fixture
def parses(monkeypatch):
    """The paths of the text tables parsed since the test began."""
    seen = []
    _track_reads(monkeypatch, seen, interpolation.load_paleos_unified_table)
    _track_reads(monkeypatch, seen, interpolation.load_paleos_table, seager, tdep)
    return seen


def _new_process(monkeypatch):
    """Forget the tables this process holds; the cache files stay."""
    monkeypatch.setattr(interpolation, '_TABLES', {})


def _digest(entry):
    """sha256 over the bytes of every array of a table entry, its interpolators included."""
    h = hashlib.sha256()
    for key, value in sorted(entry.items()):
        for part in (value, getattr(value, 'values', None), getattr(value, 'points', None)):
            if isinstance(part, np.ndarray):
                h.update(key.encode() + part.tobytes())
    return h.hexdigest()


# ---- one object, one read ----


def test_two_caches_get_the_same_unified_table(table, parses, monkeypatch):
    """A density call with a cache of its own gets the solver's table and reads no file."""
    reads = []
    _track_reads(monkeypatch, reads, interpolation.read_cache)
    first = interpolation._ensure_unified_cache(table, {})
    second = interpolation._ensure_unified_cache(table, {})
    assert second is first
    assert len(parses) == 1 and len(reads) <= 1


def test_two_caches_get_the_same_2phase_table(table, parses):
    """Density and adiabat gradient of a 2-phase side come from one read of its table."""
    material = {'solid_mantle': {'eos_file': table, 'format': 'paleos'}}
    caches = {}, {}
    rho = [seager.get_tabulated_eos(5e9, material, 'solid_mantle', 2e3, c) for c in caches]
    third = {}
    nabla = tdep._get_paleos_nabla_ad(5e9, 2e3, material, 'solid_mantle', third)
    assert rho[0] == rho[1] and 7.9e3 < rho[0] < 8.1e3
    assert 0.2 < nabla < 0.27
    assert caches[0][table] is caches[1][table] is third[table]
    assert len(parses) == 1


def test_the_two_readers_of_one_file_stay_apart(table):
    """The 2-phase and the unified reader of the same file give their own entries."""
    unified = interpolation._ensure_unified_cache(table, {})
    cache = {}
    material = {'solid_mantle': {'eos_file': table, 'format': 'paleos'}}
    seager.get_tabulated_eos(5e9, material, 'solid_mantle', 2e3, cache)
    assert unified['type'] == 'paleos_unified' and cache[table]['type'] == 'paleos'


def test_two_paths_of_one_file_share_its_entry(table, parses, tmp_path):
    """A table reached through a data link and through its own path is read and held once."""
    link = tmp_path / 'data'
    link.symlink_to(os.path.dirname(table))
    first = interpolation._ensure_unified_cache(table, {})
    second = interpolation._ensure_unified_cache(str(link / 'own_table.dat'), {})
    assert second is first
    assert len(parses) == 1


def test_phase_columns_reads_the_shared_table(table, parses, monkeypatch):
    """The phase columns look up the table the solver holds, once per profile."""
    held = interpolation._ensure_unified_cache(table, {})
    lookups = []
    _track_reads(monkeypatch, lookups, interpolation.shared_table)
    entry = {'format': 'paleos_unified', 'eos_file': table}
    monkeypatch.setattr('zalmoxis.eos_properties.EOS_REGISTRY', {'PALEOS:own': entry})
    _, phases = phase_columns.compute_layer_phase_columns(
        pressure=np.array([5e10, 2e9, 2e9]),
        temperature=np.array([1.1e3, 1.1e3, 3.9e3]),
        mass_enclosed=np.array([1.0, 3.0, 4.0]),
        cmb_mass=2.0,
        core_mantle_mass=4.0,
        layer_eos_config={'core': 'PALEOS:own', 'mantle': 'PALEOS:own'},
    )
    assert phases == ['solid', 'solid', 'liquid']
    assert lookups == [table]
    assert len(parses) == 1
    assert interpolation._ensure_unified_cache(table, {}) is held


def test_two_threads_read_a_table_once(table, monkeypatch):
    """Two threads that miss at the same time parse the table once and share the entry."""
    real, seen = interpolation.load_paleos_unified_table, []
    start = threading.Barrier(2)

    def slow(eos_file):
        seen.append(eos_file)
        time.sleep(0.05)
        return real(eos_file)

    monkeypatch.setattr(interpolation, 'load_paleos_unified_table', slow)

    def read(_):
        start.wait(5)
        return interpolation._ensure_unified_cache(table, {})

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(read, range(2))
    assert a is b
    assert len(seen) == 1


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs a POSIX fork')
@pytest.mark.filterwarnings('ignore:.*fork')
def test_a_fork_during_a_read_leaves_the_child_a_free_store(table, monkeypatch):
    """A child forked while a thread of the parent reads a table can look up a held one and
    read another; a child that waits for the lock is ended by its alarm."""
    held = interpolation._ensure_unified_cache(table, {})
    other = Path(table).with_name('other.dat')
    other.write_text(_text(rho0=9.0e3))
    real = interpolation.load_paleos_unified_table
    reading, go_on = threading.Event(), threading.Event()

    def slow(eos_file):
        reading.set()
        assert go_on.wait(20)
        return real(eos_file)

    monkeypatch.setattr(interpolation, 'load_paleos_unified_table', slow)
    with ThreadPoolExecutor(1) as pool:
        read = pool.submit(interpolation._ensure_unified_cache, str(other), {})
        try:
            assert reading.wait(5)
            child = os.fork()
            if child == 0:
                code = 1
                try:
                    signal.signal(signal.SIGALRM, signal.SIG_DFL)  # not that of pytest-timeout
                    signal.alarm(10)
                    # The inherited events can be locked by the other thread: do not use them
                    interpolation.load_paleos_unified_table = real
                    same = interpolation._ensure_unified_cache(table, {}) is held
                    new = interpolation._ensure_unified_cache(str(other), {})
                    ratio = new['density_grid'][0, 0] / held['density_grid'][0, 0]
                    code = 0 if same and abs(ratio - 9 / 8) < 1e-6 else 2
                finally:
                    os._exit(code)
            status = os.waitpid(child, 0)[1]
        finally:
            go_on.set()
        assert read.result(5) is interpolation._ensure_unified_cache(str(other), {})
    assert status == 0


# ---- a changed file is never served ----


def _replace(path):
    """A new file renamed over the table."""
    new = Path(path).with_name('new.dat')
    new.write_text(_text(rho0=9.0e3))
    os.replace(new, path)


def _rewrite_same_size(path):
    """The table rewritten in place with the same number of bytes and a later mtime."""
    size = os.path.getsize(path)
    with open(path, 'w') as f:
        f.write(_text(rho0=9.0e3))
    assert os.path.getsize(path) == size
    os.utime(path, ns=(1, os.stat(path).st_mtime_ns + 10**9))


@pytest.mark.parametrize('reader', ['unified', '2phase'])
@pytest.mark.parametrize('change', [_replace, _rewrite_same_size])
def test_a_changed_table_is_read_again(table, change, reader):
    """After a change of the file, a new cache gets the new densities, not the held ones."""

    def density():
        if reader == 'unified':
            entry = interpolation._ensure_unified_cache(table, {})
            return entry['density_grid'][0, 0]
        material = {'solid_mantle': {'eos_file': table, 'format': 'paleos'}}
        return seager.get_tabulated_eos(1e9, material, 'solid_mantle', 1e3, {})

    before = density()
    change(table)
    assert density() == pytest.approx(before * 9.0 / 8.0, rel=1e-6)


def test_a_change_during_the_read_leads_to_a_new_read(table):
    """The version is the one before the read, so a table replaced while it was read is stale."""
    texts = []

    def read(path):
        texts.append(Path(path).read_text())
        if len(texts) == 1:
            _replace(path)
        return {'text': texts[-1]}

    old = interpolation.shared_table(table, read)
    new = interpolation.shared_table(table, read)
    assert old['text'] != new['text'] == Path(table).read_text()
    assert interpolation.shared_table(table, read) is new and len(texts) == 2


def test_a_link_that_moves_during_the_read_and_back_is_not_held(tmp_path):
    """The table of the short-lived target is not kept as the one of the first target."""
    a, b, link = tmp_path / 'a', tmp_path / 'b', tmp_path / 'data'
    for folder in (a, b):
        folder.mkdir()
        (folder / 'own_table.dat').write_text(folder.name)
    link.symlink_to(a)
    path = str(link / 'own_table.dat')

    def read(eos_file):
        if eos_file == path:
            link.unlink()
            link.symlink_to(b)
        return {'text': Path(eos_file).read_text()}

    assert interpolation.shared_table(path, read)['text'] == 'b'
    link.unlink()
    link.symlink_to(a)
    assert interpolation.shared_table(str(a / 'own_table.dat'), read)['text'] == 'a'


@pytest.mark.parametrize('moves, text', [('before', 'b'), ('after', 'a')])
def test_a_link_that_moves_at_the_look_is_held_once(tmp_path, monkeypatch, moves, text):
    """The place and the version of an entry come from one look at the link, so the next
    lookup finds the entry. The link moves to b right before the look, or right after it and
    back to a before the read."""
    link = tmp_path / 'own_table.dat'
    real = interpolation.table_version

    def point(name):
        link.unlink(missing_ok=True)
        link.symlink_to(tmp_path / f'{name}.dat')

    def moved(eos_file):
        monkeypatch.setattr(interpolation, 'table_version', real)  # only the first look
        if moves == 'before':
            point('b')
        version = real(eos_file)
        point('b')
        return version

    def read(eos_file):
        point(text)
        return {'text': Path(eos_file).read_text()}

    for name in 'ab':
        (tmp_path / f'{name}.dat').write_text(name)
    point('a')
    monkeypatch.setattr(interpolation, 'table_version', moved)
    first = interpolation.shared_table(str(link), read)
    assert first['text'] == text
    assert interpolation.shared_table(str(link), read) is first


def test_a_link_to_an_absent_table_that_moves_is_dropped(tmp_path):
    """Beside a link without a target the binary cache is read; a new target makes it stale."""
    link = tmp_path / 'link.dat'
    link.symlink_to(tmp_path / 'r1.dat')
    Path(interpolation.cache_path_for(str(link))).write_text('cache')
    tables = {str(link): interpolation.shared_table(str(link), lambda p: {'text': 'cache'})}
    interpolation.drop_changed_tables(tables)
    assert list(tables) == [str(link)]
    link.unlink()
    link.symlink_to(tmp_path / 'r2.dat')
    interpolation.drop_changed_tables(tables)
    assert tables == {}


def test_replaced_link_targets_are_released(tmp_path):
    """A data link that moves over several releases leaves the arrays of the last one only."""
    link, grids = tmp_path / 'own_table.dat', []
    for i in range(3):
        target = tmp_path / f'r{i}.dat'
        target.write_text(_text(rho0=8.0e3 + i))
        link.unlink(missing_ok=True)
        link.symlink_to(target)
        grids.append(
            weakref.ref(interpolation._ensure_unified_cache(str(link), {})['density_grid'])
        )
    gc.collect()
    assert [ref() is None for ref in grids] == [True, True, False]


def test_a_table_dropped_twice_is_no_error(table, monkeypatch):
    """Another thread can drop the same table while its version is looked up."""
    tables = {table: {'file_version': None}}
    real = interpolation.table_version
    monkeypatch.setattr(
        interpolation, 'table_version', lambda path: tables.clear() or real(path)
    )
    interpolation.drop_changed_tables(tables)
    assert tables == {}


@pytest.mark.parametrize(
    'table_is',
    [
        'absent',
        pytest.param(
            'closed',
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root reads a file of mode 000'),
        ),
    ],
)
def test_a_new_cache_file_of_a_table_that_cannot_be_read_is_read(tmp_path, table_is):
    """Where the binary cache stands in for its table, the version of the cache counts."""
    path = str(tmp_path / 'own_table.dat')
    if table_is == 'closed':
        Path(path).touch(mode=0)
    cache = Path(interpolation.cache_path_for(path))
    cache.write_text('first')

    def read(eos_file):
        return {'text': cache.read_text()}

    first = interpolation.shared_table(path, read)
    assert interpolation.shared_table(path, read) is first
    cache.write_text('the second one')
    assert interpolation.shared_table(path, read)['text'] == 'the second one'


def test_a_link_moved_to_another_table_is_followed(tmp_path):
    """A data link that points to another release gives that release under the same path."""
    for name, rho in (('r1', 8.0e3), ('r2', 9.0e3)):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'own_table.dat').write_text(_text(rho0=rho))
    link = tmp_path / 'data'
    link.symlink_to(tmp_path / 'r1')
    path = str(link / 'own_table.dat')
    first = interpolation._ensure_unified_cache(path, {})
    link.unlink()
    link.symlink_to(tmp_path / 'r2')
    second = interpolation._ensure_unified_cache(path, {})
    ratio = second['density_grid'][1, 1] / first['density_grid'][1, 1]
    assert ratio == pytest.approx(9.0 / 8.0, rel=1e-6)


def test_a_table_that_is_gone_is_not_served(table):
    """A removed table with a removed cache file is a missing file, although it was held."""
    interpolation._ensure_unified_cache(table, {})
    for name in os.listdir(os.path.dirname(table)):
        os.remove(os.path.join(os.path.dirname(table), name))
    with pytest.raises(FileNotFoundError, match='own_table.dat'):
        interpolation._ensure_unified_cache(table, {})


def test_a_solve_starts_with_the_current_tables(table, tmp_path, monkeypatch):
    """main() drops a table whose file changed from the solver's cache; the tables that did
    not change, the entries of a caller and the JAX fields stay."""
    other = tmp_path / 'other_table.dat'
    other.write_text(_text())
    cache = {'_jax_adiabat_cache': {1: 'kept'}, '/synthetic/core.dat': {'type': 'paleos'}}
    monkeypatch.setattr(solver, '_interpolation_cache', cache)
    kept = interpolation._ensure_unified_cache(str(other), cache)
    interpolation._ensure_unified_cache(table, cache)
    _replace(table)
    with pytest.raises(ValueError, match='outer_solver'):
        solver.main({'outer_solver': 'none'}, {}, None, str(tmp_path))
    assert table not in cache
    assert cache.get(str(other)) is kept
    assert set(cache) == {'_jax_adiabat_cache', '/synthetic/core.dat', str(other)}


# ---- the binary cache file ----


def test_a_cache_of_the_first_format_is_neither_read_nor_changed(table, parses, monkeypatch):
    """The file name older versions use keeps its bytes and its times, and each version
    reads its own file without a rebuild."""
    old = Path(table).with_suffix('.cache.pkl')
    old.write_bytes(b'the cache of an older version')
    before = old.stat()
    opened = []
    _track_reads(monkeypatch, opened, interpolation.read_cache)
    interpolation._ensure_unified_cache(table, {})
    _new_process(monkeypatch)
    interpolation._ensure_unified_cache(table, {})
    after = old.stat()
    assert old.read_bytes() == b'the cache of an older version'
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert str(old) not in opened
    assert len(parses) == 1, 'the second process parsed the text table again'


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='needs file permissions')
def test_a_folder_without_write_permission_keeps_the_table_in_memory(table, parses):
    """No cache file can be written: the table is parsed once, held, and nothing is raised."""
    folder = os.path.dirname(table)
    os.chmod(folder, 0o555)
    try:
        first = interpolation._ensure_unified_cache(table, {})
        second = interpolation._ensure_unified_cache(table, {})
        assert os.listdir(folder) == ['own_table.dat']
    finally:
        os.chmod(folder, 0o755)
    assert second is first and first['n_p'] == 6
    assert len(parses) == 1


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='needs file permissions')
def test_a_cache_file_without_read_permission_is_rebuilt(table, parses, monkeypatch):
    """A cache another user wrote without read permission costs a parse, not an error."""
    interpolation._ensure_unified_cache(table, {})
    os.chmod(interpolation.cache_path_for(table), 0)
    _new_process(monkeypatch)
    entry = interpolation._ensure_unified_cache(table, {})
    assert entry['n_t'] == 5
    assert len(parses) == 2


def test_two_writers_with_one_process_number_do_not_collide(table, monkeypatch):
    """Two nodes can run the same process number on one shared folder: a second write that
    starts and ends inside the first leaves both without an error and a readable file."""
    path = interpolation.cache_path_for(table)
    monkeypatch.setattr(interpolation.os, 'getpid', lambda: 4242)
    real, inner = os.replace, []

    def replace(src, dst):
        if not inner:
            inner.append(src)
            interpolation.write_cache(path, {'writer': 2})
        real(src, dst)

    monkeypatch.setattr(interpolation.os, 'replace', replace)
    interpolation.write_cache(path, {'writer': 1})
    assert interpolation.read_cache(path) == {'writer': 1}
    assert sorted(os.listdir(os.path.dirname(table))) == sorted(
        ['own_table.dat', os.path.basename(path)]
    )


# ---- the entry: labels, shared arrays, unchanged bits ----


def test_phase_labels_are_held_as_codes(table):
    """Each node gives its label back; the codes take 1 byte per node."""
    entry = interpolation._ensure_unified_cache(table, {})
    labels = [[interpolation.phase_label(entry, i, j) for j in range(5)] for i in range(6)]
    assert labels == [['solid-lpcen'] * 3 + ['liquid'] * 2] * 6
    assert entry['phase_codes'].dtype == np.int8 and entry['phase_codes'].nbytes == 30
    np.testing.assert_allclose(10.0 ** entry['liquidus_log_t'], [T_AXIS[3]] * 6, rtol=1e-7)


def test_a_row_without_pressure_does_not_shift_the_labels(tmp_path):
    """The reader drops a row at P = 0; the labels of the other rows stay at their nodes."""
    path = tmp_path / 'own_table.dat'
    head, rows = _text().split('\n', 1)
    path.write_text(f'{head}\n0.0 {T_AXIS[0]:.8e} 1e3 1 1 1 1 1 0.1 vapour\n{rows}')
    entry = interpolation._ensure_unified_cache(str(path), {})
    labels = [interpolation.phase_label(entry, i, j) for i in (0, 5) for j in (0, 2, 3, 4)]
    assert labels == ['solid-lpcen', 'solid-lpcen', 'liquid', 'liquid'] * 2
    assert entry['phase_codes'].shape == (6, 5)


@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    names=st.lists(st.text('abcXYZ-_059', min_size=1, max_size=9), min_size=30, max_size=30),
    skip=st.sets(st.tuples(st.integers(1, 4), st.integers(1, 3)), max_size=5),
)
def test_any_label_comes_back_unchanged(tmp_path, names, skip):
    """Any set of labels, also ones no table uses today, is read back from the cache file as
    written, and a node without a row has the empty label."""
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / 'labels.dat'
    path.write_text(_text(skip=skip, label=lambda i, j: names[5 * i + j]))
    interpolation._ensure_unified_cache(str(path), {})
    entry = interpolation.read_cache(interpolation.cache_path_for(str(path)))['entry']
    for i in range(6):
        for j in range(5):
            want = '' if (i, j) in skip else names[5 * i + j]
            assert interpolation.phase_label(entry, i, j) == want


def test_a_label_the_codes_cannot_hold_stops_with_its_line(tmp_path):
    """A table with more labels than 1 byte can count names the file, the line and the label,
    and writes no cache."""
    path = tmp_path / 'many.dat'
    rows = [
        f'{p:.6e} {t:.6e} 8e3 1 1 1 1 1 0.3 label{12 * i + j}'
        for i, p in enumerate(np.logspace(9, 10, 11))
        for j, t in enumerate(np.logspace(3, 4, 12))
    ]
    path.write_text('# header\n' + '\n'.join(rows) + '\n')
    with pytest.raises(StaleTableError, match=r'many\.dat, line 129: .*label127'):
        interpolation._ensure_unified_cache(str(path), {})
    assert os.listdir(tmp_path) == ['many.dat']
    with pytest.raises(StaleTableError, match='line 129'):  # not logged and turned into None
        paleos.get_paleos_unified_density(5e9, 2e3, {'eos_file': str(path)}, 1.0, {})


@pytest.mark.parametrize('pressure', ['0.0', '-1.0', 'nan'])
def test_the_label_of_a_dropped_row_does_not_count(tmp_path, pressure):
    """127 labels fit beside the label of a row without a positive pressure, which is dropped."""
    path = tmp_path / 'full.dat'
    rows = [f'{pressure} 1e3 1e3 1 1 1 1 1 0.1 padding'] + [
        f'{p:.6e} {t:.6e} 8e3 1 1 1 1 1 0.3 label{min(12 * i + j, 126)}'
        for i, p in enumerate(np.logspace(9, 10, 11))
        for j, t in enumerate(np.logspace(3, 4, 12))
    ]
    path.write_text('\n'.join(rows) + '\n')
    entry = interpolation._ensure_unified_cache(str(path), {})
    assert entry['phase_labels'] == ('', *(f'label{k}' for k in range(127)))
    assert interpolation.phase_label(entry, 10, 6) == 'label126'


def test_the_fallback_trees_are_shared_only_for_equal_nodes(tmp_path, monkeypatch):
    """Density and gradient share one search tree where both are finite on the same nodes; a
    node with a NaN gradient takes the nearest finite gradient and keeps its density."""
    full, part = tmp_path / 'full.dat', tmp_path / 'part.dat'
    full.write_text(_text(skip={(5, 4)}))
    part.write_text(_text(skip={(5, 4)}, bad={(2, 2)}))
    built = []
    real = interpolation.NearestNDInterpolator
    monkeypatch.setattr(
        interpolation, 'NearestNDInterpolator', lambda *a: built.append(1) or real(*a)
    )
    for load in (interpolation.load_paleos_unified_table, interpolation.load_paleos_table):
        built.clear()
        entry = load(str(full))
        assert built == [1]
        for name in ('density', 'nabla_ad'):
            node = entry['unique_log_p'][1], entry['unique_log_t'][3]
            assert float(entry[f'{name}_nn'](node)) == entry[f'{name}_grid'][1, 3]
        assert entry['nabla_ad_nn'].tree is entry['density_nn'].tree
        assert entry['nabla_ad_nn'].points is entry['density_nn'].points
        entry = load(str(part))
        node = entry['unique_log_p'][2], entry['unique_log_t'][2]
        assert entry['nabla_ad_nn'].tree is not entry['density_nn'].tree
        assert float(entry['density_nn'](node)) == entry['density_grid'][2, 2]
        assert float(entry['nabla_ad_nn'](node)) in (
            entry['nabla_ad_grid'][2, 1],
            entry['nabla_ad_grid'][2, 3],
            entry['nabla_ad_grid'][1, 2],
            entry['nabla_ad_grid'][3, 2],
        )


def _queries(entry):
    """Bytes of scalar and array reads of an entry, inside, at a hole and at the corners."""
    lp, lt = entry['unique_log_p'], entry['unique_log_t']
    points = [
        (lp[0], lt[0]),
        (lp[5], lt[4]),
        (0.3 * lp[4] + 0.7 * lp[5], 0.4 * lt[3] + 0.6 * lt[4]),
        (0.37 * lp[1] + 0.63 * lp[2], 0.81 * lt[1] + 0.19 * lt[2]),
    ]
    batch_points = np.array(points)
    out = []
    for name in ('density', 'nabla_ad'):
        for kind in ('interp', 'nn'):
            f = entry[f'{name}_{kind}']
            out += [f(q).tobytes() for q in points]
            out.append(f(batch_points).tobytes())
        grid = entry[f'{name}_grid']
        out += [
            np.float64(interpolation._fast_bilinear(*q, grid, entry)).tobytes() for q in points
        ]
        out.append(interpolation.fast_bilinear_batch(*batch_points.T, grid, entry).tobytes())
    return out


def test_scalar_and_array_reads_leave_the_shared_entry_unchanged(tmp_path, monkeypatch):
    """The bits of a read are the same from the parse and from the cache file, before and after
    scalar and array reads, and they are the bits of an unshared table with writable arrays;
    no read writes into the shared arrays."""
    path = tmp_path / 'hole.dat'
    path.write_text(_text(skip={(5, 4), (0, 4)}, bad={(3, 3)}))
    parsed = interpolation._ensure_unified_cache(str(path), {})
    _new_process(monkeypatch)
    cached = interpolation._ensure_unified_cache(str(path), {})
    assert cached is not parsed
    digest = _digest(parsed)
    assert _digest(cached) == digest
    first = _queries(parsed)
    assert first == _queries(interpolation.load_paleos_unified_table(str(path)))
    assert _queries(cached) == first == _queries(parsed)
    assert _digest(parsed) == _digest(cached) == digest


@pytest.mark.parametrize(
    'lookup',
    [
        interpolation._ensure_unified_cache,
        lambda path, _: interpolation.shared_table(path, interpolation.load_paleos_table),
    ],
    ids=['unified', '2-phase'],
)
def test_a_write_into_a_shared_array_is_an_error(table, monkeypatch, lookup):
    """A caller cannot change a table for the others: a write into any array of the entry
    raises, from the text and from the cache file. The arrays are views of the grids and axes
    in the interpolators, which stay writable because SciPy evaluates a read-only grid on
    another path."""
    for _ in range(2):
        entry, digest = lookup(table, {}), _digest(lookup(table, {}))
        arrays = {k: v for k, v in entry.items() if isinstance(v, np.ndarray)}
        assert {'density_grid', 'nabla_ad_grid', 'unique_log_p', 'logt_valid_min'} <= set(
            arrays
        )
        for array in arrays.values():
            with pytest.raises(ValueError, match='read-only'):
                array[...] = 1
        assert _digest(lookup(table, {})) == digest
        for name in ('density', 'nabla_ad'):
            values = entry[f'{name}_interp'].values
            assert np.shares_memory(values, entry[f'{name}_grid']) and values.flags.writeable
        _new_process(monkeypatch)


def test_the_export_tables_can_be_released(table):
    """After clear_table_cache the 9-column table is parsed again; the arrays a caller holds
    stay valid."""
    eos_export.clear_table_cache()
    first = eos_export.load_paleos_all_properties(table)
    assert eos_export.clear_table_cache() == 1
    assert eos_export._parse_paleos_table.cache_info().currsize == 0
    assert eos_export.clear_table_cache() == 0
    second = eos_export.load_paleos_all_properties(table)
    assert not np.shares_memory(first['rho'], second['rho'])
    np.testing.assert_array_equal(first['rho'], second['rho'])
    eos_export.clear_table_cache()
