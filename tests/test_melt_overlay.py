"""The melt heat option on synthetic PALEOS tables of MgSiO3."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.constants import e, k
from scipy.interpolate import RegularGridInterpolator

from zalmoxis import core_profile, eos_export, solver
from zalmoxis.eos import consistency, interpolation, seager, tdep
from zalmoxis.eos import melt_overlay as overlay
from zalmoxis.eos.registry_guard import StaleTableError
from zalmoxis.invariants import StructureInvariantError
from zalmoxis.mixing import LayerMixture

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_LOG_P = np.round(np.arange(5.0, 12.05, 0.1), 10)
_LOG_T = np.round(np.arange(3.2, 4.15, 0.1), 10)
_COLUMNS = ('rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad')
_GRIDS = {'density_grid': 2, 'nabla_ad_grid': 8, 's_grid': 4, 'cp_grid': 5}
# P [Pa], T [K], s [J/(kg K)] of the liquid of PALEOS v2 and of the 'twostate' melt
_REFERENCE = (
    (1e5, 10**3.3, 3430.58, 3349.75),
    (1e5, 10**3.6, 5110.68, 4667.26),
    (10**10.5, 10**3.6, 4538.20, 4123.09),
    (10**11.7, 10**3.9, 4569.18, 4107.35),
)


def _hot(lp, lt):
    """Whether the made table leaves out this state, as PALEOS does at low P and high T."""
    return lt > 3.75 and lp < 8.0


def _table(
    tmp_path, name='liquid.dat', change=None, column=2, skip=_hot, label='liquid', shift=0.0
):
    """Write a made liquid table with the reference entropies of column ``column`` of
    ``_REFERENCE``. ``change`` maps a reference state number to a change of its entropy,
    ``skip(log_p, log_t)`` names the states that the table does not hold, ``label`` is the phase
    or a function of the temperature that gives it, and ``shift`` is added to every entropy."""
    known = {
        (round(np.log10(r[0]), 6), round(np.log10(r[1]), 6)): r[column] for r in _REFERENCE
    }
    for state, ds in (change or {}).items():
        known[list(known)[state]] += ds
    lines = ['# P T rho u s cp cv alpha nabla_ad phase']
    for lp in _LOG_P:
        for lt in _LOG_T:
            if skip(lp, lt):
                continue
            P, T = 10.0**lp, 10.0**lt
            s = known.get((round(lp, 6), round(lt, 6)), 3000.0 + 1700.0 * np.log(T / 2000.0))
            rho = 2600.0 + 1e-8 * P
            values = [P, T, rho, 1500.0 * T, s + shift, 1700.0, 1500.0, 3e-5, 0.21]
            phase = label(T) if callable(label) else label
            lines.append(' '.join(f'{v:.12e}' for v in values) + f' {phase}')
    path = tmp_path / name
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def _unified(tmp_path, labels=('solid-en', 'liquid')):
    """Write a table that holds solid states below 2500 K and melt above, and return its path."""
    return _table(
        tmp_path, 'unified.dat', label=lambda T: labels[1] if T > 2500.0 else labels[0]
    )


def _entry(path):
    """The entry of the structure solve for a 2-phase table."""
    return interpolation.shared_table(path, interpolation.load_paleos_table)


def _fine_table(log_p, log_t):
    """The 'twostate' melt on 2 axes as a table of the consistency check."""
    cells = np.ones((len(log_p), len(log_t)), bool)
    table = overlay.twostate_grids(log_p.tobytes(), log_t.tobytes(), cells.tobytes())
    phase = np.full(cells.shape, 'liquid', dtype=object)
    return {'unique_log_p': log_p, 'unique_log_t': log_t, 'phase': phase, **table}


# The option


def test_option_is_paleos_until_it_is_set():
    """The default is the melt of the files; both options can be set and read back."""
    assert overlay.MELT_HEAT_OPTIONS == ('paleos', 'twostate')
    assert overlay.get_melt_heat() == 'paleos'
    overlay.set_melt_heat('twostate')
    assert overlay.get_melt_heat() == 'twostate'


@given(
    option=st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.floats(),
        st.text().filter(lambda t: t not in ('paleos', 'twostate')),
        st.sampled_from(['TWOSTATE', ' paleos', np.array(['paleos']), ['paleos'], b'paleos']),
    ),
    before=st.sampled_from(['paleos', 'twostate']),
)
def test_an_unknown_option_is_refused_and_changes_nothing(option, before):
    """Any other value raises ValueError with the 2 names, and the selection stays."""
    overlay.set_melt_heat(before)
    with pytest.raises(ValueError, match="'paleos', 'twostate'"):
        overlay.set_melt_heat(option)
    assert overlay.get_melt_heat() == before


# The free energy


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_limits_of_the_2_level_term():
    """The heat capacity of the 2-level term goes to 0 for T to 0 and for T to infinity, and its
    entropy to c ln 2 at high T, with c = c0 x^xc k: the number of states that the term adds.
    With y = D / T and the occupation n = 1 / (exp(y) + 1), the heat capacity c y^2 n (1 - n)
    has its maximum, 0.4392 c, where y tanh(y / 2) = 2: y = 2.399."""
    p, V = overlay.TWOSTATE, np.array([4.0, 9.0, 16.0])
    c = p['c0'] * (V / p['V0']) ** p['xc'] * k / e
    gap = p['D0'] * (V / p['V0']) ** p['xd']
    cold, hot, peak = (
        overlay._two_level(V, T, p) for T in (np.full(3, 1.0), 1e9 * gap, gap / 2.39935728)
    )
    for term in cold[1:]:
        np.testing.assert_allclose(term, 0.0, atol=1e-10)
    np.testing.assert_allclose(hot[1], c * np.log(2.0), rtol=1e-10)
    np.testing.assert_allclose(hot[3] / c, 0.0, atol=1e-10)
    np.testing.assert_allclose(peak[3] / c, 0.43922884, rtol=1e-7)


@pytest.mark.physics_invariant
@given(V=st.floats(3.0, 14.0), T=st.floats(1000.0, 1e5))
def test_pressure_entropy_and_heat_follow_one_free_energy(V, T):
    """P = -dF/dV, S = -dF/dT, cv = dE/dT and dS/dV = dP/dT for F = E - T S, by central
    differences at any volume and temperature of the liquid."""

    def terms(v, t):
        return overlay._melt(np.asarray(v), np.asarray(t), overlay.TWOSTATE)

    def free_energy(v, t):
        _, s, u, *_ = terms(v, t)
        return u - t * s

    h, dt = 1e-4 * V, 1e-4 * T
    P, S, _, cv, dP_dT = terms(V, T)
    f_v = (free_energy(V + h, T) - free_energy(V - h, T)) / (2 * h) * overlay._GPA
    f_t = (free_energy(V, T + dt) - free_energy(V, T - dt)) / (2 * dt)
    assert -f_v == pytest.approx(P, rel=1e-5, abs=1e-3)
    assert -f_t == pytest.approx(S, rel=1e-5, abs=1e-9)
    assert (terms(V, T + dt)[2] - terms(V, T - dt)[2]) / (2 * dt) == pytest.approx(cv, rel=1e-6)
    slope = (terms(V, T + dt)[0] - terms(V, T - dt)[0]) / (2 * dt)
    assert slope == pytest.approx(dP_dT, rel=1e-6, abs=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('log_p0, log_t0', [(5.0, 3.2), (10.0, 3.4), (11.0, 3.8), (13.0, 4.2)])
def test_columns_follow_one_free_energy(log_p0, log_t0):
    """The 7 columns obey the 6 Maxwell and heat capacity identities of the consistency check on
    a grid of 150 nodes per decade, with cp > cv > 0 and a positive expansivity. The heat
    capacity without the 2-level term breaks them."""
    table = _fine_table(log_p0 + np.arange(24) / 150.0, log_t0 + np.arange(24) / 150.0)
    assert (table['cp'] > table['cv']).all() and (table['cv'] > 0).all()
    assert (table['alpha'] > 0).all() and (np.diff(table['rho'], axis=0) > 0).all()
    for name, found in consistency.check(table, consistency.EPS_FLOOR).items():
        assert found['tested'].sum() > 200 and not found['fail'].any(), name
    T = 10 ** table['unique_log_t']
    V = overlay._M_ATOM * 1e30 / table['rho']
    without = table | {
        'cp': table['cp'] - overlay._two_level(V, T, overlay.TWOSTATE)[3] * e / overlay._M_ATOM
    }
    assert consistency.check(without, consistency.EPS_FLOOR)['cp']['fail'].sum() > 200


@pytest.mark.physics_invariant
def test_anchor_at_1_bar_and_the_reference_entropies():
    """At 1 bar and 1831 K the melt has the entropy and energy that the anchor sets, also
    without the 2-level term, and at the 4 reference states the entropies that the guard knows,
    to 0.01 J/(kg K). Without the term the entropy at 1 bar and 3981 K is off by more than 100
    J/(kg K)."""
    no_term = overlay.TWOSTATE | {'c0': np.array(0.0)}
    for p in (no_term, overlay.TWOSTATE):
        found = overlay.melt_state(np.array([1e5]), 1831.0, p)
        assert found['s'][0] == pytest.approx(3202.0077, abs=1e-6)
        assert found['u'][0] == pytest.approx(4.396970e6, abs=1e-3)
    assert found['rho'][0] == pytest.approx(2537.7, rel=1e-3)
    for P, T, _, s in _REFERENCE:
        assert overlay.melt_state(np.array([P]), T)['s'][0] == pytest.approx(s, abs=0.01)
    P, T, _, s = _REFERENCE[1]
    assert abs(overlay.melt_state(np.array([P]), T, no_term)['s'][0] - s) > 100.0


# The end of the liquid


@pytest.mark.physics_invariant
@pytest.mark.parametrize('V0', [13.0, 13.003, 13.006, 13.009, 30.0])
def test_state_without_a_dense_liquid_is_empty(V0):
    """A made melt without a thermal pressure follows the Vinet curve, whose tension limit is
    known: d/dy [y^-2 (1 - y) exp(eta (1 - y))] = 0 at y = [eta - 1 + sqrt((eta - 1)^2 + 8 eta)]
    / (2 eta). Just above this pressure the search gives the volume on the dense side of the
    limit, and just below it every column is empty. Wherever the limit lies between 2 nodes of the
    search, no volume is beyond it and none is lost at pressures 1.3e-6 above it and more. A
    pressure above that of the smallest volume of the search, 0.25 A^3, has no volume."""
    made = dict.fromkeys(overlay.TWOSTATE, 0.0)
    made |= {'V0': V0, 'K0': 20.0, 'Kp': 6.0, 'm': 0.6, 'D0': 1e4}
    eta = 1.5 * (made['Kp'] - 1.0)
    y = (eta - 1.0 + np.sqrt((eta - 1.0) ** 2 + 8.0 * eta)) / (2.0 * eta)
    limit = 3.0 * made['K0'] * y**-2 * (1.0 - y) * np.exp(eta * (1.0 - y))
    V = overlay._dense_volume(limit * np.array([0.5, 0.999, 1.001, 2.0]), 3000.0, made)
    assert np.isfinite(V).tolist() == [True, True, False, False]
    assert V[0] < V[1] < V0 * y**3
    above = np.r_[10.0 ** np.arange(-11.0, -3.0), 1.3e-6]
    near = overlay._dense_volume(limit * (1.0 - above), 3000.0, made)
    assert np.isfinite(near[above >= 1.3e-6]).all()
    assert np.nanmax(near) < V0 * y**3 * (1.0 + 1e-6)
    smallest = overlay._melt(np.array([0.2499, 0.2501]), 3000.0, made)[0]
    found = overlay._dense_volume(smallest, 3000.0, made)
    np.testing.assert_allclose(found, [np.nan, 0.2501], rtol=1e-6)
    empty = overlay.melt_state(1e9 * limit * np.array([0.999, 1.001]), 3000.0, made)
    assert np.isfinite(empty['rho'][0])
    assert all(np.isnan(empty[name][1]) for name in _COLUMNS)


@given(P=st.floats() | st.floats(1e5, 1e14), T=st.floats() | st.floats(900.0, 1e5))
@example(P=1e5, T=0.0)
@example(P=1e5, T=-100.0)
@example(P=1e5, T=np.inf)
@example(P=3e10, T=4000.0)
def test_melt_state_takes_every_number(P, T):
    """Each pressure and temperature gives the 7 columns in the shape of the pressure, and no
    value at a temperature that is not above 0 and finite. In the range of the PALEOS tables one
    pressure, a list and an array give the same values."""
    in_tables = 1e5 <= P <= 1e14 and 900.0 <= T <= 1e5
    one = overlay.melt_state(P, T)
    for pressures in (P, [P], np.array([[P], [P]])):
        state = overlay.melt_state(pressures, T)
        for name in _COLUMNS:
            assert np.shape(state[name]) == np.shape(pressures)
            assert 0.0 < T < np.inf or np.isnan(state[name]).all()
            if in_tables:
                np.testing.assert_allclose(state[name], one[name], rtol=1e-6)


@pytest.mark.physics_invariant
def test_missing_states_of_a_table_are_empty_in_both_readers_and_counted(tmp_path, caplog):
    """A table that holds hot states at low pressure, where the melt has no dense liquid, gets no
    value there: every column of the export table and every grid of the structure table is NaN,
    the phase label is empty, and one log line gives the number and the place. States that the
    file does not hold stay empty too. The structure interpolates on writable arrays, as it does
    for the file: SciPy evaluates a read-only array on another path."""
    path = _table(tmp_path, skip=lambda lp, lt: lt > 4.05 and lp < 8.0)
    overlay.set_melt_heat('twostate')
    with caplog.at_level(logging.INFO, logger='fwl.zalmoxis.eos.melt_overlay'):
        table = eos_export.load_paleos_all_properties(path)
    P, T = 10.0 ** np.array([5.0, 7.0]), 10.0**4.0
    assert np.isnan(overlay.melt_state(P, T)['rho']).all()
    hole = np.isnan(table['rho'])
    lp, lt = np.meshgrid(_LOG_P, _LOG_T, indexing='ij')
    in_file = ~((lt > 4.05) & (lp < 8.0))
    lost = hole & in_file
    assert hole[~in_file].all() and lost[lt == 4.0].sum() > 5
    for name in _COLUMNS:
        np.testing.assert_array_equal(np.isnan(table[name]), hole, err_msg=name)
    np.testing.assert_array_equal(table['phase'] == 'liquid', ~hole)
    assert set(table['phase'][hole]) == {''}
    entry = _entry(path)
    for grid, j in _GRIDS.items():
        name = _COLUMNS[j - 2]
        np.testing.assert_array_equal(entry[grid], table[name], err_msg=name)
    assert all(entry[f'{c}_interp'].values.flags.writeable for c in ('density', 'nabla_ad'))
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1
    assert f'{lost.sum()} of {in_file.sum()} states' in lines[0]
    assert f'{10 ** lt[lost].min():.0f} to {10 ** lt[lost].max():.0f} K' in lines[0]


# The readers


def test_the_file_option_changes_no_value(tmp_path):
    """With 'paleos', the default, each column of the export table and each grid of the structure
    table has every bit of the text file, before and after a read with 'twostate', and no value
    where the file holds no state."""
    path = _table(tmp_path)
    raw = np.loadtxt(path, usecols=range(9))
    ip = np.searchsorted(_LOG_P - 0.05, np.log10(raw[:, 0])) - 1
    it = np.searchsorted(_LOG_T - 0.05, np.log10(raw[:, 1])) - 1
    tables, entries = [], []
    for option in (None, 'twostate', 'paleos'):
        if option:
            overlay.set_melt_heat(option)
        tables.append(eos_export.load_paleos_all_properties(path))
        entries.append(_entry(path))
    file = np.full((_LOG_P.size, _LOG_T.size, 9), np.nan)
    file[ip, it] = raw
    assert np.isnan(file[..., 2]).any()
    for n in (0, 2):
        for j, name in enumerate(_COLUMNS, start=2):
            np.testing.assert_array_equal(tables[n][name], file[..., j], err_msg=name)
        for name, j in _GRIDS.items():
            np.testing.assert_array_equal(entries[n][name], file[..., j], err_msg=name)
    assert np.nanmin(abs(tables[1]['cp'] / tables[0]['cp'] - 1.0)) > 1e-6
    assert entries[1]['density_grid'][0, 0] != entries[0]['density_grid'][0, 0]


@pytest.mark.physics_invariant
def test_all_readers_use_one_melt(tmp_path):
    """Between the nodes the structure solve, its JAX kernel and the export table give one density,
    and the first and the last one gradient, to 1e-12, for 'twostate' as for 'paleos'. The
    2 options differ, and the grid is calculated once for all readers."""
    jnp = pytest.importorskip('jax.numpy')
    from zalmoxis.jax_eos.bilinear import fast_bilinear_jax
    from zalmoxis.jax_eos.wrapper import _extract_sub_args

    path = _table(tmp_path)
    points = np.array([[5.03, 3.27], [9.47, 3.61], [10.55, 3.38], [11.72, 3.97]])
    material = {'melted_mantle': {'eos_file': path, 'format': 'paleos'}}
    overlay.twostate_grids.cache_clear()
    density = {}
    for option in overlay.MELT_HEAT_OPTIONS:
        overlay.set_melt_heat(option)
        cache = {}
        table = eos_export.load_paleos_all_properties(path)
        axes = np.array(table['unique_log_p']), np.array(table['unique_log_t'])
        want = [
            RegularGridInterpolator(axes, np.array(table[name]))(points)
            for name in ('rho', 'nabla_ad')
        ]
        states = 10.0**points
        rho = [
            seager.get_tabulated_eos(P, material, 'melted_mantle', T, cache) for P, T in states
        ]
        nabla = [
            tdep._get_paleos_nabla_ad(P, T, material, 'melted_mantle', cache) for P, T in states
        ]
        np.testing.assert_allclose(rho, want[0], rtol=1e-12)
        np.testing.assert_allclose(nabla, want[1], rtol=1e-12)
        a = _extract_sub_args(cache[path], 'melt')
        kernel = [
            float(
                fast_bilinear_jax(
                    lp,
                    lt,
                    jnp.asarray(a['melt_density_grid']),
                    jnp.asarray(a['melt_unique_log_p']),
                    jnp.asarray(a['melt_unique_log_t']),
                    a['melt_logp_min'],
                    a['melt_logt_min'],
                    a['melt_dlog_p'],
                    a['melt_dlog_t'],
                    a['melt_n_p'],
                    a['melt_n_t'],
                )
            )
            for lp, lt in points
        ]
        np.testing.assert_allclose(kernel, want[0], rtol=1e-12)
        density[option] = want[0]
    assert abs(density['twostate'] / density['paleos'] - 1.0).min() > 1e-3
    assert overlay.twostate_grids.cache_info().misses == 1


def test_a_new_option_replaces_the_tables_of_earlier_solves(tmp_path):
    """An interpolation cache that lives longer than one solve loses a table that was read with
    the other option, and keeps one that was read with the selected option."""
    path = _table(tmp_path)
    material = {'melted_mantle': {'eos_file': path, 'format': 'paleos'}}
    cache = {}
    seager.get_tabulated_eos(1e10, material, 'melted_mantle', 3000.0, cache)
    held = cache[path]
    interpolation.drop_changed_tables(cache)
    assert cache[path] is held
    overlay.set_melt_heat('twostate')
    interpolation.drop_changed_tables(cache)
    assert path not in cache
    new = seager.get_tabulated_eos(1e10, material, 'melted_mantle', 3000.0, cache)
    assert cache[path] is not held
    want = overlay.melt_state(10.0 ** _LOG_P[[50]], 10.0 ** _LOG_T[2])['rho'][0]
    assert cache[path]['density_grid'][50, 2] == pytest.approx(want, rel=1e-12)
    assert 2700.0 < new < 3500.0


def test_solid_and_iron_tables_are_read_as_they_are(tmp_path):
    """'twostate' changes only the MgSiO3 melt: a table without liquid states has the values of
    the file, and so have a unified table of iron and the liquid side table of an iron core,
    whose liquid is not MgSiO3."""
    solid = _table(tmp_path, 'solid.dat', change={0: 500.0}, label='solid-lpcen')
    irons = (
        _unified(tmp_path, ('solid-epsilon-hcp', 'liquid')),
        _table(tmp_path, 'iron-liquid.dat', change={0: 500.0}),
    )
    before = eos_export.load_paleos_all_properties(solid), _entry(solid)
    unified = [interpolation._ensure_unified_cache(iron, {}) for iron in irons]
    overlay.set_melt_heat('twostate')
    after = eos_export.load_paleos_all_properties(solid), _entry(solid)
    for name in _COLUMNS:
        np.testing.assert_array_equal(after[0][name], before[0][name], err_msg=name)
    for name in _GRIDS:
        np.testing.assert_array_equal(after[1][name], before[1][name], err_msg=name)
        for iron, entry in zip(irons, unified):
            np.testing.assert_array_equal(
                interpolation._ensure_unified_cache(iron, {})[name], entry[name], err_msg=name
            )


# The guard


@pytest.mark.parametrize('state', range(4))
@pytest.mark.parametrize('column', [2, 3], ids=['paleos', 'twostate'])
@pytest.mark.parametrize('change', [60.0, -11.0, np.nan])
def test_each_reference_state_stops_an_unknown_table(tmp_path, state, column, change):
    """A change of 60 or -11 J/(kg K) or a missing entropy at 1 of the 4 reference states stops
    both readers, for a table with the entropies of PALEOS and one with those of the new melt.
    The message names the table, the state and the option that reads the file."""
    path = _table(tmp_path, change={state: change}, column=column)
    overlay.set_melt_heat('twostate')
    for read in (eos_export.load_paleos_all_properties, _entry):
        with pytest.raises(StaleTableError, match="neither.*melt_heat = 'paleos'") as error:
            read(path)
        assert 'liquid.dat' in str(error.value)
    overlay.set_melt_heat('paleos')
    assert eos_export.load_paleos_all_properties(path)['rho'].size


def test_table_of_another_fit_is_refused(tmp_path):
    """A melt of the same free energy with other constants differs from the 'twostate' melt by 3,
    16, 3 and 4 J/(kg K) at the 4 reference states: 1 state outside the tolerance is enough."""
    path = _table(tmp_path, change={0: -2.9, 1: 15.9, 2: -2.6, 3: -4.2}, column=3)
    overlay.set_melt_heat('twostate')
    with pytest.raises(StaleTableError, match='neither'):
        eos_export.load_paleos_all_properties(path)
    path = _table(tmp_path, change={0: -2.9, 2: -2.6, 3: -4.2}, column=3)
    assert eos_export.load_paleos_all_properties(path)['s'].size


def test_table_that_holds_the_new_melt_is_read_as_it_is(tmp_path):
    """A table with the 4 entropies of the 'twostate' melt keeps the values of the file."""
    path = _table(tmp_path, column=3)
    file = eos_export.load_paleos_all_properties(path)
    overlay.set_melt_heat('twostate')
    table = eos_export.load_paleos_all_properties(path)
    for name in _COLUMNS:
        np.testing.assert_array_equal(table[name], file[name], err_msg=name)
    np.testing.assert_array_equal(_entry(path)['density_grid'], file['rho'])


@pytest.mark.parametrize(
    'log_p, log_t',
    [(0.0, 0.0017), (0.0017, 0.0), (0.0, -0.0026)],
    ids=['warmer nodes', 'higher pressures', 'colder nodes'],
)
def test_reference_state_that_is_no_node_is_refused(log_p, log_t):
    """A grid whose nodes miss the reference states, as the temperatures of PALEOS v1 do by 0.0017
    to 0.0026 in log10, is refused, although its nearest entropies agree. The check uses no
    neighbour node and no interpolation."""
    s = np.full((_LOG_P.size, _LOG_T.size), 4000.0)
    for P, T, s_file, _ in _REFERENCE:
        s[np.argmin(abs(_LOG_P - np.log10(P))), np.argmin(abs(_LOG_T - np.log10(T)))] = s_file
    overlay.set_melt_heat('twostate')
    grids = overlay.melt_grids(_LOG_P, _LOG_T, s, ['', 'liquid', 'out-of-range'], 'x')
    assert grids is not None and np.isfinite(grids['rho'][:, 0]).all()
    assert not any(grid.flags.writeable for grid in grids.values())
    with pytest.raises(StaleTableError, match='x: .*nan'):
        overlay.melt_grids(_LOG_P + log_p, _LOG_T + log_t, s, ['liquid'], 'x')


# A unified table


def test_unified_silicate_table_is_refused_in_the_structure(tmp_path):
    """The unified MgSiO3 table holds the melting curve of the PALEOS melt, so a structure solve
    with 'twostate' stops on it, from the text and from the binary cache, also when an
    earlier solve holds the table or when it takes the place of the liquid table."""
    path, cache = _unified(tmp_path), {}
    interpolation._ensure_unified_cache(path, cache)
    overlay.set_melt_heat('twostate')
    interpolation.drop_changed_tables(cache)
    assert Path(interpolation.cache_path_for(path)).is_file()
    with pytest.raises(StaleTableError, match='unified.dat.*PALEOS-2phase:MgSiO3'):
        interpolation._ensure_unified_cache(path, cache)
    Path(interpolation.cache_path_for(path)).unlink()
    interpolation._TABLES.clear()
    with pytest.raises(StaleTableError, match='unified.dat.*PALEOS-2phase:MgSiO3'):
        interpolation._ensure_unified_cache(path, {})
    with pytest.raises(StaleTableError, match='unified.dat.*PALEOS-2phase:MgSiO3'):
        _entry(path)
    overlay.set_melt_heat('paleos')
    assert interpolation._ensure_unified_cache(path, {})['type'] == 'paleos_unified'
    assert _entry(path)['type'] == 'paleos'


def _solidus(P):
    """A solidus of 2200 K."""
    return np.full_like(np.asarray(P, float), 2200.0)


def _liquidus(P):
    """A liquidus of 2400 K."""
    return np.full_like(np.asarray(P, float), 2400.0)


def _entropy(path):
    """The entropy of a table as the exports read it, over log10 P and log10 T."""
    table = eos_export.load_paleos_all_properties(path)
    return RegularGridInterpolator((_LOG_P, _LOG_T), np.array(table['s']))


_CURVES = _solidus, _liquidus
_EXPORTS = {
    'phase boundaries': lambda f, **kw: eos_export.generate_spider_phase_boundaries(
        _solidus, _liquidus, f, P_range=(1e9, 1e11), n_P=30, **kw
    ),
    'P-S tables': lambda f, **kw: eos_export.generate_spider_eos_tables(
        f, _solidus, _liquidus, P_range=(1e9, 1e11), n_P=5, n_S=12, **kw
    ),
    'surface entropy': lambda f, **kw: eos_export.compute_surface_entropy(
        f, 2500.0, 1e9, _solidus, _liquidus, **kw
    ),
    'adiabat': lambda f, **kw: eos_export.compute_entropy_adiabat(
        f, 2500.0, 1e9, 1e11, 5, _solidus, _liquidus, **kw
    ),
}


# (P [Pa], T [K], entropy) of melt states that each export gives
_MELT_STATES = {
    'phase boundaries': lambda r: (r['P_Pa'], np.full(30, 2400.0), r['S_liquidus']),
    'P-S tables': lambda r: (
        r['P_Pa'],
        r['melt']['temperature'][6],
        np.full_like(r['P_Pa'], r['S_melt'][6]),
    ),
    'surface entropy': lambda r: ([1e9], [2500.0], [r['S_target']]),
    'adiabat': lambda r: (r['P'], r['T'], r['S_profile']),
}


@pytest.mark.parametrize('name', _EXPORTS)
def test_export_reads_the_melt_from_the_2_phase_tables_only(tmp_path, name):
    """With 'twostate' an export from the unified table alone, with 1 phase table or in the place
    of a phase table stops, and from the 2 phase tables it gives the entropy of the calculated
    melt. With 'paleos' all 6 calls give the melt of the file. The solid table has other
    entropies, so no export takes the melt from it."""
    path = _unified(tmp_path)
    solid = _table(tmp_path, 'solid.dat', label='solid-lpcen', shift=-400.0)
    pair = {'solid_eos_file': solid, 'liquid_eos_file': _table(tmp_path)}
    alone = ({key: file} for key, file in pair.items())
    refused = ({}, *alone, pair | {'liquid_eos_file': path}, pair | {'solid_eos_file': path})

    def check(files, entropy):
        P, T, s = map(np.asarray, _MELT_STATES[name](_EXPORTS[name](path, **files)))
        assert T.size and (T > 2300.0).all()
        states = np.log10(np.column_stack([P, T]))
        # an export holds a curve at its running maximum in pressure, and the adiabat is level
        np.testing.assert_allclose(s, np.maximum.accumulate(entropy(states)), rtol=2e-3)
        return states

    file = _entropy(pair['liquid_eos_file'])
    for files in (pair, *refused):
        check(files, file)
    overlay.set_melt_heat('twostate')
    for files in refused:
        with pytest.raises(StaleTableError, match='unified.dat.*2-phase'):
            _EXPORTS[name](path, **files)
    calculated = _entropy(pair['liquid_eos_file'])
    states = check(pair, calculated)
    assert abs(file(states) / calculated(states) - 1.0).max() > 0.02


@pytest.mark.physics_invariant
def test_exact_liquidus_follows_the_calculated_melt(tmp_path):
    """The entropy of the calculated melt falls with pressure at 2400 K. The exact liquidus follows
    it at each pressure, and the flat one stays at the value of the lowest pressure."""
    solid = _table(tmp_path, 'solid.dat', label='solid-lpcen', shift=-900.0)
    files = {'solid_eos_file': solid, 'liquid_eos_file': _table(tmp_path)}
    overlay.set_melt_heat('twostate')
    entropy = _entropy(files['liquid_eos_file'])
    for form in eos_export.LIQUIDUS_CURVES:
        out = _EXPORTS['phase boundaries'](solid, **files, liquidus_curve=form)
        want = entropy((np.log10(out['P_Pa']), np.log10(2400.0)))
        assert (np.diff(want) < 0.0).all() and want[0] - want[-1] > 100.0
        want = want if form == 'exact' else want[0]
        np.testing.assert_allclose(out['S_liquidus'], want, rtol=1e-9, err_msg=form)


def test_exports_where_the_calculated_melt_has_no_dense_liquid(tmp_path):
    """On a liquidus of 5300 K the calculated melt has no dense liquid at low pressure, where the
    file holds a state. The flat curve starts above these pressures, the exact one stops with
    their number and writes nothing, and the P-T tables hold the fill value of a missing state.
    With 'paleos' no pressure is lost."""
    solid = _table(tmp_path, 'solid.dat', label='solid-lpcen', shift=-900.0)
    files = {
        'solid_eos_file': solid,
        'liquid_eos_file': _table(tmp_path, skip=lambda lp, lt: False),
    }
    grid = {'P_range': (1e7, 1e10), 'n_P': 31}

    def hot(P):
        return np.full_like(np.asarray(P, float), 5300.0)

    def curves(form, out=None):
        return eos_export.generate_spider_phase_boundaries(
            _solidus, hot, solid, **grid, **files, output_dir=out, liquidus_curve=form
        )

    def pt_density():
        eos_export.generate_aragog_pt_tables_2phase(**files, **grid, n_T=9, output_dir=tmp_path)
        return np.loadtxt(tmp_path / 'density_melt.dat').T

    P = curves('exact')['P_Pa']
    assert P.size == 31 and pt_density()[2].min() > 2000.0
    overlay.set_melt_heat('twostate')
    entropy = _entropy(files['liquid_eos_file'])
    lost = np.isnan(entropy((np.log10(P), np.log10(5300.0))))
    assert 0 < lost.sum() < 31
    np.testing.assert_allclose(curves('flat')['P_Pa'], P[~lost])
    with pytest.raises(ValueError, match=rf'{lost.sum()} of 31 have none, first at P = 1e\+07'):
        curves('exact', tmp_path / 'exact')
    assert not (tmp_path / 'exact').exists()
    P, T, rho = pt_density()
    log_t = np.clip(np.log10(T), _LOG_T[0], _LOG_T[-1])  # the ends are off at round-off
    lost = np.isnan(entropy((np.log10(P), log_t)))
    assert 0 < lost.sum() < lost.size
    np.testing.assert_array_equal(rho == consistency.PT_FILL, lost)


def test_other_exports_refuse_the_unified_table(tmp_path):
    """Without both melting curves the entropy functions read the unified table at every state,
    also when the 2 phase tables are given, so 'twostate' stops them, and it stops a unified table
    in the place of a phase table that no state reads. It also stops the P-T tables of the unified
    file, and those of 2 files when the unified table is one of them. The P-T tables of 2 phase
    files hold the entropy of each phase."""
    path = _unified(tmp_path)
    pair = {
        'solid_eos_file': _table(tmp_path, 'solid.dat', label='solid-lpcen', shift=-400.0),
        'liquid_eos_file': _table(tmp_path),
    }
    grid = {'P_range': (5e10, 1e11), 'n_P': 4, 'n_T': 4}
    two_files = eos_export.generate_aragog_pt_tables_2phase
    overlay.set_melt_heat('twostate')
    two_files(**pair, **grid, output_dir=tmp_path)
    for name, eos_file in zip(('solid', 'melt'), pair.values()):
        P, T, s = np.loadtxt(tmp_path / f'entropy_{name}.dat', skiprows=1).T
        log_t = np.clip(np.log10(T), _LOG_T[0], _LOG_T[-1])  # the ends are off at round-off
        want = _entropy(eos_file)(np.column_stack([np.log10(P), log_t]))
        np.testing.assert_allclose(s, want, rtol=1e-6, err_msg=name)
    solid, liquid = pair.values()

    def refuses(func, *args, **kwargs):
        with pytest.raises(StaleTableError, match=r'unified\.dat'):
            func(*args, **kwargs)

    start = path, 2500.0, 1e9
    surface, adiabat = eos_export.compute_surface_entropy, eos_export.compute_entropy_adiabat
    refuses(surface, *start, **pair)
    refuses(surface, *start, _solidus, **pair)
    refuses(adiabat, *start, 1e11, 5, **pair)
    refuses(adiabat, *start, 1e11, 5, liquidus_func=_liquidus, **pair)
    refuses(eos_export.generate_aragog_pt_tables, path, **grid)
    refuses(two_files, solid, path, **grid)
    refuses(two_files, path, liquid, **grid)
    tables = eos_export.generate_spider_eos_tables
    for unread in (pair | {'solid_eos_file': path}, pair | {'liquid_eos_file': path}):
        refuses(surface, solid, 2000.0, 1e9, **unread)
        refuses(adiabat, solid, 2000.0, 1e9, 1e11, 5, **unread)
        refuses(tables, solid, *_CURVES, P_range=(1e13, 2e13), n_P=5, n_S=12, **unread)


@pytest.mark.parametrize('curves', [(5000.0, 6000.0), (np.nan, np.nan)])
def test_state_that_is_no_melt_reads_the_solid_table(tmp_path, curves):
    """Below the solidus, or without a melting curve, 'twostate' takes the entropy of the solid
    table, as the structure does, also where the unified table holds melt, and an error names
    the 3 tables. With 'paleos' that entropy is the one of the unified table."""
    path = _unified(tmp_path)
    solid = _table(tmp_path, 'solid.dat', {2: -400.0}, label='solid-lpcen')
    pair = {'solid_eos_file': solid, 'liquid_eos_file': _table(tmp_path)}
    P, T, s, _ = _REFERENCE[2]
    functions = [lambda P, T=T: T for T in curves]
    for option, want in (('paleos', s), ('twostate', s - 400.0)):
        overlay.set_melt_heat(option)
        surface = eos_export.compute_surface_entropy(path, T, P, *functions, **pair)
        adiabat = eos_export.compute_entropy_adiabat(path, T, P, 1.2 * P, 2, *functions, **pair)
        assert surface['S_target'] == pytest.approx(want, abs=1e-3)
        assert adiabat['S_target'] == pytest.approx(want, abs=1e-3)
    files = r'NaN.*unified\.dat.*solid\.dat.*liquid\.dat'
    with pytest.raises(ValueError, match=r'1\.00e\+05 Pa, T=8000\.0 K.*' + files):
        eos_export.compute_surface_entropy(path, 8000.0, 1e5, *functions, **pair)
    with pytest.raises(ValueError, match=r'T=900\.0 K.*' + files):
        eos_export.compute_entropy_adiabat(path, 900.0, P, 2 * P, 2, *functions, **pair)


# The accepted structure


@pytest.mark.parametrize('T', [0.0, -1.0, np.nan, np.inf])
def test_temperature_that_is_no_number_above_0_is_outside_a_table(tmp_path, T):
    """A temperature that no table can hold is outside, also at a pressure without a valid
    band, and a state of the table is inside."""
    entry = _entry(_table(tmp_path))
    no_band = entry | {
        key: np.full_like(entry[key], np.nan) for key in ('logt_valid_min', 'logt_valid_max')
    }
    assert not interpolation.outside_table([1e10], [3000.0], entry).any()
    assert interpolation.outside_table([1e10], [T], entry).all()
    assert interpolation.outside_table([1e10], [T], no_band).all()


def test_state_beside_the_temperatures_or_in_a_hole_is_outside_a_table(tmp_path):
    """A temperature beyond the first or last node of a full table is outside, although the read
    at the last node gives a density, and so is a state beside an empty node between 2 states."""
    entry = _entry(_table(tmp_path, 'full.dat', skip=lambda lp, lt: False))
    T = 10.0 ** (_LOG_T[[0, 0, -1, -1]] + [-0.01, 0.01, -0.01, 0.01])
    outside = interpolation.outside_table(np.full(4, 1e10), T, entry)
    assert outside.tolist() == [True, False, False, True]
    hole = _table(tmp_path, 'hole.dat', skip=lambda lp, lt: (lp, lt) == (10.0, 3.6))
    T = 10.0 ** np.array([3.45, 3.55, 3.65, 3.75])
    outside = interpolation.outside_table(np.full(4, 1e10), T, _entry(hole))
    assert outside.tolist() == [False, True, True, False]


def test_iron_node_outside_its_side_table_is_found(tmp_path):
    """A node at 10000 K and 1 bar, which the table does not hold, is outside for a core mixture
    with an iron side table, and is not checked for the unified iron table."""
    side, unified = core_profile.IRON_SIDES[-1], 'PALEOS:iron'
    files = dict.fromkeys((side, unified), {'eos_file': _table(tmp_path)})
    for names, want in (((side, unified), [False, True]), ((unified,), [False, False])):
        mixture = LayerMixture(list(names), [1.0 / len(names)] * len(names))
        found = core_profile.outside_side_tables([1e10, 1e5], [3e3, 1e4], mixture, files, {})
        assert found.tolist() == want


def _check_nodes(
    liquid,
    T,
    P=(1e11, 1e10, 1e5),
    mantle='PALEOS-2phase:MgSiO3',
    ice=False,
    curves=_CURVES,
    P_surface=1e5,
):
    """Run the checks of an accepted result on a profile with one core node at 6000 K and 3
    nodes above it, of which the last is in an ice layer with ``ice``."""
    result = {
        'converged': True,
        'pressure': np.array([3e11, *P]),
        'temperature': np.array([6000.0, *T]),
        'mass_enclosed': np.array([0.0, 1.0, 2.0, 3.0]),
        'cmb_mass': 1.0,
        'core_mantle_mass': 3.0,
    }
    layers = {'core': 'PALEOS:iron', 'mantle': mantle} | (
        {'ice_layer': 'PALEOS:H2O'} if ice else {}
    )
    material = {
        'PALEOS-2phase:MgSiO3': {'melted_mantle': {'eos_file': liquid, 'format': 'paleos'}}
    }
    config = {
        'target_surface_pressure': P_surface,
        'planet_mass': 6e24,
        'layer_eos_config': layers,
    }
    solver._check_accepted(result, {}, config, material, curves, None, None)


@pytest.mark.physics_invariant
def test_accepted_mantle_node_without_a_melt_stops_the_solve(tmp_path, monkeypatch):
    """With 'twostate' an accepted structure with a melt node outside the valid states of the
    liquid table, here 10000 K at 1 bar, breaks an invariant, because its density is the one of a
    neighbour. Only mantle nodes of this EOS above the solidus, also partly molten ones, with a
    finite liquidus read the liquid table: a padded node at the surface pressure of the config,
    and a pressure below the table at its lowest one. 'paleos' has no such check. The other
    invariants, which need a solved planet, are off."""
    monkeypatch.setattr(solver, 'check_accepted', lambda *args: None)
    path = _table(tmp_path)
    hot = (5000.0, 3000.0, 10000.0)
    _check_nodes(path, hot)
    overlay.set_melt_heat('twostate')
    _check_nodes(path, (5000.0, 3000.0, 2500.0))
    _check_nodes(path, (5000.0, 3000.0, 2500.0), P=(1e11, 1e10, 0.0))
    _check_nodes(path, (5000.0, 3000.0, 2500.0), P=(1e11, 1e10, 1e3))
    _check_nodes('no file', (300.0, 300.0, 300.0))
    _check_nodes(path, hot, ice=True)
    _check_nodes(path, hot, curves=(_solidus, lambda P: np.nan))
    _check_nodes(path, hot, curves=(lambda P: 1e4, lambda P: 2e4))
    _check_nodes(path, hot, P=(1e11, 1e10, 0.0), P_surface=1e10)
    _check_nodes(path, hot, mantle='Seager2007:MgSiO3', curves=None)
    mix = 'Seager2007:MgSiO3:1.0+PALEOS-2phase:MgSiO3:0.0'
    _check_nodes(path, hot, mantle=mix, curves=None)
    partly_molten = (_solidus, lambda P: 2e4)
    for P_top, curves in ((1e5, _CURVES), (0.0, _CURVES), (1e5, partly_molten)):
        with pytest.raises(
            StructureInvariantError, match='has 1 mantle.*node 3, 1e.05 Pa and 10000 K'
        ):
            _check_nodes(path, hot, P=(1e11, 1e10, P_top), curves=curves)
    with pytest.raises(StructureInvariantError, match='has 2 mantle.*node 2, 1e.06 Pa'):
        _check_nodes(path, (5000.0, 1e4, 1e4), P=(1e11, 1e6, 1e5))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('column, value', [('cp', 1.0), ('cv', -1.0), ('alpha', -1e-9)])
def test_calculated_state_that_breaks_a_bound_stops_the_reader(monkeypatch, column, value):
    """A heat capacity cp below cv, a negative cv or a negative expansivity of 1 calculated state
    raises an error with the state, which the readers pass on; no table is made."""
    exact = overlay.melt_state

    def broken(P, T):
        state = exact(P, T)
        state[column][1] = value
        return state

    axes = np.array([10.0, 10.1]), np.array([3.4])
    grid = [axis.tobytes() for axis in (*axes, np.ones((2, 1), bool))]
    assert overlay.twostate_grids(*grid)['cp'].shape == (2, 1)
    overlay.twostate_grids.cache_clear()
    monkeypatch.setattr(overlay, 'melt_state', broken)
    with pytest.raises(overlay.MeltStateError, match='1 states.*1.259e.10 Pa and 2512 K'):
        overlay.twostate_grids(*grid)
    assert issubclass(overlay.MeltStateError, StaleTableError)
    assert overlay.twostate_grids.cache_info().currsize == 0
