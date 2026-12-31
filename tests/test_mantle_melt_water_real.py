"""Water in the melt of the mantle on the PALEOS tables: entropy, heat of melting, P-S tables and
the structure solve."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

import zalmoxis.eos.mantle_melt_water as water
from tests._converged_solve import assert_finished
from tests._core_table_helpers import _key
from tests._plot_checks import assert_text_clear, legend_below
from tests.test_eos_export_melt_window_real import _tables
from tests.test_jax_temperature_arrays import _CONFIG, _INPUT_DIR
from tests.test_mantle_melting_curve_real import _reader
from zalmoxis import solver
from zalmoxis.config import (
    load_material_dictionaries,
    load_solidus_liquidus_functions,
    load_zalmoxis_config,
)
from zalmoxis.eos.mantle_melting_curve import set_mantle_melting_curve
from zalmoxis.eos.melt_overlay import melt_state, set_melt_heat
from zalmoxis.eos.paleos_overlay import set_brg_entropy
from zalmoxis.eos_export import (
    _build_interpolator,
    generate_spider_eos_tables,
    generate_spider_phase_boundaries,
    load_paleos_all_properties,
)
from zalmoxis.melting_curves import (
    derive_solidus_from_liquidus,
    equilibrium_liquidus,
    mantle_liquidus,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

_SOLIDUS = 0.8  # solidus temperature as a share of the liquidus temperature


@pytest.fixture(autouse=True)
def _wet_curve(monkeypatch):
    """The curve and the tables that water needs, and a limit of 36 wt% for the tests of the
    range: the tables must work beyond the limit of the option."""
    set_melt_heat('twostate')
    set_brg_entropy('debye893')
    set_mantle_melting_curve('equilibrium')
    monkeypatch.setattr(water, 'MAX_WT_PCT', 36.0)


def _entropy_and_heat(name):
    """Entropy and heat capacity [J/(kg K)] of the solid or the melt table, bilinear in log P and
    log T, as the code reads them for the selected water content."""
    table = load_paleos_all_properties(_tables()[name])
    axes = table['unique_log_p'], table['unique_log_t']
    s, cp = (_build_interpolator(*axes, table[column]) for column in ('s', 'cp'))

    def at(read):
        """``read`` as a function of P [Pa] and T [K] that returns their shape."""

        def value(P, T):
            nodes = np.stack(np.broadcast_arrays(np.log10(P), np.log10(T)), -1)
            return read(nodes).reshape(nodes.shape[:-1])

        return value

    return at(s), at(cp)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_entropy_of_melting_is_that_of_the_tables(validation_plot):
    """At 1,200 pressures from 1 bar to 1,700 GPa the entropy of melting of the code is within
    4.5 % of the melt minus the solid of the tables at the dry liquidus. The error of the curve is
    at most 6.5 K at 4 wt% and 10.8 K at 8 wt% below 400 GPa. A constant 400 J/(kg K), the value
    of Tenner et al. (2012, https://doi.org/10.1029/2011GC003942), is over 40 % off.

    Reference: the 2 tables of the mantle. See ``docs/Validation/mantle_melt_water.md``.
    """
    P = np.geomspace(1e5, 1.7e12, 1200)
    T = equilibrium_liquidus(P)
    (melt, _), (solid, _) = _entropy_and_heat('liquid'), _entropy_and_heat('solid')
    dS = melt(P, T) - solid(P, T)
    error = water.melting_entropy(P) / dS - 1.0
    assert np.abs(error).max() < 0.045
    np.testing.assert_allclose((error.min(), error.max()), (-0.034, 0.043), atol=0.001)
    assert np.abs(400.0 / dS - 1.0).max() > 0.40
    low = P < 400e9
    for wt_pct, limit in ((4.0, 6.5), (8.0, 10.8)):
        lam = water.dilution_entropy(wt_pct)
        off = T / (1.0 + lam / water.melting_entropy(P)) - T / (1.0 + lam / dS)
        assert np.abs(off[low]).max() < limit + 0.1

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        x = P[::15] / 1e9
        ax.plot(x, dS[::15], color='C1', label='tables')
        ink = {'color': plt.rcParams['text.color'], 'ls': '--'}
        ax.plot(x, water.melting_entropy(P[::15]), **ink, label='law of the code')
        ax.axhline(400.0, color='C2', ls=':', label='constant value')
        ax.set(xscale='log', ylim=(300.0, 800.0), xlabel='Pressure [GPa]')
        ax.minorticks_off()  # keeps the SVG small
        ax.set_ylabel(r'$\Delta S$ [J kg$^{-1}$ K$^{-1}$]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_entropy')


def _interval_heat(P, wt_pct):
    """Heat to take 1 kg from the solid at the solidus to the melt at the liquidus [J/kg]: that
    of the P-S tables, the mean temperature times the entropy step, and that of the enthalpies.

    The enthalpies come from the heat capacities and the step at the dry liquidus. An ideal
    mixture has no heat of mixing, so water changes them only by the lower temperatures.
    """
    water.set_mantle_melt_water(wt_pct)
    (s_melt, cp_melt), (s_solid, cp_solid) = (
        _entropy_and_heat(name) for name in ('liquid', 'solid')
    )
    T_dry, T_liq = equilibrium_liquidus(P), mantle_liquidus()(P)
    T_sol = _SOLIDUS * T_liq
    lam = water.dilution_entropy()
    tables, exact = [], []
    for p, t0, tl, ts in zip(P, T_dry, T_liq, T_sol):

        def heat(cp, end):
            T = np.linspace(t0, end, 20001)
            return cumulative_trapezoid(cp(p, T), T)[-1] if end != t0 else 0.0

        step = float(s_melt(p, tl) - s_solid(p, ts))
        tables.append(0.5 * (tl + ts) * step)
        fusion = t0 * float(s_melt(p, t0) - lam - s_solid(p, t0))
        exact.append(fusion + heat(cp_melt, tl) - heat(cp_solid, ts))
    return np.array(tables), np.array(exact)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_heat_of_melting_falls_as_the_enthalpies_do(validation_plot):
    """From 1 bar to 800 GPa water lowers the heat of the melting interval in the tables by the
    share that the enthalpies give: within 0.5 points to 4 wt%, 1 point at 8 wt% and 3.5 points
    at 24 wt%. Without the entropy of dilution in the melt the heat is 3 to 7 points too low at
    4 and 8 wt%, and with the wrong sign twice as much.

    Reference: the enthalpy of an ideal mixture is the sum of those of its parts, so the heat
    follows from the heat capacities of the dry tables. See
    ``docs/Validation/mantle_melt_water.md``.
    """
    P = np.array([1e-4, 5.0, 25.0, 60.0, 135.0, 300.0, 800.0]) * 1e9
    dry, dry_exact = _interval_heat(P, 0.0)
    np.testing.assert_allclose(dry[0] / 1e6, 1.205, atol=0.005)
    changes, lost = {}, {}
    contents = (1.0, 2.0, 4.0, 8.0, 16.0, 24.0)
    for wt_pct in contents:
        tables, exact = _interval_heat(P, wt_pct)
        change = 100.0 * (tables / dry - 1.0)
        due = 100.0 * (exact / dry_exact - 1.0)
        T_mean = 0.5 * (1.0 + _SOLIDUS) * mantle_liquidus()(P)
        without = change - 100.0 * T_mean * water.dilution_entropy() / dry
        changes[wt_pct], lost[wt_pct] = (change, due), without
        limit = 0.5 if wt_pct <= 4 else 1.0 if wt_pct <= 8 else 3.5
        assert np.abs(change - due).max() < limit, wt_pct
        assert (due < 0).all() and (np.diff(np.r_[0.0, due[0]]) < 0).all()
    for wt_pct in (4.0, 8.0):
        gap = changes[wt_pct][1] - lost[wt_pct]
        assert 2.5 < gap.min() and gap.max() < 7.8
        assert (gap > 2.0 * np.abs(changes[wt_pct][0] - changes[wt_pct][1])).all()

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), sharey=True)
        for ax, i in zip(axes, (0, 4)):
            first = ax is axes[0]
            x = np.r_[0.0, contents]
            due, change, without = (
                np.r_[0.0, [y[i] for y in series]]
                for series in (
                    [changes[w][1] for w in contents],
                    [changes[w][0] for w in contents],
                    [lost[w] for w in contents],
                )
            )
            ink = plt.rcParams['text.color']
            for y, style, label in (
                (due, {'color': 'C1'}, 'enthalpies'),
                (change, {'color': ink, 'marker': 'o', 'ls': 'none', 'ms': 5}, 'tables'),
                (without, {'color': 'C2', 'ls': '--'}, 'without entropy of dilution'),
            ):
                ax.plot(x, y, **style, label=label if first else None)
            ax.set_title('1 bar' if first else f'{P[i] / 1e9:.0f} GPa', fontweight='normal')
            ax.set_xlabel('Water in the melt [wt%]')
        axes[0].set_ylabel('Change of heat [%]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_heat')


def _build(folder):
    """Write the P-S tables of the selected curve to ``folder``; return the liquidus."""
    paths, liquidus = _tables(), mantle_liquidus()
    common = {
        'solidus_func': derive_solidus_from_liquidus(liquidus, _SOLIDUS),
        'liquidus_func': liquidus,
        'eos_file': paths['solid'],
        'P_range': (1e5, 350e9),
        'n_P': 300,
        'output_dir': str(folder),
        'solid_eos_file': paths['solid'],
        'liquid_eos_file': paths['liquid'],
        'liquidus_curve': 'exact',
    }
    generate_spider_phase_boundaries(**common)
    generate_spider_eos_tables(n_S=120, **common)
    return liquidus


def _curve(folder, name):
    """Pressure [Pa] and entropy [J/(kg K)] of a written phase boundary."""
    with open(folder / f'{name}_P-S.dat') as file:
        scale = [file.readline() for _ in range(5)][4].lstrip('#').split()
    return (np.loadtxt(folder / f'{name}_P-S.dat') * np.array(scale, float)).T


@pytest.mark.physics_invariant
def test_the_written_tables_hold_the_wet_curve(tmp_path):
    """For 0.01, 8 and 36 wt% the liquidus file holds the entropy of the melt at the wet curve
    plus that of dilution, within 0.1 J/(kg K) at each pressure, above that of the solidus.

    The dry file misses the check of 0.01 wt% by over 0.19 J/(kg K). 0 wt% before and after gives
    the same 14 files, byte for byte.
    """

    def expected(P, liquidus):
        s = [melt_state([p], float(liquidus(p)))['s'][0] for p in P]
        return np.array(s) + water.dilution_entropy()

    files, held = {}, {}
    for i, wt_pct in enumerate((0.0, 0.01, 8.0, 36.0, 0.0)):
        water.set_mantle_melt_water(wt_pct)
        folder = tmp_path / str(i)
        liquidus = _build(folder)
        P, S = _curve(folder, 'liquidus')
        some = np.unique(np.linspace(0, P.size - 1, 20).astype(int))
        assert np.abs(S[some] - expected(P[some], liquidus)).max() < 0.1
        assert (S > np.interp(P, *_curve(folder, 'solidus'))).all()
        if wt_pct == 0.01:
            dry = held[0][some] - expected(P[some], liquidus)
            assert np.abs(dry).min() > 0.19
        held[i], files[i] = S, {f.name: f.read_bytes() for f in folder.iterdir()}
    assert len(files[0]) == 14 and files[0] == files[4]
    assert all(
        files[0][name] != files[2][name] for name in ('liquidus_P-S.dat', 'solidus_P-S.dat')
    )


@pytest.mark.physics_invariant
def test_another_table_set_stops_a_wet_build(tmp_path, monkeypatch):
    """With an entropy of melting in the code that is 7 % off the tables, a wet build stops before
    it writes a file; the dry build does not read this number."""
    monkeypatch.setattr(water, '_DS_NODES', 1.07 * water._DS_NODES)
    water.set_mantle_melt_water(4.0)
    with pytest.raises(ValueError, match='entropy of melting'):
        _build(tmp_path)
    assert list(tmp_path.iterdir()) == []


def _planet(wt_pct, jax):
    """Radius [m], central and core-mantle boundary pressure [Pa] and central density [kg/m3] of
    1 Earth mass with a mantle from 4300 K at the core to 1900 K at the surface."""
    water.set_mantle_melt_water(wt_pct)
    cfg = load_zalmoxis_config(_CONFIG)
    cfg.update(rock_liquidus='PALEOS-liquidus', mushy_zone_factor=_SOLIDUS, use_jax=jax)
    cfg.update(relative_tolerance=1e-8, absolute_tolerance=1e-9)
    curves = load_solidus_liquidus_functions(
        cfg['layer_eos_config'], cfg['rock_solidus'], cfg['rock_liquidus'], _SOLIDUS
    )
    r = np.linspace(3.46e6, 6.6e6, 80)
    T = np.linspace(4300.0, 1900.0, 80)
    result = solver.main(
        cfg,
        load_material_dictionaries(),
        curves,
        _INPUT_DIR,
        temperature_function=lambda r_, p_: float(np.interp(r_, r, T)),
        temperature_arrays=(r, T),
    )
    assert_finished(result)
    return _key(result)


@pytest.mark.physics_invariant
def test_the_structure_follows_the_wet_curve_on_both_solvers():
    """At the same temperatures 4 wt% of water melts more of a mantle that lies between the 2
    curves, so the planet is 0.39 % larger. The JAX and the NumPy solve agree within 1e-4."""
    dry = _planet(0.0, jax=True)
    jax, numpy = (_planet(4.0, jax=jax) for jax in (True, False))
    assert jax == pytest.approx(numpy, rel=1e-4)
    assert jax[0] / dry[0] - 1.0 == pytest.approx(3.9e-3, abs=2e-4)
    assert jax[1] < dry[1]  # a larger planet of the same mass has a lower central pressure


def test_the_reader_of_the_other_tests_sees_the_dilution():
    """The melt table that is read for 8 wt% is 63.5 J/(kg K) above the dry one at each pressure
    and equal in density."""
    path = _tables()['liquid']
    P, T = np.geomspace(1e6, 1e12, 50), 1.1 * equilibrium_liquidus(np.geomspace(1e6, 1e12, 50))
    dry = _reader(load_paleos_all_properties(path))(P, T)
    water.set_mantle_melt_water(8.0)
    wet = _reader(load_paleos_all_properties(path))(P, T)
    np.testing.assert_allclose(wet[:, 2] - dry[:, 2], 63.5, atol=0.05)
    np.testing.assert_array_equal(wet[:, 0], dry[:, 0])
