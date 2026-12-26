"""The liquidus ``'equilibrium'`` against the PALEOS tables that it is made from."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

import zalmoxis.eos.mantle_melting_curve as option
from tests._plot_checks import assert_text_clear, legend_below
from tests.test_eos_export_melt_window_real import _tables
from tests.test_melt_heat_real import _read_ps
from zalmoxis.eos.melt_overlay import set_melt_heat
from zalmoxis.eos.paleos_overlay import set_brg_entropy
from zalmoxis.eos_export import (
    generate_spider_eos_tables,
    generate_spider_phase_boundaries,
    load_paleos_all_properties,
)
from zalmoxis.melting_curves import (
    derive_solidus_from_liquidus,
    equilibrium_liquidus,
    mantle_liquidus,
    paleos_liquidus,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

_CURVES = {'equilibrium': equilibrium_liquidus, 'paleos': paleos_liquidus}
_PYROXENE = ('solid-en', 'solid-hpcen', 'solid-lpcen')
_P_REF = 150e9  # Pa, where the curve is the one of Fei et al. (2021)
_JOINT = 21.6393084037e9  # Pa, where the slope of the curve changes
_P_CHECK = np.array([25.0, 40.0, 60.0, 80.0, 100.0, 135.0]) * 1e9


@pytest.fixture(autouse=True)
def _equilibrium():
    """Each test starts with the curve and the tables that belong to it."""
    set_melt_heat('twostate')
    set_brg_entropy('debye893')
    option.set_mantle_melting_curve('equilibrium')


@pytest.fixture(scope='module')
def tables():
    """The 2-phase tables: melt and solid with each option, as Zalmoxis reads them."""
    paths, found = _tables(), {}
    try:
        for melt in ('paleos', 'twostate'):
            set_melt_heat(melt)
            found[melt] = load_paleos_all_properties(paths['liquid'])
        for solid in ('paleos', 'debye893'):
            set_brg_entropy(solid)
            found[f'solid {solid}'] = load_paleos_all_properties(paths['solid'])
    finally:
        set_melt_heat('paleos')
        set_brg_entropy('debye893')
    return found


def _reader(table, phases=None):
    """Density, energy and entropy, bilinear in log P and log T; NaN next to other phases."""
    grid = np.stack([table[name] for name in ('rho', 'u', 's')], axis=-1).copy()
    if phases is not None:
        grid[~np.isin(table['phase'], phases)] = np.nan
    axes = table['unique_log_p'], table['unique_log_t']
    read = RegularGridInterpolator(axes, grid, bounds_error=False)
    return lambda P, T: read(np.stack(np.broadcast_arrays(np.log10(P), np.log10(T)), axis=-1))


def _melting(melt, solid, P, T):
    """Melt minus solid at P [Pa], T [K]: Gibbs energy [J/kg], volume [m^3/kg], entropy
    [J/(kg K)]."""
    (rho_m, u_m, s_m), (rho_s, u_s, s_s) = (np.moveaxis(f(P, T), -1, 0) for f in (melt, solid))
    dv, ds = 1.0 / rho_m - 1.0 / rho_s, s_m - s_s
    return u_m - u_s + P * dv - T * ds, dv, ds


def _equal_gibbs(melt, solid, P, T_ref=paleos_liquidus(_P_REF)):
    """Temperature [K] at each ``P`` [Pa] where the Gibbs energy of melting has its value at
    150 GPa and ``T_ref`` [K], and that value [J/kg]; the default is the law of Fei et al.
    (2021)."""
    zero = _melting(melt, solid, np.array(_P_REF), np.array(T_ref))[0]
    T = np.linspace(1500.0, 8200.0, 3000)
    found = []
    for p in P:
        excess = _melting(melt, solid, np.full(T.size, p), T)[0] - zero
        k = np.flatnonzero((excess[:-1] > 0) & (excess[1:] <= 0))[0]
        found.append(T[k] + (T[1] - T[0]) * excess[k] / (excess[k] - excess[k + 1]))
    return np.array(found), float(np.squeeze(zero))


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_curve_from_the_gibbs_energies(tables, validation_plot):
    """From 21.64 to 150 GPa the curve is within 1 K of the temperature at which the melt and
    bridgmanite of the tables have the Gibbs energy difference of 150 GPa, 2.2984 MJ/kg.

    With the melt of the files the temperature is 1271 K higher at 25 GPa, with their bridgmanite
    631 K and with both 1474 K, so a table without its option fails. The state at 150 GPa is a
    choice: 300 K colder or hotter there moves the temperature at 25 GPa by -437 or +405 K.

    Reference: equality of the Gibbs energies on a melting curve, solved here on the tables of
    Zenodo 25242964. See ``docs/Validation/mantle_melting_curve.md``.
    """
    melt = {name: _reader(tables[name]) for name in ('paleos', 'twostate')}
    solid = {
        name: _reader(tables[f'solid {name}'], ('solid-brg',))
        for name in ('paleos', 'debye893')
    }
    P = np.r_[np.linspace(_JOINT, 22.0e9, 41), np.linspace(22.1e9, 149.9e9, 200)]
    exact, zero = _equal_gibbs(melt['twostate'], solid['debye893'], P)
    assert zero == pytest.approx(2.2984e6, abs=100.0)
    error = equilibrium_liquidus(P) - exact
    assert np.abs(error).max() < 1.0
    assert np.abs(error).max() == pytest.approx(0.308, abs=0.003)
    at_25, options = np.array([25e9]), (melt['twostate'], solid['debye893'])
    for pair, shift in (
        (('paleos', 'debye893'), 1271.0),
        (('twostate', 'paleos'), 631.0),
        (('paleos', 'paleos'), 1474.0),
    ):
        wrong, _ = _equal_gibbs(melt[pair[0]], solid[pair[1]], at_25)
        assert wrong[0] - equilibrium_liquidus(25e9) == pytest.approx(shift, abs=2.0)
    for change, shift in ((-300.0, -437.0), (300.0, 405.0)):
        moved, _ = _equal_gibbs(*options, at_25, T_ref=paleos_liquidus(_P_REF) + change)
        assert moved[0] - equilibrium_liquidus(25e9) == pytest.approx(shift, abs=2.0)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ax.axhspan(-1.0, 1.0, color=plt.rcParams['text.color'], alpha=0.08, label='limit')
        ax.plot(P / 1e9, error, color='C1', label='curve of the code minus the tables')
        ax.set_ylim(-2.0, 2.0)
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel('Difference [K]')
        legend_below(fig)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melting_curve_gibbs')


def _heat_miss(curve, melt, solid, P):
    """Entropy of melting of the tables over the one that the slope of ``curve`` needs, minus 1
    (Clausius-Clapeyron, dT/dP = dv / ds)."""
    h = 0.25e9
    slope = (curve(P + h) - curve(P - h)) / (2.0 * h)
    _, dv, ds = _melting(melt, solid, P, curve(P))
    return ds * slope / dv - 1.0


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_slope_needs_the_heat_of_the_tables(tables, validation_plot):
    """At 25 to 135 GPa the heat of melting of the tables is the heat that the slope of the curve
    needs, within 2 %. With the default curve it is 8 to 36 % too small, and with the melt of
    the files 56 to 65 % too large. At 1 bar the tables ask for 133.2 K/GPa and the curve has a
    slope within 10 % of it; from 12 to 21.6 GPa no curve agrees. The slope of the tables,
    followed from 150 GPa down to 25 GPa, meets the curve; a volume of melting 10 % larger or
    smaller ends 403 K below or 370 K above it.

    Reference: the Clausius-Clapeyron relation. See ``docs/Validation/mantle_melting_curve.md``.
    """
    melt = {name: _reader(tables[name]) for name in ('paleos', 'twostate')}
    solid = _reader(tables['solid debye893'], ('solid-brg',))
    miss = {n: _heat_miss(f, melt['twostate'], solid, _P_CHECK) for n, f in _CURVES.items()}
    assert np.abs(miss['equilibrium']).max() < 0.02
    np.testing.assert_allclose(miss['paleos'][[0, -1]], (-0.357, -0.076), atol=0.005)
    P = np.array([25.0, 60.0, 100.0, 135.0]) * 1e9
    for name, heat in (
        ('paleos', (2.37, 3.22, 3.82, 4.18)),
        ('equilibrium', (1.52, 2.88, 3.72, 4.16)),
    ):
        T = _CURVES[name](P)
        found = 1e-6 * T * _melting(melt['twostate'], solid, P, T)[2]
        np.testing.assert_allclose(found, heat, atol=0.006)
    wrong = _heat_miss(equilibrium_liquidus, melt['paleos'], solid, _P_CHECK)
    assert 0.55 < wrong.min() and wrong.max() < 0.66

    for factor, shift in ((1.0, 0.0), (1.1, -403.0), (0.9, 370.0)):

        def slope_of_the_tables(P, T):
            _, dv, ds = _melting(melt['twostate'], solid, np.array(P), T[0])
            return [factor * float(np.squeeze(dv / ds))]

        T_ref = [paleos_liquidus(_P_REF)]
        end = solve_ivp(slope_of_the_tables, (_P_REF, 25e9), T_ref, rtol=1e-6, max_step=2e9)
        assert end.t[-1] == 25e9
        assert end.y[0, -1] - equilibrium_liquidus(25e9) == pytest.approx(shift, abs=2.0)

    bar = np.array([1e5])
    _, dv, ds = _melting(
        melt['twostate'], _reader(tables['solid debye893'], _PYROXENE), bar, np.array([1831.0])
    )
    need = float(dv[0] / ds[0]) * 1e9
    slope = (equilibrium_liquidus(0.02e9) - equilibrium_liquidus(1e5)) / 0.0199
    assert need == pytest.approx(133.2, abs=0.1) and slope == pytest.approx(need, rel=0.1)

    # Open: here the solid of the tables is bridgmanite, and nature has other phases.
    gap = _heat_miss(equilibrium_liquidus, melt['twostate'], solid, np.array([16e9]))
    assert gap[0] == pytest.approx(-0.73, abs=0.01)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        P = np.r_[np.linspace(12.5, 21.0, 12), np.linspace(22.2, 148.0, 50)]
        ax.axhline(0.0, color=plt.rcParams['text.color'], lw=0.8)
        for name, color, style in (('equilibrium', 'C1', '-'), ('paleos', 'C2', '--')):
            y = 100.0 * _heat_miss(_CURVES[name], melt['twostate'], solid, P * 1e9)
            for held in (P < 21.6, P > 21.6):
                label = f'{name!r}' if P[held][0] > 21.6 else None
                ax.plot(P[held], y[held], color=color, ls=style, label=label)
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel('Heat of the tables minus\nheat of the slope [%]')
        legend_below(fig)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melting_curve_heat')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_melt_entropy_along_the_curve(tables, validation_plot):
    """Above 1 GPa the entropy of the melt on the curve changes by less than 5 J/(kg K) in steps
    of 0.02 GPa and never falls below 150 GPa. A step of 200 K at 18 GPa would give over 100.
    The solidus entropy falls in 3 places: by 23 J/(kg K) at 8.3 GPa, by 35 at 12 GPa, where the
    solid of the table becomes bridgmanite, and by 15 at 147 GPa.

    Reference: a continuous curve in a smooth table has a continuous entropy. See
    ``docs/Validation/mantle_melting_curve.md``.
    """
    read = _reader(tables['twostate'])
    P = np.arange(1.0, 150.01, 0.02) * 1e9
    entropy = {name: read(P, f(P))[:, 2] for name, f in _CURVES.items()}
    steps = np.diff(entropy['equilibrium'])
    assert np.abs(steps).max() < 5.0 and steps.min() > 0.0
    broken = equilibrium_liquidus(P) + 200.0 * (P > 18e9)
    assert np.diff(read(P, broken)[:, 2]).max() > 100.0
    solid = _reader(tables['solid debye893'])
    S = solid(P, 0.8 * equilibrium_liquidus(P))[:, 2]
    below = np.maximum.accumulate(S) - S  # J/(kg K) below the largest value before it
    lowest = [
        P[near][below[near].argmax()]
        for near in ((P < 10e9), (P > 10e9) & (P < 50e9), P > 50e9)
    ]
    np.testing.assert_allclose(lowest, (8.32e9, 12.04e9, 146.78e9), atol=0.05e9)
    np.testing.assert_allclose(below[np.isin(P, lowest)], (23.5, 34.9, 15.4), atol=0.5)
    assert (below[(P < 8.0e9) | ((P > 17.4e9) & (P < 144.5e9))] == 0.0).all()

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4))
        x = np.r_[
            np.linspace(1.0, 11.0, 12), np.linspace(11.2, 14, 30), np.linspace(15, 150, 40)
        ]
        x = np.sort(np.r_[x, 21.6393])
        for name, color, style in (('equilibrium', 'C1', '-'), ('paleos', 'C2', '--')):
            T = _CURVES[name](x * 1e9)
            label = {'color': color, 'ls': style}
            axes[0].plot(x, read(x * 1e9, T)[:, 2], **label, label=f'{name!r}')
            axes[1].plot(x, solid(x * 1e9, 0.8 * T)[:, 2], **label)
        for ax, title in zip(axes, ('melt, liquidus', 'solid, solidus')):
            ax.set_title(title, fontweight='normal')
            ax.set_xlabel('Pressure [GPa]')
        axes[0].set_ylabel(r'Entropy [J kg$^{-1}$ K$^{-1}$]')
        legend_below(fig)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melting_curve_entropy')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_every_state_between_the_curves_is_in_the_tables(tables):
    """At 2,000 pressures from 1 bar to the end of the tables the melt table has a value from
    0.8 times the curve up to it, and so has the solid table: no read falls outside."""
    melt, solid = _reader(tables['twostate']), _reader(tables['solid debye893'])
    top = min(tables['twostate']['p_max'], tables['solid debye893']['p_max'])
    P = np.geomspace(1e5, top, 2000)
    for factor in np.linspace(0.8, 1.0, 9):
        T = factor * equilibrium_liquidus(P)
        assert np.isfinite(melt(P, T)).all() and np.isfinite(solid(P, T)).all()
    assert np.isnan(melt(P, 0.2 * equilibrium_liquidus(P))).any()  # the check can fail


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_ps_tables_hold_the_curve(tmp_path, validation_plot):
    """The P-S tables that SPIDER and Aragog read give the liquidus and the solidus back within
    5 K at each pressure and between them; the default curve is more than 700 K away at 25 GPa.
    The melt entropy stays above the solid entropy, so the melt fraction rises with entropy."""
    paths, liquidus = _tables(), mantle_liquidus()
    solidus = derive_solidus_from_liquidus(liquidus, 0.8)
    common = {
        'solidus_func': solidus,
        'liquidus_func': liquidus,
        'eos_file': paths['solid'],
        'P_range': (1e5, 350e9),
        'n_P': 1350,
        'output_dir': str(tmp_path),
        'solid_eos_file': paths['solid'],
        'liquid_eos_file': paths['liquid'],
        'liquidus_curve': 'exact',
    }
    generate_spider_phase_boundaries(**common)
    generate_spider_eos_tables(n_S=280, **common)
    boundary, miss = {}, {}
    for name, phase, factor in (('liquidus', 'melt', 1.0), ('solidus', 'solid', 0.8)):
        with open(tmp_path / f'{name}_P-S.dat') as file:
            scale = [file.readline() for _ in range(5)][4].lstrip('#').split()
        curve = np.loadtxt(tmp_path / f'{name}_P-S.dat') * np.array(scale, float)
        P, S, T = _read_ps(tmp_path, f'temperature_{phase}.dat')
        axes = np.unique(S), np.unique(P)
        read = RegularGridInterpolator(axes, T.reshape(axes[0].size, -1), bounds_error=False)
        # The interpolation has its largest error where the slope of the curve changes.
        x = np.unique(np.r_[axes[1][1:-1], np.geomspace(1.001e5, 349.9e9, 6000), _JOINT])
        entropy = np.interp(x, *curve.T)
        entropy = np.clip(entropy, axes[0][0], axes[0][-1])
        found = read((entropy, x))
        np.testing.assert_allclose(found, factor * equilibrium_liquidus(x), rtol=0, atol=5.0)
        miss[name] = found - factor * equilibrium_liquidus(x)
        far = np.abs(x - 25e9).argmin()
        assert paleos_liquidus(x[far]) - found[far] / factor > 700.0
        boundary[name] = np.interp(np.geomspace(1e5, 350e9, 2000), *curve.T)
    assert (boundary['liquidus'] - boundary['solidus']).min() > 600.0
    largest = [np.abs(miss[name]).max() for name in ('liquidus', 'solidus')]
    np.testing.assert_allclose(largest, (2.18, 1.49), atol=0.02)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        for bound, label in ((-5.0, 'limit'), (5.0, None)):
            ax.axhline(bound, color=plt.rcParams['text.color'], ls=':', lw=1.0, label=label)
        edges = np.linspace(0.0, 350e9, 141)
        for (name, y), color, style in zip(miss.items(), ('C1', 'C2'), ('-', '--')):
            # The largest miss of each 2.5 GPa, so that the drawn line hides none.
            bins = [(x > a) & (x <= b) for a, b in zip(edges[:-1], edges[1:])]
            worst = [y[k][np.abs(y[k]).argmax()] for k in bins]
            ax.plot(0.5e-9 * (edges[:-1] + edges[1:]), worst, color=color, ls=style, label=name)
        ax.set_ylim(-8.0, 8.0)
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel('Tables minus curve [K]')
        legend_below(fig)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melting_curve_ps_tables')
