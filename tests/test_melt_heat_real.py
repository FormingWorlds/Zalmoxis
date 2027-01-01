"""The calculated MgSiO3 melt against simulations, calorimetry, shock data and the real tables."""

from __future__ import annotations

import hashlib
import http.client
import io
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.constants import R
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq, least_squares

from tests._plot_checks import assert_text_clear, legend_below
from tests.test_brg_entropy_real import _read
from tests.test_eos_export_melt_window_real import _tables
from zalmoxis.eos import consistency
from zalmoxis.eos import melt_overlay as melt
from zalmoxis.eos.interpolation import load_paleos_table, read_table_columns
from zalmoxis.eos_export import generate_spider_eos_tables, load_paleos_all_properties
from zalmoxis.melting_curves import derive_solidus_from_liquidus, get_melting_curve_function

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

_M = 0.100387  # molar mass of MgSiO3 in PALEOS [kg/mol]
_R_ATOM = 5.0 * R / _M  # R per atom [J/(kg K)]
_COLUMNS = ('rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad')
# Every number of this file on a liquidus belongs to this curve.
_LIQUIDUS = 'PALEOS-liquidus'
_liquidus = get_melting_curve_function(_LIQUIDUS)
_SAMPLE = Path(__file__).parent / 'validation/data/mgsio3_melt_second_script.npz'

# Table 1 of Luo and Deng (2025), units of melt.TWOSTATE, without a 2-level term.
_LUO = {
    'V0': 14.352,
    'K0': 13.53,
    'Kp': 6.767,
    'E0': -6.399,
    'g0': 0.158,
    'gp': -1.710,
    'b0': 1.763,
    'b1': 0.982,
    'b2': 2.11,
    'b3': 0.37,
    'b4': 1.9,
    'm': 0.6,
    'c0': 0.0,
    'xc': 0.0,
    'D0': 1e4,
    'xd': 0.0,
}
_CONSTANTS = {'twostate': melt.TWOSTATE, 'paleos': _LUO}


@pytest.fixture(scope='module')
def melts():
    """The PALEOS liquid table as Zalmoxis reads it with each option."""
    tables = {}
    try:
        for option in melt.MELT_HEAT_OPTIONS:
            melt.set_melt_heat(option)
            tables[option] = load_paleos_all_properties(_tables()['liquid'])
    finally:
        melt.set_melt_heat('paleos')
    return tables


def _at(table, name, P, T):
    """Bilinear value in log P, log T of column ``name`` at P [Pa] and T [K]."""
    axes = table['unique_log_p'], table['unique_log_t']
    return RegularGridInterpolator(axes, table[name])((np.log10(P), np.log10(T)))


# Case: the simulated states
_FIGSHARE = 'https://ndownloader.figshare.com/files/54001970'
_SHA256 = 'a4997dd24dbe7d48b34204276ee958067f7d6991b958602bb66dbb41f1ff761b'
_XML = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


@pytest.fixture(scope='module')
def simulated():
    """The 60 simulated states of Luo and Deng (2025), as arrays V [A^3 per atom], T [K],
    P [GPa] and E [eV per atom]: sheet 'Figure 1' of Data_summary.xlsx, read from Figshare."""
    try:
        with urllib.request.urlopen(_FIGSHARE, timeout=60) as reply:
            data = reply.read()
    except (OSError, http.client.HTTPException) as err:
        pytest.skip(f'the simulated states of Luo and Deng (2025) did not download: {err}')
    if not data.startswith(b'PK'):
        pytest.skip('the simulated states of Luo and Deng (2025): Figshare sent no xlsx file')
    assert hashlib.sha256(data).hexdigest() == _SHA256
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        strings = ElementTree.fromstring(book.read('xl/sharedStrings.xml'))
        sheet = ElementTree.fromstring(book.read('xl/worksheets/sheet1.xml'))
    names = [''.join(t.text or '' for t in s.iter(f'{_XML}t')) for s in strings]
    header, *rows = (
        [float(v.text) for v in row.iter(f'{_XML}v')] for row in sheet.iter(f'{_XML}row')
    )
    columns = dict(zip((names[int(k)] for k in header), np.array(rows).T, strict=True))
    wanted = ('V [ang3/atom]', 'T [K]', 'P [GPa]', 'E [eV/atom]')
    states = [columns[name] for name in wanted]
    assert states[0].shape == (60,)
    return states


def _misfit(states, p):
    """Energy misfit [meV per atom] and relative density misfit of the constants ``p``: the
    melt minus the simulation, the density at the pressure of the simulation."""
    V, T, P, E = states
    V_melt = np.array([melt._dense_volume(np.array([x]), t, p)[0] for x, t in zip(P, T)])
    return 1e3 * (melt._melt(V, T, p)[2] - E), V / V_melt - 1.0


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _draw_ranges(ax, T, groups, **style):
    """Draw a bar from the lowest to the highest value of each group at its temperature [K]."""
    ax.vlines(T, [x.min() for x in groups], [x.max() for x in groups], lw=4, **style)


def _temperature_axis(ax, isotherms):
    """Logarithmic temperature axis [K] with a tick at 3 of the 7 isotherms."""
    ax.set_xscale('log')
    shown = isotherms[[0, 2, 6]]
    ax.set_xticks(shown, [f'{t:.0f}' for t in shown])
    ax.set_xticks([], minor=True)
    ax.set_xlabel('Temperature [K]')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_energy_and_pressure_of_the_60_simulated_states(simulated, melts, validation_plot):
    """The energies of the 60 simulated states agree with the melt within 20 meV per atom (rms)
    in total and 30 meV on each of the 7 isotherms, and the densities above 1 GPa within 1 %.

    The constants are a fit to these states, so the test checks the code and the quality of the
    fit. Without the 2-level term the energy misfit is above 100 meV. The PALEOS table holds the
    published constants, which the density of the table shows.

    Reference: Luo and Deng 2025, https://doi.org/10.1029/2024JE008678, Fig. 1; data at
    https://doi.org/10.6084/m9.figshare.26543653.v3. See ``docs/Validation/melt_heat.md``.
    """
    V, T, P, _ = simulated
    misfit = {name: _misfit(simulated, p) for name, p in _CONSTANTS.items()}
    energy, density = misfit['twostate']
    isotherms = np.unique(T)
    assert isotherms.size == 7
    assert P.max() == pytest.approx(1161.0, abs=1.0)  # highest simulated pressure [GPa]
    assert T.min() == pytest.approx(melt.COLDEST_SIMULATED_T)
    assert _rms(energy) < 20.0
    for t in isotherms:
        assert _rms(energy[T == t]) < 30.0, t
    assert _rms(density[P > 1.0]) < 0.01
    assert _rms(_misfit(simulated, melt.TWOSTATE | {'c0': 0.0})[0]) > 100.0

    old = melts['paleos']
    held = np.isfinite(old['rho'][:, 150])
    P_node, T_node = 10.0 ** old['unique_log_p'][held], 10.0 ** old['unique_log_t'][150]
    published = melt.melt_state(P_node, T_node, _LUO)['rho']
    np.testing.assert_allclose(published, old['rho'][held, 150], rtol=1e-5)

    def figure():
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(8.0, 4.8))
        ink = plt.rcParams['text.color']
        for i, option in enumerate(melt.MELT_HEAT_OPTIONS):
            groups = [misfit[option][0][T == t] for t in isotherms]
            label = f'option {option!r}'
            left.plot(isotherms, [_rms(x) for x in groups], 'os'[i], color=f'C{i}', label=label)
            _draw_ranges(right, isotherms * (0.96 + 0.08 * i), groups, color=f'C{i}')
        left.axhline(30.0, color=ink, ls='--', lw=1, label='limit of an isotherm')
        right.axhline(0.0, color=ink, lw=0.8)
        left.set_ylim(0.0, 160.0)
        left.set_ylabel('Energy misfit, rms [meV/atom]')
        right.set_ylabel('Energy misfit, range [meV/atom]')
        _temperature_axis(left, isotherms)
        _temperature_axis(right, isotherms)
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_simulated_energy')


def _fit(states, cp, cp_error):
    """Constants of the free energy, m = 0.6 fixed, that fit simulated ``states``.

    The errors are 20 meV in energy, and 0.5 GPa and 1 % in pressure. The 1 bar volume of Lange
    (1997), as Wolf and Bower (2018) give it, counts with 0.15 GPa, and the heat capacity at
    1 bar and 1831 K with ``cp`` +- ``cp_error`` [R per atom]. A last residual keeps the dense
    liquid at 1 bar up to 5300 K.
    """
    V, T, P, E = states
    names = [n for n in melt.TWOSTATE if n != 'm']
    start = np.array([melt.TWOSTATE[n] for n in names])
    T_bar = np.array([1673.0, 1831.0, 2100.0])
    V_bar = 12.80 * np.exp(84e-6 * (T_bar - 1673.0))

    def residuals(x):
        p = dict(zip(names, x * start)) | {'m': 0.6}
        P_fit, _, E_fit, *_ = melt._melt(V, T, p)
        P_fit_bar, _, _, cv, dP_dT = melt._melt(V_bar, T_bar, p)
        K = melt._bulk_modulus(V_bar, T_bar, p)
        cp_fit = (cv + T_bar * V_bar * dP_dT**2 / K / melt._GPA) / melt._KB
        P_hot = melt._melt(np.linspace(11.0, 34.0, 240), 5300.0, p)[0]
        end = np.argmax(np.diff(P_hot) >= 0.0)
        return np.concatenate(
            [
                (E_fit - E) / 0.02,
                (P_fit - P) / np.hypot(0.5, 0.01 * P),
                P_fit_bar / 0.15,
                [(cp_fit[1] - cp) / cp_error, max(0.0, P_hot[end]) / 0.02],
            ]
        )

    # central differences: with forward ones the plotted misfits depend on the CPU
    x = least_squares(residuals, np.ones(len(names)), '3-point', x_scale='jac', max_nfev=250).x
    return dict(zip(names, x * start)) | {'m': 0.6}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_calorimetry_predicts_the_cold_isotherms(simulated, validation_plot):
    """A fit without the isotherms of 2200 and 3000 K, but with the heat capacity of Lange and
    Navrotsky (1992) at 1 bar, predicts the energies on both within 20 meV per atom (mean).

    The 4.32 R per atom of Stebbins et al. (1984) gives -20.4 meV at 2200 K, and its error of
    0.18 R is 21 meV there. With the 4.61 R that De Koker and Stixrude (2009, Table 5) list the
    fit misses both by more than 20 meV. A fit to all states gives the constants of the code back
    within 0.1 %.

    Reference: Luo and Deng 2025, https://doi.org/10.1029/2024JE008678; Lange and Navrotsky
    1992, https://doi.org/10.1007/BF00310746; Stebbins et al. 1984, Table 7,
    https://doi.org/10.1007/BF00381840; De Koker and Stixrude 2009,
    https://doi.org/10.1111/j.1365-246X.2009.04142.x. See ``docs/Validation/melt_heat.md``.
    """
    V, T, *_ = simulated
    assert _fit(simulated, 4.4, 0.2) == pytest.approx(melt.TWOSTATE, rel=1e-3)

    warm = T > 3000.0
    assert [np.sum(T == t) for t in (2200.0, 3000.0)] == [4, 6] and warm.sum() == 50
    lange, stebbins, dekoker = (
        _misfit(simulated, _fit([x[warm] for x in simulated], cp, 0.02))[0]
        for cp in (4.25, 4.32, 4.61)
    )
    for t in (2200.0, 3000.0):
        assert abs(lange[T == t].mean()) < 20.0 < abs(dekoker[T == t].mean()), t
    means = [stebbins[T == t].mean() for t in (2200.0, 3000.0)]
    assert means == pytest.approx([-20.4, -7.6], abs=0.2)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ink = plt.rcParams['text.color']
        isotherms = np.unique(T)
        cold = isotherms <= 3000.0
        for k, color, name in ((cold, 'C1', 'predicted'), (~cold, 'C0', 'in the fit')):
            groups = [lange[T == t] for t in isotherms[k]]
            _draw_ranges(ax, isotherms[k], groups, color=color, alpha=0.5)
            means = [x.mean() for x in groups]
            ax.plot(isotherms[k], means, 'o', color=color, label=f'mean and range, {name}')
        ax.axhline(0.0, color=ink, lw=0.8)
        for limit in (-20.0, 20.0):
            label = 'limit of the mean' if limit > 0 else None
            ax.axhline(limit, color=ink, ls='--', lw=1, label=label)
        ax.set_ylabel('Energy misfit [meV/atom]')
        _temperature_axis(ax, isotherms)
        legend_below(fig, ncol=2)
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_cold_isotherms')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_heat_capacity_at_1_bar_against_calorimetry(melts, validation_plot):
    """The isobaric heat capacity of the melt at 1 bar and 1831 K is 4.0 to 4.6 R per atom, near
    the values from calorimetry; the melt of the PALEOS file is above 6 R.

    Reference: sums of oxide values in J/(mol K). Stebbins et al. 1984, Table 7,
    https://doi.org/10.1007/BF00381840: SiO2 80.0 +- 0.9 and MgO 99.7 +- 7.3, or 4.32 +- 0.18 R.
    Lange and Navrotsky 1992, Table 4, https://doi.org/10.1007/BF00310746: 176.8, or 4.25 R.
    See ``docs/Validation/melt_heat.md``.
    """
    cp = {option: _at(t, 'cp', 1e5, 1831.0) / _R_ATOM for option, t in melts.items()}
    assert 4.0 < cp['twostate'] < 4.6
    assert cp['paleos'] > 6.0

    def figure():
        import matplotlib.pyplot as plt

        T = np.linspace(1700.0, 4300.0, 80)
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ink = plt.rcParams['text.color']
        for i, option in enumerate(melt.MELT_HEAT_OPTIONS):
            y = _at(melts[option], 'cp', 1e5, T) / _R_ATOM
            ax.plot(T, y, color=f'C{i}', label=f'option {option!r}')
        stebbins, error, lange = np.array([80.0 + 99.7, np.hypot(0.9, 7.3), 176.8]) / (5.0 * R)
        ax.errorbar(
            1773.0, stebbins, error, fmt='s', color=ink, ms=5, label='Stebbins et al. (1984)'
        )
        ax.plot(1895.0, lange, 'D', color=ink, mfc='none', label='Lange & Navrotsky (1992)')
        ax.set_ylim(3.5, 8.0)
        ax.set_xlabel('Temperature [K]')
        ax.set_ylabel(r'$c_p$ at 1 bar [$R$/atom]')
        legend_below(fig)
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_capacity_1_bar')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_density_at_1_bar(melts):
    """The melt at 1 bar and 1773 K has the measured density of 2582 kg/m^3 within 2 %.

    Reference: 38.88 cm^3/mol, Lange 1997, as De Koker and Stixrude 2009, Table 5, give it,
    https://doi.org/10.1111/j.1365-246X.2009.04142.x. See ``docs/Validation/melt_heat.md``.
    """
    measured = _M / 38.88e-6
    assert measured == pytest.approx(2582.0, abs=0.5)
    rho = _at(melts['twostate'], 'rho', 1e5, 1773.0)
    assert rho == pytest.approx(measured, rel=0.02)
    # a volume per formula unit in place of one per atom is wrong by a factor of 5
    assert abs(rho / 5.0 / measured - 1.0) > 0.5


# (P [GPa], entropy of melting [R per atom], error or None)
_STIXRUDE = ((25.0, 1.45), (60.0, 1.48), (135.0, 1.44))
# (P [GPa], T [K], density of the solid and of the melt [g/cm^3]) on the melting curve
_DE_KOKER = (
    (50, 3910, 4.43, 4.10),
    (75, 4450, 4.68, 4.45),
    (125, 5010, 5.15, 5.0),
    (150, 5190, 5.35, 5.23),
)
# (phase, P [GPa], T [K], entropy of melting [R per atom], error)
_DENG = (
    ('brg', 20, 2875, 0.95, 0.04),
    ('brg', 40, 4000, 1.33, 0.04),
    ('brg', 75, 5000, 1.46, 0.04),
    ('brg', 120, 5750, 1.38, 0.04),
    ('brg', 140, 6050, 1.20, 0.04),
    ('brg', 160, 6250, 1.11, 0.04),
    ('ppv', 120, 5600, 1.49, 0.27),
    ('ppv', 140, 5950, 1.45, 0.25),
    ('ppv', 160, 6200, 1.41, 0.24),
    ('ppv', 180, 6450, 1.37, 0.23),
    ('ppv', 200, 6750, 1.33, 0.23),
)


def _clapeyron(a, b):
    """Mean pressure [GPa] and entropy of melting [R per atom] between 2 states of
    ``_DE_KOKER``: the mean volume of melting over dT/dP of the melting curve."""
    dv = np.mean([1.0 / x[3] - 1.0 / x[2] for x in (a, b)]) * 1e-3  # m^3/kg
    return 0.5 * (a[0] + b[0]), dv * (b[0] - a[0]) * 1e9 / (b[1] - a[1]) / _R_ATOM


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_entropy_of_melting_against_3_groups(melts, validation_plot):
    """The entropy of melting of bridgmanite on the curve ``_LIQUIDUS``, with the solid as Zalmoxis
    reads it, agrees with 2 groups of simulations within 0.3 R per atom; the melt of the PALEOS
    file differs by more at each point.

    The values of Deng et al. (2023), a third group, are lower by 0.1 to 0.5 R at their own
    pressures and temperatures; the plot shows them and the test sets no limit. The slope of
    ``_LIQUIDUS`` asks for more: at 25 GPa the calculated melt is 36 % below its
    Clausius-Clapeyron value, and at 135 GPa 8 %. The Gibbs energy of the melt is above that of
    the solid at 25 GPa and falls below it near 1710 GPa.

    Reference: Stixrude and Karki 2005, the equations of state of Figs. 2 and 3 along the
    melting curve of Eq. 3, https://doi.org/10.1126/science.1116952; De Koker and Stixrude 2009,
    Table 12, with the Clausius-Clapeyron relation,
    https://doi.org/10.1111/j.1365-246X.2009.04142.x; Deng et al. 2023, Table I,
    https://doi.org/10.1103/PhysRevB.107.064103.
    See ``docs/Validation/melt_heat.md``.
    """
    solid = load_paleos_all_properties(_tables()['solid'])

    def of_melting(option, P):
        T = float(_liquidus(P * 1e9))
        s_solid = _read(solid, solid['s'], 'brg', P * 1e9, T)
        return (float(_at(melts[option], 's', P * 1e9, T)) - s_solid) / _R_ATOM

    def on_the_liquidus(P, phase='brg'):
        """Entropy of melting [R per atom] by the Clausius-Clapeyron relation on
        ``_LIQUIDUS``, and Gibbs energy of the calculated melt above that of the solid [J/kg]."""
        P, T = P * 1e9, float(_liquidus(P * 1e9))
        slope = (_liquidus(1.001 * P) - _liquidus(0.999 * P)) / (0.002 * P)
        u, s, v = (float(_at(melts['twostate'], k, P, T)) for k in ('u', 's', 'rho'))
        u_s, s_s, v_s = (_read(solid, solid[k], phase, P, T) for k in ('u', 's', 'rho'))
        v, v_s = 1.0 / v, 1.0 / v_s
        return (v - v_s) / slope / _R_ATOM, u - u_s - T * (s - s_s) + P * (v - v_s)

    de_koker = [_clapeyron(*_DE_KOKER[:2]), _clapeyron(*_DE_KOKER[2:])]
    np.testing.assert_allclose([x[1] for x in de_koker], [1.63, 1.70], atol=0.005)
    for P, reference in (*_STIXRUDE, *de_koker):
        assert abs(of_melting('twostate', P) - reference) < 0.3, P
        assert of_melting('paleos', P) - reference > 0.3, P
    for P, missing in ((25.0, 0.36), (135.0, 0.08)):
        below = 1.0 - of_melting('twostate', P) / on_the_liquidus(P)[0]
        assert below == pytest.approx(missing, abs=0.02), P
    assert on_the_liquidus(25.0)[1] == pytest.approx(1.83e6, abs=0.02e6)
    assert on_the_liquidus(1700.0, 'ppv')[1] > 0.0 > on_the_liquidus(1720.0, 'ppv')[1]

    def figure():
        import matplotlib.pyplot as plt

        P = np.arange(14.0, 150.0, 8.0)
        fig, ax = plt.subplots(figsize=(6.5, 5.0))
        ink = plt.rcParams['text.color']
        for i, option in enumerate(melt.MELT_HEAT_OPTIONS):
            y = [of_melting(option, x) for x in P]
            ax.plot(P, y, color=f'C{i}', label=f'option {option!r}')
        y = [on_the_liquidus(x)[0] for x in P]
        ax.plot(P, y, '--', color=ink, lw=1, label=f'slope of {_LIQUIDUS}')
        ax.errorbar(*np.transpose(_STIXRUDE), 0.3, fmt='s', color='C2', label='Stixrude 2005')
        ax.errorbar(*np.transpose(de_koker), 0.3, fmt='D', color='C3', label='De Koker 2009')
        for phase, fill in (('brg', ink), ('ppv', 'none')):
            _, x, _, y, error = zip(*(r for r in _DENG if r[0] == phase))
            ax.errorbar(x, y, error, fmt='o', color=ink, mfc=fill, label=f'Deng 2023, {phase}')
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'Entropy of melting [$R$/atom]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_entropy_of_melting')


# Start of a shock: density [g/cm^3], Mosenfelder et al. (2009), Table 2 (mean of the shots below)
# and for bridgmanite Fei et al. (2021), Methods; energy [J/kg] above the melt at 1 bar and 1816 K,
# Wolf and Bower (2018), App. E, and for the last 2 with Table 3 of Mosenfelder et al. (2009).
_ENSTATITE = -0.550 * melt._PER_KG
_START = {
    'glass': (2.737, -0.463 * melt._PER_KG),
    'enstatite': (3.199, _ENSTATITE),
    'porous enstatite': (3.040, _ENSTATITE),
    'oxide mix': (1.565, _ENSTATITE + 2192455.0 - 1952455.0),
    'bridgmanite': (4.103, _ENSTATITE + 1.10e6),
}
# (start, P [GPa], density [g/cm^3], its error, T [K] or nan) of the shocked melt
_MOSENFELDER = (
    ('glass', 101.6, 4.67, 0.03, np.nan),
    ('glass', 107.0, 4.92, 0.10, 5050),
    ('glass', 110.0, 4.94, 0.07, np.nan),
    ('glass', 116.4, 4.88, 0.05, 5580),
    ('glass', 121.0, 4.97, 0.08, 5940),
    ('glass', 135.5, 4.90, 0.03, np.nan),
    ('glass', 160.0, 5.12, 0.05, np.nan),
    ('enstatite', 174.0, 5.68, 0.05, np.nan),
    ('enstatite', 195.5, 5.79, 0.03, np.nan),
    ('enstatite', 204.3, 5.76, 0.09, np.nan),
    ('porous enstatite', 230.0, 5.85, 0.06, np.nan),
    ('oxide mix', 33.9, 3.641, 0.036, np.nan),
    ('oxide mix', 40.5, 3.733, 0.037, np.nan),
)
_FEI = (
    ('bridgmanite', 715, 7.76, 0.08, np.nan),
    ('bridgmanite', 856, 8.07, 0.07, np.nan),
    ('bridgmanite', 909, 8.19, 0.07, np.nan),
    ('bridgmanite', 1207, 8.68, 0.18, np.nan),
    ('bridgmanite', 1254, 8.87, 0.23, np.nan),
)


def _shock(p, start, P):
    """Density [g/cm^3] and temperature [K] of the melt shocked to P [GPa] from ``start``, by the
    Hugoniot relation E - E_start = P (1 / rho_start - 1 / rho) / 2."""
    rho_start, E_start = _START[start]

    def state(T, P=P):
        with np.errstate(invalid='ignore'):  # there is no dense melt at each T
            V = melt._dense_volume(np.array([P]), T, p)
            return melt._M_ATOM / V[0] * 1e27, melt._melt(V, T, p)[2][0] * melt._PER_KG

    E_melt = state(1816.0, 1e-4)[1]

    def excess(T):
        rho, E = state(T)
        return E - E_melt - E_start - 0.5 * P * 1e6 * (1.0 / rho_start - 1.0 / rho)

    grid = np.geomspace(1800.0, 45000.0, 28)
    values = np.array([excess(T) for T in grid])
    k = np.flatnonzero((values[:-1] < 0.0) & (values[1:] >= 0.0))[0]
    T = brentq(excess, grid[k], grid[k + 1], xtol=0.1)
    return state(T)[0], T


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_shock_states_of_the_melt(validation_plot):
    """The melt gives the density of bridgmanite shocked to 715 to 1254 GPa within the quoted
    uncertainty (rms) and that of 13 lower shock states not more than 5 % worse than the PALEOS
    melt does (rms); the shock temperature of the glass is nearer to the data.

    The sum hides 2 opposite changes: the 7 states of glass fit better than with the PALEOS melt,
    and the 3 of dense enstatite worse, 5.0 uncertainties against 3.3. The shock temperatures
    stay below the data by more than 500 K with both melts.

    Reference: Fei et al. 2021, https://doi.org/10.1038/s41467-021-21170-y; Mosenfelder et al.
    2009, Tables 2 and 3, https://doi.org/10.1029/2008JB005900.
    See ``docs/Validation/melt_heat.md``.
    """
    found = {
        option: np.array([_shock(p, start, P) for start, P, *_ in _FEI + _MOSENFELDER])
        for option, p in _CONSTANTS.items()
    }
    rho, error, T = np.array([row[2:] for row in _FEI + _MOSENFELDER], float).T
    misfit = {option: (x[:, 0] - rho) / error for option, x in found.items()}
    n = len(_FEI)
    assert _rms(misfit['twostate'][:n]) < 1.0
    assert _rms(misfit['twostate'][n:]) < 1.05 * _rms(misfit['paleos'][n:])
    start = np.array([row[0] for row in _FEI + _MOSENFELDER])
    pinned = {'bridgmanite': [0.57, 1.34], 'glass': [1.84, 2.97], 'enstatite': [4.97, 3.33]}
    for name, expected in pinned.items():
        rms = [_rms(misfit[option][start == name]) for option in ('twostate', 'paleos')]
        np.testing.assert_allclose(rms, expected, atol=0.02)
    measured = np.isfinite(T)
    too_cold = {o: np.mean(T[measured] - x[measured, 1]) for o, x in found.items()}
    assert 500.0 < too_cold['twostate'] < too_cold['paleos']

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.6))
        ink = plt.rcParams['text.color']
        for ax, title in zip(axes, ('bridgmanite', 'glass, enstatite', 'glass')):
            ax.set_title(title, fontweight='normal')
            ax.locator_params(nbins=3)
        data = (
            (axes[0], _FEI, 'bridgmanite', 'o', 'shock data', 700, 1270),
            (axes[1], _MOSENFELDER, 'enstatite', 's', 'enstatite data', 170, 208),
            (axes[1], _MOSENFELDER, 'glass', 'o', None, 95, 165),
        )
        for ax, states, name, mark, label, low, high in data:
            _, x, y, e, t = zip(*(r for r in states if r[0] == name))
            ax.errorbar(x, y, e, fmt=mark, ms=4, color=ink, label=label)
            P = np.linspace(low, high, 5)
            for i, option in enumerate(melt.MELT_HEAT_OPTIONS):
                curve = np.array([_shock(_CONSTANTS[option], name, q) for q in P])
                label = f'option {option!r}' if ax is axes[0] else None
                ax.plot(P, curve[:, 0], color=f'C{i}', label=label)
                if name == 'glass':
                    axes[2].plot(P, curve[:, 1], color=f'C{i}')
            if name == 'glass':
                axes[2].plot(x, t, 'o', ms=4, color=ink)
        axes[0].set_ylabel(r'Density [g cm$^{-3}$]')
        axes[2].set_ylabel('Temperature [K]')
        axes[1].set_xlabel('Pressure [GPa]')
        legend_below(fig, ncol=4)
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_shock')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_real_table_follows_one_free_energy(melts, validation_plot):
    """The 7 columns of the calculated melt on the nodes of the PALEOS table obey 6 identities
    of thermodynamics at every tested cell, with no sign broken.

    Reference: the Maxwell relations, the definitions of cp and alpha, cp - cv and the adiabatic
    gradient, as ``zalmoxis.eos.consistency`` tests them with central differences.
    See ``docs/Validation/melt_heat.md``.
    """
    table = melts['twostate']
    results = consistency.check(table, consistency.EPS_FLOOR)
    assert set(results) == set(consistency.IDENTITIES)
    for name, result in results.items():
        assert result['tested'].sum() > 150000, name
        assert not result['fail'].any(), name
    for name, result in consistency.signs(table, consistency.EPS_FLOOR).items():
        assert result['tested'].any() and not result['fail'].any(), name
    held = np.isfinite(table['rho'])
    assert (table['cp'][held] > table['cv'][held]).all() and (table['cv'][held] > 0).all()
    assert (table['alpha'][held] > 0).all()

    # a heat capacity wrong by 1e-5 breaks the identity of cp
    wrong = table | {'cp': table['cp'] * (1.0 + 1e-5)}
    assert consistency.check(wrong, consistency.EPS_FLOOR)['cp']['fail'].mean() > 0.3

    def figure():
        import matplotlib.pyplot as plt

        largest = np.fmax.reduce(
            [np.where(r['tested'], np.abs(r['rx']), np.nan) for r in results.values()]
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        colour = np.log10(np.maximum(largest.T, 1e-6))  # below: round-off, not equal on 2 CPUs
        P, T = table['unique_log_p'] - 9.0, 10.0 ** table['unique_log_t']
        image = ax.pcolormesh(P, T, colour, vmin=-8, vmax=-2, rasterized=True)
        ax.set_yscale('log')
        ax.set_xlabel(r'$\log_{10}$ pressure [GPa]')
        ax.set_ylabel('Temperature [K]')
        bar = fig.colorbar(image, ax=ax)
        bar.set_label(r'$\log_{10}$ largest residual, $\geq -6$')
        bar.ax.set_ylim(-6, -2)
        fig.tight_layout()
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_identities', kind='map')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_table_of_the_independent_script(melts, validation_plot):
    """The calculated melt agrees within 1e-6 (relative) in all 7 columns with a second script,
    which has its own code for the equations and brackets the volume, and holds the same 182,344
    of the 182,398 states of the PALEOS file.

    The 54 other states, all at 5329 K and below 0.031 GPa, have no dense liquid: the lowest
    pressure of the melt on this isotherm is above them, and that of the next colder one is below
    the table.

    Reference: ``tests/validation/data/mgsio3_melt_second_script.npz``, every 97th state.
    See ``docs/Validation/melt_heat.md``.
    """
    table, file = melts['twostate'], melts['paleos']
    with np.load(_SAMPLE) as sample:
        P, T, values = sample['P'], sample['T'], sample['values']
    ip = np.abs(table['unique_log_p'][:, None] - np.log10(P)).argmin(axis=0)
    it = np.abs(table['unique_log_t'][:, None] - np.log10(T)).argmin(axis=0)
    np.testing.assert_allclose(10.0 ** table['unique_log_p'][ip], P, rtol=1e-7)
    np.testing.assert_allclose(10.0 ** table['unique_log_t'][it], T, rtol=1e-7)
    for name, want in zip(_COLUMNS, values.T, strict=True):
        np.testing.assert_allclose(table[name][ip, it], want, rtol=1e-6, err_msg=name)

    held, kept = np.isfinite(file['rho']), np.isfinite(table['rho'])
    assert (held.sum(), kept.sum()) == (182398, 182344)
    lost_p, lost_t = np.nonzero(held & ~kept)
    assert np.unique(lost_t).size == 1
    P_lost = 10.0 ** file['unique_log_p'][lost_p] / 1e9
    T_lost = 10.0 ** file['unique_log_t'][lost_t[0]]
    assert T_lost == pytest.approx(5329.0, abs=1.0)

    def end(t):
        """Lowest pressure [GPa] of the dense melt at temperature ``t`` [K]."""
        P_V = melt._melt(
            np.exp(np.linspace(np.log(9.0), np.log(45.0), 4000)), t, melt.TWOSTATE
        )[0]
        return P_V[np.argmax(np.diff(P_V) >= 0.0)]

    assert P_lost.max() < end(T_lost) < 1.05 * P_lost.max()
    assert (
        end(10.0 ** file['unique_log_t'][lost_t[0] - 1]) < 10.0 ** file['unique_log_p'][0] / 1e9
    )

    def figure():
        import matplotlib.pyplot as plt

        t = np.linspace(5310.0, 7600.0, 40)
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ink = plt.rcParams['text.color']
        ax.plot(t, [end(x) for x in t], color='C1', label='end of the dense melt')
        edge = [10.0 ** file['unique_log_p'][c][0] / 1e9 for c in held.T if c.any()]
        T_edge = 10.0 ** file['unique_log_t'][held.any(axis=0)]
        shown = (T_edge > 5000.0) & (T_edge < 7600.0)
        ax.plot(T_edge[shown], np.array(edge)[shown], '.', color=ink, label='edge of the file')
        ax.plot([T_lost] * 2, P_lost[[0, -1]], color='C3', lw=3, label='states without a value')
        ax.set_yscale('log')
        ax.set_xlabel('Temperature [K]')
        ax.set_ylabel('Pressure [GPa]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_end_of_the_melt')


def test_the_file_option_reads_the_real_files_as_they_are(melts):
    """With the option ``'paleos'`` every value of the liquid table equals that of the file bit
    by bit, in the export and in the structure reader, with no value where the file has none;
    and the option ``'twostate'`` leaves the solid table alone."""
    paths = _tables()
    rows = read_table_columns(paths['liquid'], range(9))
    table = melts['paleos']
    ip = np.searchsorted(table['unique_log_p'], np.log10(rows[:, 0]))
    it = np.searchsorted(table['unique_log_t'], np.log10(rows[:, 1]))
    for k, name in enumerate(_COLUMNS, 2):
        np.testing.assert_array_equal(table[name][ip, it], rows[:, k], err_msg=name)
        assert np.isfinite(table[name]).sum() == np.isfinite(rows[:, k]).sum()
    entry = load_paleos_table(paths['liquid'])
    grids = {'density_grid': 'rho', 'nabla_ad_grid': 'nabla_ad', 's_grid': 's', 'cp_grid': 'cp'}
    for grid, name in grids.items():
        np.testing.assert_array_equal(entry[grid], table[name], err_msg=grid)
    solid = load_paleos_all_properties(paths['solid'])
    melt.set_melt_heat('twostate')
    again = load_paleos_all_properties(paths['solid'])
    for name in (*_COLUMNS, 'phase'):
        np.testing.assert_array_equal(solid[name], again[name], err_msg=name)


def _read_ps(folder, name):
    """Pressures [Pa], entropies [J/(kg K)] and values in SI of a written P-S table."""
    with open(folder / name) as f:
        head = [f.readline().lstrip('#').split() for _ in range(5)]
    return np.loadtxt(folder / name).T * np.array(head[4], float)[:, None]


@pytest.mark.physics_invariant
def test_exact_liquidus_reads_back_the_melting_curve(melts):
    """The P-S table of the calculated melt gives the curve ``_LIQUIDUS`` back within 1 K at the
    exact liquidus, at each pressure of a table up to 350 GPa. The written entropy is the one of
    this melt, in the lower mantle more than 300 J/(kg K) below that of the PALEOS melt. At the
    flat liquidus the table is more than 100 K too hot at 350 GPa, because the entropy on the
    liquidus has its maximum between 135 and 145 GPa."""
    paths, P_range = _tables(), (1e5, 350e9)
    files = {'solid_eos_file': paths['solid'], 'liquid_eos_file': paths['liquid']}
    curves = derive_solidus_from_liquidus(_liquidus, 0.8), _liquidus
    melt.set_melt_heat('twostate')
    error = {}
    for form in ('flat', 'exact'):
        out = generate_spider_eos_tables(
            paths['solid'], *curves, P_range, 350, 280, None, **files, liquidus_curve=form
        )
        P, T = out['P_Pa'], out['melt']['temperature']
        at_curve = [np.interp(s, out['S_melt'], t) for s, t in zip(out['S_curve']['melt'], T.T)]
        error[form] = at_curve - _liquidus(P)
    s = {option: _at(melts[option], 's', P, _liquidus(P)) for option in melts}
    np.testing.assert_allclose(out['S_curve']['melt'], s['twostate'], rtol=1e-4)
    assert (s['paleos'] - s['twostate'])[P > 25e9].min() > 300.0
    assert np.abs(error['exact']).max() < 1.0
    assert error['flat'][-1] > 100.0
    P = np.linspace(100e9, 200e9, 401)
    peak = P[np.argmax(_at(melts['twostate'], 's', P, _liquidus(P)))]
    assert 135e9 < peak < 145e9


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_ps_tables_read_back(tmp_path, melts, validation_plot):
    """The P-S tables of the calculated melt give the P-T table back at every valid cell: the
    entropy at (P, T(P, S)) within 0.01 J/(kg K), density and heat capacity within 0.01 %.

    At the written states the PALEOS melt has another entropy, by more than 100 J/(kg K) in the
    median, so an export that ignores the option fails.

    Reference: the inversion S(P, T(P, S)) = S. See ``docs/Validation/melt_heat.md``.
    """
    paths = _tables()
    solidus = derive_solidus_from_liquidus(_liquidus, 0.8)
    melt.set_melt_heat('twostate')
    generate_spider_eos_tables(
        paths['solid'],
        solidus,
        _liquidus,
        P_range=(1e5, 1700e9),
        n_P=160,
        n_S=80,
        output_dir=str(tmp_path),
        solid_eos_file=paths['solid'],
        liquid_eos_file=paths['liquid'],
    )
    P, S, T = _read_ps(tmp_path, 'temperature_melt.dat')
    valid = np.loadtxt(tmp_path / 'valid_mask_melt.dat').astype(bool).ravel()
    assert valid.shape == P.shape and valid.sum() > 4000
    at = np.maximum(P, 1e5 * (1 + 1e-9))[valid], T[valid]
    new, old = melts['twostate'], melts['paleos']
    np.testing.assert_allclose(_at(new, 's', *at), S[valid], rtol=0, atol=0.01)
    for name, file in (('rho', 'density_melt.dat'), ('cp', 'heat_capacity_melt.dat')):
        np.testing.assert_allclose(
            _read_ps(tmp_path, file)[2][valid], _at(new, name, *at), rtol=1e-4, err_msg=name
        )
    assert np.nanmedian(np.abs(_at(old, 's', *at) - S[valid])) > 100.0

    def figure():
        import matplotlib.pyplot as plt

        shape = (np.unique(S).size, np.unique(P).size)
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        grid = [x.reshape(shape) for x in (P / 1e9, S, np.where(valid, T, np.nan))]
        image = ax.pcolormesh(*grid, rasterized=True)
        ax.contour(*grid[:2], valid.reshape(shape), [0.5], colors=plt.rcParams['text.color'])
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'Entropy [J kg$^{-1}$ K$^{-1}$]')
        fig.colorbar(image, ax=ax).set_label('Temperature [K]')
        fig.tight_layout()
        return assert_text_clear(fig)

    validation_plot(figure, 'melt_heat_ps_table', kind='map')
