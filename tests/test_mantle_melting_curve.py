"""The option ``mantle_melting_curve``: the law of each curve, the refusals and the readers."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.optimize import curve_fit

import zalmoxis.eos.mantle_melting_curve as option
from tests._plot_checks import assert_text_clear, legend_below
from zalmoxis import solver
from zalmoxis.config import load_solidus_liquidus_functions
from zalmoxis.eos.melt_overlay import set_melt_heat
from zalmoxis.eos.paleos_overlay import set_brg_entropy
from zalmoxis.eos_export import generate_spider_eos_tables, generate_spider_phase_boundaries
from zalmoxis.jax_eos import wrapper
from zalmoxis.melting_curves import (
    _EQ_JOINT_GPA,
    _EQ_LOW_A_GPA,
    _EQ_LOW_C,
    derive_solidus_from_liquidus,
    equilibrium_liquidus,
    get_melting_curve_function,
    mantle_liquidus,
    paleos_liquidus,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_TWO_PHASE = {'core': 'PALEOS:iron', 'mantle': 'PALEOS-2phase:MgSiO3'}
_CURVES = (equilibrium_liquidus, paleos_liquidus)
_JOINTS_GPA = (2.551686137257537, _EQ_JOINT_GPA)
_DATA = Path(__file__).parent / 'validation/data'


@pytest.fixture
def equilibrium():
    """The curve ``'equilibrium'`` with the melt and the bridgmanite that it needs."""
    set_melt_heat('twostate')
    set_brg_entropy('debye893')
    option.set_mantle_melting_curve('equilibrium')


def _joined(P):
    """A plausible wrong curve: the same low part, then the published laws of Deng et al. (2023,
    p. 7) to 124 GPa and of Fei et al. (2021, p. 5) above, joined without the tables."""
    p = np.asarray(P, float) / 1e9
    deng = 2875.0 * np.maximum((p - 20.0) / 8.11 + 1.0, 1e-9) ** (1.0 / 3.73)
    low = 1831.0 * (1.0 + p / _EQ_LOW_A_GPA) ** (1.0 / _EQ_LOW_C)
    return np.select([p < 18.0518, p < 124.098], [low, deng], 6000.0 * (p / 140.0) ** 0.26)


# The option


@given(value=st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text()))
@example(value=np.array('equilibrium'))
def test_an_unknown_value_is_refused_and_changes_nothing(value):
    """The default is ``'paleos'``. Any value but the 2 names, of any type, raises ValueError and
    keeps the selection."""
    assert option.get_mantle_melting_curve() == 'paleos'
    assert option.MANTLE_MELTING_CURVE_OPTIONS == ('paleos', 'equilibrium')
    if isinstance(value, str) and value in option.MANTLE_MELTING_CURVE_OPTIONS:
        return
    for before in ('equilibrium', 'paleos'):
        option.set_mantle_melting_curve(before)
        with pytest.raises(ValueError, match='mantle_melting_curve must be one of'):
            option.set_mantle_melting_curve(value)
        assert option.get_mantle_melting_curve() == before


@pytest.mark.parametrize('melt', ['paleos', 'twostate'])
@pytest.mark.parametrize('brg', ['paleos', 'debye893'])
@pytest.mark.parametrize('order', list(itertools.permutations(range(3))))
def test_equilibrium_needs_its_melt_and_its_bridgmanite(melt, brg, order):
    """``'equilibrium'`` is read with ``'twostate'`` and ``'debye893'`` only, in any order of
    the 3 calls; ``'paleos'`` is read with each of the 4 pairs."""
    calls = [
        lambda: set_melt_heat(melt),
        lambda: set_brg_entropy(brg),
        lambda: option.set_mantle_melting_curve('equilibrium'),
    ]
    for i in order:
        calls[i]()
    if (melt, brg) == ('twostate', 'debye893'):
        assert mantle_liquidus() is equilibrium_liquidus
        assert get_melting_curve_function('PALEOS-liquidus') is equilibrium_liquidus
    else:
        with pytest.raises(ValueError, match='melt_heat = .twostate. and brg_entropy = '):
            mantle_liquidus()
        with pytest.raises(
            ValueError, match=f'not melt_heat = {melt!r} and brg_entropy = {brg!r}'
        ):
            get_melting_curve_function('PALEOS-liquidus')
    option.set_mantle_melting_curve('paleos')
    assert mantle_liquidus() is paleos_liquidus
    assert get_melting_curve_function('PALEOS-liquidus') is paleos_liquidus


@pytest.mark.parametrize('factor', [0.7, 0.8, 1.0])
def test_the_solidus_follows_the_selected_liquidus(equilibrium, factor):
    """In the 2-phase mantle the solidus is the factor times the selected liquidus."""
    P = np.array([1e5, 5e9, 21.7e9, 60e9, 135e9, 400e9])
    solidus, liquidus = load_solidus_liquidus_functions(
        _TWO_PHASE, liquidus_id='PALEOS-liquidus', mushy_zone_factor=factor
    )
    assert liquidus is equilibrium_liquidus
    np.testing.assert_allclose(solidus(P), factor * equilibrium_liquidus(P), rtol=1e-14)
    assert np.abs(solidus(P) - factor * paleos_liquidus(P)).max() > 400.0 * factor


@pytest.mark.parametrize(
    ('mantle', 'liquidus'),
    [
        ('PALEOS:MgSiO3', 'PALEOS-liquidus'),
        ('PALEOS-2phase:MgSiO3', 'Stixrude14-liquidus'),
        ('WolfBower2018:MgSiO3', 'PALEOS-liquidus'),
        ('Seager2007:MgSiO3', 'PALEOS-liquidus'),
        ('PALEOS-2phase:MgSiO3:0.5+PALEOS:MgSiO3:0.5', 'PALEOS-liquidus'),
        ('WolfBower2018:MgSiO3:1.0+PALEOS-2phase:MgSiO3:0.0', 'PALEOS-liquidus'),
    ],
)
@pytest.mark.parametrize('core', ['PALEOS:iron', 'PALEOS-2phase:MgSiO3'])
def test_a_mantle_that_does_not_use_the_curve_is_refused(equilibrium, core, mantle, liquidus):
    """The unified table, also as a part of the mantle, another curve and other mantles name the
    2 fields that must change, whatever the core is; with ``'paleos'`` the same layers load."""
    layers = {'core': core, 'mantle': mantle}
    with pytest.raises(ValueError, match="'PALEOS-2phase:MgSiO3'.*rock_liquidus = ") as error:
        load_solidus_liquidus_functions(layers, liquidus_id=liquidus)
    assert mantle in str(error.value) and liquidus in str(error.value)
    option.set_mantle_melting_curve('paleos')
    curves = load_solidus_liquidus_functions(layers, liquidus_id=liquidus)
    assert curves is None or curves[1](60e9) > 3000.0


@pytest.mark.parametrize(
    'export', [generate_spider_eos_tables, generate_spider_phase_boundaries]
)
def test_the_export_refuses_what_the_curve_does_not_allow(equilibrium, export, tmp_path):
    """The P-S tables of ``'equilibrium'`` need the exact liquidus, the curve itself and its melt
    and bridgmanite; each refusal comes before a file is read or written. ``'paleos'`` allows
    all of them, so the export goes on to the files."""
    files = {'solid_eos_file': 'no_solid.dat', 'liquid_eos_file': 'no_liquid.dat'}

    def run(curve, liquidus_curve):
        curves = {
            'solidus_func': derive_solidus_from_liquidus(curve, 0.8),
            'liquidus_func': curve,
        }
        table = {'eos_file': 'no_table.dat', 'output_dir': tmp_path, **files}
        export(liquidus_curve=liquidus_curve, **curves, **table)

    with pytest.raises(ValueError, match="needs liquidus_curve = 'exact'"):
        run(equilibrium_liquidus, 'flat')
    with pytest.raises(ValueError, match='gives 3833.* K at 25 GPa, not 3000'):
        run(paleos_liquidus, 'exact')
    with pytest.raises(FileNotFoundError):
        run(equilibrium_liquidus, 'exact')
    for change, back in ((set_melt_heat, 'twostate'), (set_brg_entropy, 'debye893')):
        change('paleos')
        with pytest.raises(ValueError, match="needs melt_heat = 'twostate' and brg_entropy = "):
            run(equilibrium_liquidus, 'exact')
        change(back)
    option.set_mantle_melting_curve('paleos')
    for liquidus_curve in ('flat', 'exact'):
        with pytest.raises(FileNotFoundError):
            run(paleos_liquidus, liquidus_curve)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ('curve', 'melt', 'match'),
    [
        (paleos_liquidus, 'twostate', 'gives 3833.* K at 25 GPa, not 3000'),
        (lambda P: equilibrium_liquidus(P) + 0.02, 'twostate', 'K at 25 GPa, not 3000'),
        (lambda P: np.full(np.shape(P), np.nan), 'twostate', 'gives nan K at 25 GPa'),
        (equilibrium_liquidus, 'paleos', "needs melt_heat = 'twostate'"),
    ],
)
def test_the_structure_solver_refuses_another_curve(equilibrium, curve, melt, match):
    """``main`` stops before it solves when the liquidus of the caller is not the selected one,
    also after a later change of the melt; with ``'paleos'`` any curve passes this check."""
    set_melt_heat(melt)
    config = {'layer_eos_config': {'core': 'PALEOS:iron', 'mantle': 'PALEOS-2phase:MgSiO3'}}
    with pytest.raises(ValueError, match=match):
        solver.main(config, {}, (curve, curve), None)
    option.set_mantle_melting_curve('paleos')
    with pytest.raises(KeyError):  # the next step of main reads a field that is not here
        solver.main(config, {}, (curve, curve), None)


# The law


def _law_in_use(P):
    """The default liquidus written again: Belonoshko et al. (2005), Eq. 2, below
    2.551686137257537 GPa and Fei et al. (2021), p. 5, above."""
    p = P * 1e-9
    with np.errstate(divide='ignore'):
        low, high = 1831.0 * (1.0 + p / 4.6) ** 0.33, 6000.0 * (p / 140.0) ** 0.26
    return np.where(P > 0, np.where(p < 2.551686137257537, low, high), 0.0)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_default_is_bit_for_bit_the_law_in_use():
    """20,007 pressures give the same bits as the law written in this file, as an array and one
    by one; a last digit of the exponent changes them."""
    kink = _JOINTS_GPA[0] * 1e9
    near = [np.nextafter(kink, 0.0), kink, np.nextafter(kink, 1e12)]
    P = np.r_[0.0, 1.0, 1e5, np.geomspace(1e5, 2e12, 20001), near]
    curve = mantle_liquidus()
    assert np.array_equal(curve(P), _law_in_use(P))
    single = np.array([curve(float(p)) for p in P])
    np.testing.assert_allclose(single, _law_in_use(P), rtol=5e-16, atol=0)
    wrong = 6000.0 * (P[P > kink] * 1e-9 / 140.0) ** 0.2600000000000001
    assert not np.array_equal(curve(P[P > kink]), wrong)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_curve_is_continuous_and_rises():
    """The step at both joints is below 0.1 K, 1 bar and all pressures above 150 GPa have the
    value of the default, and the temperature rises with pressure."""
    for joint in (_EQ_JOINT_GPA * 1e9, 150e9):
        step = equilibrium_liquidus(joint * (1 + 1e-9)) - equilibrium_liquidus(
            joint * (1 - 1e-9)
        )
        assert abs(step) < 1e-3
        for P in (np.nextafter(joint, 0.0), joint, np.nextafter(joint, 1e12)):
            assert equilibrium_liquidus(np.array([P]))[0] == pytest.approx(
                equilibrium_liquidus(P), rel=1e-14
            )
    assert equilibrium_liquidus(1e5) == pytest.approx(paleos_liquidus(1e5), abs=1e-6)
    high = np.geomspace(150.0001e9, 2e12, 5000)
    assert np.array_equal(equilibrium_liquidus(high), paleos_liquidus(high))
    P = np.geomspace(1e5, 2e12, 20000)
    T = equilibrium_liquidus(P)
    assert (np.diff(T) > 0).all() and T[0] > 1830.0
    h = 1e6  # Pa
    slopes = [
        (equilibrium_liquidus(P + h) - equilibrium_liquidus(P)) * 1e9 / h
        for P in (
            _EQ_JOINT_GPA * 1e9 - 2 * h,
            _EQ_JOINT_GPA * 1e9 + h,
            150e9 - 2 * h,
            150e9 + h,
        )
    ]
    np.testing.assert_allclose(slopes, (20.7, 79.3, 11.15, 10.59), rtol=2e-3)
    colder = paleos_liquidus(P) - T
    assert colder.max() == pytest.approx(942.4, abs=0.2)
    assert P[colder.argmax()] == pytest.approx(_EQ_JOINT_GPA * 1e9, rel=1e-3)
    pressures = np.array([5.0, 25.0, 135.0]) * 1e9
    found = paleos_liquidus(pressures) - equilibrium_liquidus(pressures)
    np.testing.assert_allclose(found, (297.0, 833.6, 11.4), atol=0.3)


@example(P=5e-324)  # its value in GPa is 0
@given(P=st.floats(allow_nan=True, allow_infinity=True))
def test_every_number_as_a_pressure(P):
    """A single pressure and an array of one give one value: 0 K at and below 0 Pa as with the
    default, a finite positive temperature at each finite pressure above it."""
    one = equilibrium_liquidus(P)
    assert isinstance(one, float)
    with np.errstate(invalid='raise'):
        array = equilibrium_liquidus(np.array([P, 25e9, -1.0]))
    np.testing.assert_allclose(array, (one, 3000.0, 0.0), rtol=1e-3, atol=0)
    np.testing.assert_allclose(array[0], one, rtol=1e-14)
    if np.isnan(P):
        assert np.isnan(one)
    elif P <= 0:
        assert one == paleos_liquidus(P) == 0
    elif np.isfinite(P):
        assert 1830.0 < one < np.inf


def test_the_structure_grid_follows_the_curve(equilibrium, monkeypatch):
    """The table of the structure solver is within 2 K of the curve at 20,000 pressures; the
    256 points of the default would miss ``'equilibrium'`` by over 10 K, and the default keeps
    them."""
    monkeypatch.setattr(wrapper, '_MELT_TABLE_CACHE', {})
    P = np.linspace(8.0, np.log10(5e12), 20001)
    solidi = {f: derive_solidus_from_liquidus(f, 0.8) for f in _CURVES}

    def worst(curve):
        table = wrapper._melt_curve_tables(solidi[curve], curve)
        axis = table['melt_log_p_min'] + table['melt_dlog_p'] * np.arange(table['melt_n'])
        errors = [
            np.abs(10.0 ** np.interp(P, axis, table[name]) - factor * curve(10.0**P)).max()
            for name, factor in (('log_T_liq_table', 1.0), ('log_T_sol_table', 0.8))
        ]
        return table['melt_n'], *errors

    n, liquidus, solidus = worst(equilibrium_liquidus)
    assert n == 4096 and liquidus < 1.0 and solidus < 1.0
    option.set_mantle_melting_curve('paleos')
    n, liquidus, solidus = worst(equilibrium_liquidus)  # the same functions, another size
    assert n == 256 and liquidus > 10.0
    n, liquidus, solidus = worst(paleos_liquidus)
    assert n == 256 and liquidus == pytest.approx(2.9, abs=0.1)


# Measured melting points


def _brackets(name):
    """The bars of a data file: P [GPa], lower and upper temperature [K], source."""
    with open(_DATA / name) as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith('#')))
    P = np.array([float(row['p_gpa']) for row in rows])
    low = np.array([float(row['t_solid_k'] or 'nan') for row in rows])
    high = np.array([float(row['t_liquid_k']) for row in rows])
    return P, low, high, np.array([row['source'] for row in rows])


@pytest.fixture(scope='module')
def points():
    """The melting points with the values of the papers."""
    return _brackets('mgsio3_melting_points.csv')


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _figure(points, start, stop):
    """The 2 curves and the measurements between 2 pressures [GPa]."""
    import matplotlib.pyplot as plt

    P, low, high, source = points
    T = 0.5 * (low + high)
    cell = np.isin(source, ('Shen & Lazor (1995)', 'Zerr & Boehler (1993)'))
    pierru = source == 'Pierru et al. (2022)'
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ink = plt.rcParams['text.color']
    x = np.union1d(np.linspace(start, stop, 50), _JOINTS_GPA)
    x = x[(x >= start) & (x <= stop)]
    ax.plot(x, equilibrium_liquidus(x * 1e9), color='C1', label="'equilibrium'")
    ax.plot(x, paleos_liquidus(x * 1e9), color='C2', ls='--', label="'paleos'")
    for name, kind, mark in (
        ('press', np.isfinite(T) & ~cell & ~pierru, 'o'),
        ('laser cell, 1990s', cell, 'D'),
        ('Pierru et al. (2022)', pierru, '^'),
        ('sample with liquid', ~np.isfinite(T), 'v'),
    ):
        held = kind & (P >= start) & (P <= stop)
        if held.any():
            bound = name == 'sample with liquid'
            y, bars = (high, None) if bound else (T, 0.5 * (high - low)[held])
            style = {'fmt': mark, 'ms': 4.5, 'lw': 0.8, 'mfc': 'none' if bound else ink}
            ax.errorbar(P[held], y[held], bars, color=ink, label=name, **style)
    ax.set_xlabel('Pressure [GPa]')
    ax.set_ylabel('Melting temperature [K]')
    legend_below(fig, ncol=2)
    return assert_text_clear(fig)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_melting_points_at_low_pressure(points, validation_plot):
    """17 measured points from 1 bar to 16.5 GPa lie within 30 K (rms) of the curve, 447 K below
    the default, and the curve stays within 30 K of the law of Presnall & Gasparik (1990,
    p. 15773), P = 2.61 ((T / 1832)^5.39 - 1), and of a new fit to the 16 points above 1 bar.

    30 K is the error that Presnall & Gasparik give for their points. The case is not
    independent: the low part of the curve is a fit to 13 of these points, with the values that
    the database of Dong et al. (2025) lists for them. That fit gives the curve again within 1 K.
    The fits are weighted with the width of the brackets.

    Reference: Boyd et al. 1964, Table 1, https://doi.org/10.1029/JZ069i010p02101, Presnall &
    Gasparik 1990, Table 1, https://doi.org/10.1029/JB095iB10p15771, and Shen & Lazor 1995,
    Table 4, https://doi.org/10.1029/95JB01864. See ``docs/Validation/mantle_melting_curve.md``.
    """
    P, low, high, _ = points
    T = 0.5 * (low + high)
    held = np.isfinite(T) & (P < 17.0)
    assert held.sum() == 17
    found = [_rms(f(P[held] * 1e9) - T[held]) for f in (equilibrium_liquidus, paleos_liquidus)]
    np.testing.assert_allclose(found, (13.2, 446.9), atol=0.1)
    assert found[0] < 30.0 < found[1]
    curve = equilibrium_liquidus(P[held] * 1e9)
    assert P[held][(curve < low[held]) | (curve > high[held])].tolist() == [2.51, 3.23]

    held &= P > 0.01
    law = lambda p, a, c: 1831.0 * (1.0 + p / a) ** (1.0 / c)  # noqa: E731
    refit = lambda P, low, high: curve_fit(law, P, (low + high) / 2, (3, 5), high - low)[0]  # noqa: E731
    p = np.linspace(0.0001, _EQ_JOINT_GPA - 1e-6, 200)
    fitted = _brackets('mgsio3_melting_curve_fit.csv')[:3]
    database = refit(*fitted)
    assert fitted[0].size == 13 and database == pytest.approx((2.60499, 5.48512), rel=1e-4)
    np.testing.assert_allclose(law(p, *database), equilibrium_liquidus(p * 1e9), atol=1.0)
    papers = law(p, *refit(P[held], low[held], high[held]))
    published = lambda p: 1832.0 * (1.0 + p / 2.61) ** (1.0 / 5.39)  # noqa: E731
    for other, largest in ((papers, 14.6), (published(p), 20.3)):
        above = other - equilibrium_liquidus(p * 1e9)
        assert -0.01 < above.min() and above.max() < 30.0
        assert above.max() == pytest.approx(largest, abs=0.2)
        assert np.abs(other - paleos_liquidus(p * 1e9)).max() > 900.0
    assert published(16.5) - equilibrium_liquidus(16.5e9) == pytest.approx(17.5, abs=0.2)

    validation_plot(lambda: _figure(points, 1e-4, 26.0), 'mantle_melting_curve_low_pressure')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_melting_points_of_the_lower_mantle(points, validation_plot):
    """The curve follows the measurements from 22 to 62.5 GPa. The default does not, nor does a
    curve joined from published laws.

    - 4 points of a multi-anvil press at 22 to 25 GPa: rms below 250 K.
    - 19 points of laser-heated cells at 26 to 62.5 GPa: rms below 250 K. The points scatter by
      173 K around their own best line.
    - Slope of a straight line through the 20 points at 25 to 62.5 GPa: within 2.5 of its
      standard errors. The default misses this limit, the joined curve does not.
    The points check the part from the tables and 1 state at 150 GPa. That state is on the law of
    Fei et al. (2021), who used the points of Zerr & Boehler (1993), so these 11 points are not
    fully independent. Without them the slope no longer refuses the default; the rms does. 6
    points at 65 to 140 GPa, 4 between 16.5 and 25 GPa and 9 samples with liquid have no limit.

    Reference: Ito & Katsura 1992, Table 1, https://doi.org/10.1029/GM067p0315, Shen & Lazor
    1995, Table 4, https://doi.org/10.1029/95JB01864, Pierru et al. 2022, Table 2,
    https://doi.org/10.1016/j.epsl.2022.117770, and Zerr & Boehler 1993,
    https://doi.org/10.1126/science.262.5133.553, from the database of Dong et al. 2025,
    https://doi.org/10.3847/PSJ/adc717. See ``docs/Validation/mantle_melting_curve.md``.
    """
    P, low, high, source = points
    T = 0.5 * (low + high)
    curves = *_CURVES, _joined
    press = np.isfinite(T) & (source == 'Ito & Katsura (1992)')
    cell = np.isfinite(T) & (P > 25.0) & (P < 62.5)
    for held, n, pinned in ((press, 4, (109, 983, 375)), (cell, 19, (182, 614, 293))):
        assert held.sum() == n
        found = [_rms(f(P[held] * 1e9) - T[held]) for f in curves]
        np.testing.assert_allclose(found, pinned, atol=1.0)
        assert found[0] < 250.0 < min(found[1:])
    scatter = _rms(np.polyval(np.polyfit(P[cell], T[cell], 1), P[cell]) - T[cell])
    assert scatter == pytest.approx(172.6, abs=1.0)

    def slopes(held):
        """Slope of the points [K/GPa], its error, and the misses of the curves in errors."""
        line, covariance = np.polyfit(P[held], T[held], 1, cov=True)
        error = float(np.sqrt(covariance[0, 0]))
        found = [np.polyfit(P[held], f(P[held] * 1e9), 1)[0] for f in curves]
        return line[0], error, *np.abs(np.array(found) - line[0]) / error

    held = np.isfinite(T) & (P >= 25.0) & (P < 62.5)
    found = slopes(held)
    np.testing.assert_allclose(found, (45.2, 4.2, 0.5, 4.2, 1.8), atol=0.1)
    assert held.sum() == 20 and found[2] < 2.5 < found[3]

    # Open: what the points do not decide, pinned so that the page stays true.
    zerr = source == 'Zerr & Boehler (1993)'
    assert (held & zerr).sum() == 11
    np.testing.assert_allclose(slopes(held & ~zerr), (38.4, 8.4, 0.8, 1.2, 0.1), atol=0.1)
    rest = [_rms(f(P[cell & ~zerr] * 1e9) - T[cell & ~zerr]) for f in curves]
    np.testing.assert_allclose(rest, (207, 563, 277), atol=1.0)
    miss = equilibrium_liquidus(P * 1e9) - np.where(np.isfinite(T), T, high)
    between = np.isfinite(T) & (P > 16.5) & (P < 25.0) & ~press
    np.testing.assert_allclose(miss[between], (317, -125, 256, 248), atol=1.0)
    shen = (source == 'Shen & Lazor (1995)') & (P > 20.0)
    np.testing.assert_allclose(miss[shen], (-125, -159, -210, -186, -142), atol=1.0)
    above = equilibrium_liquidus(P[press] * 1e9) - high[press]
    np.testing.assert_allclose(above, (-45, 32, 6, 77), atol=1.0)
    np.testing.assert_allclose(miss[(P > 62.5) & (P < 70.0)], (223, 326), atol=1.0)
    deep = np.isfinite(T) & (P > 80.0)
    found = [_rms(f(P[deep] * 1e9) - T[deep]) for f in curves]
    np.testing.assert_allclose(found, (710, 746, 729), atol=1.0)
    liquid = ~np.isfinite(T)
    okuda = source == 'Okuda et al. (2024)'
    assert source[liquid][:2].tolist() == ['Ito & Katsura (1992)', 'Akins et al. (2004)']
    assert okuda.sum() == 7 and P[okuda & (miss > 0.1 * high)].tolist() == [72.81]
    above = (34, -457, 176, 330, 247, 254, 32, 342, 556)  # in the order of the file
    np.testing.assert_allclose(miss[liquid], above, atol=1.0)

    validation_plot(lambda: _figure(points, 20.0, 145.0), 'mantle_melting_curve_points')
