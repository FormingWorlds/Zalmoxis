"""Water in the melt of the mantle: the option, the lower melting curve and its readers."""

from __future__ import annotations

import csv
import itertools
import logging
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import zalmoxis.eos.mantle_melt_water as water
from tests._plot_checks import assert_text_clear, legend_below
from tests.test_melt_overlay import _COLUMNS, _GRIDS, _entry, _table
from zalmoxis import eos_export, solver
from zalmoxis.config import load_solidus_liquidus_functions
from zalmoxis.eos.mantle_melting_curve import set_mantle_melting_curve
from zalmoxis.eos.melt_overlay import (
    _with_colder_melt,
    melt_state,
    set_melt_heat,
    twostate_grids,
)
from zalmoxis.eos.paleos_overlay import set_brg_entropy
from zalmoxis.jax_eos import wrapper
from zalmoxis.melting_curves import (
    derive_solidus_from_liquidus,
    equilibrium_liquidus,
    mantle_liquidus,
    paleos_liquidus,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_DATA = Path(__file__).parent / 'validation/data'
_R = 8.31446261815324  # J/(mol K)
_TWO_PHASE = {'core': 'PALEOS:iron', 'mantle': 'PALEOS-2phase:MgSiO3'}
_CURVES = (_TWO_PHASE, 'Stixrude14-solidus', 'PALEOS-liquidus', 0.8)
# Entropy of melting [J/(kg K)] of the tables at 9 pressures [GPa], linear in ln(1 + P / 10 GPa)
_P_GPA = (0.0, 3.0, 10.0, 25.0, 60.0, 135.0, 300.0, 800.0, 1700.0)
_DS = (424.0, 442.0, 481.3, 503.1, 639.7, 710.8, 709.3, 629.0, 529.4)


@pytest.fixture
def equilibrium():
    """The curve ``'equilibrium'`` with the melt and the bridgmanite that it needs."""
    set_melt_heat('twostate')
    set_brg_entropy('debye893')
    set_mantle_melting_curve('equilibrium')


def _dilution(wt_pct, silicate=59.0, per_water=2.0):
    """Entropy [J/(kg K)] that 1 kg of silicate gains with ``wt_pct`` of water in the melt, for
    ``silicate`` g/mol and ``per_water`` OH for each H2O (1: molecules of water)."""
    solute, rock = per_water * wt_pct / 18.015, (100.0 - wt_pct) / silicate
    return _R / (1e-3 * silicate) * np.log((rock + solute) / rock)


def _wet(T_dry, P_GPa, wt_pct, dS=None, **unit):
    """The law written again: the liquidus [K] at which crystals and diluted melt agree."""
    x = np.log(1.0 + np.asarray(P_GPa) / 10.0)
    dS = np.interp(x, np.log(1.0 + np.array(_P_GPA) / 10.0), _DS) if dS is None else dS
    return T_dry / (1.0 + _dilution(wt_pct, **unit) / dS)


# The option


@given(value=st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text()))
@example(value=0)
@example(value=-0.0)
@example(value=0.01)
@example(value=40.0)
@example(value=np.float32(4.0))
@example(value=True)
@example(value=np.True_)
@example(value='4.0')
@example(value=np.array(4.0))
@example(value=1e-300)
@example(value=np.nextafter(0.01, 0.0))
@example(value=np.nextafter(40.0, 41.0))
@example(value=40.1)
@example(value=-4.0)
@example(value=10**400)
def test_only_a_water_content_in_range_is_taken(value):
    """0 and 0.01 to 40 wt% are taken as a float, 0 without a sign. Every other value of any type
    raises ValueError and keeps the selection."""
    number = isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)
    for before in (4.0, 0.0):
        water.set_mantle_melt_water(before)
        if number and (value == 0 or 0.01 <= value <= 40):
            water.set_mantle_melt_water(value)
            assert repr(water.get_mantle_melt_water()) == repr(abs(float(value)))
        else:
            with pytest.raises(
                ValueError, match='mantle_melt_water must be 0 or 0.01 to 40 wt%'
            ):
                water.set_mantle_melt_water(value)
            assert repr(water.get_mantle_melt_water()) == repr(before)


def test_the_process_starts_dry_and_warns_beyond_the_measurements(caplog):
    """No water is selected at the start. A value above 15 wt% gives a warning with the value,
    and one above 24 wt% 2 more, with the errors of the curve and of the heat of melting. They
    are the sentences of ``known_errors``, which takes each content."""
    assert water.get_mantle_melt_water() == 0
    for wt_pct, count in {0.0: 0, 15.0: 0, 15.1: 1, 24.0: 1, 24.1: 3, 40.0: 3}.items():
        known = water.known_errors(wt_pct)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger='fwl'):
            water.set_mantle_melt_water(wt_pct)
        assert len(known) == count
        assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
            ('WARNING', f'mantle_melt_water = {wt_pct:g} wt%: {text}') for text in known
        ]
    assert 'above 15 wt%' in known[0]
    assert 'too high, by 164 K in the mean and 225 K at most, in 10 measurements' in known[1]
    assert 'below 800 GPa it is 2 to 10 % too high relative to dry rock' in known[2]


# The law


@pytest.mark.physics_invariant
@pytest.mark.parametrize('wt_pct', [0.01, 1.0, 4.0, 15.0, 24.0, 29.0, 36.0, 40.0])
def test_the_curve_is_the_law_of_ideal_dilution(equilibrium, wt_pct):
    """At 3,000 pressures the liquidus is T_dry / (1 + lambda / dS), as an array and one by one,
    in the 3 parts of the dry curve and 1 step beside their joints. It never falls and
    stays between 0 K and the dry curve. The factor twice, water as molecules and a silicate
    unit of 1 oxygen all miss it."""
    water.set_mantle_melt_water(wt_pct)
    curve = mantle_liquidus()
    joints = np.array([21.6393084037e9, 150e9])
    beside = np.r_[np.nextafter(joints, 0.0), joints, np.nextafter(joints, 1e12)]
    P = np.sort(np.r_[np.geomspace(1e5, 1.6e12, 3000), beside])
    dry, wet = equilibrium_liquidus(P), curve(P)
    np.testing.assert_allclose(wet, _wet(dry, P / 1e9, wt_pct), rtol=1e-12)
    np.testing.assert_allclose([curve(float(p)) for p in P], wet, rtol=1e-14)
    assert (np.diff(wet) > -1e-9).all() and (0 < wet).all() and (wet < dry).all()
    for wrong in (
        _wet(wet, P / 1e9, wt_pct),
        _wet(dry, P / 1e9, wt_pct, per_water=1.0),
        _wet(dry, P / 1e9, wt_pct, silicate=100.4 / 3),
    ):
        assert np.abs(wrong / wet - 1).max() > 1e-8
    assert isinstance(curve(1e9), float)


@pytest.mark.physics_invariant
def test_the_size_of_the_drop(equilibrium):
    """The entropy of dilution at 9 water contents and the drop at 1 bar and 135 GPa have the
    values of a calculation by hand: 4 wt% is 0.4441 mol OH against 1.6271 mol of silicate for
    100 g of melt. More water always gives a lower curve."""
    found = [
        water.dilution_entropy(w) for w in (1.0, 2.0, 4.0, 8.0, 15.0, 24.0, 29.0, 36.0, 40.0)
    ]
    due = (9.0, 17.7, 34.0, 63.5, 108.3, 158.0, 183.4, 217.6, 236.8)
    np.testing.assert_allclose(found, due, atol=0.05)
    by_hand = _R / 0.059 * math.log(1.0 + (2 * 4 / 18.015) / (96 / 59))
    assert water.dilution_entropy(4.0) == pytest.approx(by_hand, rel=1e-12)
    drops = []
    for w in (4.0, 8.0):
        water.set_mantle_melt_water(w)
        assert water.dilution_entropy() == water.dilution_entropy(w)
        drops.append([equilibrium_liquidus(P) - mantle_liquidus()(P) for P in (1e5, 135e9)])
    np.testing.assert_allclose(drops, [(135.9, 271.0), (238.5, 487.2)], atol=1.0)


@example(P=5e-324)
@given(P=st.floats(allow_nan=True, allow_infinity=True))
def test_every_number_as_a_pressure(P):
    """A single pressure and an array give one value: 0 K at and below 0 Pa and NaN for NaN, as
    with the dry curve, and a positive temperature below the dry one at a finite pressure."""
    set_melt_heat('twostate'), set_brg_entropy('debye893')
    set_mantle_melting_curve('equilibrium')
    water.set_mantle_melt_water(8.0)
    curve = mantle_liquidus()
    one, dry = curve(P), equilibrium_liquidus(P)
    assert isinstance(one, float)
    np.testing.assert_allclose(curve(np.array([P, 25e9]))[0], one, rtol=1e-14)
    if np.isnan(P):
        assert np.isnan(one)
    elif P <= 0:
        assert one == dry == 0
    elif np.isfinite(P):
        assert 0 < one < dry


def _peridotite_solidus(P):
    """Solidus [K] of dry peridotite at ``P`` [GPa], for the upper mantle to 23.5 GPa: Hirschmann
    (2000) to 10 GPa, then Eq. 2a of Hirschmann et al. (2009)."""
    low = 1120.7 + 132.9 * P - 5.1 * P**2
    high = -1.092 * (P - 10.0) ** 2 + 32.39 * (P - 10.0) + 1935.0
    return np.where(P < 10.0, low, high) + 273.15


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_law_gives_the_water_contents_of_the_source(validation_plot):
    """The dilution with an entropy of melting of 400 J/(kg K) needs the water that Hirschmann
    et al. (2009, p. 65 and 66) state for 4 drops below the solidus of dry peridotite.

    They give about 6, 5, 11.5 and 14.5 to 17 wt% for 190 K at 90 km, 170 K at 110 km, 370 K at
    220 km and 500 K at 300 to 400 km, from Eq. 13 and 14 with 59 g/mol for the silicate. The
    solidus is that of their Eq. 2a and of Hirschmann (2000); the pressures of the depths are
    2.8, 3.45, 7.2 and 13.4 GPa. Water as molecules needs over 3 wt% more in each case.

    Reference: Hirschmann et al. 2009, https://doi.org/10.1016/j.pepi.2009.04.001. See
    ``docs/Validation/mantle_melt_water.md``.
    """
    P = np.array([2.8, 3.45, 7.2, 13.4])
    solidus = _peridotite_solidus(P)
    w = np.linspace(0.1, 40.0, 4000)

    def need(entropy):
        drops = solidus[:, None] * (1.0 - 1.0 / (1.0 + entropy / 400.0))
        return np.array([np.interp(d, row, w) for d, row in zip((190, 170, 370, 500), drops)])

    stated = np.array([6.0, 5.0, 11.5, 15.75])
    found = need(np.array([water.dilution_entropy(x) for x in w]))
    limit = np.array([0.5, 0.5, 0.5, 1.25])
    assert (np.abs(found - stated) < limit).all()
    molecules = need(_dilution(w, per_water=1.0))
    assert (molecules - stated > 3.0).all()

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ax.errorbar(
            range(4),
            stated,
            limit,
            fmt='o',
            color=plt.rcParams['text.color'],
            capsize=4,
            label='source paper',
        )
        ax.plot(range(4), found, 'D', color='C1', mfc='none', ms=9, label='law of the code')
        ax.plot(range(4), molecules, 's', color='C2', ms=6, label='water as molecules')
        ax.set_xticks(range(4), [f'{p:g} GPa' for p in P])
        ax.set_ylim(0.0, None)
        ax.set_ylabel('Water in the melt [wt%]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_source')


# The readers of the curve


def test_water_needs_the_equilibrium_curve(equilibrium):
    """With water the default curve, another melt and another bridgmanite are refused where the
    curve is read and where the layers of a structure are loaded, for any mantle. Without water
    the 2 functions of the code come back."""
    assert mantle_liquidus() is equilibrium_liquidus
    water.set_mantle_melt_water(4.0)
    assert load_solidus_liquidus_functions(*_CURVES)[1] is mantle_liquidus()
    for change, back in ((set_melt_heat, 'twostate'), (set_brg_entropy, 'debye893')):
        change('paleos')
        with pytest.raises(ValueError, match="needs melt_heat = 'twostate'"):
            mantle_liquidus()
        change(back)
    set_mantle_melting_curve('paleos')
    for read in (
        mantle_liquidus,
        lambda: load_solidus_liquidus_functions(*_CURVES),
        lambda: load_solidus_liquidus_functions({'mantle': 'Seager2007:MgSiO3'}),
    ):
        with pytest.raises(ValueError, match="mantle_melt_water = 4.0 needs .*'equilibrium'"):
            read()
    water.set_mantle_melt_water(0.0)
    assert mantle_liquidus() is paleos_liquidus


def test_one_function_per_water_content(equilibrium, monkeypatch):
    """0, 8 and 0 wt% in one process: the liquidus, the solidus and the curve tables of the JAX
    structure solve follow, and the dry ones come back bit for bit."""
    monkeypatch.setattr(wrapper, '_MELT_TABLE_CACHE', {})
    P, held = np.geomspace(1e8, 5e12, 4096), []
    for w in (0.0, 8.0, 0.0, 8.0):
        water.set_mantle_melt_water(w)
        solidus, liquidus = load_solidus_liquidus_functions(*_CURVES)
        table = wrapper._melt_curve_tables(solidus, liquidus)
        np.testing.assert_allclose(10.0 ** table['log_T_liq_table'], liquidus(P), rtol=1e-9)
        np.testing.assert_allclose(
            table['log_T_sol_table'], table['log_T_liq_table'] + np.log10(0.8), rtol=1e-12
        )
        held.append((liquidus, table))
    for name in ('log_T_liq_table', 'log_T_sol_table'):
        np.testing.assert_array_equal(held[0][1][name], held[2][1][name])
        assert (held[1][1][name] < held[0][1][name]).all()
    assert held[0][0] is held[2][0] and held[1][0] is held[3][0]


@pytest.mark.parametrize('wt_pct', [0.01, 8.0])
def test_a_dry_liquidus_is_refused_in_a_wet_process(equilibrium, wt_pct):
    """The structure solve, both exports and both adiabats stop before they read a file when the
    caller holds the dry curve, or that of another water content."""
    dry = mantle_liquidus()
    water.set_mantle_melt_water(24.0)
    other = mantle_liquidus()
    water.set_mantle_melt_water(wt_pct)
    config = {'layer_eos_config': _TWO_PHASE}
    files = {'solid_eos_file': 'no_solid.dat', 'liquid_eos_file': 'no_liquid.dat'}
    for curve in (dry, other):
        with pytest.raises(ValueError, match='needs the liquidus of mantle_liquidus'):
            solver.main(config, {}, (curve, curve), None)
        curves = {
            'solidus_func': derive_solidus_from_liquidus(curve, 0.8),
            'liquidus_func': curve,
        }
        for reader, own in (
            (eos_export.generate_spider_eos_tables, {'liquidus_curve': 'exact'}),
            (eos_export.generate_spider_phase_boundaries, {'liquidus_curve': 'exact'}),
            (eos_export.compute_surface_entropy, {'T_surface': 3000.0}),
            (eos_export.compute_entropy_adiabat, {'T_surface': 3000.0}),
        ):
            with pytest.raises(ValueError, match='needs the liquidus of mantle_liquidus'):
                reader(eos_file='no.dat', **own, **curves, **files)


@pytest.mark.parametrize('wt_pct', [0.01, 8.0])
def test_2_curves_that_do_not_belong_together_are_refused(equilibrium, wt_pct):
    """The structure solve and both adiabats stop for the wet liquidus with the solidus of dry
    rock or with a solidus above it, and for a curve that is wrong at 1 bar or 135 GPa alone. They
    read the file for 2 wet curves, also equal ones. Without water the solidus is not checked."""
    dry, dry_solidus = mantle_liquidus(), derive_solidus_from_liquidus(mantle_liquidus(), 0.8)
    adiabats = eos_export.compute_surface_entropy, eos_export.compute_entropy_adiabat
    water.set_mantle_melt_water(wt_pct)
    wet = mantle_liquidus()
    share = wet(25e9) / dry(25e9)
    for solidus, liquidus, reason in (
        (dry_solidus, wet, 'same share of the liquidus'),
        (lambda P: 1.05 * wet(P), wet, 'same share of the liquidus .* at most 1'),
        (lambda P: 1.0000005 * wet(P), wet, 'same share of the liquidus .* at most 1'),
        (lambda P: (0.8 if P < 1e11 else 0.7) * wet(P), wet, 'same share of the liquidus'),
        (lambda P: np.nan, wet, 'same share of the liquidus'),
        (lambda P: 0.8 * share * dry(P), lambda P: share * dry(P), 'at 0.0001 GPa'),
        (wet, lambda P: wet(P) if P < 1e11 else 1.01 * wet(P), 'at 135 GPa'),
    ):
        with pytest.raises(ValueError, match=reason):
            solver.main({'layer_eos_config': _TWO_PHASE}, {}, (solidus, liquidus), None)
        for adiabat in adiabats:
            with pytest.raises(ValueError, match=reason):
                adiabat('no.dat', 3000.0, solidus_func=solidus, liquidus_func=liquidus)
    for adiabat, solidus in itertools.product(adiabats, (lambda P: 0.8 * wet(P), wet)):
        with pytest.raises(FileNotFoundError):
            adiabat('no.dat', 3000.0, solidus_func=solidus, liquidus_func=wet)
    water.set_mantle_melt_water(0.0)
    with pytest.raises(FileNotFoundError):
        adiabats[0]('no.dat', 3000.0, solidus_func=lambda P: 0.7 * P, liquidus_func=dry)


# The melt of the tables


@pytest.mark.physics_invariant
def test_the_melt_gains_the_entropy_of_dilution(tmp_path):
    """Both readers add lambda to the entropy of each melt state and change no other column.
    0 wt% gives the dry bits again in the same process."""
    path = _table(tmp_path)
    set_melt_heat('twostate')

    def read(wt_pct):
        water.set_mantle_melt_water(wt_pct)
        return eos_export.load_paleos_all_properties(path), _entry(path)

    (dry, dry_entry), (wet, wet_entry), (again, again_entry) = map(read, (0.0, 8.0, 0.0))
    gain = (wet['s'] - dry['s'])[np.isfinite(dry['rho'])]
    np.testing.assert_allclose(gain, _dilution(8.0), rtol=1e-9)
    for name in _COLUMNS:
        np.testing.assert_array_equal(again[name], dry[name], err_msg=name)
        if name != 's':
            np.testing.assert_array_equal(wet[name], dry[name], err_msg=name)
    states = np.isfinite(dry_entry['s_grid'])
    gain = (wet_entry['s_grid'] - dry_entry['s_grid'])[states]
    np.testing.assert_allclose(gain, _dilution(8.0), rtol=1e-9)
    assert states.sum() == np.isfinite(dry['rho']).sum() > 100
    for name in ('density_grid', 'nabla_ad_grid', 's_grid', 'cp_grid'):
        np.testing.assert_array_equal(again_entry[name], dry_entry[name], err_msg=name)
        if name != 's_grid':
            np.testing.assert_array_equal(wet_entry[name], dry_entry[name], err_msg=name)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('wt_pct', [0.01, 4.0, 24.0, 40.0])
def test_the_melt_with_water_reaches_colder_states(equilibrium, tmp_path, wt_pct):
    """A file whose melt ends at a cold edge gets the states down to this edge times T_wet / T_dry
    of its pressure, and no other: none where that is less than 1 step of the table. Both readers
    take them from the same free energy, with the dilution. 0 wt% has the states of the file."""

    def too_cold(lp, lt):
        return lt < 3.25 + 0.05 * (lp - 5.0)

    path = _table(tmp_path, skip=lambda lp, lt: too_cold(lp, lt) or lt > 4.05)
    dry = eos_export.load_paleos_all_properties(path)
    water.set_mantle_melt_water(wt_pct)
    wet, entry = eos_export.load_paleos_all_properties(path), _entry(path)
    log_p, log_t = dry['unique_log_p'], dry['unique_log_t']
    P = 10.0**log_p
    fall = np.log10(equilibrium_liquidus(P) / mantle_liquidus()(P))[:, None]
    above = ~too_cold(log_p[:, None], log_t + 1e-9)
    edge = np.where(above, log_t, np.inf).min(axis=1, keepdims=True)
    due = np.isfinite(dry['s']) | ((log_t < edge) & (log_t >= edge - fall))
    added = due & np.isnan(dry['s'])
    np.testing.assert_array_equal(np.isfinite(wet['s']), due)
    np.testing.assert_array_equal(wet['phase'] == 'liquid', due)
    assert added.sum() == {0.01: 0, 4.0: 0, 24.0: 48, 40.0: 60}[wt_pct]
    for ip, it in np.argwhere(added)[::7]:
        state = melt_state([P[ip]], 10.0 ** log_t[it])
        assert wet['rho'][ip, it] == pytest.approx(state['rho'][0], rel=1e-12)
        assert wet['s'][ip, it] == pytest.approx(state['s'][0] + _dilution(wt_pct), rel=1e-9)
    for grid, j in _GRIDS.items():
        np.testing.assert_array_equal(entry[grid], wet[_COLUMNS[j - 2]], err_msg=grid)
    water.set_mantle_melt_water(0.0)
    again = eos_export.load_paleos_all_properties(path)
    np.testing.assert_array_equal(again['s'], dry['s'])


def test_the_colder_states_end_at_the_coldest_one_of_the_file():
    """At 10 and 63 GPa the states that the water adds are all colder than the coldest one of the
    file, so a gap in the file stays. A pressure without a state, 25 GPa, gets none."""
    log_p, log_t = np.log10([1e10, 2.5e10, 6.3e10]), np.linspace(3.2, 3.8, 121)
    held = np.tile(log_t > 3.5, (3, 1))
    held[0, 80], held[1] = False, False
    added = _with_colder_melt(log_p, log_t, held, _dilution(24.0)) & ~held
    np.testing.assert_array_equal(added.any(axis=1), [True, False, True])
    assert log_t[np.nonzero(added)[1]].max() < log_t[held[0]].min()


@pytest.mark.physics_invariant
def test_a_file_that_holds_the_calculated_melt_gains_it_too(tmp_path):
    """A liquid table with the entropies of the ``'twostate'`` melt is read as it is without
    water. With water both readers give the same diluted melt as for the PALEOS table."""
    calculated, paleos = _table(tmp_path, 'new.dat', column=3), _table(tmp_path)
    file = eos_export.load_paleos_all_properties(calculated)
    set_melt_heat('twostate')
    dry = eos_export.load_paleos_all_properties(calculated)
    np.testing.assert_array_equal(dry['s'], file['s'])
    water.set_mantle_melt_water(8.0)
    wet = eos_export.load_paleos_all_properties(calculated)
    for name in _COLUMNS:
        expected = eos_export.load_paleos_all_properties(paleos)[name]
        np.testing.assert_array_equal(wet[name], expected, err_msg=name)
    expected, entry = _entry(paleos), _entry(calculated)
    for name in _GRIDS:
        np.testing.assert_array_equal(entry[name], expected[name], err_msg=name)


@pytest.mark.physics_invariant
def test_the_adiabat_of_the_melt_keeps_its_temperatures(equilibrium, tmp_path):
    """Water raises the entropy of the melt by that of dilution at every state, so an adiabat in
    the melt has the same temperatures. The entropy of the solid stays, and that of a state
    between the 2 curves rises by more, because at this temperature there is more melt."""
    solid = _table(tmp_path, 'solid.dat', label='solid-lpcen', shift=-900.0)
    files = {'eos_file': solid, 'solid_eos_file': solid, 'liquid_eos_file': _table(tmp_path)}

    def read(wt_pct):
        water.set_mantle_melt_water(wt_pct)
        files['liquidus_func'] = mantle_liquidus()
        files['solidus_func'] = derive_solidus_from_liquidus(mantle_liquidus(), 0.8)
        surface = [
            eos_export.compute_surface_entropy(T_surface=T, P_surface=1e10, **files)['S_target']
            for T in (1700.0, 2100.0, 4000.0)
        ]
        adiabat = eos_export.compute_entropy_adiabat(
            T_surface=4000.0, P_surface=1e10, P_cmb=1e11, n_points=8, **files
        )
        return np.array(surface), adiabat

    (dry, dry_adiabat), (wet, wet_adiabat) = read(0.0), read(8.0)
    gain = _dilution(8.0)
    np.testing.assert_allclose((wet - dry)[[0, 2]], (0.0, gain), atol=1e-9)
    assert (wet - dry)[1] > 5 * gain
    np.testing.assert_allclose(wet_adiabat['T'], dry_adiabat['T'], rtol=1e-9)
    np.testing.assert_allclose(wet_adiabat['S_profile'], dry[2] + gain, rtol=1e-9)


def test_solid_and_unselected_melt_stay_dry(tmp_path):
    """Water changes no solid table, and no liquid table that is read with ``'paleos'``."""
    set_brg_entropy('paleos')
    solid = _table(tmp_path, 'solid.dat', label='solid-brg')
    liquid = _table(tmp_path)
    for melt, path in (('twostate', solid), ('paleos', liquid)):
        set_melt_heat(melt)
        water.set_mantle_melt_water(0.0)
        dry = eos_export.load_paleos_all_properties(path)
        water.set_mantle_melt_water(24.0)
        wet = eos_export.load_paleos_all_properties(path)
        for name in _COLUMNS:
            np.testing.assert_array_equal(wet[name], dry[name], err_msg=name)


@pytest.mark.physics_invariant
def test_the_aragog_tables_hold_the_diluted_melt(tmp_path):
    """In the P-T tables of Aragog 8 wt% of water adds lambda to the entropy of the melt and
    changes no other file."""
    solid, liquid = _table(tmp_path, 'solid.dat', label='solid-lpcen'), _table(tmp_path)
    set_melt_heat('twostate')

    def written(wt_pct):
        water.set_mantle_melt_water(wt_pct)
        folder = tmp_path / f'{wt_pct:g}'
        eos_export.generate_aragog_pt_tables_2phase(
            solid, liquid, P_range=(1e10, 1e11), n_P=6, n_T=8, output_dir=folder
        )
        return {file.name: np.genfromtxt(file) for file in folder.iterdir()}

    dry, wet = written(0.0), written(8.0)
    assert wet.keys() == dry.keys() and len(dry) == 8 and 'entropy_melt.dat' in dry
    for name, rows in dry.items():
        gain = np.zeros_like(rows)
        if name == 'entropy_melt.dat':
            gain[:, 2] = _dilution(8.0)  # columns: P, T, value
        np.testing.assert_allclose(wet[name] - rows, gain, rtol=1e-4, err_msg=name)


def _tables_with(dS_factor):
    """Entropy of a solid and a melt whose difference on the dry liquidus is ``dS_factor`` times
    that of the code and grows by 600 J/(kg K) per unit of ln T: at the liquidus of 24 wt% it is
    17 to 45 % smaller."""
    log_p, log_t = np.linspace(5.0, 12.2, 200), np.linspace(3.0, 4.2, 40)
    cells = np.ones((200, 40), bool)
    melt = twostate_grids(log_p.tobytes(), log_t.tobytes(), cells.tobytes())['s']
    dS = np.interp(np.log1p(10.0**log_p / 1e10), np.log1p(np.array(_P_GPA) / 10.0), _DS)
    lam = _dilution(water.get_mantle_melt_water())
    T_ratio = 10.0**log_t / equilibrium_liquidus(10.0**log_p)[:, None]
    solid = melt - dS_factor * dS[:, None] - 600.0 * np.log(T_ratio)
    return tuple(eos_export._build_interpolator(log_p, log_t, s) for s in (solid, melt + lam))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('wt_pct', [0.01, 24.0])
def test_a_table_set_with_another_entropy_of_melting_is_refused(equilibrium, wt_pct):
    """A wet build passes for tables whose entropy of melting is within 6 % of that of the curve
    and stops for 7 % less, 7 % more and a gap. A dry build checks nothing."""
    P = np.geomspace(1e5, 1.5e12, 300)
    water.set_mantle_melt_water(wt_pct)
    curves = 0.8 * mantle_liquidus()(P), mantle_liquidus()(P)
    for factor in (1.0, 0.95, 1.05):
        eos_export._check_wet_curve(P, *curves, *_tables_with(factor))
    solid, melt = _tables_with(1.0)

    def gap(state):
        """The solid without states around 100 GPa."""
        return np.where(np.abs(state[:, 0] - 11.0) < 0.1, np.nan, solid(state))

    for wrong, off in (
        (_tables_with(0.93), '7'),
        (_tables_with(1.07), '7'),
        ((gap, melt), 'nan'),
    ):
        with pytest.raises(ValueError, match=f'entropy of melting .* is {off}'):
            eos_export._check_wet_curve(P, *curves, *wrong)
    water.set_mantle_melt_water(0.0)
    assert eos_export._check_wet_curve(P, *curves, gap, melt) is None


@pytest.mark.physics_invariant
def test_a_build_takes_the_2_curves_of_one_water_content(equilibrium, monkeypatch):
    """The build stops for a liquidus that is right at 25 GPa alone, for the curve of 8.01 wt%, for
    one that falls with pressure, for a solidus of dry rock, also where it is below the
    liquidus, and for a solidus above the liquidus."""
    P = np.geomspace(1e5, 1.5e12, 300)
    water.set_mantle_melt_water(8.01)
    other = mantle_liquidus()(P)
    water.set_mantle_melt_water(8.0)
    good, tables = mantle_liquidus()(P), _tables_with(1.0)
    dry = equilibrium_liquidus(P)
    share = mantle_liquidus()(25e9) / equilibrium_liquidus(25e9)
    for wrong in (share * dry, other, np.full(P.size, np.nan)):
        with pytest.raises(ValueError, match='must be that of mantle_liquidus'):
            eos_export._check_wet_curve(P, 0.8 * wrong, wrong, *tables)
    for solidus in (0.8 * dry, 1.05 * good, np.full(P.size, np.nan)):
        with pytest.raises(ValueError, match='same share of the liquidus'):
            eos_export._check_wet_curve(P, solidus, good, *tables)
    eos_export._check_wet_curve(P, 0.8 * good, good, *tables)
    falling = good - 200.0 * (P > 50e9)
    monkeypatch.setattr(eos_export, 'mantle_liquidus', lambda: lambda p: falling)
    with pytest.raises(ValueError, match='rise with pressure'):
        eos_export._check_wet_curve(P, 0.8 * falling, falling, *tables)


@pytest.mark.parametrize(
    'export',
    [eos_export.generate_spider_phase_boundaries, eos_export.generate_spider_eos_tables],
)
def test_an_export_to_a_low_pressure_refuses_the_solidus_of_dry_rock(equilibrium, export):
    """Up to 0.1 GPa the solidus of dry rock is one share of the liquidus of 0.01 wt%. Both
    exports stop all the same, before they read a table."""
    dry_solidus = derive_solidus_from_liquidus(mantle_liquidus(), 0.8)
    water.set_mantle_melt_water(0.01)
    curves = {'solidus_func': dry_solidus, 'liquidus_func': mantle_liquidus()}
    P = np.geomspace(1e5, 1e8, 30)
    assert np.ptp(dry_solidus(P) / mantle_liquidus()(P)) < 1e-6
    files = dict.fromkeys(('eos_file', 'solid_eos_file', 'liquid_eos_file'), 'no.dat')
    with pytest.raises(ValueError, match='same share of the liquidus'):
        export(P_range=(1e5, 1e8), liquidus_curve='exact', **curves, **files)


@pytest.mark.parametrize('name', ['phase boundaries', 'P-S tables'])
def test_an_export_that_does_not_fit_writes_no_file(equilibrium, tmp_path, name):
    """With water both exports stop before the first file for the solidus of dry rock, and for
    made tables whose entropy of melting is not that of the curve."""
    export = {
        'phase boundaries': eos_export.generate_spider_phase_boundaries,
        'P-S tables': eos_export.generate_spider_eos_tables,
    }[name]
    solid = _table(tmp_path, 'solid.dat', label='solid-lpcen', shift=-900.0)
    dry = derive_solidus_from_liquidus(mantle_liquidus(), 0.8)
    water.set_mantle_melt_water(4.0)
    liquidus, out = mantle_liquidus(), tmp_path / 'out'
    inputs = {'eos_file': solid, 'liquidus_func': liquidus, 'output_dir': out, 'n_P': 5}
    inputs |= {'solid_eos_file': solid, 'liquid_eos_file': _table(tmp_path)}
    inputs |= {'P_range': (1e9, 1e11), 'liquidus_curve': 'exact'}
    for solidus, reason in (
        (dry, 'same share of the liquidus'),
        (derive_solidus_from_liquidus(liquidus, 0.8), 'entropy of melting'),
    ):
        with pytest.raises(ValueError, match=reason):
            export(solidus_func=solidus, **inputs)
        assert not list(out.glob('*'))


# Measured melting temperatures


def _rows(name):
    """The rows of a data file, without its comments."""
    with open(_DATA / name) as file:
        return list(csv.DictReader(line for line in file if not line.startswith('#')))


def _code(P_GPa, wt_pct):
    """Liquidus of the code [K] for a water content."""
    water.set_mantle_melt_water(wt_pct)
    return mantle_liquidus()(P_GPa * 1e9)


_WRONG = {
    'dry': lambda P, w: equilibrium_liquidus(P * 1e9),
    'Katz': lambda P, w: equilibrium_liquidus(P * 1e9) - 43.0 * w**0.75,
    'molecules': lambda P, w: _wet(equilibrium_liquidus(P * 1e9), P, w, per_water=1.0),
    '111 g/mol': lambda P, w: _wet(equilibrium_liquidus(P * 1e9), P, w, silicate=111.0),
}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_samples_with_and_without_crystals(equilibrium, validation_plot):
    """43 of 49 samples of MgSiO3 with 4 to 15 wt% of water at 6 and 13 GPa lie on the right side
    of the liquidus: colder with crystals, hotter without. 5 others miss it by at most 50 K, the
    error of the temperature. The sample at 13 GPa, 1700 C and 11.9 wt% misses it by 171 K.

    The dry curve misses 13 samples by more than 50 K, water as molecules 13, the fall of Katz
    et al. (2003) at 1 bar 12, and a silicate unit of 111 g/mol 9.

    Reference: Novella 2013, Tables 5.1 to 5.3, https://epub.uni-bayreuth.de/1799, and Novella
    et al. 2017, https://doi.org/10.1016/j.gca.2016.12.042. See
    ``docs/Validation/mantle_melt_water.md``.
    """
    rows = _rows('mgsio3_water_melting.csv')
    P, T, w = (np.array([float(r[k]) for r in rows]) for k in ('p_gpa', 't_c', 'water_wt_pct'))
    T, crystals = T + 273.15, np.array([r['state'] == 'crystals' for r in rows])

    def misses(curve):
        """Kelvin on the wrong side of the curve, for each sample on it."""
        above = np.array([curve(p, x) for p, x in zip(P, w)]) - T
        return np.sort(np.abs(above[(above > 0) != crystals]))[::-1]

    found = misses(_code)
    assert len(rows) == 49 and len(found) == 6
    np.testing.assert_allclose(found, (171, 34, 34, 25, 17, 15), atol=1.0)
    assert (found[1:] < 50.0).all()
    large = {name: int((misses(curve) > 50.0).sum()) for name, curve in _WRONG.items()}
    assert large == {'dry': 13, 'Katz': 12, 'molecules': 13, '111 g/mol': 9}

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), sharey=True)
        ink, x = plt.rcParams['text.color'], np.linspace(0.01, 16.0, 20)
        for ax, p in zip(axes, (6.0, 13.0)):
            first = ax is axes[0]
            curve = [_code(p, v) - 273.15 for v in x]
            ax.plot(x, curve, color='C1', label='liquidus with water' if first else None)
            dry = [equilibrium_liquidus(p * 1e9) - 273.15] * 2
            ax.plot(
                x[[0, -1]], dry, color='C2', ls='--', label='dry liquidus' if first else None
            )
            for held, face, name in (
                (crystals, ink, 'crystals and melt'),
                (~crystals, 'none', 'melt only'),
            ):
                k = held & (P == p)
                label = name if first else None
                ax.plot(w[k], T[k] - 273.15, 'o', color=ink, mfc=face, ms=5, label=label)
            ax.set_title(f'{p:.0f} GPa', fontweight='normal')
            ax.set_xlabel('Water in the sample [wt%]')
        axes[0].set_ylabel(r'Temperature [$^\circ$C]')
        legend_below(fig, ncol=4)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_samples')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_drop_of_the_melting_temperature_of_peridotite(equilibrium, validation_plot):
    """At 3.5 GPa the fall of the melting temperature of peridotite agrees with 12 runs with less
    than 13 wt% of water: mean within 15 K, each within 50 K. The 4 runs with 16.5 to 23.4 wt%
    are at most 100 K off: the law is too strong there.

    The dry curve, the fall of Katz et al. (2003) at 1 bar, water as molecules and a silicate
    unit of 1 oxygen (33.5 g/mol) miss a limit.

    Reference: Tenner et al. 2012, Table 5, https://doi.org/10.1029/2011GC003942. See
    ``docs/Validation/mantle_melt_water.md``.
    """
    rows = _rows('peridotite_water_melting.csv')
    T, w, drop = (
        np.array([float(r[k]) for r in rows]) for k in ('t_c', 'water_wt_pct', 'drop')
    )
    dry = T + 273.15 + drop  # K, peridotite without water and with the same melt fraction
    low = w < 13.0

    def miss(curve):
        """Fall of the law minus the measured one [K]; the ratio wet to dry is that of MgSiO3."""
        ratio = np.array([curve(3.5, x) for x in w]) / equilibrium_liquidus(3.5e9)
        return dry * (1.0 - ratio) - drop

    found = miss(_code)
    assert low.sum() == 12 and w[~low].min() == pytest.approx(16.5)
    assert abs(found[low].mean()) < 15.0 and np.abs(found[low]).max() < 50.0
    assert np.abs(found[~low]).max() < 100.0
    pinned = found[low].mean(), np.abs(found[low]).max(), np.abs(found[~low]).max()
    np.testing.assert_allclose(pinned, (4.0, 38.0, 91.0), atol=1.0)
    others = _WRONG | {
        '33.5 g/mol': lambda P, w: _wet(equilibrium_liquidus(P * 1e9), P, w, silicate=33.5)
    }
    for name in ('dry', 'Katz', 'molecules', '33.5 g/mol'):
        wrong = miss(others[name])[low]
        assert abs(wrong.mean()) > 15.0 and np.abs(wrong).max() > 50.0, name

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        x, at = np.linspace(0.01, 24.0, 80), float(np.median(dry))
        for name, curve, color, style in (
            ('law of the code', _code, 'C1', '-'),
            ('water as molecules', _WRONG['molecules'], 'C2', '--'),
        ):
            ratio = np.array([curve(3.5, v) for v in x]) / equilibrium_liquidus(3.5e9)
            ax.plot(x, at * (1.0 - ratio), color=color, ls=style, label=name)
        ax.plot(w, drop, 'o', color=plt.rcParams['text.color'], ms=5, label='measured')
        ax.set_xlabel('Water in the melt [wt%]')
        ax.set_ylabel('Fall of the melting point [K]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_peridotite')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_mantle_rock_with_up_to_60_wt_pct_of_water(validation_plot):
    """The law against 90 experiments of 7 studies in Fig. 10 of Hirschmann et al. (2009).

    Below 24 wt% the mean difference of each study and pressure range is less than 90 K. Between
    24 and 40 wt%, at 14 to 24 GPa, the law falls too little in all 10 experiments: by 164 K in
    the mean and 225 K at most. These are the numbers that the option logs. The pressure of an
    experiment is the middle of the range in the figure. The figure takes the fall at the same
    melt fraction, which it does not give, so the law starts from the solidus of dry peridotite,
    as the curves of the figure do. From 100 K above it, the mean of the 10 is 135 K.

    Reference: Hirschmann et al. 2009, https://doi.org/10.1016/j.pepi.2009.04.001. See
    ``docs/Validation/mantle_melt_water.md``.
    """
    rows = _rows('peridotite_water_studies.csv')
    low, high, wt_pct, measured = (
        np.array([float(row[name]) for row in rows])
        for name in ('p_low_gpa', 'p_high_gpa', 'water_wt_pct', 'drop_k')
    )
    P = 0.5 * (low + high)
    dS = water.melting_entropy(P * 1e9)

    def miss(entropy, above=0.0):
        """Fall of the law minus the measured one [K], from ``above`` [K] over the dry solidus."""
        return (_peridotite_solidus(P) + above) * (1.0 - 1.0 / (1.0 + entropy / dS)) - measured

    dilution = np.array([water.dilution_entropy(w) for w in wt_pct])
    law = miss(dilution)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row['study'], low[i], high[i]), []).append(i)
    means = [law[i].mean() for i in groups.values() if wt_pct[i].max() < 24.0]
    assert len(means) == 6 and np.abs(means).max() < 90.0
    counts, table = zip(*((len(i), law[i].mean()) for _, i in sorted(groups.items())))
    assert counts == (14, 19, 11, 12, 7, 5, 4, 3, 8, 7)
    np.testing.assert_allclose(table, [6, 19, -39, -36, -162, -152, 101, -21, -41, 85], atol=1)
    wet = (wt_pct > 24.0) & (wt_pct < 40.0)
    assert {rows[i]['study'] for i in np.flatnonzero(wet)} == {'Kawamoto (2004)'}
    assert wet.sum() == 10 and low[wet].min() == 14.0 and high[wet].max() == 24.0
    assert wt_pct.max() == pytest.approx(60.2, abs=0.1)
    assert law[wet].mean() == pytest.approx(-164.0, abs=1.5)
    assert law[wet].min() == pytest.approx(-225.0, abs=1.5)
    assert law[wet].max() < 0.0
    assert miss(dilution, above=100.0)[wet].mean() == pytest.approx(-135.0, abs=1.5)
    molecules = miss(_dilution(wt_pct, per_water=1.0))
    assert molecules[wet].mean() < -300.0  # water as molecules is further off

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        for style, label, i in (
            ('o', '1 to 3 GPa', high < 5.0),
            ('D', '5 to 11 GPa', (low >= 5.0) & (high <= 11.0)),
            ('s', '10 to 17 GPa', (low == 10.0) & (high == 17.0)),
            ('v', '19.5 to 25 GPa', low == 19.5),
            ('^', '14 to 24 GPa', (low >= 14.0) & (high <= 24.0)),
        ):
            ax.plot(wt_pct[i], law[i], style, ms=5, mfc='none', label=label)
        ax.axhline(0.0, color=plt.rcParams['text.color'], lw=1.0)
        ax.set_xlabel('Water in the melt [wt%]')
        ax.set_ylabel('Law minus data [K]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_studies')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_wet_point_at_24_gpa(equilibrium, validation_plot):
    """At 24 GPa about 13 wt% of water lowers the 2480 C at which bridgmanite melts to within
    100 K of 2100 C, where a melt was found beside bridgmanite and stishovite.

    The case is weak: the melt is that of a peridotite, 2 solids are present, and its water is
    an estimate. No melting point with a known water content exists above 26 GPa.

    Reference: Xie et al. 2024, Table 1, run S7705, and p. 5,
    https://doi.org/10.1016/j.epsl.2024.118651. See ``docs/Validation/mantle_melt_water.md``.
    """
    dry, measured = 2480.0, 2100.0

    def law(curve, wt_pct):
        """Melting temperature [C]; the ratio wet to dry is that of MgSiO3."""
        ratio = curve(24.0, wt_pct) / equilibrium_liquidus(24e9)
        return (dry + 273.15) * ratio - 273.15

    found = law(_code, 13.0)
    assert abs(found - measured) < 100.0
    assert found == pytest.approx(2037.0, abs=1.0)
    for name in ('dry', 'molecules'):
        assert abs(law(_WRONG[name], 13.0) - measured) > 100.0, name

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        x = np.linspace(0.01, 24.0, 60)
        for name, curve, color, style in (
            ('law of the code', _code, 'C1', '-'),
            ('water as molecules', _WRONG['molecules'], 'C2', '--'),
        ):
            ax.plot(x, [law(curve, v) for v in x], color=color, ls=style, label=name)
        ax.plot(
            [13.0],
            [measured],
            'o',
            color=plt.rcParams['text.color'],
            ms=6,
            label='run at 24 GPa',
        )
        ax.set_xlabel('Water in the melt [wt%]')
        ax.set_ylabel(r'Melting point [$^\circ$C]')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'mantle_melt_water_24_gpa')
