"""Heat that a planet takes up at 1 bar while it warms and melts (``zalmoxis.energetics``).

The unit tests build iron and rock with constant heat capacities, for which the heat has a closed
form. The pinned test compares the heat from the PALEOS tables with the NIST-JANAF tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from zalmoxis.energetics import (
    incompressible_binding_energies,
    isobaric_heat_curve,
    retained_heat,
    warmed_temperature,
)

P0 = 1.0e5
T_FE, L_FE, C_FE = 1800.0, 2.5e5, 800.0  # melting point [K], heat of melting, heat capacity
C_SOL, C_LIQ, L_ROCK = 1200.0, 1700.0, 7.0e5  # rock: heat capacities, heat of melting at T_LIQ
T_SOL, T_LIQ = 1500.0, 1900.0


def _write(path, T, h, s, pressures=(P0, 1.0e6)):
    """Write a PALEOS table with the enthalpy ``h`` [J/kg] and entropy ``s`` [J/kg/K]."""
    rho = 4000.0
    rows = [
        f'{P:.8e} {t:.12e} {rho} {hi - P / rho:.12e} {si:.12e} 1.0 1.0 1.0 0.3 solid\n'
        for P in pressures
        for t, hi, si in zip(T, h, s)
    ]
    path.write_text('# synthetic\n' + ''.join(rows))
    return str(path)


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Iron, solid rock and liquid rock with constant heat capacities.

    The enthalpy of the iron table jumps by 4 times the heat of melting that its entropy gives.
    """
    folder = tmp_path_factory.mktemp('tables')
    T = np.geomspace(100.0, 6000.0, 1200)
    above = T > T_FE
    iron = _write(
        folder / 'iron.dat',
        T,
        C_FE * T + 4 * L_FE * above,
        C_FE * np.log(T) + L_FE / T_FE * above,
    )
    solid = _write(
        folder / 'solid.dat', T[T < 2500], C_SOL * T[T < 2500], C_SOL * np.log(T[T < 2500])
    )
    offset = C_SOL * T_LIQ + L_ROCK - C_LIQ * T_LIQ
    hot = T[(T > 1000) & (T < 5000)]
    liquid = _write(folder / 'liquid.dat', hot, C_LIQ * hot + offset, C_LIQ * np.log(hot))
    return iron, solid, liquid


def _curve(tables, cmf=0.32, solidus=T_SOL, liquidus=T_LIQ, **kwargs):
    return isobaric_heat_curve(*tables, lambda P: solidus, lambda P: liquidus, cmf, **kwargs)


def _exact_rock(T, solidus=T_SOL, liquidus=T_LIQ):
    """Heat of the rock from 300 K to ``T``: the mixture of the 2 phases at ``T`` that has the
    melt fraction linear in temperature."""
    solid = C_SOL * (T - 300.0)
    liquid = C_SOL * (T_LIQ - 300.0) + L_ROCK + C_LIQ * (T - T_LIQ)
    phi = np.clip((T - solidus) / (liquidus - solidus), 0.0, 1.0)
    return (1 - phi) * solid + phi * liquid


@pytest.mark.unit
class TestHeatCurve:
    """Enthalpy of rock and iron at 1 bar, with the heat of melting of both."""

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('T', [900.0, 1500.0, 1700.0, 1900.0, 3000.0])
    def test_the_rock_takes_the_heat_of_melting_over_the_melting_interval(self, tables, T):
        """Without iron the heat is that of the solid, of the mixture of both phases, or of the melt.

        At 3000 K a curve without the heat of melting is 15 % too low. At 1700 K, half molten, a
        straight line between the ends of the interval is 2.5 % too high.
        """
        curve = _curve(tables, cmf=0.0)
        heat = np.interp(T, *curve) - np.interp(300.0, *curve)
        assert heat == pytest.approx(_exact_rock(T), rel=1e-4)
        assert L_ROCK > 0.14 * heat
        if T == 1700.0:
            straight = (_exact_rock(T_SOL) + _exact_rock(T_LIQ)) / 2
            assert straight / heat > 1.02

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('T, melted', [(1500.0, 0.0), (2500.0, 1.0)])
    def test_the_iron_melts_with_the_heat_of_its_entropy(self, tables, T, melted):
        """A pure iron planet takes T ds, not the jump of the enthalpy column, 4 times larger."""
        curve = _curve(tables, cmf=1.0)
        heat = np.interp(T, *curve) - np.interp(300.0, *curve)
        exact = C_FE * (T - 300.0) + melted * L_FE
        assert heat == pytest.approx(exact, rel=1e-3)
        assert exact + 3 * L_FE > 1.3 * heat

    @pytest.mark.physics_invariant
    def test_the_planet_is_the_mass_mean_of_rock_and_iron(self, tables):
        """The curve is linear in the core mass fraction, and it rises with temperature."""
        parts = [_curve(tables, cmf=x) for x in (0.0, 0.32, 1.0)]
        T = np.linspace(300.0, 4900.0, 40)
        rock, planet, iron = (np.interp(T, *c) - np.interp(300.0, *c) for c in parts)
        np.testing.assert_allclose(planet, 0.68 * rock + 0.32 * iron, rtol=1e-9, atol=1e-6)
        assert np.all(np.diff(parts[1][1]) > 0) and np.all(np.diff(parts[1][0]) > 0)
        assert parts[1][0][[0, -1]] == pytest.approx([100.0, 5000.0], rel=0.01)

    @pytest.mark.physics_invariant
    def test_another_melting_curve_gives_another_heat(self, tables):
        """A liquidus 300 K lower melts the rock earlier: the same heat gives a colder planet."""
        cold, hot = (
            warmed_temperature(300.0, 1.8e6, _curve(tables, 0.0, *pair))
            for pair in ((1280.0, 1600.0), (T_SOL, T_LIQ))
        )
        assert _exact_rock(cold, 1280.0, 1600.0) == pytest.approx(1.8e6, rel=1e-4)
        assert _exact_rock(hot) == pytest.approx(1.8e6, rel=1e-4)
        assert 30.0 < hot - cold

    @pytest.mark.physics_invariant
    def test_a_solidus_equal_to_the_liquidus_melts_the_rock_at_one_temperature(self, tables):
        """With no melting interval the heat of melting is taken up within 1 K of the liquidus."""
        curve = _curve(tables, 0.0, solidus=T_LIQ)
        step = np.interp([T_LIQ - 0.5, T_LIQ + 0.5], *curve)
        assert np.diff(step)[0] == pytest.approx(L_ROCK, rel=0.01)
        assert np.all(np.isfinite(curve[1]))

    @pytest.mark.parametrize(
        'solidus, liquidus',
        [
            (2000.0, 2700.0),
            (2400.0, 5500.0),
            (900.0, 1900.0),
            (1900.0, 1500.0),
            (np.nan, 1900.0),
        ],
        ids=['above-solid', 'above-liquid', 'below-liquid', 'reversed', 'nan'],
    )
    def test_a_melting_curve_outside_the_tables_is_refused(self, tables, solidus, liquidus):
        """Both tables must hold the melting interval."""
        with pytest.raises(ValueError, match='solidus .* liquidus') as err:
            _curve(tables, solidus=solidus, liquidus=liquidus)
        assert '1 bar' in str(err.value) or '1e+05 Pa' in str(err.value)

    def test_a_pressure_that_is_no_row_of_the_table_is_refused(self, tables):
        """The curve reads 1 isobar of the tables: 10 bar is in them, 3 bar is not."""
        assert _curve(tables, pressure=1.0e6)[0].size > 100
        with pytest.raises(ValueError, match='no row at 3e.05 Pa'):
            _curve(tables, pressure=3.0e5)

    @pytest.mark.parametrize('cmf', [-0.1, 1.1, float('nan')])
    def test_a_core_fraction_outside_0_to_1_is_refused(self, tables, cmf):
        """The message names the core mass fraction."""
        with pytest.raises(ValueError, match='core_mass_fraction') as err:
            _curve(tables, cmf=cmf)
        assert str(cmf) in str(err.value)


@pytest.mark.unit
class TestRetainedHeat:
    """Heat per kg that the planet keeps of its growth and of its core formation."""

    @pytest.mark.physics_invariant
    def test_the_two_heats_are_the_shares_of_the_binding_energies(self):
        """0.04 of the mixed energy and 0.50 of the difference, per kg."""
        mixed, layered = incompressible_binding_energies(6e24, 0.32)
        growth, core = retained_heat(6e24, 0.32)
        assert growth == pytest.approx(0.04 * mixed / 6e24, rel=1e-12)
        assert core == pytest.approx(0.50 * (layered - mixed) / 6e24, rel=1e-9)
        assert growth > core > 0.5e6

    @pytest.mark.parametrize('cmf', [0.0, 1.0])
    def test_one_material_keeps_no_heat_of_core_formation(self, cmf):
        """Rounding of 2 equal energies gives no negative heat."""
        growth, core = retained_heat(6e24, cmf)
        assert core == pytest.approx(0.0, abs=1e-6 * growth)
        assert core >= 0.0

    @given(st.floats().filter(lambda share: not 0.0 <= share <= 1.0))
    @example(1.0000001)
    @example(-0.1)
    @example(float('nan'))
    def test_a_share_outside_0_to_1_is_refused(self, share):
        """A planet keeps no more heat than its growth and its core formation release."""
        with pytest.raises(ValueError, match='shares of the retained heat must be in 0 to 1'):
            retained_heat(6e24, 0.32, f_accretion=share)
        with pytest.raises(ValueError, match='shares of the retained heat must be in 0 to 1'):
            retained_heat(6e24, 0.32, f_differentiation=share)

    @pytest.mark.parametrize('value', [0.0, -6e24, float('nan'), float('inf')])
    def test_a_planet_without_a_mass_or_a_density_is_refused(self, value):
        """A negative mass would give a positive heat: both energies grow with its square."""
        for call in (
            lambda: retained_heat(value, 0.32),
            lambda: incompressible_binding_energies(6e24, 0.32, rho_iron=value),
            lambda: incompressible_binding_energies(6e24, 0.32, rho_silicate=value),
        ):
            with pytest.raises(
                ValueError, match='mass and the densities must be finite and above 0'
            ):
                call()


@pytest.mark.unit
class TestWarmedTemperature:
    """The temperature at which the planet has taken up its heat."""

    @pytest.mark.physics_invariant
    @settings(max_examples=200, deadline=None)
    @given(st.floats(100.0, 4000.0), st.floats(0.0, 1.0), st.floats(0.0, 1.0))
    @example(100.0, 1.0, 0.0)
    @example(T_LIQ, 0.0, 1.0)
    def test_the_heat_of_the_result_is_the_heat_given(self, tables, T_start, part, cmf):
        """Every heat up to the end of the curve comes back, and no result is below the start."""
        T, H = _curve(tables, cmf)
        heat = part * (H[-1] - np.interp(T_start, T, H))
        result = warmed_temperature(T_start, heat, (T, H))
        assert np.interp(result, T, H) - np.interp(T_start, T, H) == pytest.approx(
            heat, rel=1e-9, abs=1e-8 * H[-1]
        )
        assert T_start * (1 - 1e-12) <= result <= T[-1]

    def test_a_heat_beyond_the_curve_names_the_temperature_and_the_end(self, tables):
        """The error gives the temperature with the last slope continued, and the last value."""
        curve = _curve(tables, 0.0)
        beyond = _exact_rock(5300.0)
        with pytest.raises(
            ValueError, match=r'5300 K, above the end of the tables at (49\d\d|5000) K'
        ):
            warmed_temperature(300.0, beyond, curve)
        with pytest.raises(ValueError, match='above the end of the tables at 3000 K'):
            warmed_temperature(300.0, _exact_rock(3100.0), curve, T_end=3000.0)
        assert warmed_temperature(300.0, _exact_rock(2999.0), curve, T_end=3000.0) < 3000.0

    @pytest.mark.physics_invariant
    def test_the_error_names_the_temperature_of_the_curve_below_its_end(self, tables):
        """Where only ``T_end`` limits the result, the curve still gives the temperature."""
        curve = T, H = _curve(tables, 0.0)
        for T_hot in (1300.0, 3100.0):
            heat = np.interp(T_hot, T, H) - np.interp(300.0, T, H)
            with pytest.raises(ValueError, match=f'to {T_hot:.0f} K, above the end'):
                warmed_temperature(300.0, heat, curve, T_end=1000.0)

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('heat', [0.0, 1e6])
    def test_a_start_above_the_tables_is_refused(self, tables, heat):
        """The end of the tables is no temperature that a hotter planet cools to."""
        curve = _curve(tables)
        with pytest.raises(ValueError, match='start temperature of 6000 K is above the end'):
            warmed_temperature(6000.0, heat, curve)
        with pytest.raises(ValueError, match='above the end of the tables at 2500 K'):
            warmed_temperature(2600.0, heat, curve, T_end=2500.0)
        assert warmed_temperature(2500.0, 0.0, curve, T_end=2500.0) == pytest.approx(2500.0)

    def test_a_start_below_the_tables_counts_as_their_lowest_temperature(self, tables):
        """At 40 K the planet starts from the 100 K of the tables, and the heat adds to that."""
        curve = _curve(tables)
        assert warmed_temperature(40.0, 1e6, curve) == warmed_temperature(100.0, 1e6, curve)
        assert warmed_temperature(40.0, 0.0, curve) == pytest.approx(100.0, rel=1e-9)

    @pytest.mark.parametrize('heat', [0.0, 1e6])
    @pytest.mark.parametrize('T_end', [float('nan'), 60.0, -1.0])
    def test_an_end_that_no_temperature_can_reach_is_refused(self, tables, heat, T_end):
        """With NaN, or an end below the 100 K of the first table row, no result is right."""
        with pytest.raises(ValueError, match='above the end of the tables') as err:
            warmed_temperature(40.0, heat, _curve(tables), T_end=T_end)
        assert f'at {T_end:.0f} K' in str(err.value)

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('heat', [0.0, 1e-9])
    def test_no_heat_leaves_the_planet_colder_than_its_start(self, tables, heat):
        """The round-off of the 2 interpolations stays above the start temperature."""
        curve = _curve(tables)
        starts = np.linspace(110.0, 4000.0, 3000)
        warmed = np.array([warmed_temperature(T, heat, curve) for T in starts])
        assert np.all(warmed >= starts)
        np.testing.assert_allclose(warmed, starts, rtol=1e-10)

    @pytest.mark.parametrize('T_start', [0.0, -3.0, float('nan'), float('inf')])
    def test_a_start_that_is_no_temperature_is_refused(self, tables, T_start):
        """Zero, a negative value, NaN and infinity stop with their value."""
        with pytest.raises(ValueError, match='finite and above 0 K') as err:
            warmed_temperature(T_start, 1e6, _curve(tables))
        assert str(T_start) in str(err.value)

    @pytest.mark.parametrize('heat', [-1.0, float('nan'), float('inf')])
    def test_a_heat_that_is_negative_or_not_finite_is_refused(self, tables, heat):
        """No temperature belongs to such a heat."""
        with pytest.raises(ValueError, match='heat'):
            warmed_temperature(300.0, heat, _curve(tables))


@pytest.mark.integration
@pytest.mark.timeout(300)
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_heat_of_rock_and_iron_against_the_janaf_tables(validation_plot):
    """Heat of MgSiO3 and iron at 1 bar from 298 K: PALEOS tables against NIST-JANAF.

    Reference: Chase (1998), NIST-JANAF Thermochemical Tables, 4th edition, tables Fe-007 and
    Mg-014. Solid iron agrees within 6 %, solid rock within 8 % and the heat of melting of the rock
    within 5 %. The melts take more heat than in JANAF, up to 35 % for the rock at 3000 K.
    The enthalpy column of the iron table is outside the limit for liquid iron.
    """
    from zalmoxis.config import load_material_dictionaries
    from zalmoxis.energetics import _isobar
    from zalmoxis.melting_curves import paleos_liquidus

    registry = load_material_dictionaries()
    pair = registry['PALEOS-2phase:MgSiO3']
    files = [registry['PALEOS:iron'], pair['solid_mantle'], pair['melted_mantle']]
    files = [entry['eos_file'] for entry in files]
    if not all(Path(f).is_file() for f in files):
        pytest.skip('PALEOS tables are not on this machine')

    data = Path(__file__).parent / 'validation' / 'data' / 'janaf1998_heat_fe_mgsio3.csv'
    names, *columns = np.loadtxt(data, delimiter=',', skiprows=5, dtype=str, unpack=True)
    T_ref, H_ref = (c.astype(float) for c in columns)
    janaf, code = {}, {}
    for name, molar_mass, cmf in (('Fe', 55.847e-3, 1.0), ('MgSiO3', 100.3887e-3, 0.0)):
        rows = names == name
        janaf[name] = T_ref[rows], H_ref[rows] * 1e3 / molar_mass
        # Rock that melts at 1 temperature, as in JANAF
        T, h = isobaric_heat_curve(*files, paleos_liquidus, paleos_liquidus, cmf)
        code[name] = T, h - np.interp(298.15, T, h)

    def ratio(name, low, high):
        T, h = janaf[name]
        keep = (T >= low) & (T <= high)
        return np.interp(T[keep], *code[name]) / h[keep]

    T_liq = float(paleos_liquidus(P0))
    np.testing.assert_allclose(ratio('Fe', 400.0, 1800.0), 1.0, atol=0.06)
    np.testing.assert_allclose(ratio('MgSiO3', 400.0, 1800.0), 1.0, atol=0.08)
    melting = np.diff(np.interp([T_liq - 1.0, T_liq + 1.0], *code['MgSiO3']))[0]
    assert melting == pytest.approx((256.529 - 181.217) * 1e3 / 100.3887e-3, rel=0.05)
    for name, limit in (('Fe', 1.2), ('MgSiO3', 1.35)):
        hot = ratio(name, 1900.0, 3000.0)
        assert np.all((hot > 0.95) & (hot < limit)), (name, hot)
    T, h_column, _ = _isobar(files[0], P0)
    h_column = h_column - np.interp(298.15, T, h_column)
    assert np.interp(1900.0, T, h_column) / np.interp(1900.0, *janaf['Fe']) > 1.8

    def figure():
        import matplotlib.pyplot as plt

        from ._plot_checks import assert_text_clear, legend_below

        fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharex=True, sharey=True)
        titles = {'MgSiO3': '(a) Rock', 'Fe': '(b) Iron'}
        for ax, (name, title) in zip(axes, titles.items()):
            T_code, h = code[name]
            keep = np.flatnonzero((T_code > 298.15) & (T_code < 3000.0))[::2]
            ax.plot(T_code[keep], h[keep] / 1e6, '-', color='C0')
            T_dot, h_dot = (column[::3] for column in janaf[name])
            ax.plot(T_dot, h_dot / 1e6, 'o', ms=4, mfc='none', color='C1')
            ax.set(xlabel='Temperature [K]', xticks=[1000, 2000, 3000])
            ax.set_title(title, loc='left', fontsize='medium')
        axes[0].set(ylabel='Heat from 298 K [MJ/kg]')
        keep = (T > 298.15) & (T < 3000.0)
        axes[1].plot(T[keep], h_column[keep] / 1e6, ':', color='C2')
        axes[0].plot([], [], '-', color='C0', label='code')
        axes[0].plot([], [], ':', color='C2', label='iron table, enthalpy')
        axes[0].plot([], [], 'o', ms=4, mfc='none', color='C1', label='NIST-JANAF')
        legend_below(fig, ncol=3)
        return assert_text_clear(fig)

    validation_plot(figure, 'energetics_heat_at_1_bar')
