"""Heat that a planet takes up at 1 bar while it warms and melts (``zalmoxis.energetics``).

The unit tests build iron and rock with constant heat capacities, for which the heat has a closed
form. The pinned test reads the PALEOS tables and checks them against the first law.
"""

from __future__ import annotations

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

    @pytest.mark.parametrize('share', [-0.1, float('nan'), float('inf')])
    def test_a_share_that_gives_no_heat_is_refused(self, share):
        """A negative or not finite share stops, for each of the 2 heats."""
        with pytest.raises(ValueError, match='retained heat'):
            retained_heat(6e24, 0.32, f_accretion=share)
        with pytest.raises(ValueError, match='retained heat'):
            retained_heat(6e24, 0.32, f_differentiation=share)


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

    def test_a_start_below_the_tables_counts_as_their_lowest_temperature(self, tables):
        """At 40 K the planet starts from the 100 K of the tables, and the heat adds to that."""
        curve = _curve(tables)
        assert warmed_temperature(40.0, 1e6, curve) == warmed_temperature(100.0, 1e6, curve)
        assert warmed_temperature(40.0, 0.0, curve) == pytest.approx(100.0, rel=1e-9)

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
