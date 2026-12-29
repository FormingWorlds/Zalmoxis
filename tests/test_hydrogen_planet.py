"""Closed planets with one boundary between silicate melt and hydrogen gas.

Closed form, second integration and published gas masses for ``zalmoxis.hydrogen_planet``.
Each case also runs a plausible fault through the solver, which must miss the limit.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests._dissolved_planet import (
    H2_FLOOR,
    melt_adiabat,
    own_planet,
    reference_rows,
    table_density,
    table_path,
)
from tests._plot_checks import assert_text_clear, legend_below
from zalmoxis import hydrogen_planet as hp
from zalmoxis.constants import G, earth_mass
from zalmoxis.hydrogen_planet import HYDROGEN, IRON, SILICATE, ClosedPlanet, solve_closed_planet
from zalmoxis.hydrogen_saturation import (
    GILMORE2026,
    FluidPair,
    coexisting_fluids,
    critical_temperature,
)
from zalmoxis.mixing import LayerMixture, VolatileProfile, calculate_mixed_density_batch

GPA = 1e9
CORE = 0.325  # iron, part of the planet mass
# Lowest and highest dissolved share in % for (Earth masses, K), as the explanation page quotes
RANGES = {(1, 3000): (4, 47), (5, 3000): (20, 82), (10, 3000): (55, 91)}
RANGES |= {(1, 3400): (10, 65), (5, 3400): (66, 94), (10, 3400): (81, 97)}
ONE_UNIT = GILMORE2026._replace(units=1)


def _planet(mass_earth, temperature, h2=0.03, **options):
    """Solve a planet with ``h2`` of the mass outside its iron core of 32.5 %."""
    for name in (IRON, SILICATE, HYDROGEN):
        table_path(name)
    M = mass_earth * earth_mass
    return solve_closed_planet(M, CORE * M, h2 * (1 - CORE) * M, temperature, **options)


def _molten(P):
    """Liquidus in K far below each planet of the tests."""
    return np.full(np.shape(P), 100.0)


# ---------------------------------------------------------------------------
# Closed form
# ---------------------------------------------------------------------------


def _constant_materials(monkeypatch, w_melt, w_fluid):
    """Give each material one density and both phases one composition."""
    rho = {IRON: 12000.0, SILICATE: 4000.0, HYDROGEN: 400.0}
    monkeypatch.setattr(
        hp._Tables, 'density', lambda self, name, P, T: np.full(np.shape(P), rho[name])
    )
    monkeypatch.setattr(hp._Tables, 'gradient', lambda self, name, P, T: np.zeros(np.shape(P)))
    monkeypatch.setattr(hp._Tables, 'require_inside', lambda *_: None)
    pair = FluidPair(False, False, 0.4, 0.95, w_melt, w_fluid)
    monkeypatch.setattr(hp, 'coexisting_fluids', lambda *_, **__: pair)
    monkeypatch.setattr(hp, 'fluid_hydrogen', lambda P, T, law: np.full(np.shape(P), w_fluid))
    return rho


def _closed_form(M, h2, w_melt, w_fluid, rho):
    """Return interface radius [m], base pressure [Pa] and dissolved share of 3 uniform layers."""
    core, outside = CORE * M, (1 - CORE) * M
    gas = outside * (h2 - w_melt) / (w_fluid - w_melt)
    volume = [
        core / rho[IRON],
        (outside - gas) * ((1 - w_melt) / rho[SILICATE] + w_melt / rho[HYDROGEN]),
        gas * ((1 - w_fluid) / rho[SILICATE] + w_fluid / rho[HYDROGEN]),
    ]
    R_b, R_top = (np.cbrt(3 * v / (4 * np.pi)) for v in (sum(volume[:2]), sum(volume)))
    rho_gas = gas / volume[2]
    m0 = M - gas - 4 / 3 * np.pi * rho_gas * R_b**3
    lift = m0 * (1 / R_b - 1 / R_top) + 2 / 3 * np.pi * rho_gas * (R_top**2 - R_b**2)
    share = (outside - gas) * w_melt / (h2 * outside)
    return R_b, 1e6 + G * rho_gas * lift, share


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(('mass_earth', 'h2'), [(1, 0.03), (5, 0.03), (10, 0.06)])
def test_uniform_layers_meet_the_closed_form(monkeypatch, mass_earth, h2):
    """Three uniform layers: interface radius to 0.1 km, base pressure to 1e-3 and dissolved
    share to 1e-6, for bases up to 13.7 GPa. H2 counted per kilogram of dry melt moves the radius
    by more than 3 km."""
    w_melt, w_fluid = 0.0146, 0.80
    rho = _constant_materials(monkeypatch, w_melt, w_fluid)
    monkeypatch.setattr(hp, 'load_material_dictionaries', dict)
    M = mass_earth * earth_mass
    options = dict(liquidus=_molten, wet_liquidus=False, cells=64)

    def solve():
        """Solve with the materials of the moment."""
        return solve_closed_planet(M, CORE * M, h2 * (1 - CORE) * M, 3000.0, **options)

    got = solve()
    R_b, P_b, share = _closed_form(M, h2, w_melt, w_fluid, rho)
    assert got.status == 'saturated' and got.melt_fraction == 1
    assert got.interface_radius == pytest.approx(R_b, abs=100)
    assert got.pressure == pytest.approx(P_b, rel=1e-3)
    assert got.share == pytest.approx(share, abs=1e-6)
    _constant_materials(monkeypatch, w_melt / (1 - w_melt), w_fluid)
    wrong = solve()
    assert abs(wrong.interface_radius - R_b) > 3e3
    assert wrong.share / share - 1 > 0.01


# ---------------------------------------------------------------------------
# Tables of the materials
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_planets_meet_the_second_integration(validation_plot):
    """1, 5 and 10 Earth masses with 3 % H2 outside the core at 3000 and 3400 K: radius of the
    interface to 1 km, dissolved share to 0.002 and base pressure to 0.2 % of a second
    integration (``hydrogen_planets.csv``)."""
    rows = reference_rows('hydrogen_planets.csv')
    got = [_planet(float(row['mass_earth']), float(row['T_K'])) for row in rows]
    assert {r.status for r in got} == {'saturated'}
    share = np.array([r.share for r in got])
    radius = np.array([r.interface_radius for r in got]) / 1e3
    np.testing.assert_allclose(share, rows['share'], atol=0.002, rtol=0)
    np.testing.assert_allclose(radius, rows['R_km'], atol=1.0, rtol=0)
    np.testing.assert_allclose([r.pressure / GPA for r in got], rows['P_GPa'], rtol=2e-3)
    np.testing.assert_allclose([r.melt_fraction for r in got], rows['melt'], atol=0.002)
    masses = np.array([1, 1.5, 2, 3, 4, 5, 6.5, 8, 10])
    lines = {T: [_planet(m, float(T), cells=64).share for m in masses] for T in (3000, 3400)}

    def figure():
        """Draw the dissolved share against the planet mass."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for T, line in lines.items():
            (drawn,) = ax.plot(masses, np.round(line, 3), label=f'Zalmoxis, {T} K')
            at = rows['T_K'] == T
            marks = dict(
                mfc='none', color=drawn.get_color(), label=f'Second integration, {T} K'
            )
            ax.plot(rows['mass_earth'][at], rows['share'][at], 'o', **marks)
        ax.set(xlabel='Planet mass [Earth masses]', ylabel='Dissolved part of all H$_2$ [1]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'hydrogen_planet_share')


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_faults_that_the_second_integration_sees(monkeypatch):
    """At 5 Earth masses and 3000 K each fault moves the dissolved share by more than 2 times
    the limit of 0.002: one silicate unit per MgSiO3, a fully molten mantle, the dry liquidus
    and H2 counted per kilogram of dry melt."""
    right = _planet(5, 3000.0).share
    moved = [
        _planet(5, 3000.0, law=ONE_UNIT).share - right,
        _planet(5, 3000.0, liquidus=_molten).share - right,
        _planet(5, 3000.0, wet_liquidus=False).share - right,
    ]

    def per_dry_melt(P, T, **options):
        """Return the fluids with H2 per dry melt in place of the mass fraction."""
        pair = coexisting_fluids(P, T, **options)
        if pair.one_fluid:
            return pair
        return replace(pair, w_melt=pair.w_melt / (1 - pair.w_melt))

    monkeypatch.setattr(hp, 'coexisting_fluids', per_dry_melt)
    moved.append(_planet(5, 3000.0).share - right)
    assert moved == pytest.approx([-0.130, 0.117, -0.164, 0.006], abs=0.001)
    assert min(map(abs, moved)) > 0.004


@pytest.mark.integration
@pytest.mark.timeout(600)
def test_ranges_of_the_share():
    """The quoted ranges are the ends of 41 stored calculations. The published law, the
    dry liquidus and the 2 parameter sets with the lowest and the highest share give the stored
    shares again at 5 Earth masses, 3000 and 3400 K."""
    rows = reference_rows('hydrogen_share_ranges.csv')
    shares = np.array([[row[f'share_{m}_{T}'] for row in rows] for m, T in RANGES])
    assert shares.shape == (6, 41)
    ends = [(np.nanmin(s), np.nanmax(s)) for s in shares]
    assert [tuple(round(100 * x) for x in e) for e in ends] == list(RANGES.values())
    sets = np.flatnonzero([name.startswith('parameter set') for name in rows['case']])
    for T in (3000, 3400):
        stored = rows[f'share_5_{T}']
        order = sets[np.argsort(stored[sets])]
        for row in rows[[0, order[0], order[-1]]]:
            law = GILMORE2026._replace(**{k: float(row[k]) for k in ('a', 'b', 'tau', 'p0')})
            got = _planet(5, float(T), law=law, cells=96).share
            assert got == pytest.approx(row[f'share_5_{T}'], abs=2e-4)
        dry = _planet(5, float(T), wet_liquidus=False, cells=96).share
        assert dry == pytest.approx(stored[rows['case'] == 'dry liquidus'][0], abs=2e-4)


def _stable_phase(w, P, T):
    """Density [kg/m^3] of silicate in its stable phase with the H2 mass fraction ``w``."""
    volume = (1 - w) / table_density(SILICATE, P, T)
    return 1 / (volume + (w / table_density(HYDROGEN, max(P, H2_FLOOR), T) if w else 0))


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass_earth', [1, 5, 10])
def test_interior_meets_an_integration_without_zalmoxis(mass_earth):
    """Core and melt below the interface on one prescribed adiabat, 3000 K at 0.1 GPa: radius to
    1 km and central pressure to 0.1 % of ``own_planet``, which reads the table files itself. The
    H2 volume is 20 times the limit or more."""
    adiabat = melt_adiabat(3000.0, 1e8)
    got = _planet(mass_earth, lambda P: float(adiabat(P)), liquidus=_molten)
    core = CORE * mass_earth * earth_mass / got.interface_mass
    state = (got.temperature, got.pressure)
    radius, centre = own_planet(
        got.interface_mass, core, got.w_melt, *state, density=_stable_phase
    )
    assert got.status == 'saturated' and got.melt_fraction == pytest.approx(1, abs=1e-12)
    assert got.interface_radius == pytest.approx(radius, abs=1e3)
    assert got.central_pressure == pytest.approx(centre, rel=1e-3)
    dry, _ = own_planet(got.interface_mass, core, 0.0, *state, density=_stable_phase)
    assert radius - dry > 2e4


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('mass_earth', 'temperature', 'core'), [(1, 3400.0, 0.325), (3, 3485.0, 0.05)]
)
def test_slow_freezing_front_converges(mass_earth, temperature, core):
    """On 64 cells the depth where the silicate of these planets freezes moves by one cell in
    several steps. The interior still converges, to the radius of 256 cells within 5 km."""
    for name in (IRON, SILICATE, HYDROGEN):
        table_path(name)
    M = mass_earth * earth_mass
    masses = (M, core * M, 0.03 * (1 - core) * M)
    coarse, fine = (solve_closed_planet(*masses, temperature, cells=n) for n in (64, 256))
    assert (coarse.status, fine.status) == ('saturated', 'saturated')
    assert coarse.interface_radius == pytest.approx(fine.interface_radius, abs=5e3)
    assert coarse.share == pytest.approx(fine.share, abs=2e-3)


@pytest.mark.integration
@pytest.mark.timeout(600)
def test_interior_that_does_not_converge_raises(monkeypatch):
    """An iron density without a fixed value raises after 600 steps and returns no planet."""
    factor, density = [1.0], hp._Tables.density

    def flipping(self, name, P, T):
        """Return the density of iron changed by 10 % at every second call."""
        if name == IRON:
            factor.append(2.1 - factor[-1])
        return density(self, name, P, T) * (factor[-1] if name == IRON else 1)

    monkeypatch.setattr(hp._Tables, 'density', flipping)
    with pytest.raises(RuntimeError, match='Interior not converged, last relative change'):
        _planet(1, 3000.0)
    assert len(factor) == 601


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_dissolved_hydrogen_has_the_density_of_the_structure_solver(monkeypatch):
    """The melt has the density of ``calculate_mixed_density_batch`` with the same prescribed
    H2, also below 2 GPa. H2 that expands below 2 GPa moves the radius by more than 1 km."""
    got = _planet(1, 3400.0)
    inside = got.interior
    n = inside['pressure'].size // 2  # cells of the core
    mass, cube = np.diff(np.r_[0.0, inside['mass']]), np.diff(np.r_[0.0, inside['radius'] ** 3])
    density = (3 * mass / (4 * np.pi * cube))[n:]
    P, T = inside['pressure'][n:], inside['temperature'][n:]
    mixture = LayerMixture([SILICATE, HYDROGEN], [1 - got.w_melt, got.w_melt])
    tables = hp._Tables()
    curves = (lambda P: 100.0, lambda P: 200.0)  # molten everywhere
    rest = (mixture, tables.materials, *curves, tables.cache)
    target = calculate_mixed_density_batch(P, T, *rest, volatile_profile=got.volatile_profile())
    assert np.sum(P < 2 * GPA) >= 3
    np.testing.assert_allclose(density, target, rtol=1e-6)
    monkeypatch.setattr(hp, 'DISSOLVED_H2_P_FLOOR', 1e5)
    free = _planet(1, 3400.0)
    assert free.interface_radius - got.interface_radius > 1e3


# ---------------------------------------------------------------------------
# Gas mass of Marcum et al. (2026)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_gas_mass_of_marcum2026(validation_plot):
    """Marcum et al. (2026), Section 4.3: gas of pure H2 above a given interface of 2 planets of
    6 Earth masses, 0.60 and 2.50 % of the planet, met to 15 %. A thin layer of constant
    gravity gives 27 and 36 % too little."""
    M, R_earth = 6 * earth_mass, 6.371e6
    states = ((1.0, 3746.0, 2.060, 0.60), (5.0, 3204.0, 1.899, 2.50))
    for name in (SILICATE, HYDROGEN):
        table_path(name)
    options = (1e6, 1000.0, _molten, 0.8, True, 16, GILMORE2026, hp._Tables())
    problem = hp._Problem(M, 0.0, 0.04 * M, 3000.0, *options)
    got, thin, profiles = [], [], []
    for P, T, radius, percent in states:
        below = (1 - percent / 100) * M
        state = problem.gas_state(P * GPA - problem.top_pressure, T, h2=1.0)
        gas = problem.lift(state, radius * R_earth, below)
        got.append(100 * gas.mass[-1] / M)
        thin.append(100 * 4 * np.pi * (radius * R_earth) ** 4 * P * GPA / (G * below * M))
        profiles.append((gas.radius / R_earth, 100 * gas.mass / M))
        assert gas.hydrogen == pytest.approx(gas.mass[-1], rel=1e-12)
    paper = np.array([row[3] for row in states])
    np.testing.assert_allclose(got, paper, rtol=0.15)
    assert got == pytest.approx([0.661, 2.788], abs=0.005)
    assert np.all(1 - np.array(thin) / paper > 0.25)

    def figure():
        """Draw the gas mass below each radius with the published total."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for (r, mass), (P, _, _, percent), low in zip(profiles, states, thin):
            (line,) = ax.plot(r[::5], mass[::5], label=f'Zalmoxis, base at {P:.0f} GPa')
            marks = dict(color=line.get_color(), ls='none')
            ax.errorbar(r[-1] + 0.05, percent, 0.15 * percent, marker='o', capsize=3, **marks)
            ax.plot(r[-1] + 0.05, low, 'x', **marks)
        ax.plot([], [], 'o', color=line.get_color(), label='Marcum et al. (2026), 15 %')
        ax.plot([], [], 'x', color=line.get_color(), label='Thin layer')
        ax.set(xlabel='Radius [Earth radii]', ylabel='Gas mass [% of the planet]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'hydrogen_planet_gas_mass')


# ---------------------------------------------------------------------------
# Limits of the split
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_share_is_continuous_at_the_critical_temperature(caplog, validation_plot):
    """At 3488 K, the critical temperature of 2 GPa and 3490 K the shares differ by less than
    0.005 at 1, 5 and 10 Earth masses, and only the 2 hot planets are marked as an extension.
    Full mixing above it would dissolve all H2 and raise the share by 0.1 to 0.84. Gilmore &
    Stixrude (2026) give 3500 +- 50 K for this temperature."""
    T_crit = critical_temperature(2 * GPA)
    assert T_crit == pytest.approx(3500, abs=50)
    shares = []
    for mass in (1, 5, 10):
        with caplog.at_level(logging.WARNING, logger='zalmoxis'):
            caplog.clear()
            planets = [_planet(mass, T, wet_liquidus=False) for T in (3488.0, T_crit, 3490.0)]
        assert [p.extended for p in planets] == [False, True, True]
        assert caplog.text.count('contents from an extension of the law') == 2
        shares.append([p.share for p in planets])
    shares = np.array(shares)
    assert np.all(np.diff(shares, axis=1) > 0)
    assert np.max(np.ptp(shares, axis=1)) < 0.005
    assert np.min(1 - shares) > 0.09
    T_line = np.linspace(3300, 3700, 9)
    lines = {
        m: [_planet(m, T, wet_liquidus=False, cells=64).share for T in T_line]
        for m in (1, 5, 10)
    }

    def figure():
        """Draw the dissolved share against the temperature of the interface."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.axvline(T_crit, color=plt.rcParams['text.color'], lw=1, ls=':')
        for m, line in lines.items():
            ax.plot(T_line, np.round(line, 3), label=f'{m} Earth mass{"es" * (m > 1)}')
        ax.set(xlabel='Temperature of the interface [K]', ylim=(0, 1.02))
        ax.set(ylabel='Dissolved part of all H$_2$ [1]')
        return assert_text_clear(legend_below(fig, ncol=3))

    validation_plot(figure, 'hydrogen_planet_critical')


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('mass_earth', 'temperature', 'h2', 'low', 'high'),
    [(5, 3300.0, 0.30, 2.0, 5.0), (10, 3600.0, 0.12, 1.5, 2.0), (5, 3600.0, 0.15, 1.5, 2.0)],
)
def test_planet_without_two_fluids_gets_no_share(
    caplog, mass_earth, temperature, h2, low, high
):
    """Where the base would lie at or above the critical state, the result names pressure and
    temperature and holds no share, no content and no radius."""
    with caplog.at_level(logging.WARNING, logger='zalmoxis'):
        got = _planet(mass_earth, temperature, h2)
    assert got.status == 'one_fluid'
    assert low <= got.pressure / GPA <= high
    assert got.temperature == temperature
    assert (got.share, got.w_melt, got.interface_radius, got.gas_mass) == (None,) * 4
    assert 'one_fluid' in caplog.text
    beyond = coexisting_fluids(got.pressure * (1 + 1e-6), temperature)
    assert beyond.one_fluid
    with pytest.raises(ValueError, match='one_fluid'):
        got.volatile_profile()


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(('mass_earth', 'temperature'), [(5, 3000.0), (10, 3400.0)])
def test_deeper_melt_could_hold_more_hydrogen(mass_earth, temperature):
    """All melt holds the H2 content of the interface, crystals hold none, and at each depth the
    melt could dissolve more than it holds, so there is no second interface."""
    got = _planet(mass_earth, temperature)
    inside = got.interior
    melt = inside['melt_fraction'] > 0
    assert got.status == 'saturated' and melt.any()
    phi, w = inside['melt_fraction'][melt], got.w_melt
    np.testing.assert_allclose(
        inside['hydrogen'][melt], phi * w / (1 - w + phi * w), rtol=1e-12
    )
    assert np.all(inside['hydrogen'][~melt] == 0)
    limits = [
        coexisting_fluids(float(P), float(T))
        for P, T in zip(inside['pressure'][melt], inside['temperature'][melt])
    ]
    assert all(f.one_fluid or f.w_melt > w for f in limits)
    assert any(not f.one_fluid for f in limits)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_melt_that_gets_colder_with_depth_has_a_second_interface(caplog):
    """A temperature that falls by 500 K per decade of pressure makes deep melt poorer in H2 than
    the interface. The result then names the uppermost such melt and holds no share."""

    def falling(P):
        """Return the temperature in K."""
        return 3400.0 - 500.0 * math.log10(P / GPA)

    with caplog.at_level(logging.WARNING, logger='zalmoxis'):
        got = _planet(5, falling, liquidus=_molten, wet_liquidus=False)
    assert got.status == 'second_interface'
    assert got.share is None and got.w_melt is None
    assert got.temperature == pytest.approx(falling(got.pressure))
    assert 2.0 < got.pressure / GPA < 2.2
    assert 'cannot hold the H2' in caplog.text


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass_earth', [1, 3])
def test_planets_without_a_gas(mass_earth):
    """No H2 gives a dry planet, and a trace of H2 dissolves in full below the top pressure, down
    to 1e-13 of the mantle. The dissolved mass is the prescribed one."""
    dry, more = (_planet(mass_earth, 3000.0, h2) for h2 in (0.0, 1e-4))
    assert (dry.status, more.status) == ('no_hydrogen', 'saturated')
    assert dry.share is None and dry.w_melt == 0 and dry.gas == {} and dry.pressure == 1e6
    assert 0 < more.share < 1 and more.pressure > 1e6
    for h2 in (1e-6, 1e-9, 1e-13):
        trace = _planet(mass_earth, 3000.0, h2)
        assert trace.status == 'undersaturated' and trace.pressure == 1e6
        assert trace.share == pytest.approx(1, rel=1e-9) and trace.gas_mass == 0
        assert 0 < trace.w_melt < coexisting_fluids(1e6, 3000.0).w_melt
        assert trace.interface_mass == pytest.approx(mass_earth * earth_mass, rel=1e-12)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_solid_interface_gets_no_share(caplog):
    """At 1500 K the mantle is solid at its top, so no melt touches the gas and there is no
    dissolved share. At 1800 K the top is partly molten."""
    with caplog.at_level(logging.WARNING, logger='zalmoxis'):
        solid = _planet(1, 1500.0)
    assert solid.status == 'solid_interface' and 'solid at the interface' in caplog.text
    assert (solid.share, solid.w_melt, solid.melt_fraction) == (None,) * 3
    assert solid.pressure > 1e6 and solid.temperature == 1500.0
    with pytest.raises(ValueError, match='solid_interface'):
        solid.volatile_profile()
    molten = _planet(1, 1800.0)
    assert molten.status == 'saturated' and molten.interior['melt_fraction'][-1] > 0


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('cells', [64, 128, 256])
def test_melt_at_the_interface_and_not_in_the_first_cell_counts(cells):
    """At 20 Earth masses and 1480 K the interface is 4 % molten, also where the centre of a wide
    first cell is solid. A temperature that rises with depth leaves the interface solid above a
    cell with melt."""
    M = 20 * earth_mass
    got = solve_closed_planet(M, 0, 1e-5 * M, 1480.0, cells=cells)
    assert got.status == 'saturated'
    M = earth_mass

    def rising(P):
        """Return the temperature in K."""
        return 1463 + 1000 * math.tanh(P / 3e9)

    got = solve_closed_planet(M, 0, 1e-5 * M, rising, cells=cells)
    assert got.status == 'solid_interface'


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('top', [1e6, 2e9, 3e9])
def test_gas_that_starts_near_its_top(top):
    """A gas can end at the pressure of the simulations. The melt below 2 or 3 GPa then holds
    0.5 % H2 without a gas, and 3 % H2 needs a gas whose base lies a little deeper."""
    trace, more = (_planet(1, 3000.0, h2, top_pressure=top) for h2 in (1e-6, 0.03))
    assert (trace.status, more.status) == ('undersaturated', 'saturated')
    assert trace.pressure == top and trace.gas_mass == 0
    assert more.pressure > top and 0 < more.share < 1
    fluids = coexisting_fluids(more.pressure, 3000.0)
    assert (more.w_melt, more.w_fluid) == pytest.approx((fluids.w_melt, fluids.w_fluid))
    if top > 1e6:
        half = _planet(1, 3000.0, 0.005, top_pressure=top)
        assert half.status == 'undersaturated' and half.share == pytest.approx(1, rel=1e-6)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_heavy_gas_beyond_the_highest_base_pressure():
    """1 Earth mass at 3400 K: as the gas gets heavier, the pressure of its base rises, turns and
    falls, since a wide gas weighs less. The dissolved share falls all the way. The planet with
    20 % H2 has the values of a joint solution of both mass balances, while a search in
    pressure alone finds none."""
    planets = [_planet(1, 3400.0, h2) for h2 in (0.17, 0.19, 0.20, 0.25)]
    assert {r.status for r in planets} == {'saturated'}
    pressure, share = np.array([(r.pressure, r.share) for r in planets]).T
    assert pressure[0] < pressure[1] > pressure[2] > pressure[3] and np.all(np.diff(share) < 0)
    got = planets[2]
    assert got.pressure == pytest.approx(854561034.734, rel=1e-6)
    assert got.share == pytest.approx(0.037622847, rel=1e-6)
    assert got.interface_mass / earth_mass == pytest.approx(0.867096021, rel=1e-7)
    assert got.gas['radius'][-1] / got.interface_radius == pytest.approx(9.72775, rel=1e-4)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_thin_mantle_on_a_large_core():
    """A mantle of 5 % on a hot planet of 0.05 Earth masses keeps half of its H2 in the melt."""
    for name in (IRON, SILICATE, HYDROGEN):
        table_path(name)
    M = 0.05 * earth_mass
    masses = (M, 0.95 * M, 0.0931 * 0.05 * M)
    got = solve_closed_planet(*masses, 5000.0, top_pressure=7.75e8)
    assert got.status == 'saturated'
    assert got.share == pytest.approx(0.510523, abs=1e-5)
    assert got.interface_mass / M == pytest.approx(0.975656, abs=1e-6)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('masses', 'temperature', 'top', 'most'),
    [
        ((1, CORE, 9.99506e16), 2200.0, 1e5, 1e-13),
        ((0.05, 0, 1.8691323097018464e21), 3000.0, 1e9, 1e-14),
        ((0.05, 0, 1.869132309703529e21), 3000.0, 1e9, 2e-14),
    ],
)
def test_mass_of_the_first_trace_of_gas(masses, temperature, top, most):
    """A gas of 1e-14 of the planet keeps its mass: more than its H2 and equal to the weight of a
    thin layer, 4 pi R^4 dP/(G M), where the pressure of its base has the digits for it."""
    mass, core, hydrogen = masses
    M = mass * earth_mass
    got = solve_closed_planet(M, core * M, hydrogen, temperature, top_pressure=top)
    layer = 4 * np.pi * got.interface_radius**4 * (got.pressure - top) / (G * M)
    assert got.status == 'saturated'
    assert 0 < got.gas_hydrogen < got.gas_mass < most * M
    digits = np.spacing(top) / (got.pressure - top)
    assert got.gas_mass == pytest.approx(layer, rel=1e-6 + digits)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('masses', 'temperature', 'top', 'base', 'share'),
    [
        ((0.05, 0.28), 4000.0, 1e8, 320644299.5, 0.00730124248),
        ((1, 0.1), 2000.0, 1e5, 1387788668.1, 0.000482599847),
    ],
)
def test_first_planet_that_fits_is_found(masses, temperature, top, base, share):
    """The total H2 of a planet of 0.05 Earth masses peaks at a gas of 75 % of its mass, and at 1
    Earth mass a gas is bound at 1.4 and at 10 GPa but not at 2 GPa. The search finds the first
    planet with both masses, with the values of a separate solution."""
    mass, h2 = masses
    M = mass * earth_mass
    got = solve_closed_planet(M, 0, h2 * M, temperature, top_pressure=top, cells=64)
    assert got.status == 'saturated'
    assert got.pressure == pytest.approx(base, rel=1e-6)
    assert got.share == pytest.approx(share, rel=1e-6)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(('mass_earth', 'h2'), [(1, 0.4), (3, 0.03)])
def test_hot_layer_with_one_fluid_ends_the_search(mass_earth, h2):
    """A temperature with a peak of 3900 K at 2.25 GPa leaves one fluid between about 2.0 and
    2.6 GPa. A gas that grows from zero meets this layer before its base gets deeper, at a
    pressure that follows from the law alone and not from the planet."""

    def peak(P):
        """Return the temperature in K."""
        return 2100.0 + 1800.0 * math.exp(-(((P - 2.25 * GPA) / (0.75 * GPA)) ** 2))

    M = mass_earth * earth_mass
    got = solve_closed_planet(M, 0, h2 * M, peak, top_pressure=GPA, cells=64)
    assert got.status == 'one_fluid' and got.share is None
    pressures = got.pressure * np.array([1 - 1e-6, 1 + 1e-6, 1.5])
    one_fluid = [coexisting_fluids(P, peak(P)).one_fluid for P in pressures]
    assert one_fluid == [False, True, False]


@pytest.mark.integration
@pytest.mark.timeout(600)
def test_search_ends_at_the_limit_of_the_mass_or_the_pressure():
    """A top at the last pressure with 2 fluids leaves no room for a gas: one fluid. On a mantle
    of 5 % the gas can take 90 % of the mass outside the core, at the base pressure of that
    planet."""
    M = earth_mass
    top = 1097267318.787505
    got = solve_closed_planet(M, CORE * M, 0.2 * M, 5000.0, top_pressure=top, cells=64)
    assert got.status == 'one_fluid' and got.pressure == pytest.approx(top, rel=1e-9)
    M = 0.05 * earth_mass
    masses = (M, 0.95 * M, 0.44 * 0.05 * M)
    heavy = solve_closed_planet(*masses, 5000.0, top_pressure=1e8, cells=64)
    assert heavy.status == 'unbound_gas'
    assert heavy.pressure == pytest.approx(5.5448e8, rel=1e-3)


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_root_search_with_a_limit():
    """The search finds a root below a limit and one below a gap, from a trial on each side, and
    raises the limit where the function stays negative."""

    def line(root, limit, gap=(9.0, 9.0)):
        """Return x - root, which has no value from ``limit`` up and inside ``gap``."""

        def excess(x):
            """Return the difference."""
            if x >= limit or gap[0] < x < gap[1]:
                raise hp._NoStructure('one_fluid', x)
            return x - root

        return excess

    for trial in (1e-3, 0.5, 0.99, 1.5, 40.0):
        assert hp._rising_root(line(0.7, 1.0), trial, 1e-12) == pytest.approx(0.7)
        assert hp._rising_root(line(1.1, 8.0, (1.2, 2.0)), trial, 1e-12) == pytest.approx(1.1)
        for root, limit in ((1.2, 1.0), (1.0, 1e-300)):
            with pytest.raises(hp._NoStructure) as stop:
                hp._rising_root(line(root, limit), trial, 1e-12)
            assert stop.value.args == ('one_fluid', pytest.approx(limit, abs=5e-11))


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_root_search_with_a_limit_inside_the_bracket():
    """A curved function sends the refinement into a gap between the last value below zero and a
    trial above it. The gap is then the limit, not the trial."""

    def excess(x):
        """Return x^2 - 1/4, which has no value between 0.24 and 0.30."""
        if 0.24 < x < 0.30:
            raise hp._NoStructure('one_fluid', x)
        return x * x - 0.25

    with pytest.raises(hp._NoStructure) as stop:
        hp._rising_root(excess, 1.0, 1e-12)
    assert stop.value.args == ('one_fluid', pytest.approx(0.24, abs=1e-10))


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_steps_of_the_root_search():
    """Without a limit each trial is at most 1.5 times the one before, so that the first root is
    not jumped over. A limit once found is kept, which ends the search after about 50 trials."""
    trials = []

    def excess(x):
        """Return x - 10 and note the trial."""
        trials.append(x)
        return x - 10

    assert hp._rising_root(excess, 1.0, 1e-12) == pytest.approx(10)
    rising = np.array(trials[: 1 + next(i for i, x in enumerate(trials) if x >= 10)])
    assert rising.size == 7 and rising[1:] / rising[:-1] == pytest.approx(1.5)

    def limited(x):
        """Return x - 1.2 below a limit at 1 and note the trial."""
        trials.append(x)
        if x >= 1:
            raise hp._NoStructure('one_fluid', x)
        return x - 1.2

    trials.clear()
    with pytest.raises(hp._NoStructure):
        hp._rising_root(limited, 1.5, 1e-12)
    assert len(trials) < 60


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_search_starts_with_a_thin_gas():
    """A temperature that peaks near 2.25 GPa makes 1 fluid there, so no planet with a deeper
    base can be reached from a thin gas, also for 40 % H2."""

    def temperature(P):
        """Return the temperature in K at ``P`` in Pa."""
        return 2100 + 1800 * math.exp(-(((P - 2.25e9) / 0.75e9) ** 2))

    for name in (IRON, SILICATE, HYDROGEN):
        table_path(name)
    masses = (earth_mass, 0.0, 0.4 * earth_mass)
    got = solve_closed_planet(*masses, temperature, top_pressure=1e9, cells=64)
    assert got.status == 'one_fluid'
    assert got.pressure == pytest.approx(1.96938e9, rel=1e-4)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_planet_just_below_the_last_pressure_with_two_fluids():
    """A planet with 2e-10 less H2 than the limit is found."""
    got = _planet(5, 5000.0, 0.09483280633, cells=64)
    assert got.status == 'saturated'
    assert got.share == pytest.approx(0.9752052022, abs=1e-8)


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_masses_in_single_precision_end_the_search():
    """The steps between 2 numbers in single precision are wider than the limit of the search,
    so the search must run in double precision to end."""
    for name in (IRON, SILICATE, HYDROGEN):
        table_path(name)
    M = earth_mass
    masses = (np.float32(M), np.float32(CORE * M), np.float32(0.135 * M))
    got = solve_closed_planet(*masses, 5000.0, top_pressure=1e9, cells=64)
    assert got.status == 'one_fluid'


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_temperature_limit_holds_for_the_result_only():
    """A temperature that rises with pressure passes 5000 K at some trial pressures. The base of
    the planet lies at 1.52 GPa and 3617 K, and a planet that needs a hotter base raises."""

    def rising(P):
        """Return the temperature in K."""
        return 3000 + 500 * math.sqrt(P / GPA)

    M = 20 * earth_mass
    got = solve_closed_planet(M, 0, 0.03 * M, rising)
    assert got.status == 'saturated' and got.extended
    assert got.pressure == pytest.approx(1.523853e9, rel=1e-5)
    assert got.temperature == pytest.approx(rising(got.pressure))
    assert got.share == pytest.approx(0.961487, abs=1e-5)
    with pytest.raises(ValueError, match='Temperature of the interface'):
        solve_closed_planet(M, 0, 0.3 * M, lambda P: 4500 + 1000 * math.sqrt(P / GPA))


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_base_at_the_last_pressure_with_two_fluids():
    """At 5000 K the base ends where the melt reaches the critical mixture. H2 masses that need
    the last 1e-9 of this pressure give a planet or the status of one fluid, no error."""
    M, core = 5 * earth_mass, CORE * 5 * earth_mass
    ends = [_planet(5, 5000.0, h2) for h2 in (0.0941, 0.12)]
    assert [r.status for r in ends] == ['saturated', 'one_fluid']
    limit = ends[1].pressure
    assert ends[0].pressure < limit == pytest.approx(1.0972673e9, rel=1e-6)
    for h2 in (1.911416212476222e24, 1.9114162141964964e24):
        got = solve_closed_planet(M, core, h2, 5000.0)
        assert got.status in ('saturated', 'one_fluid')
        assert got.pressure == pytest.approx(limit, rel=1e-8)


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_gas_that_is_not_bound():
    """A hot planet of 0.1 Earth masses with 40 % H2 cannot hold its gas: no share is given."""
    got = _planet(0.1, 3400.0, 0.40)
    assert got.status == 'unbound_gas'
    assert (got.share, got.w_melt, got.interface_radius) == (None,) * 3


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('coldest', [1000.0, 1500.0])
def test_masses_and_profiles_of_a_planet_without_a_core(coldest):
    """Interior and gas add up to the planet and to its H2, the pressure falls and the radius
    rises outward, and the 2 profiles meet at the interface. The gas cools to its lowest
    temperature."""
    M = earth_mass
    got = solve_closed_planet(M, 0, 0.03 * M, 3000.0, gas_temperature=coldest)
    assert got.interface_mass + got.gas_mass == pytest.approx(M, rel=1e-8)
    assert got.share * 0.03 * M + got.gas_hydrogen == pytest.approx(0.03 * M, rel=1e-6)
    assert got.gas_hydrogen < got.gas_mass
    pressure = np.r_[got.central_pressure, got.interior['pressure'], got.gas['pressure']]
    radius = np.r_[got.interior['radius'], got.gas['radius'][1:]]
    assert np.all(np.diff(pressure) < 0) and np.all(np.diff(radius) > 0)
    assert got.interior['radius'][-1] == got.gas['radius'][0] == got.interface_radius
    assert got.gas['pressure'][-1] == pytest.approx(1e6)
    assert got.gas['temperature'].min() == coldest
    assert got.gas['hydrogen'][0] == pytest.approx(got.w_fluid, rel=1e-9)
    assert got.interior['hydrogen'].max() <= got.w_melt < 0.01 * got.w_fluid


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.physics_invariant
def test_number_of_cells_and_start_do_not_change_the_result():
    """128 and 512 cells agree to 0.7 km and 2e-4 in the share."""
    coarse, fine = (_planet(5, 3000.0, cells=n) for n in (128, 512))
    assert coarse.interface_radius == pytest.approx(fine.interface_radius, abs=700)
    assert coarse.share == pytest.approx(fine.share, abs=2e-4)
    assert coarse.interior['radius'].size == 256


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

GOOD = dict(planet_mass=6e24, core_mass=2e24, hydrogen_mass=1e23, temperature=3000.0)


@pytest.fixture
def no_solve(monkeypatch):
    """Fail the test when an input reaches the solver."""

    def reached(problem):
        """Report the call."""
        pytest.fail(f'refused input reached the solver: {problem}')

    monkeypatch.setattr(hp, '_solve', reached)


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_global_miscibility_may_not_place_the_same_hydrogen(no_solve):
    """A profile with ``global_miscibility`` or with volatiles of its own raises before any
    solve, so that no H2 counts twice."""
    miscible = VolatileProfile(global_miscibility=True, x_interior={HYDROGEN: 0.03})
    with pytest.raises(ValueError, match='global_miscibility'):
        solve_closed_planet(**GOOD, volatile_profile=miscible)
    for phase in ('w_liquid', 'w_solid'):
        held = VolatileProfile(**{phase: {HYDROGEN: 0.01}})
        with pytest.raises(ValueError, match='already holds volatiles'):
            solve_closed_planet(**GOOD, volatile_profile=held)


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_empty_profile_is_accepted(monkeypatch):
    """No profile, an empty one and one with zero volatiles start the solve with the inputs."""
    seen = []
    monkeypatch.setattr(hp, '_solve', seen.append)
    zero = VolatileProfile(w_liquid={HYDROGEN: 0.0}, w_solid={SILICATE: 1.0})
    for profile in (None, VolatileProfile(), zero):
        solve_closed_planet(**GOOD, volatile_profile=profile)
    assert len(seen) == 3
    assert {p.hydrogen_mass for p in seen} == {1e23}
    assert {p.top_pressure for p in seen} == {1e6}


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_profile_of_the_result_leaves_miscibility_off():
    """The profile for a structure solve holds the content of the melt, none in crystals, and
    keeps ``global_miscibility`` off."""
    profile = ClosedPlanet('saturated', GPA, 3000.0, share=0.2, w_melt=0.01).volatile_profile()
    assert profile.w_liquid == {HYDROGEN: 0.01} and profile.w_solid == {HYDROGEN: 0.0}
    assert profile.global_miscibility is False
    with pytest.raises(ValueError, match='already holds volatiles'):
        hp._refuse_inventory(profile)


WRONG = st.one_of(
    st.sampled_from([True, False, np.True_, math.nan, math.inf, -math.inf, None, '1', [1.0]]),
    st.floats(max_value=0, exclude_max=True, allow_nan=False),
)
NUMBERS = ('planet_mass', 'core_mass', 'hydrogen_mass', 'temperature')
OPTIONS = ('top_pressure', 'gas_temperature', 'mushy_zone_factor', 'cells')


@pytest.mark.unit
@pytest.mark.timeout(30)
@settings(max_examples=200, deadline=None)
@given(name=st.sampled_from(NUMBERS + OPTIONS), value=WRONG)
def test_wrong_input_is_refused(name, value):
    """A boolean, NaN, an infinite, a negative value or no number raises for each argument."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hp, '_solve', lambda problem: pytest.fail('reached the solver'))
        with pytest.raises(ValueError, match=name):
            solve_closed_planet(**GOOD | {name: value})


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ('name', 'good', 'bad'),
    [
        ('planet_mass', 6e24, 0.0),
        ('core_mass', 0.95 * 6e24, 0.951 * 6e24),
        ('core_mass', 0, 6e24),
        ('hydrogen_mass', 2e24, 2.001e24),
        ('hydrogen_mass', 0, 6e24),
        ('top_pressure', 1e5, 0.99e5),
        ('gas_temperature', 100, 99.9),
        ('temperature', 100, 99.9),
        ('temperature', 5000, 5000.1),
        ('mushy_zone_factor', 0.99, 0.991),
        ('mushy_zone_factor', 1e-3, 0.0),
        ('cells', 64, 63),
        ('cells', np.int64(64), 64.0),
    ],
)
def test_limits_of_each_input(monkeypatch, name, good, bad):
    """The last allowed value of each argument starts the solve and the next one raises."""
    seen = []
    monkeypatch.setattr(hp, '_solve', seen.append)
    dry = {'hydrogen_mass': 0.0} if name == 'core_mass' else {}
    solve_closed_planet(**GOOD | dry | {name: good})
    assert getattr(seen[0], name) == good
    with pytest.raises(ValueError, match=name):
        solve_closed_planet(**GOOD | dry | {name: bad})
    assert len(seen) == 1


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.parametrize('bad', [0.0, 99.9, -3000.0, 5000.1, math.nan, True, None])
def test_temperature_outside_the_range_raises(bad):
    """A temperature of the interface outside 100 to 5000 K raises, as a number and as the value
    of a function."""
    with pytest.raises(ValueError, match='emperature'):
        _planet(1, bad)
    with pytest.raises(ValueError, match='Temperature of the interface'):
        _planet(1, lambda P: bad)


# ---------------------------------------------------------------------------
# Balances of an accepted structure
# ---------------------------------------------------------------------------


def _accepted():
    """Return a problem, an interior of 2 cells and a gas that fulfil each balance."""
    tables = hp._Tables({})
    tables.require_inside = lambda *_: None
    options = (3000.0, 1e6, 1000.0, _molten, 0.8, True, 16, GILMORE2026, tables)
    problem = hp._Problem(10.0, 4.0, 1.0, *options)
    core_first = (np.array([4.0, 5.0]), np.array([2.0, 1.0]), np.full(2, 3000.0))
    inner = hp._Interior(
        1, *core_first, np.array([0.0, 0.1]), np.ones(2), np.array([1.0, 2.0]), 3.0
    )
    gas = hp._Gas(*(np.ones(2),) * 4, 0.0, np.array([2.0, 3.0]), np.array([0.0, 1.0]), 0.5)
    return problem, inner, gas


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('change', 'message'),
    [
        (dict(h2=np.array([0.0, 0.1 + 0.3e-6])), 'H2 of the planet'),
        (dict(h2=np.array([0.0, math.nan])), 'H2 of the planet'),
        (dict(cell_mass=np.array([4.0 + 1.1e-7, 5.0])), 'Mass of the planet'),
        (dict(cell_mass=np.array([math.nan, 5.0])), 'H2 of the planet'),
        (dict(pressure=np.array([1.0, 1.0])), 'out of order'),
        (dict(radius=np.array([2.0, 1.0])), 'out of order'),
    ],
)
def test_broken_balance_is_no_result(change, message):
    """An accepted structure conserves H2 and mass and has its pressure and radius in order; a
    change of any of them raises."""
    problem, inner, gas = _accepted()
    problem.check(inner, gas)
    near = dict(h2=np.array([0.0, 0.1 + 0.1e-6]), cell_mass=np.array([4.0 + 0.9e-7, 5.0]))
    problem.check(replace(inner, **near), gas)
    with pytest.raises(RuntimeError, match=message):
        problem.check(replace(inner, **change), gas)
    for lost in (dict(hydrogen=math.nan), dict(mass=np.array([0.0, math.nan]))):
        with pytest.raises(RuntimeError, match='of the planet'):
            problem.check(inner, replace(gas, **lost))


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
def test_share_does_not_pass_one_by_rounding():
    """A melt that holds all H2 has the share 1, also when its H2 is 1e-9 above the prescribed."""
    problem, inner, _ = _accepted()
    problem.planet_mass, problem.hydrogen_mass = 9.0, inner.hydrogen * (1 - 1e-9)
    problem.find_gas, problem.dissolve_all = lambda: 0.0, lambda: (0.0, inner)
    got = hp._solve(problem)
    assert got.status == 'undersaturated'
    assert inner.hydrogen > problem.hydrogen_mass and got.share == 1


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
def test_melt_fraction_counts_the_silicate():
    """Of 9 kg of silicate, 3 kg are molten and hold 1 kg of H2: a melt fraction of 1/3. With the
    cell masses as weights it would be 0.4."""
    _, inner, _ = _accepted()
    cells = dict(cell_mass=[4.0, 6.0, 4.0], h2=[0.0, 0.0, 0.25], melt_fraction=[0.0, 0.0, 1.0])
    got = hp._dimensions(replace(inner, **{k: np.array(v) for k, v in cells.items()}), None)
    assert got['melt_fraction'] == pytest.approx(1 / 3)


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
def test_second_interface_in_the_uppermost_melt():
    """The first cell below the interface counts: where only this cell is too cold for the
    content, its state is returned, and none once the cell is solid."""
    problem, inner, _ = _accepted()
    states = dict(
        cell_mass=[4.0, 6.0, 4.0],
        pressure=[60 * GPA, 5 * GPA, 3 * GPA],
        temperature=[3000.0, 3000.0, 2500.0],
        melt_fraction=[0.0, 1.0, 1.0],
    )
    inner = replace(inner, **{k: np.array(v) for k, v in states.items()})
    w_melt = coexisting_fluids(3 * GPA, 2700.0).w_melt
    assert problem.second_interface(inner, w_melt) == (3 * GPA, 2500.0)
    solid = replace(inner, melt_fraction=np.array([0.0, 1.0, 0.0]))
    assert problem.second_interface(solid, w_melt) is None


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
def test_step_of_a_gas_much_thinner_than_its_top_pressure(monkeypatch):
    """A base 1e-12 of the top pressure below the top keeps its step of ln P to 1e-9. The
    difference of the rounded pressures would have an error of 1e-4."""
    _constant_materials(monkeypatch, 0.01, 0.8)
    problem, _, _ = _accepted()
    problem.tables = hp._Tables({})
    gas = problem.gas_state(1e-12 * problem.top_pressure, 3000.0, 1.0)
    assert gas.step * hp._GAS_STEPS / 1e-12 == pytest.approx(-1, rel=1e-9)


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('material', [IRON, SILICATE, HYDROGEN])
def test_each_layer_is_checked_against_its_own_table(material):
    """The core, the mantle and the gas each stay inside the table of their material. A table
    that ends 1 % below the hottest state of its layer stops the result with its name."""
    problem, inner, gas = _accepted()
    inner = replace(inner, temperature=np.array([5000.0, 4000.0]))
    hottest = {IRON: 5000.0, SILICATE: 4000.0, HYDROGEN: 3000.0}
    gas = replace(gas, temperature=np.array([3000.0, 1000.0]))
    limits = dict(hottest)

    def inside(name, P, T):
        """Raise for a state that is hotter than the table of ``name``."""
        assert P.shape == T.shape
        if np.any(T > limits[name]):
            raise RuntimeError(f'{name} table left')

    problem.tables.require_inside = inside
    problem.check(inner, gas)
    limits[material] *= 0.99
    with pytest.raises(RuntimeError, match=f'{material} table left'):
        problem.check(inner, gas)


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_gas_mass_that_no_base_can_hold():
    """A gas that reaches only half of its mass at the highest base pressure is not bound. The
    result is that status and never the structure at the limit."""
    problem, _, _ = _accepted()
    problem.rise = 1e9
    half = replace(_accepted()[2], mass=np.array([0.0, 0.5]))
    problem.layers = lambda rise, gas_mass: (None, None, half)
    with pytest.raises(hp._NoStructure) as stop:
        problem.structure(1.0)
    assert stop.value.args == ('unbound_gas', problem.top_pressure + hp._DEEPEST)


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_extrapolation_of_the_iteration_is_limited():
    """Two steps of a linear iteration give its fixed point. An extrapolation by more than 0.3
    in the logarithm of the state gives the plain step instead."""

    def second(slope, offset):
        """Return the second step of x -> slope x + offset from zero, and the plain step."""
        past = []
        first = hp._accelerate(past, np.zeros(1), np.full(1, offset))
        plain = slope * first + offset
        return hp._accelerate(past, first, plain)[0], plain[0]

    accelerated, _ = second(0.5, 0.1)
    assert accelerated == pytest.approx(0.2)  # the plain step gives 0.15
    limited, plain = second(0.9, 0.1)
    assert limited == plain == pytest.approx(0.19)  # the fixed point is 1


@pytest.mark.unit
@pytest.mark.parametrize('kind', [np.float32, np.int64, int, float])
def test_inputs_become_double_precision(kind):
    """The searches need the resolution of double precision whatever number the caller has."""
    got = hp._require('mass', kind(3), 0)
    assert type(got) is float and got == 3


@pytest.mark.integration
@pytest.mark.timeout(600)
def test_state_outside_a_table_raises():
    """A state beyond the pressure or the temperature of the H2 table raises with the name of the
    table and the state, and one inside it passes."""
    table_path(HYDROGEN)
    tables = hp._Tables()
    tables.require_inside(HYDROGEN, np.array([GPA]), np.array([3000.0]))
    for P, T in ((1e30, 3000.0), (GPA, 1e9)):
        with pytest.raises(
            RuntimeError, match=f'Chabrier:H table left at {P:.4g} Pa'.replace('+', '.')
        ):
            tables.require_inside(HYDROGEN, np.array([GPA, P]), np.array([3000.0, T]))
