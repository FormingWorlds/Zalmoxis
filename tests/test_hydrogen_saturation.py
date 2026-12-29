"""Hydrogen in silicate melt and in the fluid beside it, against laws, simulations and codes.

Each case also runs a plausible wrong law through the same function, which must miss the limit.
A published limit that the law misses is a strict expected failure, with our own value and its
signed error next to it as an ordinary assertion.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.constants import R
from scipy.spatial import ConvexHull
from scipy.special import xlogy

from tests._dissolved_planet import reference_rows
from tests._plot_checks import assert_text_clear, legend_below
from zalmoxis import hydrogen_saturation as hs
from zalmoxis.hydrogen_saturation import (
    GILMORE2026,
    coexisting_fluids,
    critical_temperature,
    fluid_hydrogen,
    liquidus_factor,
    saturate_melt,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

GPA = 1e9
BASALT = GILMORE2026._replace(a=86420.0)  # A of the CALLIOPE module h2_melt, J/mol
ONE_UNIT = GILMORE2026._replace(units=1)  # MgSiO3 counted as 1 silicate unit
WRONG_SIGN = GILMORE2026._replace(p0=-35.0)  # pressure favours the split
ROGERS2025 = hs.SilicateLaw(-6260.0, 786000.0, 4670.0, 1)
HULL_STATES = [(2.05, 3000), (1.65, 3500), (5.14, 3000), (9.58, 2500), (5, 2500), (3, 3200)]


class LimitMissed(Exception):
    """A valid result lies outside a published limit."""


def _within(got, low, high):
    """Raise ``LimitMissed`` for a number outside the limits; a value that is no number fails."""
    assert np.all(np.isfinite(got)) and np.all(np.asarray(got) > 0)
    if not np.all((low <= got) & (got <= high)):
        raise LimitMissed(f'{got} is not between {low} and {high}')


def _hull(P_GPa, T, law=GILMORE2026):
    """Return the ends of the widest tie line on the lower hull of G/(RT) and the first inflection."""
    x = np.linspace(0, 1, 100001)
    excess = x * (1 - x) * (law.a * (1 - x) + law.b * x) * (1 - T / law.tau - P_GPa / law.p0)
    energy = xlogy(x, x) + xlogy(1 - x, 1 - x) + excess / (R * T)
    hull = ConvexHull(np.column_stack((x, energy)))
    edges = hull.simplices[hull.equations[:, 1] < 0]
    inside = slice(10, -10)
    bend = np.diff(np.sign(np.gradient(np.gradient(energy, x), x)[inside]))
    return np.sort(x[edges[np.ptp(edges, axis=1).argmax()]]), x[inside][np.flatnonzero(bend)[0]]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_both_fluids_lie_on_the_lower_hull(validation_plot):
    """Gilmore & Stixrude (2026), Eq. 8: both compositions meet the lower convex hull of the
    Gibbs energy to 2e-5 in mole fraction, and the critical temperature at 2 GPa is the printed
    3500 K to 50 K. The point of zero curvature misses the melt by more than 0.05, and a
    pressure term of the other sign gives 3912 K."""
    got, target, bend = [], [], []
    for P, T in HULL_STATES:
        pair = coexisting_fluids(P * GPA, T)
        # The state at 1.65 GPa checks the tangent of the law itself, so use its own pressure.
        k = (1 - T / GILMORE2026.tau - P / GILMORE2026.p0) / (R * T)
        ends = [float(hs.expit(hs._end(k, GILMORE2026, side))) for side in (1, 2)]
        if P >= 2:
            assert ends == pytest.approx([pair.x_melt, pair.x_fluid], abs=1e-12)
        edge, inflection = _hull(P, T)
        got.append(ends), target.append(edge), bend.append(inflection)
    np.testing.assert_allclose(got, target, atol=2e-5, rtol=0)
    assert np.min(np.array(bend) - np.array(got)[:, 0]) > 0.05
    assert critical_temperature(2 * GPA) == pytest.approx(3500, abs=50)
    assert critical_temperature(2 * GPA, WRONG_SIGN) == pytest.approx(3912, abs=1)

    lines = {}
    for P in (2, 5, 10):
        T = np.linspace(1500, critical_temperature(P * GPA) - 0.01, 200)
        pairs = [coexisting_fluids(P * GPA, t) for t in T]
        lines[P] = T, np.array([(f.x_melt, f.x_fluid) for f in pairs])

    def figure():
        """Draw both fluids against temperature with the ends of the hull."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for P, (T, x) in lines.items():
            ax.plot(np.r_[x[:, 0], x[::-1, 1]], np.r_[T, T[::-1]], label=f'{P} GPa')
        points = np.array(target).round(4)
        T_hull = np.repeat([[T] for _, T in HULL_STATES], 2, axis=1)
        ax.plot(
            points.ravel(),
            T_hull.ravel(),
            'o',
            mfc='none',
            color=plt.rcParams['text.color'],
            label='Lower hull',
        )
        ax.set(xlabel='H$_2$ mole fraction [1]', ylabel='Temperature [K]')
        return assert_text_clear(legend_below(fig, ncol=4))

    validation_plot(figure, 'hydrogen_saturation_fluids')


# ---------------------------------------------------------------------------
# Simulations of Gilmore & Stixrude (2026), Extended Data Table 1
# ---------------------------------------------------------------------------

# Our mass per cent of H2 where the law misses the simulation, melt and fluid.
MISSES = {(1.65, 'melt'): 2.67, (1.65, 'fluid'): 9.36, (2.05, 'fluid'): 79.41}
MISSES |= {(5.14, 'melt'): 2.59, (5.14, 'fluid'): 39.12}


def _simulated():
    """Return {(P in GPa, phase): (T, x, lowest and highest mass per cent of H2)}."""
    rows = reference_rows('gilmore2026_phase.csv')
    out = {}
    for row in rows[rows['fluids'] == 2]:
        for phase, x in (('melt', row['x_poor']), ('fluid', row['x_rich'])):
            low, high = (_percent(np.clip(x + d, 0, 1)) for d in (-0.05, 0.05))
            out[float(row['P_GPa']), phase] = float(row['T_K']), float(x), low, high
    return out


def _percent(x):
    """Convert the H2 mole fraction to a mass per cent with the masses 2.016 and 100.39 g/mol."""
    return 100 * x * 2.016 / (x * 2.016 + (1 - x) * 100.39 / 2)


def _computed(P, T, phase, law=GILMORE2026):
    """Return the mass per cent of H2 of one phase, NaN for one fluid."""
    pair = coexisting_fluids(P * GPA, T, law=law)
    if pair.one_fluid:
        return math.nan
    return 100 * (pair.w_melt if phase == 'melt' else pair.w_fluid)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'state',
    [
        pytest.param(s, marks=pytest.mark.xfail(strict=True, raises=LimitMissed))
        if s in MISSES
        else s
        for s in [(p, f) for p in (2.05, 1.65, 5.14, 9.58) for f in ('melt', 'fluid')]
    ],
    ids=lambda s: f'{s[0]}GPa-{s[1]}',
)
def test_composition_of_the_simulations(state):
    """Extended Data Table 1 of Gilmore & Stixrude (2026): each composition within the stated
    0.05 in mole fraction. The strict expected failures are the 5 compositions that the law of
    the same paper misses."""
    T, _, low, high = _simulated()[state]
    _within(_computed(state[0], T, state[1]), low, high)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_signed_errors_against_the_simulations(validation_plot):
    """The 5 compositions outside the limit keep the values stated here to 0.01 mass per cent,
    so that a growing error does not hide behind an expected failure. One silicate unit per
    MgSiO3 loses both melts that pass, and the law of Rogers et al. (2025) keeps 1 of 8."""
    data = _simulated()
    got = {key: _computed(key[0], row[0], key[1]) for key, row in data.items()}
    for key, value in MISSES.items():
        assert got[key] == pytest.approx(value, abs=0.01)

    def passes(law):
        """Return the states within the limit."""
        return {
            key
            for key, (T, _, low, high) in data.items()
            if low <= _computed(key[0], T, key[1], law) <= high
        }

    assert passes(GILMORE2026) == {(2.05, 'melt'), (9.58, 'melt'), (9.58, 'fluid')}
    assert not passes(ONE_UNIT) & {(2.05, 'melt'), (9.58, 'melt')}
    assert len(passes(ROGERS2025)) == 1

    def figure():
        """Draw the simulated range and the law for each composition."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, phase in zip(axes, ('melt', 'fluid')):
            keys = sorted(key for key in data if key[1] == phase)
            place = np.arange(len(keys))
            middle = np.array([_percent(data[key][1]) for key in keys])
            ends = np.array([data[key][2:] for key in keys])
            bars = np.abs(ends - middle[:, None]).T
            ax.errorbar(
                place,
                middle,
                bars,
                fmt='o',
                color=plt.rcParams['text.color'],
                capsize=3,
                label='Simulation',
            )
            ax.plot(place + 0.2, [got[key] for key in keys], 'x', ms=8, label='Zalmoxis')
            ax.set_xticks(place, [f'{key[0]}\n{data[key][0]:.0f}' for key in keys])
            ax.set(xlabel='Pressure [GPa], temperature [K]', ylabel='H$_2$ [mass %]')
            ax.set(title=f'({"ab"[phase == "fluid"]}) {phase.capitalize()}', xlim=(-0.5, 3.5))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, fontsize='small')
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        return assert_text_clear(fig)

    validation_plot(figure, 'hydrogen_saturation_simulations')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_phases_of_young2025():
    """Young et al. (2025), arXiv:2507.00947, simulations with 4.3 mass per cent H2: one fluid at
    4000 K and 3.5 GPa, melt and fluid at 3000 K and 2.5 GPa. Our melt holds 1.30 % there;
    4 wrong laws give at most 0.93 %."""
    hot = saturate_melt(3.5 * GPA, 4000.0, 0.957, 0.043)
    cool = saturate_melt(2.5 * GPA, 3000.0, 0.957, 0.043)
    assert (hot.status, cool.status) == ('one_fluid', 'saturated')
    assert hot.dissolved is None and hot.fluid_mass is None
    assert 100 * cool.fluids.w_melt == pytest.approx(1.30, abs=0.02)
    wrong = (ONE_UNIT, GILMORE2026._replace(tau=4800.0), WRONG_SIGN, ROGERS2025)
    low = [_computed(2.5, 3000.0, 'melt', law) for law in wrong]
    assert low == pytest.approx([0.65, 0.93, 0.63, 0.35], abs=0.01)


@pytest.mark.xfail(strict=True, raises=LimitMissed, reason='the law gives 1.30 mass per cent')
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_melt_of_young2025_holds_at_most_one_per_cent():
    """Young et al. (2025), arXiv:2507.00947: at most 1 mass per cent H2 in the melt at 3000 K
    and 2.5 GPa."""
    _within(_computed(2.5, 3000.0, 'melt'), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Mass balance
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('P_GPa', 'fluid', 'dissolved', 'one_unit'),
    [
        (2.0, 0.023091760, 0.011566303, (0.0365, 0.0057)),
        (0.5, 0.033329346, 0.003393839, None),
    ],
)
def test_masses_of_three_per_cent_hydrogen(P_GPa, fluid, dissolved, one_unit):
    """0.03 kg H2 with 0.97 kg melt at 3000 K: fluid and dissolved H2 to 1e-8 kg, with
    2.016 and 100.39 g/mol. The fluid is not pure H2, so H2 is conserved only with its
    silicate. One silicate unit per MgSiO3 halves the dissolved H2."""
    got = saturate_melt(P_GPa * GPA, 3000.0, 0.97, 0.03)
    assert (got.fluid_mass, got.dissolved) == pytest.approx((fluid, dissolved), abs=1e-8)
    in_fluid = got.fluid_mass * got.fluids.w_fluid
    assert got.dissolved + in_fluid == pytest.approx(0.03, rel=1e-12)
    assert in_fluid < 0.99 * got.fluid_mass
    if one_unit:
        wrong = saturate_melt(P_GPa * GPA, 3000.0, 0.97, 0.03, law=ONE_UNIT)
        assert (wrong.fluid_mass, wrong.dissolved) == pytest.approx(one_unit, abs=1e-4)


@pytest.mark.physics_invariant
def test_masses_without_the_gas_rule_below_2_gpa():
    """At 0.5 GPa the tangent of the law at 2 GPa alone, without the fugacity of the gas, would
    dissolve more than 3 times the H2."""
    gas = coexisting_fluids(0.5 * GPA, 3000.0)
    tangent = coexisting_fluids(2.0 * GPA, 3000.0)
    assert tangent.w_melt > 3 * gas.w_melt
    assert gas.w_fluid == pytest.approx(tangent.w_fluid, rel=1e-12)


@pytest.mark.physics_invariant
def test_status_of_each_mixture():
    """Melt alone below its content, fluid alone above that of the fluid, both between, and the
    H2 of the lever rule rises from 0 to all of it. The limits themselves have one phase."""
    pair = coexisting_fluids(3 * GPA, 3000.0)

    def at(w):
        """Return the state of 1 kg with the H2 mass fraction ``w``."""
        return saturate_melt(3 * GPA, 3000.0, 1 - w, w)

    dry, poor, both, rich = (at(w) for w in (0.0, 0.5 * pair.w_melt, 0.1, 0.99))
    assert [s.status for s in (dry, poor, both, rich)] == [
        *('undersaturated', 'undersaturated', 'saturated', 'no_melt')
    ]
    assert (dry.dissolved, poor.dissolved) == (0.0, 0.5 * pair.w_melt)
    assert poor.fluid_mass == 0.0
    assert (rich.dissolved, rich.fluid_mass) == (0.0, pytest.approx(1.0))
    assert 0 < both.dissolved < 0.1 and 0 < both.fluid_mass < 1
    assert (both.pressure, both.temperature) == (3 * GPA, 3000.0)
    full, empty = at(pair.w_melt), at(pair.w_fluid)
    assert (full.status, empty.status) == ('undersaturated', 'no_melt')
    assert (full.dissolved, full.fluid_mass) == (pair.w_melt, 0.0)
    assert (empty.dissolved, empty.fluid_mass) == (0.0, 1.0)


# ---------------------------------------------------------------------------
# CALLIOPE
# ---------------------------------------------------------------------------


def _against_calliope(rows, law):
    """Return phase differences, and errors of the mole fraction and of the mass per dry melt."""
    states = zip(rows['P_GPa'], rows['T_K'], rows['h2_share'])
    pairs = [coexisting_fluids(P * GPA, float(T), y, law) for P, T, y in states]
    phases = [p.one_fluid != bool(one) for p, one in zip(pairs, rows['miscible'])]
    x = np.array([np.nan if p.one_fluid else p.x_melt for p in pairs])
    dry = np.array([np.nan if p.one_fluid else p.w_melt / (1 - p.w_melt) for p in pairs])
    return np.array(phases), x / rows['x'] - 1, dry / rows['kg_per_kg'] - 1


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_melt_equals_calliope(validation_plot):
    """The stored values of CALLIOPE 26.12.28 at 200 states each for 2 parameters A: same number
    of fluids, mole fraction to 1e-9 and mass per dry melt to 1e-4 (the molar masses of the 2
    codes differ by 3e-5). A on one side only gives -6.5 % at 3000 K and 0.5 GPa, and one
    silicate unit per MgSiO3 halves the mass."""
    rows = reference_rows('calliope_h2_melt.csv')
    for law in (BASALT, GILMORE2026):
        mine = rows[rows['A'] == law.a]
        phases, x, dry = _against_calliope(mine, law)
        assert len(mine) == 200 and 0 < np.sum(mine['miscible']) < 100
        assert not phases.any()
        assert np.nanmax(abs(x)) < 1e-9
        assert np.nanmax(abs(dry)) < 1e-4
    basalt = coexisting_fluids(0.5 * GPA, 3000.0, law=BASALT)
    assert basalt.x_melt / coexisting_fluids(0.5 * GPA, 3000.0).x_melt - 1 == pytest.approx(
        -0.065, abs=0.001
    )
    _, _, halved = _against_calliope(mine, ONE_UNIT)
    assert np.nanmax(halved) < -0.45

    P_line = np.geomspace(0.05, 9, 60)
    show = mine[mine['h2_share'] == 1]
    shown_T = (1800, 2500, 3000, 3300, 3700)
    lines = {T: [_computed(P, float(T), 'melt') for P in P_line] for T in shown_T}

    def figure():
        """Draw the H2 content against pressure with the values of CALLIOPE."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for T, line in lines.items():
            (drawn,) = ax.loglog(P_line, line, label=f'{T} K')
            at = show[show['T_K'] == T]
            percent = 100 * at['kg_per_kg'] / (1 + at['kg_per_kg'])
            ax.plot(at['P_GPa'], percent, 'o', ms=4, mfc='none', color=drawn.get_color())
        ax.set(xlabel='Pressure [GPa]', ylabel='H$_2$ in the melt [mass %]')
        return assert_text_clear(legend_below(fig, ncol=5))

    validation_plot(figure, 'hydrogen_saturation_calliope')


# ---------------------------------------------------------------------------
# Critical temperature
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_two_fluids_become_one_at_the_critical_temperature():
    """Below 2 GPa the content runs through the critical temperature without a jump, at 2 GPa or
    more the split ends there, and the critical temperature itself counts as hot."""
    T_crit = critical_temperature(2 * GPA)
    assert T_crit == pytest.approx(3488.86, abs=0.01)
    below, at, above = (
        coexisting_fluids(1.9 * GPA, T) for T in (T_crit - 1e-3, T_crit, T_crit + 1e-3)
    )
    assert [f.extended for f in (below, at, above)] == [False, True, True]
    contents = [f.w_melt for f in (below, at, above)]
    assert max(contents) / min(contents) - 1 < 1e-3
    assert not coexisting_fluids(2 * GPA, T_crit - 0.01).one_fluid
    assert coexisting_fluids(2 * GPA, T_crit).one_fluid
    assert coexisting_fluids(2.5 * GPA, 3600.0).one_fluid


@pytest.mark.physics_invariant
def test_melt_richer_than_the_critical_mixture_is_one_fluid():
    """Above the critical temperature and below 2 GPa the content rises with pressure up to the
    critical mixture, 9.4 mass per cent H2, and no melt beyond it is returned."""
    pairs = [coexisting_fluids(P * GPA, 3700.0) for P in np.linspace(1.0, 1.999, 200)]
    held = np.array([100 * p.w_melt for p in pairs if not p.one_fluid])
    assert 0 < len(held) < len(pairs)
    assert np.all(np.diff(held) > 0)
    limit = _percent(hs._critical_point(GILMORE2026)[1])
    assert limit == pytest.approx(9.36, abs=0.01)
    assert 0.97 * limit < held[-1] <= limit
    assert all(p.one_fluid for p in pairs[len(held) :])


def test_warning_above_the_critical_temperature(caplog):
    """The extension is marked in the result and in the log from 3489 K on, and not below."""
    with caplog.at_level(logging.WARNING, logger='zalmoxis'):
        assert not saturate_melt(GPA, 3488.0, 1.0, 0.03).fluids.extended
        assert not caplog.records
        assert saturate_melt(GPA, 3490.0, 1.0, 0.03).fluids.extended
    assert 'above the critical temperature' in caplog.text
    assert '1 GPa and 3490 K' in caplog.text
    with caplog.at_level(logging.WARNING, logger='zalmoxis'):
        assert saturate_melt(2.5 * GPA, 3490.0, 1.0, 0.03).status == 'one_fluid'
    assert 'one fluid at 2.5 GPa and 3490 K' in caplog.text


@pytest.mark.physics_invariant
def test_pressure_is_held_outside_the_simulations():
    """Above 10 GPa the law does not change, and the two sides of 2 GPa meet."""
    assert coexisting_fluids(30 * GPA, 2400.0) == coexisting_fluids(10 * GPA, 2400.0)
    assert coexisting_fluids(9 * GPA, 2400.0) != coexisting_fluids(10 * GPA, 2400.0)
    assert critical_temperature(30 * GPA) == critical_temperature(10 * GPA)
    assert critical_temperature(GPA) == critical_temperature(2 * GPA)
    low, high = (coexisting_fluids((2 + d) * GPA, 3000.0).w_melt for d in (-1e-7, 1e-7))
    assert low == pytest.approx(high, rel=1e-5)


# ---------------------------------------------------------------------------
# Liquidus with dissolved H2
# ---------------------------------------------------------------------------


def _figure7(content):
    """Return pressure, temperature and ratio to the dry curve of Marcum et al. (2026), Fig. 7."""
    rows = reference_rows('marcum2026_fig7.csv')
    rows = rows[rows['h2_percent'] == content]
    for value, error in (('T_K', 'T_err'), ('dry_K', 'dry_err')):
        assert np.all(abs(rows[value + '_1'] - rows[value + '_2']) <= rows[error])
    T, dry = (0.5 * (rows[k + '_1'] + rows[k + '_2']) for k in ('T_K', 'dry_K'))
    return rows['P_GPa'], T, T / dry


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_liquidus_with_3_44_per_cent_hydrogen(validation_plot):
    """Marcum et al. (2026), Fig. 7, Eqs. 17 and 18: the liquidus with 3.44 mass per cent H2 is
    0.828 of the dry one, met to 0.02 at every pressure. The activity of one of the 2 silicate
    units of MgSiO3 alone gives 0.90."""
    P, T, ratio = _figure7(3.44)
    got = liquidus_factor(0.0344, P * GPA, T)
    assert np.mean(ratio) == pytest.approx(0.828, abs=0.005)
    np.testing.assert_allclose(got, ratio, atol=0.02, rtol=0)
    once = 1 / (1 + 0.5 * (1 / got - 1))
    assert np.min(once - ratio) > 0.06
    poor = _figure7(1.52)

    def figure():
        """Draw the liquidus with H2 over the dry one for both contents."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for w, (p, t, drawn) in ((1.52, poor), (3.44, (P, T, ratio))):
            mine = np.round(liquidus_factor(w / 100, p * GPA, t), 4)
            (line,) = ax.plot(p, mine, '-x', label=f'Zalmoxis, {w} %')
            marks = dict(color=line.get_color(), mfc='none', label=f'Marcum et al., {w} %')
            ax.errorbar(p, drawn, 0.02, fmt='o', capsize=3, **marks)
        ax.set(xlabel='Pressure [GPa]', ylabel='Liquidus over the dry one [1]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'hydrogen_saturation_liquidus')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_signed_error_of_the_liquidus_with_1_52_per_cent_hydrogen():
    """Marcum et al. (2026), Fig. 7: at 1.52 mass per cent H2 our factor lies 0.07 above the
    drawn curve, held here to 0.01."""
    P, T, ratio = _figure7(1.52)
    got = liquidus_factor(0.0152, P * GPA, T)
    assert np.mean(ratio) == pytest.approx(0.868, abs=0.005)
    np.testing.assert_allclose(got - ratio, 0.07, atol=0.01, rtol=0)


@pytest.mark.xfail(
    strict=True, raises=LimitMissed, reason='our factor is 0.07 higher than the drawn curve'
)
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_liquidus_with_1_52_per_cent_hydrogen():
    """Marcum et al. (2026), Fig. 7: the liquidus with 1.52 mass per cent H2, limit 0.02."""
    P, T, ratio = _figure7(1.52)
    _within(liquidus_factor(0.0152, P * GPA, T), ratio - 0.02, ratio + 0.02)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

BAD = [math.nan, math.inf, -math.inf, -1.0, True, np.True_]


@pytest.mark.parametrize('bad', BAD)
def test_state_that_is_no_number_is_refused(bad):
    """A boolean, NaN, an infinite or a negative value raises for each argument of the state and
    for each mass."""
    calls = [
        lambda: coexisting_fluids(bad, 3000.0),
        lambda: coexisting_fluids(GPA, bad),
        lambda: coexisting_fluids(GPA, 3000.0, bad),
        lambda: critical_temperature(bad),
        lambda: saturate_melt(GPA, 3000.0, bad, 0.03),
        lambda: saturate_melt(GPA, 3000.0, 1.0, bad),
    ]
    for call in calls:
        with pytest.raises((ValueError, TypeError)):
            call()


def test_limits_of_the_inputs():
    """Zero pressure or no H2 in the gas dissolves nothing; less than 100 K, a share above 1, two
    empty masses and a law without a flattest activity (4 b = 5 a or less) raise."""
    cold = coexisting_fluids(GPA, 100.0)
    assert 0 < cold.x_melt < 1e-30 and cold.w_fluid == 1.0
    assert coexisting_fluids(0.0, 3000.0).w_melt == 0.0
    assert coexisting_fluids(GPA, 3000.0, 0.0).w_melt == 0.0
    assert coexisting_fluids(5 * GPA, 3000.0, 1).w_melt > 0.02
    for call in (
        lambda: coexisting_fluids(GPA, 99.9),
        lambda: critical_temperature(GPA, GILMORE2026._replace(b=93750.0)),
        lambda: coexisting_fluids(GPA, 3000.0, law=GILMORE2026._replace(b=75000.0)),
        lambda: coexisting_fluids(GPA, 3000.0, 1.0 + 1e-9),
        lambda: saturate_melt(GPA, 3000.0, 0.0, 0.0),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    P=st.floats(0, 1e13),
    T=st.floats(100, 6000),
    share=st.floats(0, 1),
    law=st.sampled_from([GILMORE2026, BASALT]),
)
def test_pair_of_fluids_keeps_its_order(P, T, share, law):
    """At each state the melt holds less H2 than the fluid, both in [0, 1], a gas with less H2
    dissolves no more, and one fluid needs at least the critical temperature."""
    pair = coexisting_fluids(P, T, share, law)
    if pair.one_fluid:
        assert T >= min(critical_temperature(P, law), critical_temperature(2 * GPA, law)) - 1e-6
        assert pair.w_melt is None and pair.x_fluid is None
        return
    assert 0 <= pair.x_melt <= pair.x_fluid <= 1
    assert 0 <= pair.w_melt <= pair.w_fluid <= 1
    assert pair.w_fluid == pytest.approx(float(fluid_hydrogen(P, T, law)), rel=1e-12)
    pure = coexisting_fluids(P, T, 1.0, law)
    assert pure.one_fluid or pair.w_melt <= pure.w_melt * (1 + 1e-9)


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    P=st.floats(0, 1e11),
    T=st.floats(1000, 5000),
    melt=st.floats(0, 1e25),
    gas=st.floats(1e-3, 1e25),
)
def test_hydrogen_is_conserved_at_each_state(P, T, melt, gas):
    """The dissolved H2 and that of the fluid add up to the input, and no phase is negative."""
    got = saturate_melt(P, T, melt, gas)
    if got.status == 'one_fluid':
        assert got.dissolved is None
        return
    assert 0 <= got.dissolved <= gas and 0 <= got.fluid_mass <= (melt + gas) * (1 + 1e-12)
    if got.status == 'saturated':
        total = got.dissolved + got.fluid_mass * got.fluids.w_fluid
        assert total == pytest.approx(gas, rel=1e-9, abs=1e-12 * (melt + gas))
    else:
        assert got.dissolved == (gas if got.status == 'undersaturated' else 0.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_liquidus_of_an_ideal_mixture():
    """Marcum et al. (2026), Eqs. 17 and 18, by hand: with equal amounts of H2 and of the 2
    silicate units, and no interaction, the activity of MgSiO3 is 1/4 and its melting entropy
    7.5 R, so the liquidus is 1/(1 + ln(4)/7.5) of the dry one."""
    ideal = GILMORE2026._replace(a=0.0, b=0.0)
    hydrogen = 2 * hs.MU_H2
    w = hydrogen / (hydrogen + hs.MU_MGSIO3)
    got = liquidus_factor(w, 2 * GPA, 3000.0, ideal)
    assert got == pytest.approx(1 / (1 + math.log(4) / 7.5), rel=1e-12)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    w=st.one_of(st.floats(0, 1, exclude_max=True), st.just(np.nextafter(1.0, 0.0))),
    P=st.floats(0, 5e12),
    T=st.floats(1000, 15000),
)
def test_hydrogen_never_raises_the_liquidus(w, P, T):
    """The liquidus with H2 is never above the dry one and stays above 0 K, up to the last H2
    content below 1. Without H2 both are equal."""
    assert 0 < float(liquidus_factor(w, P, T)) <= 1
    assert liquidus_factor(0.0, P, T) == 1


@pytest.mark.physics_invariant
def test_liquidus_falls_with_the_content_of_one_melt():
    """At 3000 K and 2 GPa the liquidus falls with each step of the H2 content up to that of the
    melt beside the fluid."""
    w = np.linspace(0, coexisting_fluids(2 * GPA, 3000.0).w_melt, 50)
    factor = np.array([liquidus_factor(x, 2 * GPA, 3000.0) for x in w])
    assert np.all(np.diff(factor) < 0) and factor[0] == 1 and factor[-1] < 0.95
