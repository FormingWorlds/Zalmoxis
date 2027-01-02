"""Planets with H2 dissolved in a molten mantle against an independent integration.

The integration (``tests/_dissolved_planet.py``) solves d(r^3)/dm and dP/dm outward from the
centre on the same tables and adiabat, without code of ``zalmoxis``. See
``docs/Validation/mass_radius.md``. The plots show rounded values, so that the last digits of a
solve on another platform do not change them.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._dissolved_planet import (
    M_EARTH,
    MELT,
    SILICATE,
    own_planet,
    published_mixture,
    reference_rows,
    solve_planet,
    table_density,
)
from tests._plot_checks import assert_text_clear, legend_below

pytest.importorskip('diffrax')
pytestmark = [pytest.mark.integration, pytest.mark.timeout(3000)]

H2 = 'Chabrier:H'


def _no_volume(w, pressure, temperature):
    """H2 with its mass and without a volume: the melt of 1 kg mixture fills (1 - w)/rho."""
    return table_density(MELT, pressure, temperature) / (1.0 - w)


def _free_below_2_gpa(w, pressure, temperature):
    """Additive volumes with that of H2 at the local pressure, also below 2 GPa."""
    h2 = table_density(H2, pressure, temperature)
    return 1.0 / ((1.0 - w) / table_density(MELT, pressure, temperature) + w / h2)


def _additive_volumes(w, pressure, temperature):
    """The densities of ``published_mixture`` with volumes added by mass, not by mole."""
    melt = table_density(MELT, pressure, temperature)
    return melt / (1.0 - w + w * 2500.0 / 90.0)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_radius_and_central_pressure_with_dissolved_h2(validation_plot):
    """1 Earth mass, 32.5 % iron core, 4000 K at 1 GPa, 0 to 4 wt% H2 in the melt: the radius
    meets the independent integration to 0.1 % and the central pressure to 1 %. The mass of H2
    without its volume misses the radius by more than 20 times the tolerance from 1 wt% on, and
    H2 that expands freely below 2 GPa misses it at 4 wt%."""
    case = (M_EARTH, 0.325)
    state = (4000.0, 1.0e9)
    share = np.array([0.0, 0.01, 0.04])
    solved = [solve_planet(*case, {H2: w} if w else {}, *state, use_jax=True) for w in share]
    radius = np.array([r['radii'][-1] for r in solved])
    centre = np.array([r['pressure'][0] for r in solved])
    own = np.array([own_planet(*case, w, *state) for w in share])
    np.testing.assert_allclose(radius, own[:, 0], rtol=1e-3)
    np.testing.assert_allclose(centre, own[:, 1], rtol=1e-2)
    assert np.all(np.diff(radius) > 0) and np.all(np.diff(centre) < 0)
    wrong = np.array([own_planet(*case, w, *state, density=_no_volume)[0] for w in share])
    free = own_planet(*case, 0.04, *state, density=_free_below_2_gpa)[0]
    assert free / radius[2] - 1.0 > 2e-3
    assert np.all(1.0 - wrong[1:] / radius[1:] > 2e-2) and np.all(np.diff(wrong) < 0)
    w_line = np.linspace(0.0, 0.04, 9)
    line = np.array([own_planet(*case, w, *state)[0] for w in w_line])

    def figure():
        import matplotlib.pyplot as plt

        ink = plt.rcParams['text.color']
        fig, ax = plt.subplots()
        shown = {'line': line, 'wrong': wrong, 'radius': radius}
        shown = {k: np.round(v / 1e6, 3) for k, v in shown.items()}  # to 1 km
        ax.plot(100 * w_line, shown['line'], color=ink, lw=1, label='Independent integration')
        ax.plot(100 * share, shown['wrong'], ':', color=ink, label='No H$_2$ volume')
        ax.plot(100 * share, shown['radius'], 'o', label='Zalmoxis')
        ax.set(xlabel='H$_2$ in the melt [wt%]', ylabel='Radius [1000 km]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'dissolved_h2_radius')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_sub_neptune_interior_beside_published_radii(validation_plot):
    """Interior of the 6 Earth mass planet with 3 wt% H2 of Rogers et al. (2025), Fig. 5, at
    3 ages, from its published surface temperature, pressure and H2 content.

    The mixing rule of that paper in the independent integration gives the published ratio of
    the radii with and without H2 to 3 %; H2 without its volume misses it at every age, and
    volumes added by mass miss it at 100 Myr. Zalmoxis meets the independent integration with
    free H2 to 0.1 %, and its ratios are 1.033, 1.032 and 1.018. With both planets at the
    surface point of the one with H2, the H2 alone gives 1.077, 1.046 and 1.017. The 2 GPa floor
    of the H2 volume changes these radii by less than the tolerance;
    ``test_the_h2_volume_is_held_below_2_gpa`` and the 4 wt% planet above test it."""
    rows = reference_rows('rogers2025_fig5.csv')
    ages = np.unique(rows['time_yr'])

    def read(quantity, curve):
        pick = (rows['quantity'] == quantity) & (rows['curve'] == curve)
        assert np.all(np.abs(rows['read_1'] - rows['read_2'])[pick] < rows['read_2_err'][pick])
        return rows['read_1'][pick]

    in_melt = 0.03 * read('h2_share_in_interior', 'miscible')  # of the planet mass
    published = read('binodal_radius', 'miscible') / read('binodal_radius', 'standard')
    ratio = {k: [] for k in ('solver', 'own', 'same_point', 'rule', 'no_volume', 'by_mass')}
    for k in range(ages.size):
        surface = {
            curve: (
                1e3 * read('binodal_temperature', curve)[k],
                1e9 * read('binodal_pressure', curve)[k],
            )
            for curve in ('standard', 'miscible')
        }
        dry = (0.97 * 6 * M_EARTH, 0.01)
        wet = ((0.97 + in_melt[k]) * 6 * M_EARTH, 0.01)
        w = in_melt[k] / (0.97 + in_melt[k]) / 0.99  # the 1 % core holds no H2
        own_dry = own_planet(*dry, 0.0, *surface['standard'], core=MELT)[0]
        own_wet = own_planet(*wet, w, *surface['miscible'], core=MELT)[0]
        kwargs = dict(core=SILICATE, use_jax=True)
        got_dry = solve_planet(*dry, {}, *surface['standard'], **kwargs)['radii'][-1]
        result = solve_planet(*wet, {H2: w}, *surface['miscible'], **kwargs)
        held = w * (result['mass_enclosed'][-1] - result['cmb_mass'])
        assert held == pytest.approx(in_melt[k] * 6 * M_EARTH, rel=1e-3)
        got_wet = result['radii'][-1]
        assert got_dry == pytest.approx(own_dry, rel=1e-3)
        assert got_wet == pytest.approx(own_wet, rel=1e-3)
        ratio['solver'].append(got_wet / got_dry)
        ratio['own'].append(own_wet / own_dry)
        moved = own_planet(*dry, 0.0, *surface['miscible'], core=MELT)[0]
        ratio['same_point'].append(own_wet / moved)
        rules = published_mixture, _no_volume, _additive_volumes
        for name, rule in zip(('rule', 'no_volume', 'by_mass'), rules):
            other = own_planet(*wet, w, *surface['miscible'], density=rule, core=MELT)[0]
            ratio[name].append(other / own_dry)
    ratio = {k: np.array(v) for k, v in ratio.items()}
    np.testing.assert_allclose(ratio['rule'], published, rtol=3e-2)
    assert np.all(ratio['no_volume'] < 0.97 * published)
    assert ratio['by_mass'][1] > 1.03 * published[1]
    np.testing.assert_allclose(ratio['solver'], [1.0330, 1.0316, 1.0176], rtol=1e-3)
    np.testing.assert_allclose(ratio['same_point'], [1.0773, 1.0458, 1.0170], rtol=1e-3)

    def figure():
        import matplotlib.pyplot as plt

        ink = plt.rcParams['text.color']
        fig, ax = plt.subplots()
        myr = ages / 1e6
        shown = {k: np.round(v, 3) for k, v in ratio.items()}
        ax.plot(myr, published, 'o', label='Rogers et al. (2025)')
        ax.plot(myr, shown['rule'], '--', color=ink, label='Integration, their rule')
        ax.plot(myr, shown['solver'], 'D', label='Zalmoxis')
        ax.plot(myr, shown['own'], color=ink, lw=1, label='Integration, free H$_2$')
        ax.set_xscale('log')
        ax.set(xlabel='Age [Myr]', ylabel='Radius with H$_2$ / without', ylim=(1.0, 1.25))
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'dissolved_h2_published_radii')
