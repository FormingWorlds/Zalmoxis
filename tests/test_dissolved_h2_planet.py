"""Planets with H2 dissolved in a molten mantle against an own integration of their structure.

The own integration (``tests/_dissolved_planet.py``) solves dr/dm and dP/dm outward from the
centre on the same tables and adiabat, without code of ``zalmoxis``. See
``docs/Validation/mass_radius.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._dissolved_planet import (
    M_EARTH,
    MELT,
    SILICATE,
    additive,
    own_planet,
    reference_rows,
    solve_planet,
    table_density,
)
from tests._plot_checks import assert_text_clear, legend_below

pytest.importorskip('diffrax')
pytestmark = [pytest.mark.integration, pytest.mark.timeout(3000)]

H2 = 'Chabrier:H'


def _no_volume(w, pressure, temperature):
    """H2 mass without its volume: the density of the pure melt."""
    return table_density(MELT, pressure, temperature)


def _fixed_ratio(w, pressure, temperature):
    """Mixture of 0.09 (H2) and 2.5 g/cm^3 (melt) compressed as melt: Young et al. (2025),
    Appendix, and Eq. 12 of Rogers et al. (2025)."""
    melt = table_density(MELT, pressure, temperature)
    return melt / (1.0 - w + w * 2500.0 / 90.0)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_radius_and_central_pressure_with_dissolved_h2(validation_plot):
    """1 Earth mass, 32.5 % iron core, 4000 K at 1 GPa, 0 to 4 wt% H2 in the melt: the radius
    meets the own integration to 0.1 % and the central pressure to 1 %. The mass of H2 without
    its volume misses the radius by more than 20 times the tolerance from 1 wt% on."""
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
    for w, r in zip(share[1:], radius[1:]):
        wrong = own_planet(*case, w, *state, density=_no_volume)[0]
        assert 1.0 - wrong / r > 2e-2
    w_line = np.linspace(0.0, 0.04, 9)
    line, wrong = (
        [own_planet(*case, w, *state, density=rule, rtol=1e-5)[0] for w in w_line]
        for rule in (additive, _no_volume)
    )

    def figure():
        import matplotlib.pyplot as plt

        ink = plt.rcParams['text.color']
        fig, ax = plt.subplots()
        ax.plot(100 * w_line, np.array(line) / 1e6, color=ink, lw=1, label='Own integration')
        ax.plot(100 * w_line, np.array(wrong) / 1e6, color=ink, ls=':', label='No H$_2$ volume')
        ax.plot(100 * share, radius / 1e6, 'o', label='Zalmoxis')
        ax.set(xlabel='H$_2$ in the melt [wt%]', ylabel='Radius [1000 km]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'dissolved_h2_radius')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_sub_neptune_interior_beside_published_radii(validation_plot):
    """Interior of the 6 Earth mass planet with 3 wt% H2 of Rogers et al. (2025), Fig. 5, at
    3 ages, from its published surface temperature, pressure and H2 content.

    The radius with and without H2 meets the own integration to 0.1 %. The published ratio of
    the 2 radii is drawn beside the ratio of this rule and that of the fixed density ratio; it
    lies between them at every age, and the test pins that order, not an agreement."""
    rows = reference_rows('rogers2025_fig5.csv')
    ages = np.unique(rows['time_yr'])

    def read(quantity, curve):
        pick = (rows['quantity'] == quantity) & (rows['curve'] == curve)
        assert np.all(np.abs(rows['read_1'] - rows['read_2'])[pick] < rows['read_2_err'][pick])
        return rows['read_1'][pick]

    in_melt = 0.03 * read('h2_share_in_interior', 'miscible')  # of the planet mass
    published = read('binodal_radius', 'miscible') / read('binodal_radius', 'standard')
    ratio = {'solver': [], 'additive': [], 'fixed': []}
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
        w = in_melt[k] / (0.97 + in_melt[k])
        own_dry = own_planet(*dry, 0.0, *surface['standard'], core=MELT)[0]
        own_wet = own_planet(*wet, w, *surface['miscible'], core=MELT)[0]
        kwargs = dict(core=SILICATE, use_jax=True)
        got_dry = solve_planet(*dry, {}, *surface['standard'], **kwargs)['radii'][-1]
        got_wet = solve_planet(*wet, {H2: w}, *surface['miscible'], **kwargs)['radii'][-1]
        assert got_dry == pytest.approx(own_dry, rel=1e-3)
        assert got_wet == pytest.approx(own_wet, rel=1e-3)
        fixed = own_planet(*wet, w, *surface['miscible'], density=_fixed_ratio, core=MELT)[0]
        ratio['solver'].append(got_wet / got_dry)
        ratio['additive'].append(own_wet / own_dry)
        ratio['fixed'].append(fixed / own_dry)
    ratio = {k: np.array(v) for k, v in ratio.items()}
    assert np.all(ratio['solver'] > 1.0 + 5e-3)
    assert np.all((ratio['solver'] < published) & (published < ratio['fixed']))

    def figure():
        import matplotlib.pyplot as plt

        ink = plt.rcParams['text.color']
        fig, ax = plt.subplots()
        myr = ages / 1e6
        ax.plot(myr, ratio['fixed'], '--', marker='s', color=ink, label='Fixed density ratio')
        ax.plot(myr, published, 'o', label='Rogers et al. (2025)')
        ax.plot(myr, ratio['additive'], color=ink, lw=1, label='Own integration')
        ax.plot(myr, ratio['solver'], 'D', label='Zalmoxis')
        ax.set_xscale('log')
        ax.set(xlabel='Age [Myr]', ylabel='Radius with H$_2$ / without', ylim=(1.0, 1.25))
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'dissolved_h2_published_radii')
