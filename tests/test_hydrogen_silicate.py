"""Hydrogen and silicate against Gibbs energies, published curves and fluid simulations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import R
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.special import xlogy

from tests._dissolved_planet import reference_rows
from tests._plot_checks import assert_text_clear, legend_below
from zalmoxis import binodal
from zalmoxis.mixing import LayerMixture, _binodal_factor

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

# A and B in J/mol, entropy scale in K, units per MgSiO3, critical mole fraction.
LAWS = {
    'gilmore2026': (75000.0, 424000.0, 4400.0, 2, 0.7200),
    'rogers2025': (-6260.0, 786000.0, 4670.0, 1, 0.73913),
}


def _mass(x, units):
    """H2 mass fraction from the component count of each paper."""
    return x * 2.016 / (x * 2.016 + (1 - x) * 100.39 / units)


def _boundary(x, pressure, law):
    """Return the boundary in K on the mole axis of the selected paper."""
    w = _mass(x, LAWS[law][3])
    return binodal.h2_silicate_binodal_temperature(w, pressure, law)


def _pair(pressure, temperature, law):
    """Invert the two sides of the production curve at one (GPa, K) state."""
    crest = LAWS[law][-1]

    def residual(x):
        """Return the temperature difference in K."""
        return _boundary(x, pressure, law) - temperature

    return np.array([brentq(residual, 0, crest), brentq(residual, crest, 1)])


def _hull(pressure, temperature, law):
    """Find the widest tie line on the lower hull of the molar Gibbs energy."""
    a, b, tau, _, _ = LAWS[law]
    x = np.linspace(0, 1, 20001)
    ideal = R * temperature * (xlogy(x, x) + xlogy(1 - x, 1 - x))
    excess = (a * (1 - x) + b * x) * x * (1 - x)
    energy = ideal + excess * (1 - temperature / tau - pressure / 35)
    hull = ConvexHull(np.column_stack((x, energy / (R * temperature))))
    edges = hull.simplices[hull.equations[:, 1] < 0]
    return np.sort(x[edges[np.ptp(edges, axis=1).argmax()]])


def _appendix(x):
    """Print fit at zero pressure from Rogers et al. (2025), A1 to A11, x = 0.03 to 0.99."""
    crest = 0.73913

    def fit(z, height, shape, rate, offset):
        """Return the temperature in K on one side of the critical point."""

        def step(u):
            """Evaluate the generalised logistic function."""
            return height * (1 + shape * np.exp(-rate * (u - offset))) ** (-1 / shape)

        return 4223 * 10 ** (step(z) - step(0))

    poor = fit(np.log10(x / crest), -4.515523, 0.075651, -0.933822, -2.206251)
    rich = fit(np.log10((1 - x) / (1 - crest)), 0.544371, 30.217687, 2.504075, -1.712032)
    return np.where(x <= crest, poor, rich)


@pytest.mark.physics_invariant
def test_silicate_axis_in_density_weight():
    """At 1 GPa and 1 wt% H2 the boundary is near 2998 K, between the two probes."""
    mix = LayerMixture(['Chabrier:H', 'PALEOS:MgSiO3'], [0.01, 0.99])
    for temperature, expected in [(2980.0, 0), (3020.0, 1)]:
        assert _binodal_factor('Chabrier:H', 0.01, mix, 1e9, temperature, 0) == expected
    assert binodal.h2_silicate_binodal_temperature(0.01, 1) == pytest.approx(2998, abs=1)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hydrogen_silicate_figure(validation_plot):
    """Rogers et al. (2025), Fig. A1, numerical curves at 1, 5 and 10 GPa."""
    ref = reference_rows('rogers2025_fig_a1.csv')
    x, p, t = (ref[k] for k in ('x', 'P_GPa', 'T_numerical'))
    assert set(p) == {1, 5, 10} and len(x) == 132
    assert np.max(abs(t - ref['T_pixels'])) <= 15
    got = np.array([_boundary(u, v, 'rogers2025') for u, v in zip(x, p)])
    np.testing.assert_allclose(got, t, atol=15, rtol=0)
    assert np.max(abs(got[p == 1] - t[p == 10])) > 15

    def figure():
        """Plot the numerical result and the reference values."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for pressure in (1, 5, 10):
            mask = p == pressure
            (line,) = ax.plot(x[mask], got[mask], label=f'{pressure} GPa')
            ax.plot(x[mask], t[mask], 'o', ms=3, mfc='none', color=line.get_color())
        ax.set(xlabel='H$_2$ mole fraction [1]', ylabel='Separation temperature [K]')
        return assert_text_clear(legend_below(fig, ncol=3))

    validation_plot(figure, 'hydrogen_silicate_figure')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hydrogen_silicate_hull(validation_plot):
    """Lower hull of Rogers et al. (2025) Eq. 7 and Gilmore & Stixrude (2026) Eq. 8."""
    states = [(1, 3000), (1.65, 3500), (2.05, 3000), (5.14, 3000), (9.58, 2500), (10, 2400)]
    hull, got = (
        np.array([[fn(p, t, law) for p, t in states] for law in LAWS]) for fn in (_hull, _pair)
    )
    np.testing.assert_allclose(got, hull, atol=0.002, rtol=0)
    assert np.max(abs(got - hull)) < 1e-4  # the hull samples lie 5e-5 apart
    assert np.max(abs(got[0] - hull[1])) > 0.002
    x = np.linspace(0.03, 0.99, 401)
    curve = [_boundary(v, 0, 'rogers2025') for v in x]
    np.testing.assert_allclose(curve, _appendix(x), atol=30, rtol=0)

    def figure():
        """Plot the numerical result and the reference values."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for model, target, label, marker in zip(
            got, hull, ('Gilmore & Stixrude', 'Rogers et al.'), ('o', 'x')
        ):
            ax.plot(target.ravel(), 1e3 * (model - target).ravel(), marker, label=label)
        for limit in (-2, 2):
            ax.axhline(limit, color=plt.rcParams['text.color'], ls=':', lw=1)
        ax.set(
            xlabel='Mole fraction of H$_2$ from the lower hull [1]',
            ylabel='Model minus hull [$10^{-3}$]',
            ylim=(-2.4, 2.4),
        )
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'hydrogen_silicate_hull')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hydrogen_silicate_simulations(validation_plot):
    """Phase counts and poor fluid in Gilmore & Stixrude (2026), Extended Data Table 1."""
    ref = reference_rows('gilmore2026_phase.csv')
    p, t, n = (ref[k] for k in ('P_GPa', 'T_K', 'H_atoms'))
    split = ref['fluids'] == 2
    assert len(p) == 14 and split.sum() == 4
    x = n / (n + 4 * ref['MgSiO3'])
    top = [_boundary(0.72, v, 'gilmore2026') for v in (2, 10)]
    np.testing.assert_allclose(top, [3500, 2600], atol=50, rtol=0)
    box = np.array([_boundary(u, v, 'gilmore2026') for u, v in zip(x, p)])
    assert p[(t < box) != split] == pytest.approx([1.65])
    poor = ref['x_poor'][split]
    targets = t[split]
    model = np.array([_boundary(u, v, 'gilmore2026') for u, v in zip(poor, p[split])])
    np.testing.assert_allclose(model, targets, atol=150, rtol=0)
    wrong = [_boundary(u / (2 - u), v, 'gilmore2026') for u, v in zip(poor, p[split])]
    assert np.max(abs(wrong - targets)) > 150

    # Compare both fluids of both laws on the oxide scale of Extended Data Table 1.
    fluids = np.column_stack((poor, ref['x_rich'][split]))
    rich = [False, False, False, True]
    for law, melt in [('gilmore2026', [True, False, False, True]), ('rogers2025', [False] * 4)]:
        pairs = np.array([_pair(q, temp, law) for q, temp in zip(p[split], targets)])
        if law == 'rogers2025':
            pairs = pairs / (2 - pairs)
        np.testing.assert_array_equal(abs(pairs - fluids) <= 0.05, np.transpose([melt, rich]))

    def figure():
        """Plot the numerical result and the reference values."""
        import matplotlib.pyplot as plt

        fig, (ax, melt) = plt.subplots(1, 2, figsize=(8, 4))
        ax.axhline(0, color=plt.rcParams['text.color'], lw=1, ls=':')
        ax.plot(p[~split], (box - t)[~split], 'o', label='One fluid')
        ax.plot(p[split], (box - t)[split], '^', label='Two fluids')
        ax.set_yscale('symlog', linthresh=100)
        ax.set(
            xlabel='Pressure [GPa]',
            ylabel='Boundary minus simulation [K]',
            title='(a) Bulk mixture',
        )
        for limit in (-150, 150):
            melt.axhline(limit, color=plt.rcParams['text.color'], lw=1, ls=':')
        melt.plot(p[split], model - targets, 'x', label='H$_2$-poor fluid')
        melt.set(
            xlabel='Pressure [GPa]',
            ylabel='Boundary minus simulation [K]',
            title='(b) H$_2$-poor fluid',
            ylim=(-180, 180),
        )
        return assert_text_clear(legend_below(fig, ncol=3))

    validation_plot(figure, 'hydrogen_silicate_simulations')
