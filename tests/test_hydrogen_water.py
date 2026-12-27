"""Hydrogen and water at the critical pressure and at fixed composition."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from tests._dissolved_planet import reference_rows
from tests._plot_checks import assert_text_clear, legend_below
from zalmoxis import binodal
from zalmoxis.mixing import LayerMixture, _binodal_factor

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


def _pressure(temperature):
    """Pressure in GPa on the x = 0.6 line, from the temperature in K."""
    return brentq(
        lambda p: binodal.gupta2025_boundary_temperature(0.6, p) - temperature, 0.01, 3000
    )


@pytest.mark.physics_invariant
def test_water_axis_in_density_weight():
    """At 10 GPa and 3 wt% H2 the boundary is near 1149 K, far below the crest."""
    mix = LayerMixture(['Chabrier:H', 'PALEOS:H2O'], [0.03, 0.97])
    assert _binodal_factor('Chabrier:H', 0.03, mix, 1e10, 1155, 0) == 1
    assert _binodal_factor('Chabrier:H', 0.03, mix, 1e10, 1140, 0) == 0
    assert binodal.gupta2025_critical_temperature(10) == pytest.approx(2184, abs=1)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hydrogen_water_figure(validation_plot):
    """Gupta et al. (2025), Fig. 3, Eqs. A7 and A8, 1000 to 5000 K."""
    ref = reference_rows('gupta2025_fig3.csv')
    crit = ref['curve'] == 'critical'
    assert crit.sum() == 9 and (~crit).sum() == 42
    np.testing.assert_allclose(ref['P_path'], ref['P_pixel'], rtol=0.04, atol=0)
    for read in ('pixel', 'path'):
        t, p = ref['T_' + read], ref['P_' + read]
        got = np.array(
            [
                binodal.gupta2025_critical_pressure(temp) if is_critical else _pressure(temp)
                for temp, is_critical in zip(t, crit)
            ]
        )
        np.testing.assert_allclose(got, p, rtol=0.04, atol=0)
    assert _pressure(2000) == pytest.approx(9.95, rel=0.04)
    assert abs(binodal.gupta2025_critical_pressure(2000) / _pressure(2000) - 1) > 0.04

    def figure():
        """Plot the two pressure curves with the published points."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for mask, label in ((crit, 'Critical curve'), (~crit, 'H$_2$ mole fraction 0.6')):
            (line,) = ax.plot(t[mask], got[mask], label=label)
            ax.plot(t[mask], p[mask], 'o', ms=4, mfc='none', color=line.get_color())
        ax.set(yscale='log', xlabel='Temperature [K]', ylabel='Separation pressure [GPa]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'hydrogen_water_figure')


@pytest.mark.physics_invariant
def test_pressure_above_critical_separates_water():
    """Gupta et al. (2025), Eq. A7, gives two roots at 2000 K and 20 GPa."""
    pc = binodal.gupta2025_critical_pressure(2000)
    assert 0 < pc < 20
    assert binodal.gupta2025_coexistence_compositions(2000, pc / 2) is None
    pair = binodal.gupta2025_coexistence_compositions(2000, 20)
    assert pair is not None
    assert 0 < pair[0] < 0.6 < pair[1] < 1
    for x in pair:
        assert binodal.gupta2025_boundary_temperature(x, 20) == pytest.approx(2000, abs=1e-5)
