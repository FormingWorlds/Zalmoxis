"""Volume of H2 dissolved in MgSiO3 melt against first-principles simulations.

Reference: Gilmore & Stixrude (2026), Nature 650, 60, Extended Data Tables 1 and 2, stored in
``tests/validation/data/gilmore_stixrude2026_volumes.csv``. See
``docs/Validation/equation_of_state.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._dissolved_planet import (
    M_H2,
    M_MGSIO3,
    MELT,
    published_mixture,
    reference_rows,
    table_path,
)
from tests._plot_checks import assert_text_clear, legend_below

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

H2 = 'Chabrier:H'
CELL = 6.02214076e23 * 1e-30  # m^3/mol of cells per A^3
BASALT = 10.6  # cm^3/mol at 1673 K, 0.7 to 3 GPa: Hirschmann et al. (2012), Fig. 4; drawn only
BAND = (1.0, 1.4)  # accepted ratio of the H2 volume to the simulated one


def _solver_density(w, pressure, temperature, mats, cache):
    """Density [kg/m^3] that the solver gives molten MgSiO3 with the H2 mass fraction ``w``."""
    from zalmoxis.mixing import LayerMixture, VolatileProfile, calculate_mixed_density

    profile = VolatileProfile(w_liquid={H2: w}, w_solid={}, primary_component=MELT)
    mix = LayerMixture([MELT, H2], [1.0 - w, w]) if w else LayerMixture([MELT], [1.0])
    curves = (lambda p: 1000.0, lambda p: 1001.0)  # far below every state: fully molten
    args = (pressure, temperature, mix, mats, *curves, cache)
    return calculate_mixed_density(*args, volatile_profile=profile)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_h2_volume_in_melt_against_simulated_volumes(validation_plot):
    """The volume of H2 is 1.0 to 1.4 times the simulated one at 11 states (1.8 to 10.4 GPa,
    3000 to 6000 K, 1.2 to 17 wt% H2), and pure melt has its simulated volume within the
    published error of 1.7 %.

    The volume of H2 is what remains of the cell without the MgSiO3 at its table density. H2 at
    the density of the silicate falls outside at every state. The mixing rule of Rogers et al.
    (2025) falls outside at the 8 states above 2 GPa with more than 5 wt% H2."""
    from zalmoxis.config import load_material_dictionaries

    table_path(MELT)
    table_path(H2)
    mats, cache = load_material_dictionaries(), {}
    rows = reference_rows('gilmore_stixrude2026_volumes.csv')

    pure = rows[(rows['use'] == 'pure') & (rows['n_h'] == 0)][0]
    cell = 5 * pure['n_mgsio3'] * CELL * pure['volume_a3_per_atom']
    rho = _solver_density(0.0, pure['pressure_gpa'] * 1e9, pure['temperature_k'], mats, cache)
    error = pure['volume_err'] / pure['volume_a3_per_atom']
    assert pure['n_mgsio3'] * M_MGSIO3 / rho == pytest.approx(cell, rel=error)

    rows = rows[rows['use'] == 'case']
    assert rows.size == 11
    pressure = rows['pressure_gpa'] * 1e9
    n_h2, n_sil = rows['n_h'] / 2, rows['n_mgsio3']
    mass = n_h2 * M_H2 + n_sil * M_MGSIO3
    states = list(zip(n_h2 * M_H2 / mass, pressure, rows['temperature_k'].astype(float)))
    rho_mix = np.array([_solver_density(w, p, t, mats, cache) for w, p, t in states])
    rho_sil = np.array([_solver_density(0.0, p, t, mats, cache) for _, p, t in states])
    cell = (2 * n_h2 + 5 * n_sil) * CELL * rows['volume_a3_per_atom']
    silicate = n_sil * M_MGSIO3 / rho_sil
    simulated, solver = (1e6 * (v - silicate) / n_h2 for v in (cell, mass / rho_mix))
    as_silicate = 1e6 * M_H2 / rho_sil
    rho_rule = np.array([published_mixture(*state) for state in states])
    rule = 1e6 * (mass / rho_rule - silicate) / n_h2

    ratio = solver / simulated
    assert np.all((ratio > BAND[0]) & (ratio < BAND[1])), ratio
    assert np.all(as_silicate / simulated < 0.2)
    deep = (pressure > 2.0e9) & (n_h2 * M_H2 / mass > 0.05)
    assert deep.sum() == 8
    assert np.all((rule / simulated)[deep] > 1.05 * BAND[1])

    def figure():
        import matplotlib.pyplot as plt

        ink = plt.rcParams['text.color']
        fig, ax = plt.subplots()
        ax.plot(simulated, solver, 'o', label='Zalmoxis')
        ax.plot(simulated, rule, '^', label='Rule of Rogers et al. (2025)')
        ax.plot(simulated, as_silicate, 'v', label='Density of the melt')
        ends = np.array([0.0, 27.0])
        ax.plot(ends, BAND[0] * ends, color=ink, lw=1, label='Simulated volume')
        ax.plot(ends, BAND[1] * ends, color=ink, lw=1, ls='--', label='1.4 times')
        ax.axhline(BASALT, color=ink, lw=1, ls=':', label='Measured in basalt')
        ax.set(xlim=ends, ylim=(-1.0, 36.0))
        ax.set_xlabel('Simulated volume of H$_2$ [cm$^3$/mol]')
        ax.set_ylabel('Volume of H$_2$ [cm$^3$/mol]')
        return assert_text_clear(legend_below(fig, ncol=2))

    validation_plot(figure, 'dissolved_h2_volume')
