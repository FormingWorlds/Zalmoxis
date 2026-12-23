"""H2 and H2O dissolved in the mantle: the JAX and the numpy path on the real tables.

See the case "JAX and numpy right-hand sides" in ``docs/Validation/hydrostatic_structure.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._dissolved_planet import (
    IRON,
    M_EARTH,
    MELT,
    shell_density_pair,
    solve_planet,
    table_path,
)

pytest.importorskip('diffrax')
pytestmark = [pytest.mark.integration, pytest.mark.timeout(3000)]

H2, H2O = 'Chabrier:H', 'PALEOS:H2O'
CASES = {'h2': {H2: 0.02}, 'h2_and_h2o': {H2: 0.01, H2O: 0.01}}
# Radius [m] of the planets of test_the_solved_radius_... from an integration without zalmoxis
RADIUS = {'h2': 7.29598e6, 'h2_and_h2o': 7.07814e6}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('melting', ['PALEOS', 'Monteux16'])
@pytest.mark.parametrize('case', CASES)
def test_the_shell_density_agrees_on_the_real_tables(case, melting, monkeypatch):
    """Cross-implementation check of the density in the full right-hand side at 300 states of a
    solid, partly molten or molten mantle (1 bar to 300 GPa), and at 40 states beside the
    pressures where the curves join 2 fits: 1e-5. The solidus is 0.8 times the PALEOS liquidus,
    as in PROTEUS, or that of Monteux et al. (2016). At a melt fraction above 0.1, a dropped
    volatile changes the density by more than 0.2 times its mass fraction."""
    from zalmoxis.config import load_material_dictionaries
    from zalmoxis.melting_curves import get_solidus_liquidus_functions, paleos_liquidus
    from zalmoxis.mixing import LayerMixture, VolatileProfile

    w_liquid = CASES[case]
    for eos in (IRON, MELT, *w_liquid):
        table_path(eos)
    mats, cache = load_material_dictionaries(), {}
    if melting == 'PALEOS':
        curves = (lambda p: 0.8 * paleos_liquidus(p), paleos_liquidus)
    else:
        names = 'Monteux16-solidus', 'Monteux16-liquidus-A-chondritic'
        curves = get_solidus_liquidus_functions(*names)
    factors = {IRON: 0.8, MELT: 0.8, H2: 1.0, H2O: 1.0}
    mix = LayerMixture([MELT, *w_liquid], [1.0 - sum(w_liquid.values()), *w_liquid.values()])
    layers = {'core': LayerMixture([IRON], [1.0]), 'mantle': mix}

    def densities(fractions):
        profile = VolatileProfile(w_liquid=fractions, w_solid={}, primary_component=MELT)
        return shell_density_pair(monkeypatch, layers, profile, mats, cache, curves, factors)

    numpy_density, jax_density = densities(w_liquid)
    dropped = {
        eos: densities({k: (0.0 if k == eos else w) for k, w in w_liquid.items()})[0]
        for eos in (w_liquid if len(w_liquid) > 1 else ())
    }
    rng = np.random.default_rng(1851)
    states = [*zip(10 ** rng.uniform(5.0, np.log10(3e11), 300), rng.uniform(-0.1, 1.1, 300))]
    beside = [p * (1.0 + d) for p in (2.551686137e9, 2e10) for d in (-3e-3, -1e-9, 1e-9, 3e-3)]
    states += [(p, phi) for p in beside for phi in (0.0, 0.1, 0.5, 0.9, 1.0)]
    molten = 0
    for p, phi in states:
        t = curves[0](p) + phi * (curves[1](p) - curves[0](p))
        want = numpy_density(p, t)
        assert jax_density(p, t) == pytest.approx(want, rel=1e-5), (p, t, phi)
        molten += 0.1 < phi < 0.9
        for eos, other in dropped.items() if phi > 0.1 and p > 1e9 else ():
            assert abs(other(p, t) / want - 1.0) > 0.2 * min(phi, 1.0) * w_liquid[eos]
    assert molten > 150


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('case', CASES)
def test_the_solved_radius_agrees_on_the_real_tables(case):
    """Radius (1e-4) and central pressure (1e-3) of a molten 1 Earth mass planet with 2 wt% of
    volatiles. The numpy radius meets that of an independent integration (``own_planet`` with
    additive volumes, and the vapour weights on silicate and water) to 1e-3; the dry planet has
    6.809e6 m, and 1.3 times the H2 volume adds 2 % at 2 wt% H2."""
    planet = (M_EARTH, 0.325, CASES[case], 4000.0, 1.0e9)
    want, got = (solve_planet(*planet, use_jax=jax) for jax in (False, True))
    assert got['radii'][-1] == pytest.approx(want['radii'][-1], rel=1e-4)
    assert got['pressure'][0] == pytest.approx(want['pressure'][0], rel=1e-3)
    assert want['radii'][-1] == pytest.approx(RADIUS[case], rel=1e-3)
