"""H2 and H2O dissolved in the mantle: the JAX and the numpy path on the real tables.

See the case "JAX and numpy right-hand sides" in ``docs/Validation/hydrostatic_structure.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._dissolved_planet import M_EARTH, MELT, solve_planet, table_path

pytest.importorskip('diffrax')
pytestmark = [pytest.mark.integration, pytest.mark.timeout(1800)]

H2, H2O = 'Chabrier:H', 'PALEOS:H2O'
CASES = {'h2': {H2: 0.02}, 'h2_and_h2o': {H2: 0.01, H2O: 0.01}}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('case', CASES)
def test_the_mixture_density_agrees_on_the_real_tables(case):
    """Cross-implementation check of the wet mantle density at 400 states (1 bar to 1 TPa, 2000 to
    9000 K, melt fraction 0 to 1): 1e-5. Above 1 GPa and a melt fraction of 0.1, a dropped
    volatile changes the density by more than 0.2 times its mass fraction, at least 2e-4."""
    from zalmoxis.config import load_material_dictionaries
    from zalmoxis.eos import calculate_density
    from zalmoxis.jax_eos.rhs import _wet_density_jax
    from zalmoxis.jax_eos.wrapper import _volatile_args
    from zalmoxis.mixing import LayerMixture, VolatileProfile, calculate_mixed_density

    w_liquid = CASES[case]
    for eos in (MELT, *w_liquid):
        table_path(eos)
    mats, cache = load_material_dictionaries(), {}
    rng = np.random.default_rng(1851)
    states = np.c_[10 ** rng.uniform(5, 12, 400), rng.uniform(2000, 9000, 400), rng.random(400)]

    def profile(fractions):
        return VolatileProfile(w_liquid=fractions, w_solid={}, primary_component=MELT)

    mix = LayerMixture([MELT, *w_liquid], [1.0 - sum(w_liquid.values()), *w_liquid.values()])
    active = {eos: (w, 0.0) for eos, w in w_liquid.items()}
    volatiles = _volatile_args(active, profile(w_liquid), mats, cache)
    compared = 0
    for p, t, phi in states:
        # curves that give the wanted melt fraction at this temperature
        curves = (lambda q: t - 100.0 * phi, lambda q: t + 100.0 * (1.0 - phi))
        silicate = calculate_density(p, mats, MELT, t, *curves, cache, 1.0)

        def numpy_density(fractions):
            args = (p, t, mix, mats, *curves, cache)
            return calculate_mixed_density(*args, volatile_profile=profile(fractions))

        want = numpy_density(w_liquid)
        if silicate is None or want is None:
            continue
        got = float(_wet_density_jax(silicate, p, t, phi, volatiles, 322.0, 50.0))
        assert got == pytest.approx(want, rel=1e-5), (p, t, phi)
        compared += 1
        for eos in w_liquid if phi > 0.1 and p > 1e9 else ():
            rest = {k: (0.0 if k == eos else w) for k, w in w_liquid.items()}
            assert abs(numpy_density(rest) / want - 1.0) > 0.2 * phi * w_liquid[eos]
    assert compared > 350


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('case', CASES)
def test_the_solved_radius_agrees_on_the_real_tables(case):
    """Radius (1e-4) and central pressure (1e-3) of a molten 1 Earth mass planet with 2 wt% of
    volatiles; the volatiles raise the radius by more than 1e-2."""
    planet = (M_EARTH, 0.325, CASES[case], 4000.0, 1.0e9)
    want, got = (solve_planet(*planet, use_jax=jax) for jax in (False, True))
    assert got['radii'][-1] == pytest.approx(want['radii'][-1], rel=1e-4)
    assert got['pressure'][0] == pytest.approx(want['pressure'][0], rel=1e-3)
    assert want['radii'][-1] > 1.01 * 6.8095e6
