"""Tests of H2 and H2O dissolved together in the mantle on the JAX path (src/zalmoxis/jax_eos).

Invariants and contract clauses: the JAX and the numpy structure integration agree with H2, with
H2 and H2O, and with H2O alone, on fabricated tables that need no EOS files; each volatile
changes the mass by much more than the tolerance, so a dropped one fails; the profiles outside
the JAX range still raise ValueError, on which ``solve_structure`` turns to numpy.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_jax_parity_synthetic import _synthetic_unified_cache, _synthetic_world
from zalmoxis.mixing import LayerMixture, VolatileProfile
from zalmoxis.structure_model import solve_structure

pytest.importorskip('jax')
from zalmoxis.jax_eos.wrapper import solve_structure_via_jax  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

FE, SIL, H2, H2O = 'PALEOS:iron', 'PALEOS:MgSiO3', 'Chabrier:H', 'PALEOS:H2O'


def _solve(path, w_liquid, w_solid=None, components=None, **profile):
    """(mass, gravity, pressure) of one integration from a fixed centre through a wet mantle."""
    world = _synthetic_world()
    world['interp_cache']['/synthetic/h2.dat'] = _synthetic_unified_cache(
        200.0, 250.0, -150.0, 1500.0, 4000.0
    )
    # as in the table of Chabrier et al. (2019), which holds 1 phase and no liquidus
    world['interp_cache']['/synthetic/h2.dat'].update(
        liquidus_log_p=np.array([]), liquidus_log_t=np.array([])
    )
    world['mats'][H2] = {'eos_file': '/synthetic/h2.dat', 'format': 'paleos_unified'}
    names = [SIL, *(components if components is not None else w_liquid)]
    fractions = [1.0 - 0.01 * (len(names) - 1)] + [0.01] * (len(names) - 1)
    wet = VolatileProfile(
        w_liquid=w_liquid, w_solid=w_solid or {}, primary_component=SIL, **profile
    )

    def temperature(r, P):
        return float(np.interp(np.log10(max(P, 1.0)), world['T_grid'], world['T_vals']))

    return path(
        layer_mixtures={
            'core': LayerMixture([FE], [1.0]),
            'mantle': LayerMixture(names, fractions),
        },
        cmb_mass=world['cmb_mass'],
        core_mantle_mass=world['cmb_mass'] + 4.0e24,
        radii=np.linspace(100.0, 5.6e6, 60),
        adaptive_radial_fraction=0.98,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-10,
        maximum_step=1e5,
        material_dictionaries=world['mats'],
        interpolation_cache=world['interp_cache'],
        y0=np.array([0.0, 0.0, 4.0e11]),
        solidus_func=world['sol_func'],
        liquidus_func=world['liq_func'],
        temperature_function=temperature,
        mushy_zone_factors=world['mushy_zone_factors'],
        volatile_profile=wet,
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'w_liquid, w_solid',
    [({H2: 0.02}, {}), ({H2: 0.02, H2O: 0.05}, {H2O: 0.01}), ({H2O: 0.05}, {H2O: 0.01})],
    ids=['h2', 'h2_and_h2o', 'h2o'],
)
def test_the_jax_integration_agrees_with_numpy(w_liquid, w_solid):
    """Cross-implementation check: mass, gravity and pressure agree to 1e-6 at every node with
    P above 1 % of the central value; without one of the volatiles the outer mass changes by
    more than 1e-3."""
    want = _solve(solve_structure, w_liquid, w_solid)
    got = _solve(solve_structure_via_jax, w_liquid, w_solid)
    inside = want[2] > 4.0e9
    assert inside.sum() > 40 and want[0][inside][-1] > 2.5e24  # well into the mantle
    for a, b in zip(got, want):
        np.testing.assert_allclose(a[inside][1:], b[inside][1:], rtol=1e-6)
    for dropped in w_liquid:
        rest = {k: (0.0 if k == dropped else w) for k, w in w_liquid.items()}
        solid = {k: w for k, w in w_solid.items() if k != dropped}
        other = _solve(solve_structure, rest, solid)
        assert abs(other[0][inside][-1] / want[0][inside][-1] - 1.0) > 1e-3


@pytest.mark.parametrize(
    'case, message',
    [
        ('binodal', 'global_miscibility'),
        ('x_interior', 'x_interior'),
        ('no_volatile', 'no active volatile'),
        ('unmanaged', 'outside the volatile profile'),
        ('no_material', 'no material entry'),
    ],
)
def test_profiles_outside_the_jax_range_raise(case, message):
    """The numpy fallback depends on a ValueError from the wrapper, not on a silent dry solve."""
    wet, options = {H2: 0.02}, {}
    if case == 'binodal':
        options['global_miscibility'] = True
    elif case == 'x_interior':
        options['x_interior'] = {H2: 0.02}
    elif case == 'no_volatile':
        wet = {H2: 0.0}
    elif case == 'unmanaged':
        options['components'] = [H2, H2O]
    else:
        wet = {H2: 0.02, 'Seager2007:H2O': 0.02}
    with pytest.raises(ValueError, match=message):
        _solve(solve_structure_via_jax, wet, **options)
