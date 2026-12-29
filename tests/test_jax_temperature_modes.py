"""Radius of the JAX and the numpy path in every temperature mode, on the PALEOS tables."""

from __future__ import annotations

import os

import numpy as np
import pytest

from tests._converged_solve import solve_converged
from tests.test_spider_coupling_convergence import _has_paleos_data
from zalmoxis import get_zalmoxis_root
from zalmoxis.config import (
    load_material_dictionaries,
    load_solidus_liquidus_functions,
    load_zalmoxis_config,
)
from zalmoxis.constants import earth_mass

pytest.importorskip('jax')

import zalmoxis.jax_eos.wrapper as jw  # noqa: E402

# 3 times the slowest mode measured, 324 s for adiabatic_from_cmb
pytestmark = [pytest.mark.integration, pytest.mark.timeout(1000)]


def _solve(mode, use_jax, input_dir):
    """1 Earth mass of the default configuration, 1500 K at the surface to 6000 K at the centre
    (4500 K at the CMB for ``adiabatic_from_cmb``)."""
    cfg = load_zalmoxis_config(os.path.join(get_zalmoxis_root(), 'input', 'default.toml'))
    cfg.update(
        planet_mass=earth_mass,
        temperature_mode=mode,
        surface_temperature=1500.0,
        center_temperature=6000.0,
        cmb_temperature=4500.0,
        temp_profile_file='profile.txt',
        num_layers=75,
        tolerance_outer=1e-4,  # on the mass; the default 1e-3 leaves about 3e-4 in the radius
        relative_tolerance=1e-7,
        absolute_tolerance=1e-8,
        use_jax=use_jax,
    )
    x = np.linspace(0.0, 1.0, cfg['num_layers'])
    np.savetxt(input_dir / 'profile.txt', 6000.0 - 4500.0 * x**3)
    curves = load_solidus_liquidus_functions(
        cfg['layer_eos_config'], cfg['rock_solidus'], cfg['rock_liquidus']
    )
    calls = jw._CALL_COUNT
    res = solve_converged(cfg, load_material_dictionaries(), curves, str(input_dir))
    assert (jw._CALL_COUNT > calls) == use_jax
    return res


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'mode', ['linear', 'prescribed', 'isothermal', 'adiabatic', 'adiabatic_from_cmb']
)
def test_jax_and_numpy_give_the_same_radius(mode, tmp_path, caplog):
    """R and P_c of the 2 paths agree to 1e-4; the JAX integration runs in the JAX solve only,
    which does not fall back. A linear or prescribed T held at its mid-radius value moves R by
    2.9 % or more, far outside the tolerance."""
    if not _has_paleos_data():
        pytest.skip('PALEOS tables not on disk')
    with caplog.at_level('WARNING', logger='fwl.zalmoxis'):
        jax = _solve(mode, True, tmp_path)
    assert not any('fell back to numpy' in m for m in caplog.messages)
    ref = _solve(mode, False, tmp_path)
    assert jax['radii'][-1] == pytest.approx(ref['radii'][-1], rel=1e-4)
    assert jax['pressure'][0] == pytest.approx(ref['pressure'][0], rel=1e-4)
