"""Radius of the JAX and the numpy path in every temperature mode, on the PALEOS tables."""

from __future__ import annotations

import os
from functools import lru_cache
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest

from tests._converged_solve import solve_converged
from tests._plot_checks import assert_text_clear, legend_below
from tests.test_spider_coupling_convergence import _has_paleos_data
from zalmoxis import get_zalmoxis_root, structure_model
from zalmoxis.config import (
    load_material_dictionaries,
    load_solidus_liquidus_functions,
    load_zalmoxis_config,
)
from zalmoxis.constants import earth_mass

pytest.importorskip('jax')

import zalmoxis.jax_eos.wrapper as jw  # noqa: E402

# 3 times the slowest mode on a GitHub runner, 864 s for adiabatic_from_cmb
pytestmark = [pytest.mark.integration, pytest.mark.timeout(2600)]

MODES = ('linear', 'prescribed', 'isothermal', 'adiabatic', 'adiabatic_from_cmb')
TOL = 1e-4  # relative, on the radius and on the central pressure
# On the pressure axis T(r) becomes 1 temperature [K]: that of the radius where it is sampled.
T_HELD = {
    'linear': {'the surface': 1500.0, 'half the radius': 3750.0},
    'prescribed': {'the surface': 1500.0, 'half the radius': 5437.5},
}


@lru_cache(maxsize=None)
def _solve(mode, use_jax, surface_temperature=1500.0):
    """Radius [m] and central pressure [Pa] of 1 Earth mass of the default configuration, from
    ``surface_temperature`` [K] to 6000 K at the centre (4500 K at the CMB for
    ``adiabatic_from_cmb``). A JAX solve runs the JAX integration and never falls back. The plot
    reads the solves of the tests again from the cache."""
    cfg = load_zalmoxis_config(os.path.join(get_zalmoxis_root(), 'input', 'default.toml'))
    cfg.update(
        planet_mass=earth_mass,
        temperature_mode=mode,
        surface_temperature=surface_temperature,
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
    curves = load_solidus_liquidus_functions(
        cfg['layer_eos_config'], cfg['rock_solidus'], cfg['rock_liquidus']
    )
    calls = jw._CALL_COUNT
    log = structure_model.logger
    with (
        TemporaryDirectory() as input_dir,
        patch.object(log, 'warning', wraps=log.warning) as w,
    ):
        np.savetxt(os.path.join(input_dir, 'profile.txt'), 6000.0 - 4500.0 * x**3)
        res = solve_converged(cfg, load_material_dictionaries(), curves, input_dir)
    assert (jw._CALL_COUNT > calls) == use_jax
    assert 'fell back to numpy' not in str(w.call_args_list)
    return res['radii'][-1], res['pressure'][0]


def _figure():
    """The relative radius difference to numpy per mode, of JAX and of the held temperature."""
    import matplotlib.pyplot as plt

    ref = {mode: _solve(mode, False)[0] for mode in MODES}
    jax = [abs(_solve(mode, True)[0] / ref[mode] - 1) for mode in MODES]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    # Differences below 1e-6 change between platforms and are drawn at that floor.
    ax.plot(range(len(MODES)), np.maximum(jax, 1e-6), 'o', label='JAX against numpy')
    for marker, at in (('X', 'half the radius'), ('v', 'the surface')):
        held = [
            abs(_solve('isothermal', False, T[at])[0] / ref[mode] - 1)
            for mode, T in T_HELD.items()
        ]
        ax.plot(range(len(held)), held, marker, ms=8, label=f'T at {at} in every shell')
    ax.axhline(TOL, color=plt.rcParams['text.color'], ls='--', label='tolerance')
    ax.set(yscale='log', ylim=(5e-7, 0.3), xlim=(-0.5, len(MODES) - 0.5))
    ax.minorticks_off()
    ax.set_xticks(range(len(MODES)), [m.replace('_from', '\n_from') for m in MODES])
    ax.set(xlabel='Temperature mode', ylabel='Relative radius\ndifference')
    legend_below(fig)
    return assert_text_clear(fig)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('mode', MODES)
def test_jax_and_numpy_give_the_same_radius(mode, request):
    """R and P_c of the 2 paths agree to 1e-4; the JAX integration runs in the JAX solve only,
    which does not fall back. On the wrong axis every shell gets the linear or prescribed T of
    the surface, or of half the radius: each moves R by more than 50 times that tolerance."""
    if not _has_paleos_data():
        pytest.skip('PALEOS tables not on disk')
    radius, central_pressure = _solve(mode, True)
    for T in T_HELD.get(mode, {}).values():
        held, _ = _solve('isothermal', False, T)
        assert abs(held / radius - 1) > 50 * TOL
    ref_radius, ref_pressure = _solve(mode, False)
    assert radius == pytest.approx(ref_radius, rel=TOL)
    assert central_pressure == pytest.approx(ref_pressure, rel=TOL)
    if mode == MODES[-1] and request.config.getoption('validation_plots') is not None:
        request.getfixturevalue('validation_plot')(_figure, 'jax_temperature_modes_radius')
