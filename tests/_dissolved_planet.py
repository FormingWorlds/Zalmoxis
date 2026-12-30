"""Planet with volatiles dissolved in a molten mantle: Zalmoxis and an independent integration.

Both take the same tables and the same adiabat T(P), so their radii can be compared.
``own_planet`` shares only the constant G with ``zalmoxis``: it reads the density columns of the table files,
integrates d(r^3)/dm and dP/dm outward with scipy, and shoots on the central pressure.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from zalmoxis.constants import G  # m^3 kg^-1 s^-2

M_EARTH = 5.972e24  # kg
M_H2, M_MGSIO3 = 2.016e-3, 100.387e-3  # kg/mol
H2_FLOOR = 2.0e9  # Pa: dissolved H2 keeps the volume it has here at lower pressures
MELT = 'PALEOS-2phase:MgSiO3'
IRON = 'PALEOS:iron'
SILICATE = 'PALEOS:MgSiO3'
FOLDERS = {
    IRON: ('EOS_PALEOS_iron', 'paleos_iron_eos_table_pt.dat'),
    MELT: ('EOS_PALEOS_MgSiO3', 'paleos_mgsio3_tables_pt_proteus_liquid.dat'),
    SILICATE: ('EOS_PALEOS_MgSiO3_unified', 'paleos_mgsio3_eos_table_pt.dat'),
    'PALEOS:H2O': ('EOS_PALEOS_H2O', 'paleos_water_eos_table_pt.dat'),
    'Chabrier:H': ('EOS_Chabrier2021_HHe', 'chabrier2021_H.dat'),
}


def reference_rows(name):
    """Rows of ``tests/validation/data/<name>`` as a record array, without its ``#`` header."""
    lines = (Path(__file__).parent / 'validation' / 'data' / name).read_text().splitlines()
    lines = [line for line in lines if not line.startswith('#')]
    return np.genfromtxt(lines, delimiter=',', names=True, dtype=None, encoding='utf-8')


def table_path(eos):
    """Path of the table file of ``eos``; skip the test without it."""
    from zalmoxis import get_zalmoxis_root

    path = os.path.join(get_zalmoxis_root(), 'data', *FOLDERS[eos])
    if not os.path.isfile(path):
        pytest.skip(f'EOS table not found: {path}')
    return path


@lru_cache(maxsize=8)
def _column(eos, column, p_max=1.0e13):
    """Interpolator of one column of a table file in (ln P [Pa], ln T [K]), linear between its
    nodes. Column 2 is the density [kg/m^3], 8 the adiabatic gradient dlnT/dlnP."""
    from scipy.interpolate import RegularGridInterpolator

    rows = np.loadtxt(table_path(eos), usecols=(0, 1, column))
    rows = rows[(rows[:, 0] >= 1e7) & (rows[:, 0] <= p_max)]
    p, t = np.unique(rows[:, 0]), np.unique(rows[:, 1])
    grid = np.full((p.size, t.size), np.nan)
    grid[np.searchsorted(p, rows[:, 0]), np.searchsorted(t, rows[:, 1])] = rows[:, 2]
    return RegularGridInterpolator((np.log(p), np.log(t)), grid)


def table_density(eos, pressure, temperature):
    """Density [kg/m^3] of ``eos`` at ``pressure`` [Pa] and ``temperature`` [K]."""
    return float(_column(eos, 2)((np.log(pressure), np.log(temperature))))


@lru_cache(maxsize=16)
def melt_adiabat(t_surface, p_surface):
    """T(P) [K] of an adiabat of the MgSiO3 melt through (``p_surface`` [Pa], ``t_surface`` [K]),
    held constant at lower pressures."""
    from scipy.integrate import solve_ivp

    nabla = _column(MELT, 8)
    ends = np.log((p_surface, 9.0e12))
    sol = solve_ivp(
        lambda x, y: [float(nabla((x, y[0])))],
        ends,
        [np.log(t_surface)],
        rtol=1e-8,
        dense_output=True,
    )
    assert sol.success and np.all(np.isfinite(sol.y))
    grid = np.linspace(*ends, 4000)
    values = sol.sol(grid)[0]
    return lambda p: np.exp(np.interp(np.log(np.maximum(p, 1.0)), grid, values))


def additive(w, pressure, temperature):
    """Density of melt with the H2 mass fraction ``w`` from additive volumes [kg/m^3]."""
    volume = (1.0 - w) / table_density(MELT, pressure, temperature)
    if w:
        volume += w / table_density('Chabrier:H', max(pressure, H2_FLOOR), temperature)
    return 1.0 / volume


def published_mixture(w, pressure, temperature):
    """Density [kg/m^3] of melt with the H2 mass fraction ``w`` as in Rogers et al. (2025).

    Their Eq. 12 (Eq. 14 of Young et al. 2025) takes the harmonic mean of the molar volumes of
    H2 and MgSiO3, weighted with the mole fractions, at 0.09 and 2.5 g/cm^3 (Young et al.,
    Appendix B). The mixture is taken to compress as the melt."""
    n_h2, n_sil = w / M_H2, (1.0 - w) / M_MGSIO3  # mol per kg
    molar_density = (n_h2 * 90.0 / M_H2 + n_sil * 2500.0 / M_MGSIO3) / (n_h2 + n_sil)
    uncompressed = molar_density / (n_h2 + n_sil)
    return table_density(MELT, pressure, temperature) * uncompressed / 2500.0


def own_planet(mass, core_fraction, w, t_surface, p_surface, density=additive, core=IRON):
    """Radius [m] and central pressure [Pa] of a planet of ``mass`` [kg] on the melt adiabat.

    ``density(w, P, T)`` gives the mantle density. The mass coordinate runs from the centre,
    where P is known to second order in r, to the surface; the central pressure is the root of
    P(mass) = ``p_surface``."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    adiabat = melt_adiabat(t_surface, p_surface)
    cmb, m0 = core_fraction * mass, 1e-7 * mass

    def shoot(p_centre):
        def rhs(m, y, mantle):
            p = max(y[1], p_surface)  # only a trial step goes below the surface pressure
            t = float(adiabat(p))
            rho = density(w, p, t) if mantle else table_density(core, p, t)
            return [3.0 / (4.0 * np.pi * rho), -G * m / (4.0 * np.pi * y[0] ** (4.0 / 3.0))]

        def empty(m, y, mantle):
            return y[1] - 0.3 * p_surface

        empty.terminal = True
        rho = table_density(core, p_centre, float(adiabat(p_centre)))
        cube = 3.0 * m0 / (4.0 * np.pi * rho)
        y = [cube, p_centre - 2.0 * np.pi / 3.0 * G * rho**2 * cube ** (2.0 / 3.0)]
        for a, b, mantle in ((m0, cmb, False), (cmb, mass, True)):
            sol = solve_ivp(rhs, (a, b), y, args=(mantle,), rtol=1e-7, events=empty)
            y = sol.y[:, -1]
            if sol.status == 1:  # the pressure ran out below the surface
                return -(mass - sol.t[-1]) / mass, np.nan
        return np.log(y[1] / p_surface), y[0] ** (1.0 / 3.0)

    lo, hi = 1e10, 1e10
    while shoot(hi)[0] < 0:
        lo, hi = hi, 1.5 * hi
    p_centre = brentq(lambda p: shoot(p)[0], lo, hi, xtol=1e4, rtol=1e-9)
    return shoot(p_centre)[1], p_centre


def solve_planet(
    mass,
    core_fraction,
    fractions,
    t_surface,
    p_surface,
    core=IRON,
    use_jax=False,
):
    """``zalmoxis.solver.main`` on the melt adiabat with dissolved volatiles.

    ``fractions`` gives the mass fraction of each volatile in the melt. The mantle is molten at
    each depth, as in ``own_planet``.
    With ``use_jax`` every structure integration must come from the JAX path."""
    from unittest.mock import patch

    from zalmoxis import get_zalmoxis_root, structure_model
    from zalmoxis.config import load_material_dictionaries, load_zalmoxis_config
    from zalmoxis.jax_eos import wrapper
    from zalmoxis.mixing import VolatileProfile
    from zalmoxis.solver import main

    for eos in (core, MELT, *fractions):
        table_path(eos)
    fractions = {eos: float(w) for eos, w in fractions.items()}
    root = get_zalmoxis_root()
    config = load_zalmoxis_config(os.path.join(root, 'input', 'default.toml'))
    mantle = ''.join(
        [f'{MELT}:{1.0 - sum(fractions.values())!r}']
        + [f'+{eos}:{w!r}' for eos, w in fractions.items()]
    )
    config.update(
        planet_mass=mass,
        core_mass_fraction=core_fraction,
        layer_eos_config={'core': core, 'mantle': mantle if fractions else MELT},
        surface_temperature=t_surface,
        target_surface_pressure=p_surface,
        outer_solver='newton',
        relative_tolerance=1e-9,
        absolute_tolerance=1e-10,
        use_jax=use_jax,
        wall_timeout=1000.0,
        data_output_enabled=False,
        plotting_enabled=False,
    )
    adiabat = melt_adiabat(t_surface, p_surface)

    def temperature(r, p):
        """Return the melt temperature [K] at pressure p [Pa], independent of radius r [m]."""
        return adiabat(p) if np.ndim(p) else float(adiabat(p))

    temperature.axis = 'pressure'
    profile = None
    if fractions:
        profile = VolatileProfile(w_liquid=dict(fractions), w_solid={}, primary_component=MELT)
    paths = set()  # of all structure integrations; one that JAX refuses is on both

    def record(path, integrate):
        def recorded(*args, **kwargs):
            paths.add(path)
            return integrate(*args, **kwargs)

        return recorded

    jax_solve, numpy_solve = wrapper.solve_structure_via_jax, structure_model.solve_ivp
    with (
        patch.object(wrapper, 'solve_structure_via_jax', record('jax', jax_solve)),
        patch.object(structure_model, 'solve_ivp', record('numpy', numpy_solve)),
    ):
        result = main(
            config,
            material_dictionaries=load_material_dictionaries(),
            melting_curves_functions=(lambda p: 1000.0, lambda p: 1500.0),  # molten everywhere
            input_dir=os.path.join(root, 'input'),
            volatile_profile=profile,
            temperature_function=temperature,
        )
    assert result['converged']
    assert paths == {'jax' if use_jax else 'numpy'}
    return result


def shell_density_pair(monkeypatch, layers, profile, mats, cache, curves, factors):
    """Functions (P [Pa], T [K]) -> density [kg/m^3] of a mantle shell in the numpy and in the
    JAX right-hand side, the latter with the arguments that the wrapper gives the solver."""
    from zalmoxis.jax_eos import wrapper
    from zalmoxis.jax_eos.rhs import coupled_odes_jax
    from zalmoxis.structure_model import coupled_odes

    args, cmb, top, r = {}, 2.0e24, 6.0e24, 5.5e6

    def capture(*_, rtol, atol, **kwargs):
        args.update(kwargs)
        raise RuntimeError('captured')

    monkeypatch.setattr(wrapper, 'solve_structure_jax', capture)
    setup = (np.linspace(100.0, r, 10), 0.98, 1e-9, 1e-10, 1e5, mats, cache)
    centre = np.array([0.0, 0.0, 4.0e11])
    with pytest.raises(RuntimeError, match='captured'):
        wrapper.solve_structure_via_jax(
            *(layers, cmb, top, *setup, centre, *curves),
            mushy_zone_factors=factors,
            volatile_profile=profile,
        )

    def numpy_density(p, t):
        shell = (r, [4.0e24, 9.0, p], cmb, top, layers, cache, mats, t, *curves, factors)
        return coupled_odes(*shell, volatile_profile=profile)[0] / (4.0 * np.pi * r**2)

    def jax_density(p, t):
        args.update(T_axis_grid=np.array([4.0, 13.0]), T_values=np.array([t, t]))
        slope = coupled_odes_jax(r, np.array([4.0e24, 9.0, p]), **args)[0]
        return float(slope) / (4.0 * np.pi * r**2)

    return numpy_density, jax_density
