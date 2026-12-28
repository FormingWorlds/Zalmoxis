"""Closed planet of iron, silicate and hydrogen with one boundary between melt and gas.

:func:`solve_closed_planet` takes the masses of the planet, its core and its hydrogen. It
finds the mass of the gas at which the hydrogen of the melt and of the gas adds up to the
prescribed one, with the contents of :mod:`zalmoxis.hydrogen_saturation`. No configuration
key selects this solver, and the loop of :mod:`zalmoxis.solver` does not call it.

Notes
-----
The melt is well mixed: it holds the H2 content of the interface at every depth, and crystals
hold none. The gas is saturated with silicate at each pressure. Both sides follow the adiabat
of the pure material. H2 and MgSiO3 add their volumes, with the density of dissolved H2 of
:func:`zalmoxis.mixing.calculate_mixed_density`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.optimize import brentq

from .config import load_material_dictionaries
from .constants import G, earth_mass
from .eos import calculate_density_batch
from .eos.interpolation import (
    _ensure_unified_cache,
    brg_nabla_ad,
    fast_bilinear_batch,
    outside_table,
)
from .hydrogen_saturation import (
    GILMORE2026,
    coexisting_fluids,
    fluid_hydrogen,
    liquidus_factor,
)
from .melting_curves import paleos_liquidus
from .mixing import DISSOLVED_H2_P_FLOOR, VolatileProfile, add_dissolved_h2

logger = logging.getLogger(__name__)

IRON, SILICATE, HYDROGEN = 'PALEOS:iron', 'PALEOS:MgSiO3', 'Chabrier:H'
_GAS_STEPS = 300  # Runge-Kutta steps in ln P from the base of the gas to its top
_COLDEST, _HOTTEST = 100.0, 5000.0  # K, ends of the law and of the fit of the H2 fugacity
_MAX_EXTENT = 20.0  # interface radii: a gas that reaches further is not bound
_DEEPEST = 1e13  # Pa, largest pressure of a trial base above the top
_MOST_GAS = 0.9  # of the mass outside the core


class _NoStructure(Exception):
    """No planet has its base at a trial pressure: the status that says why, and the pressure."""


class _Tables:
    """Density and adiabatic gradient of the pure materials."""

    def __init__(self, material_dictionaries=None):
        self.materials = material_dictionaries or load_material_dictionaries()
        self.cache = {}

    def density(self, name, P, T):
        """Return the density in kg/m3 for arrays of pressure in Pa and temperature in K."""
        rho = calculate_density_batch(P, T, self.materials, name, None, None, self.cache)
        if not np.all(rho > 0):
            raise RuntimeError(f'No density of {name} at a state of the planet')
        return rho

    def gradient(self, name, P, T):
        """Return dlnT/dlnP at constant entropy for arrays of states in Pa and K."""
        path = self.materials[name]['eos_file']
        entry = brg_nabla_ad(_ensure_unified_cache(path, self.cache), path)
        log_p, log_t = np.log10(P), np.log10(T)
        value = fast_bilinear_batch(log_p, log_t, entry['nabla_ad_grid'], entry)
        gap = ~np.isfinite(value)
        if gap.any():
            value[gap] = entry['nabla_ad_nn'](np.column_stack([log_p[gap], log_t[gap]]))
        return value

    def require_inside(self, name, P, T):
        """Raise a RuntimeError for a state outside the table of ``name``."""
        entry = _ensure_unified_cache(self.materials[name]['eos_file'], self.cache)
        out = outside_table(P, T, entry)
        if out.any():
            i = int(np.argmax(out))
            raise RuntimeError(f'{name} table left at {P[i]:.4g} Pa and {T[i]:.0f} K')


@dataclass(frozen=True)
class _Interior:
    """Cells of the core and the mantle from the centre outward, in SI units."""

    core_cells: int
    cell_mass: np.ndarray
    pressure: np.ndarray
    temperature: np.ndarray
    h2: np.ndarray  # mass fraction of H2 per cell, zero in the core
    melt_fraction: np.ndarray  # of the silicate per cell, zero in the core
    radius: np.ndarray  # outer edge of each cell
    central_pressure: float

    @property
    def hydrogen(self):
        """Dissolved H2 in kg."""
        return float(self.h2 @ self.cell_mass)


@dataclass(frozen=True)
class _Gas:
    """Gas from its base outward: state against pressure, and radius and mass once lifted."""

    pressure: np.ndarray
    temperature: np.ndarray
    h2: np.ndarray  # mass fraction
    volume: np.ndarray  # m3/kg
    step: float  # of ln P between 2 radii, not above 0
    radius: np.ndarray | None = None
    mass: np.ndarray | None = None  # above the base
    hydrogen: float = 0.0  # kg


@dataclass(frozen=True)
class ClosedPlanet:
    """Result of :func:`solve_closed_planet`.

    Attributes
    ----------
    status : str
        ``'saturated'``: melt below a gas, with one boundary.
        ``'undersaturated'``: the melt holds all H2 at the top pressure, no gas.
        ``'no_hydrogen'``: dry planet.
        ``'one_fluid'``: the base would lie where melt and hydrogen mix in every proportion.
        ``'solid_interface'``: the mantle is solid at the base of the gas, so no melt there
        exchanges H2 with it.
        ``'second_interface'``: deeper melt cannot hold the H2 content of the interface.
        ``'unbound_gas'``: the gas would reach 20 interface radii before its top pressure, or
        take 90 % of the mass outside the core.
    pressure, temperature : float
        Interface in Pa and K. For ``'second_interface'`` the uppermost melt that cannot hold
        the content. For ``'one_fluid'`` and ``'unbound_gas'`` the limit that the base reaches as
        the gas gets heavier, or the base of a gas with 90 % of the mass outside the core. All
        planets with less gas that the search tried hold too little H2.
    share : float or None
        Dissolved part of all H2, in [0, 1]. None unless saturated or undersaturated.
    w_melt, w_fluid : float or None
        Mass fraction of H2 in the melt and in the gas at the interface.
    melt_fraction : float or None
        Molten part of the silicate of the mantle by mass.
    interface_radius, interface_mass : float or None
        Radius in m, and mass below it in kg.
    gas_mass, gas_hydrogen : float or None
        Mass of the gas with its silicate, and of its H2, in kg.
    central_pressure : float or None
        In Pa.
    extended : bool
        True where the interface is at or above the critical temperature of 2 GPa, 3489 K for
        the default law. The only simulation with two fluids there, at 1.65 GPa, disagrees with
        the contents.
    interior, gas : dict
        Profiles as arrays in SI units, from the centre and from the interface outward.
    """

    status: str
    pressure: float
    temperature: float
    extended: bool = False
    share: float | None = None
    w_melt: float | None = None
    w_fluid: float | None = None
    melt_fraction: float | None = None
    interface_radius: float | None = None
    interface_mass: float | None = None
    gas_mass: float | None = None
    gas_hydrogen: float | None = None
    central_pressure: float | None = None
    interior: dict = field(default_factory=dict, repr=False)
    gas: dict = field(default_factory=dict, repr=False)

    def volatile_profile(self):
        """Return the dissolved H2 as the prescribed profile of a structure solve.

        Returns
        -------
        VolatileProfile
            Content of the melt with ``global_miscibility`` off, crystals without H2. Its blend
            takes the melt fraction with the H2 included and this module takes that of the
            silicate, so a partly molten mantle holds up to ``w_melt`` relative less H2 there.

        Raises
        ------
        ValueError
            If the result has no content of the melt.
        """
        if self.w_melt is None:
            raise ValueError(f'No hydrogen content of the melt for status {self.status!r}')
        return VolatileProfile(w_liquid={HYDROGEN: self.w_melt}, w_solid={HYDROGEN: 0.0})


@dataclass
class _Problem:
    """One closed planet and the last accepted structure, the start of the next one."""

    planet_mass: float
    core_mass: float
    hydrogen_mass: float
    temperature: object  # K at the interface, or T(P) of the interior
    top_pressure: float
    gas_temperature: float
    liquidus: object
    mushy_zone_factor: float
    wet_liquidus: bool
    cells: int
    law: object
    tables: _Tables
    start: tuple | None = None  # mass coordinate, pressure, temperature of an interior
    rise: float = 0.0  # Pa, base of the last structure above the top pressure

    def interface_temperature(self, P_b):
        """Return the temperature of an interface at ``P_b`` in Pa."""
        T_b = self.temperature(P_b) if callable(self.temperature) else self.temperature
        T_b = _require('Temperature of the interface', T_b, _COLDEST)
        if T_b > _HOTTEST:
            raise _NoStructure('too_hot', P_b)
        return T_b

    def fluids(self, P_b):
        """Return the contents of melt and gas at an interface at ``P_b`` in Pa."""
        return coexisting_fluids(P_b, self.interface_temperature(P_b), law=self.law)

    def _adiabat(self, name, P, T_first, T):
        """Return one integration of dlnT = gradient dlnP along ``P`` from ``T_first``.

        The gradient is taken at the temperatures ``T`` of the step before.
        """
        slope, log_p = self.tables.gradient(name, P, T), np.log(P)
        rise = 0.5 * (slope[1:] + slope[:-1]) * np.diff(log_p)
        return T_first * np.exp(np.r_[0.0, np.cumsum(rise)])

    def _interior_temperature(self, P, P_cmb, P_b, T_b, T, n_core):
        """Return the temperature of the cells, from the interface down and through the core."""
        if callable(self.temperature):
            return np.array([float(self.temperature(p)) for p in P])
        mantle = np.r_[P_b, P[n_core:][::-1], P_cmb]
        T_old = np.r_[T_b, T[n_core:][::-1], T[n_core]]
        new = self._adiabat(SILICATE, mantle, T_b, T_old)
        if not n_core:
            return new[1:-1][::-1]
        T_old = np.r_[new[-1], T[:n_core][::-1]]
        core = self._adiabat(IRON, np.r_[P_cmb, P[:n_core][::-1]], new[-1], T_old)
        return np.r_[core[1:][::-1], new[1:-1][::-1]]

    def melt(self, P, T, w_melt):
        """Return the melt fraction and the H2 mass fraction of mantle cells.

        A kilogram of silicate with the melt fraction phi holds phi w/(1 - w) of H2, so the
        mass fraction of the cell is phi w/(1 - w + phi w).
        """
        liquidus = np.asarray(self.liquidus(P), float)
        if self.wet_liquidus and w_melt > 0:
            liquidus = liquidus * liquidus_factor(w_melt, P, T, self.law)
        width = liquidus * (1 - self.mushy_zone_factor)
        phi = np.clip(1 + (T - liquidus) / width, 0.0, 1.0)
        return phi, phi * w_melt / (1 - w_melt + phi * w_melt)

    def _volume(self, P, T, h2):
        """Return the volume in m3/kg of mantle cells with dissolved H2."""
        v_h2 = h2 / self.tables.density(HYDROGEN, np.maximum(P, DISSOLVED_H2_P_FLOOR), T)
        v_rock = (1 - h2) / self.tables.density(SILICATE, P, T)
        mass, volume = add_dissolved_h2(h2, v_h2, 1 - h2, v_rock)
        return volume / mass

    def _mesh(self, m_b):
        """Return the edges in kg of the cells below ``m_b``, finer towards centre and top."""
        u = np.linspace(0, 1, self.cells + 1)
        mantle = self.core_mass + (m_b - self.core_mass) * (1 - (1 - u) ** 2)
        if self.core_mass == 0:
            return m_b * u * u * (3 - 2 * u), 0
        return np.r_[self.core_mass * u**3, mantle[1:]], self.cells

    def solve_interior(self, P_b, T_b, m_b, w_melt):
        """Return the hydrostatic interior of ``m_b`` in kg below a pressure ``P_b`` in Pa.

        Each cell has one density. With M(r) = m0 + 4/3 pi rho r^3 in the cell, its pressure
        difference is G rho [m0 (1/r1 - 1/r2) + 2/3 pi rho (r2^2 - r1^2)].
        """
        edges, n_core = self._mesh(m_b)
        dm, mid = np.diff(edges), 0.5 * (edges[1:] + edges[:-1]) / m_b
        if self.start is None:
            scale = 4e11 * (self.planet_mass / earth_mass) ** 0.85  # Pa, a guess of the centre
            P, T = P_b + (1 - mid ** (2 / 3)) * scale, np.full(mid.size, T_b)
        else:
            P, T = (np.interp(mid, self.start[0], y) for y in self.start[1:])
        volume, n = np.empty(mid.size), mid.size
        h2, phi = np.zeros(n), np.zeros(n)
        state, past = np.log(np.r_[P, T, P[n_core]]), []
        for step in range(600):
            P, T, P_cmb = np.exp(state[:n]), np.exp(state[n:-1]), math.exp(state[-1])
            T_new = self._interior_temperature(P, P_cmb, P_b, T_b, T, n_core)
            phi[n_core:], h2[n_core:] = self.melt(P[n_core:], T_new[n_core:], w_melt)
            volume[:n_core] = 1 / self.tables.density(IRON, P[:n_core], T_new[:n_core])
            volume[n_core:] = self._volume(P[n_core:], T_new[n_core:], h2[n_core:])
            cubes = np.r_[0.0, np.cumsum(3 * dm * volume / (4 * np.pi))]
            r, rho = np.cbrt(cubes), 1 / volume
            m0 = edges[:-1] - 4 / 3 * np.pi * rho * cubes[:-1]
            inverse = np.r_[0.0, np.diff(r)[1:] / (r[1:-1] * r[2:])]
            drop = G * rho * (m0 * inverse + 2 / 3 * np.pi * rho * np.diff(r**2))
            P_edge = P_b + np.r_[np.cumsum(drop[::-1])[::-1], 0.0]
            new = np.log(np.r_[0.5 * (P_edge[1:] + P_edge[:-1]), T_new, P_edge[n_core]])
            change = np.max(abs(new - state))
            if change < 1e-10:
                break
            # Plain steps carry a melting front through the cells, which the extrapolation disturbs.
            state = _accelerate(past, state, new) if step % 200 < 40 else new
        else:
            raise RuntimeError(f'Interior not converged, last relative change {change:.1e}')
        self.start = (mid, P, T)
        return _Interior(n_core, dm, P, T, h2, phi, r[1:], P_edge[0])

    def gas_state(self, rise, T_b, h2=None):
        """Return temperature, H2 content and volume of the gas against pressure.

        The base has the pressure ``rise`` in Pa above the top. The gas follows the adiabat of
        H2 down to the lowest gas temperature. ``h2`` fixes the mass fraction of H2; without it
        the gas is saturated with silicate.
        """
        span = -math.log1p(rise / self.top_pressure)
        P = (self.top_pressure + rise) * np.exp(span * np.linspace(0, 1, 2 * _GAS_STEPS + 1))
        lowest = min(self.gas_temperature, T_b)
        T = np.full(P.size, T_b)
        for _ in range(100):
            old, T = T, np.maximum(self._adiabat(HYDROGEN, P, T_b, T), lowest)
            if np.max(abs(T / old - 1)) < 1e-12:
                break
        else:
            raise RuntimeError('Adiabat of the gas not converged')
        w = fluid_hydrogen(P, T, self.law) if h2 is None else np.full(P.size, float(h2))
        volume = w / self.tables.density(HYDROGEN, P, T)
        volume += (1 - w) / self.tables.density(SILICATE, P, T)
        return _Gas(P, T, w, volume, span / _GAS_STEPS)

    def lift(self, gas, R_b, m_b):
        """Return ``gas`` in hydrostatic balance above the radius ``R_b`` and the mass ``m_b``.

        Fourth-order Runge-Kutta in ln P for dr = -r^2 P v/(G m) dlnP and
        dm = -4 pi r^4 P/(G m) dlnP. The H2 mass is the integral of h2 dm.
        A gas that is not bound raises ``_NoStructure``.
        """
        P, pv, w = gas.pressure.tolist(), (gas.pressure * gas.volume).tolist(), gas.h2.tolist()
        h = gas.step

        def slope(i, r, m):
            """Return dr, dm and dm of H2 per ln P at node ``i``, with ``m`` counted from the base."""
            below = G * (m_b + m)
            dm = -4 * math.pi * r**4 * P[i] / below
            return -r * r * pv[i] / below, dm, dm * w[i]

        r, m, hydrogen = R_b, 0.0, 0.0
        radius, mass = [r], [m]
        for i in range(0, 2 * _GAS_STEPS, 2):
            a = slope(i, r, m)
            b = slope(i + 1, r + h / 2 * a[0], m + h / 2 * a[1])
            c = slope(i + 1, r + h / 2 * b[0], m + h / 2 * b[1])
            d = slope(i + 2, r + h * c[0], m + h * c[1])
            dr, dm, dh = (h / 6 * (a[j] + 2 * b[j] + 2 * c[j] + d[j]) for j in range(3))
            if not 0 <= dr < _MAX_EXTENT * R_b - r:
                raise _NoStructure('unbound_gas', gas.pressure[0])
            r, m, hydrogen = r + dr, m + dm, hydrogen + dh
            radius.append(r)
            mass.append(m)
        state = (y[::2] for y in (gas.pressure, gas.temperature, gas.h2, gas.volume))
        return _Gas(*state, h, np.array(radius), np.array(mass), hydrogen)

    def layers(self, rise, gas_mass):
        """Return the contents, the interior and the gas with its base ``rise`` above the top.

        ``rise`` is in Pa. The interior has the mass that ``gas_mass`` in kg leaves. The gas
        between both pressures has its own mass, which is ``gas_mass`` only for one base.
        """
        P_b = self.top_pressure + rise
        T_b, fluids = self.interface_temperature(P_b), self.fluids(P_b)
        if fluids.one_fluid:
            raise _NoStructure('one_fluid', P_b)
        m_b = self.planet_mass - gas_mass
        inner = self.solve_interior(P_b, T_b, m_b, fluids.w_melt)
        return fluids, inner, self.lift(self.gas_state(rise, T_b), float(inner.radius[-1]), m_b)

    def structure(self, gas_mass):
        """Return the pressure in Pa of the base of ``gas_mass`` in kg, and the layers.

        A gas gets heavier as its base gets deeper, so the rise of the base above the top
        pressure is the root of a rising function.
        """

        @cache
        def excess(rise):
            """Return the mass of the gas below the top relative to ``gas_mass``, less 1."""
            return self.layers(rise, gas_mass)[2].mass[-1] / gas_mass - 1

        if not self.rise:  # a thin layer of gas on a planet of rock
            radius = 6.4e6 * (self.planet_mass / earth_mass) ** 0.27  # m
            self.rise = G * self.planet_mass * gas_mass / (4 * math.pi * radius**4)
        rise = _rising_root(excess, 1.2 * self.rise, 1e-13, highest=_DEEPEST)
        if rise is None:
            raise _NoStructure('unbound_gas', self.top_pressure + _DEEPEST)
        self.rise = rise
        return self.top_pressure + rise, self.layers(rise, gas_mass)

    def find_gas(self):
        """Return the mass of the gas in kg, zero where the melt holds all H2.

        The search follows the planets from a thin gas to a heavy one and stops at the first
        with enough H2. The pressure of the base is no measure of the gas: a heavy, wide gas
        can weigh less on its base than a lighter one. A maximum of the total H2 that lies
        between 2 steps of 5 % of the planet mass can be missed. With a temperature that is a
        function of pressure the search starts at 0.1 % of the planet mass, so that it meets a
        layer with one fluid on its way. The steps by a factor of 1.5 can miss a thin layer.
        """

        @cache
        def excess(gas_mass):
            """Return the H2 of the planet relative to the prescribed, less 1."""
            _, inner, gas = self.structure(gas_mass)[1] if gas_mass else self.layers(0.0, 0.0)
            return (inner.hydrogen + gas.hydrogen) / self.hydrogen_mass - 1

        if excess(0.0) >= 0:
            return 0.0
        most = _MOST_GAS * (self.planet_mass - self.core_mass)
        step = 0.05 * self.planet_mass
        first = 1e-3 * self.planet_mass if callable(self.temperature) else step
        gas_mass = _rising_root(excess, min(self.hydrogen_mass, first), 1e-11, step, most)
        if gas_mass is None:
            raise _NoStructure('unbound_gas', self.structure(most)[0])
        return gas_mass

    def dissolve_all(self):
        """Return the H2 content of the melt and the interior of a planet without a gas."""
        P, T = self.top_pressure, self.interface_temperature(self.top_pressure)

        def excess(w):
            """Return the dissolved H2 relative to the prescribed, less 1."""
            inner = self.solve_interior(P, T, self.planet_mass, w)
            return inner.hydrogen / self.hydrogen_mass - 1

        w = 0.0
        if self.hydrogen_mass:
            w = _rising_root(excess, self.fluids(P).w_melt, 1e-12)
        return w, self.solve_interior(P, T, self.planet_mass, w)

    def second_interface(self, inner, w_melt):
        """Return pressure and temperature of the uppermost melt that cannot hold ``w_melt``.

        None where all melt below the interface can hold more than the content of the
        interface, so that no H2 leaves it at depth.
        """
        for i in range(inner.pressure.size - 1, inner.core_cells - 1, -1):
            if inner.melt_fraction[i] == 0:
                continue
            P, T = float(inner.pressure[i]), float(inner.temperature[i])
            fluids = coexisting_fluids(P, T, law=self.law)
            if not fluids.one_fluid and fluids.w_melt < w_melt * (1 - 1e-9):
                return P, T
        return None

    def check(self, inner, gas):
        """Raise a RuntimeError where the structure breaks a balance or leaves a table.

        A mass that is no number fails too.
        """
        n = inner.core_cells
        hydrogen, mass = inner.hydrogen, float(inner.cell_mass.sum())
        if gas is not None:
            hydrogen, mass = hydrogen + gas.hydrogen, mass + gas.mass[-1]
            self.tables.require_inside(HYDROGEN, gas.pressure, gas.temperature)
        if not abs(hydrogen - self.hydrogen_mass) <= 1e-6 * self.hydrogen_mass:
            raise RuntimeError(f'H2 of the planet is {hydrogen:.8g} kg')
        if not abs(mass / self.planet_mass - 1) <= 1e-8:
            raise RuntimeError(f'Mass of the planet is {mass:.10g} kg')
        if not (np.all(np.diff(inner.pressure) < 0) and np.all(np.diff(inner.radius) > 0)):
            raise RuntimeError('Pressure or radius of the interior out of order')
        P, T = inner.pressure, inner.temperature
        self.tables.require_inside(IRON, P[:n], T[:n])
        self.tables.require_inside(SILICATE, P[n:], T[n:])


def _rising_root(excess, trial, rtol, step=math.inf, highest=math.inf):
    """Return the first root found of a function that is negative at zero and rises.

    The search goes up from ``trial`` by a factor of 1.5, at most by ``step``. Where the
    function raises ``_NoStructure``, it halves the way back to the last value below zero. It
    raises this limit once the rest of the way is 1e-12 of it or of the first trial.
    It returns None for a function that is negative at ``highest``.
    """
    low, high, limit, nearest = 0.0, None, None, 1e-12 * trial

    def value(x):
        """Return the function and note the place."""
        nonlocal trial
        trial = x
        return excess(x)

    while True:
        trial = min(trial, highest)
        try:
            if value(trial) >= 0:
                return brentq(value, low, trial, xtol=1e-300, rtol=rtol)
            low = trial
        except _NoStructure as stop:
            high, limit = trial, stop
        if limit and high - low <= 1e-12 * high + nearest:
            raise limit
        if low == highest:
            return None
        trial = 0.5 * (low + high) if limit else min(1.5 * low, low + step)


def _accelerate(past, state, new, depth=5):
    """Return the next state of a fixed-point iteration from its last ``depth`` steps.

    Anderson acceleration: the weights of the steps minimise the change ``new - state`` in the
    least-squares sense. ``past`` holds the steps and gets the present one. A result further
    than 0.3 from ``new``, in the logarithm of the state, is replaced by ``new``.
    """
    past.append((new, new - state))
    del past[: -depth - 1]
    if len(past) == 1:
        return new
    news, changes = (np.diff(np.array(rows), axis=0).T for rows in zip(*past))
    step = news @ np.linalg.lstsq(changes, new - state, rcond=1e-10)[0]
    return new - step if np.max(abs(step)) < 0.3 else new


def _require(name, value, low, high=math.inf, include_low=True):
    """Return ``value`` in double precision, or raise a ValueError outside both limits."""
    number = isinstance(value, (int, float, np.integer, np.floating))
    if isinstance(value, bool) or not number or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number, got {value!r}')
    if not (low <= value <= high) or (value == low and not include_low):
        raise ValueError(f'{name} is outside its range: {value!r}')
    return float(value)


def _refuse_inventory(volatile_profile):
    """Raise a ValueError for a mantle whose volatiles are prescribed or set by a binodal."""
    if volatile_profile is None:
        return
    if volatile_profile.global_miscibility:
        raise ValueError('global_miscibility already places the hydrogen of this planet')
    contents = (volatile_profile.w_liquid, volatile_profile.w_solid)
    primary = volatile_profile.primary_component
    if any(w > 0 for phase in contents for name, w in phase.items() if name != primary):
        raise ValueError('The volatile profile already holds volatiles of this planet')


def solve_closed_planet(
    planet_mass,
    core_mass,
    hydrogen_mass,
    temperature,
    *,
    top_pressure=1e6,
    gas_temperature=1000.0,
    liquidus=paleos_liquidus,
    mushy_zone_factor=0.8,
    wet_liquidus=True,
    volatile_profile=None,
    cells=256,
    law=GILMORE2026,
    material_dictionaries=None,
):
    """Share the hydrogen of a planet between its melt and its gas.

    The search starts with a thin gas and adds mass. It returns the first planet that holds the
    H2, also where a heavier gas would fit the same masses. Very close to the largest H2 mass
    that a planet can hold, it can miss the planet and return ``'unbound_gas'``.

    Parameters
    ----------
    planet_mass, core_mass, hydrogen_mass : float
        Total mass, iron core and all H2 of melt and gas in kg. The rest is MgSiO3. The core
        has at most 95 % of the total, and the H2 at most 50 % of the mass outside the core.
    temperature : float or callable
        Temperature of the interface in K, 100 to 5000, with the adiabats of silicate and iron
        below. A function T(P) in K and Pa gives the temperature at every depth instead. It
        must be smooth on the scale of a cell. A steep one can allow several planets, of which
        the result is one.
    top_pressure : float
        Pressure in Pa down to which the gas counts, at least 1e5.
    gas_temperature : float
        Lowest temperature of the gas in K, at least 100. The gas follows the adiabat of H2 down
        to it. An interface that is colder sets the temperature of all gas.
    liquidus : callable
        Liquidus of dry silicate in K as a function of an array of pressures in Pa.
    mushy_zone_factor : float
        Solidus over liquidus, in (0, 0.99]. The melt fraction is linear between them.
    wet_liquidus : bool
        Lower the liquidus by the dissolved H2, Marcum et al. (2026), Eqs. 17 and 18.
    volatile_profile : VolatileProfile or None
        Volatiles that another part of a calculation has put in the mantle. It must be empty.
    cells : int
        Number of cells in the core and in the mantle, at least 64.
    law : SilicateLaw
        Parameters of the Gibbs energy, with 4 b > 5 a.
    material_dictionaries : dict or None
        Registry of the tables, the registry of Zalmoxis by default.

    Returns
    -------
    ClosedPlanet
        Interface, contents and profiles. Read ``status`` first: only ``'saturated'`` and
        ``'undersaturated'`` have a dissolved share.

    Raises
    ------
    ValueError
        If an input is outside its range, or ``volatile_profile`` holds volatiles or uses
        ``global_miscibility``.
    RuntimeError
        If an iteration does not converge, or an accepted structure breaks a balance of mass
        or leaves a table.
    """
    _refuse_inventory(volatile_profile)
    planet_mass = _require('planet_mass', planet_mass, 0, include_low=False)
    core_mass = _require('core_mass', core_mass, 0, 0.95 * planet_mass)
    most = 0.5 * (planet_mass - core_mass)
    hydrogen_mass = _require('hydrogen_mass', hydrogen_mass, 0, most)
    top_pressure = _require('top_pressure', top_pressure, 1e5)
    gas_temperature = _require('gas_temperature', gas_temperature, _COLDEST)
    if not callable(temperature):
        temperature = _require('temperature', temperature, _COLDEST, _HOTTEST)
    mushy_zone_factor = _require(
        'mushy_zone_factor', mushy_zone_factor, 0, 0.99, include_low=False
    )
    if isinstance(cells, bool) or not isinstance(cells, (int, np.integer)) or cells < 64:
        raise ValueError(f'cells must be an integer of at least 64, got {cells!r}')
    problem = _Problem(
        planet_mass=planet_mass,
        core_mass=core_mass,
        hydrogen_mass=hydrogen_mass,
        temperature=temperature,
        top_pressure=top_pressure,
        gas_temperature=gas_temperature,
        liquidus=liquidus,
        mushy_zone_factor=mushy_zone_factor,
        wet_liquidus=wet_liquidus,
        cells=cells,
        law=law,
        tables=_Tables(material_dictionaries),
    )
    return _solve(problem)


def _solve(problem):
    """Return the :class:`ClosedPlanet` of ``problem`` and log the limits of its result."""
    P_b, gas, w_fluid = problem.top_pressure, None, None
    status = 'undersaturated' if problem.hydrogen_mass else 'no_hydrogen'
    try:
        gas_mass = problem.find_gas() if problem.hydrogen_mass else 0.0
        if gas_mass:
            status = 'saturated'
            P_b, (fluids, inner, gas) = problem.structure(gas_mass)
            w_melt, w_fluid = fluids.w_melt, fluids.w_fluid
        else:
            w_melt, inner = problem.dissolve_all()
    except _NoStructure as stop:
        status, P_b = stop.args
        if status == 'too_hot':
            raise ValueError(
                f'Temperature of the interface is above {_HOTTEST:.0f} K from {P_b:.4g} Pa up'
            ) from None
    T_b = problem.interface_temperature(P_b)
    extended = problem.fluids(P_b).extended
    if status in ('one_fluid', 'unbound_gas'):
        logger.warning('No base of the gas up to %.4g GPa, %.0f K: %s', P_b / 1e9, T_b, status)
        return ClosedPlanet(status, P_b, T_b, extended)
    problem.check(inner, gas)
    if gas and problem.melt(np.array([P_b]), np.array([T_b]), w_melt)[0][0] == 0:
        logger.warning('Mantle solid at the interface, %.4g GPa and %.0f K', P_b / 1e9, T_b)
        return ClosedPlanet('solid_interface', P_b, T_b, extended)
    if below := problem.second_interface(inner, w_melt):
        logger.warning(
            'Melt at %.4g GPa and %.0f K cannot hold the H2', below[0] / 1e9, below[1]
        )
        return ClosedPlanet('second_interface', *below, extended)
    if extended:
        logger.warning('Interface at %.0f K: contents from an extension of the law', T_b)
    share = None
    if problem.hydrogen_mass:
        share = min(inner.hydrogen / problem.hydrogen_mass, 1.0)
    contents = dict(share=share, w_melt=w_melt, w_fluid=w_fluid)
    return ClosedPlanet(status, P_b, T_b, extended, **contents, **_dimensions(inner, gas))


def _dimensions(inner, gas):
    """Return the radii, masses and profiles of :class:`ClosedPlanet` for a structure."""
    n = inner.core_cells
    silicate = inner.cell_mass[n:] * (1 - inner.h2[n:])
    out = dict(
        melt_fraction=float(np.average(inner.melt_fraction[n:], weights=silicate)),
        interface_radius=float(inner.radius[-1]),
        interface_mass=float(inner.cell_mass.sum()),
        central_pressure=float(inner.central_pressure),
        gas_mass=float(gas.mass[-1]) if gas else 0.0,
        gas_hydrogen=float(gas.hydrogen) if gas else 0.0,
    )
    out['interior'] = dict(
        mass=np.cumsum(inner.cell_mass),
        radius=inner.radius,
        pressure=inner.pressure,
        temperature=inner.temperature,
        hydrogen=inner.h2,
        melt_fraction=inner.melt_fraction,
    )
    if gas:
        out['gas'] = dict(
            pressure=gas.pressure,
            temperature=gas.temperature,
            radius=gas.radius,
            mass=gas.mass,
            hydrogen=gas.h2,
        )
    return out
