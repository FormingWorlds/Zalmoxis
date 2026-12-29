"""Main function to solve the coupled ODEs for the structure model.

!!! Imports
    - [`constants`](zalmoxis.constants.md): G
    - [`mixing`](zalmoxis.mixing.md): LayerMixture, calculate_mixed_density, any_component_is_tdep

"""

# This file contains the main function that solves the coupled ODEs for the structure model.
from __future__ import annotations

import logging

import numpy as np
from scipy.integrate import solve_ivp

from .constants import CONDENSED_RHO_MIN_DEFAULT, CONDENSED_RHO_SCALE_DEFAULT, G
from .mixing import BINODAL_T_SCALE_DEFAULT, any_component_is_tdep, calculate_mixed_density

# Set up logging
logger = logging.getLogger('fwl.' + __name__)

# A stop in the integration at or below this fraction of the central pressure
# is the planet's surface; a stop at a higher pressure is a failed solve.
SURFACE_STOP_P_FRACTION = 1e-6

# One step-size collapse to scipy's min_step takes at most about 470 rejections (2800
# non-finite right-hand sides); past this count per solve_ivp call the RHS is NaN.
MAX_NONFINITE_RHS = 10000


def stop_is_surface(y_stop, p_center, p_surface=0.0):
    """Return True when a stop at the state ``y_stop`` = [m, g, P] is the surface.

    It is the surface when the state is finite and P is at most
    ``SURFACE_STOP_P_FRACTION * p_center`` or the target surface pressure
    ``p_surface``; any other stop is a failed solve (see ``pad_after_stop``).
    """
    return bool(
        np.all(np.isfinite(y_stop))
        and float(y_stop[2]) <= max(SURFACE_STOP_P_FRACTION * p_center, p_surface)
    )


def pad_after_stop(radii, mass, gravity, pressure, y_stop, p_center, p_surface=0.0):
    """Extend profiles cut short by a stop in the integration to the full grid.

    The integration stops between ``radii[n - 1]`` and ``radii[n]``, with ``n``
    the length of the profiles. A stop at a pressure of at most
    ``SURFACE_STOP_P_FRACTION * p_center``, or below the target surface
    pressure ``p_surface``, is padded as the surface: the remaining nodes take
    the mass at the stop, the gravity of that mass at their own radius (no
    mass lies above the stop) and zero pressure. Below the target the
    pressure has fallen short before the outer radius, so the zero surface
    pressure gives the pressure solve the right sign (central pressure too
    low). A stop at a higher pressure, or with a non-finite state, is a failed
    solve: the remaining nodes are NaN, which the callers treat as a failed
    evaluation, and a WARNING names the stop.

    Parameters
    ----------
    radii : numpy.ndarray
        Full radial grid [m].
    mass, gravity, pressure : numpy.ndarray
        Profiles up to the last grid node before the stop.
    y_stop : array_like
        State [m, g, P] where the integration stopped.
    p_center : float
        Central pressure of the solve [Pa].
    p_surface : float, optional
        Target surface pressure [Pa].

    Returns
    -------
    tuple of numpy.ndarray
        Mass, gravity and pressure on the full grid.
    """
    n = len(mass)
    tail = np.asarray(radii, dtype=float)[n:]
    m_stop, g_stop, p_stop = (float(v) for v in y_stop)
    if stop_is_surface(y_stop, p_center, p_surface):
        with np.errstate(divide='ignore', invalid='ignore'):
            fill = (m_stop, np.where(tail > 0, G * m_stop / tail**2, g_stop), 0.0)
    else:
        where = f'between r = {radii[n - 1]:.6e} and {radii[n]:.6e} m' if n else 'at r = 0'
        logger.warning(
            'Structure integration stopped at P = %.3e Pa (P_c = %.3e Pa), %s; '
            'treating the solve as failed.',
            p_stop,
            p_center,
            where,
        )
        fill = (np.nan, np.nan, np.nan)
    return tuple(
        np.concatenate([a, np.broadcast_to(f, tail.shape)])
        for a, f in zip((mass, gravity, pressure), fill)
    )


def _two_columns(columns, name, form, min_size):
    """The 2 one-dimensional numeric arrays of ``columns`` as float arrays; ValueError with the
    argument ``name`` and its ``form`` for another type, form or a length below ``min_size``."""
    if isinstance(columns, np.ndarray) and columns.ndim == 2:
        columns = tuple(columns)
    if isinstance(columns, (tuple, list)) and len(columns) == 2:
        x, y = (np.asarray(a) for a in columns)
        numeric = x.dtype.kind in 'iuf' and y.dtype.kind in 'iuf'
        if numeric and x.ndim == 1 and x.shape == y.shape and x.size >= min_size:
            return x.astype(float), y.astype(float)
    raise ValueError(
        f'{name} must be {form}: 2 one-dimensional numeric arrays of equal length >= {min_size}'
    )


def check_temperature_arrays(temperature_arrays):
    """Return ``temperature_arrays`` as 2 float arrays, or raise ValueError.

    Parameters
    ----------
    temperature_arrays : tuple of array_like
        ``(r_arr, T_arr)``: radii [m], finite and not falling (a repeated radius is a step),
        and temperatures [K], finite and above 0; 2 one-dimensional numeric arrays of equal
        length >= 1.

    Returns
    -------
    tuple of ndarray
        ``(r_arr, T_arr)`` as float arrays.

    Raises
    ------
    ValueError
        For any other form or value.
    """
    r, t = _two_columns(temperature_arrays, 'temperature_arrays', '(r_arr, T_arr)', 1)
    if not np.all(np.isfinite(r)) or np.any(np.diff(r) < 0):
        raise ValueError('temperature_arrays needs finite radii that do not fall')
    if not np.all((t > 0) & np.isfinite(t)):
        raise ValueError('temperature_arrays needs temperatures that are finite and above 0 K')
    return r, t


def temperature_from_arrays(temperature_arrays):
    """Temperature function T(r, P) of an r-indexed profile, as the JAX path reads it.

    Parameters
    ----------
    temperature_arrays : tuple of array_like
        ``(r_arr, T_arr)``: radii [m] that do not fall and temperatures [K].

    Returns
    -------
    callable
        ``T(r, P)``, linear in r and held at the end values outside ``r_arr``;
        P is ignored.

    Raises
    ------
    ValueError
        For arrays that ``check_temperature_arrays`` refuses.
    """
    r_arr, T_arr = check_temperature_arrays(temperature_arrays)

    def temperature_function(r, P):
        return float(np.interp(r, r_arr, T_arr))

    temperature_function.axis = 'radius'
    return temperature_function


def temperature_of_caller(f):
    """The T(r, P) [K] of a caller as a new function with its ``axis`` and ``core`` only.

    The solver marks its own temperature functions with more attributes (``full``, ``liquid``),
    which a function of the caller must not set. The JAX path keeps 1 table per function object:
    the new object, also for ``core``, gives each solve a table of the present temperatures.
    """

    def copy_of(part):
        def temperature_function(r, P):
            return part(r, P)

        if hasattr(part, 'axis'):
            temperature_function.axis = part.axis
        return temperature_function

    copy = copy_of(f)
    if getattr(f, 'core', None) is not None:
        copy.core = copy_of(f.core)
    return copy


def check_core_temperature_arrays(core_temperature_arrays):
    """Return the core temperature table as 2 float arrays, or raise ValueError.

    Parameters
    ----------
    core_temperature_arrays : tuple of array_like
        ``(P_arr, T_arr)``: pressures [Pa], finite, positive and strictly increasing, and
        temperatures [K], finite, positive and not falling with P (an adiabat rises with P);
        2 one-dimensional numeric arrays of equal length >= 2.

    Returns
    -------
    tuple of ndarray
        ``(P_arr, T_arr)`` as float arrays.

    Raises
    ------
    ValueError
        For any other form or value.
    """
    p, t = _two_columns(core_temperature_arrays, 'core_temperature_arrays', '(P_arr, T_arr)', 2)
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t))):
        raise ValueError('core_temperature_arrays must be finite')
    if p[0] <= 0 or np.any(np.diff(p) <= 0) or np.any(t <= 0) or np.any(np.diff(t) < 0):
        raise ValueError(
            'core_temperature_arrays needs P > 0 strictly increasing and T > 0 not falling with P'
        )
    return p, t


def is_core(mass, cmb_mass):
    """True at an enclosed mass [kg] of the core: the layer rule of ``get_layer_mixture``."""
    return mass < cmb_mass * (1.0 - 1e-12)


def core_temperature(pressure, core_temperature_arrays, xp=np):
    """Core temperature [K] at ``pressure`` [Pa] from the table ``(P_arr, T_arr)``.

    Linear in P inside the table and linear with the slope of the end interval outside it, so
    a central pressure probed outside the table still has a temperature. The same formula
    serves numpy (``xp=np``) and JAX (``xp=jax.numpy``).
    """
    p, t = core_temperature_arrays
    below = t[0] + (t[1] - t[0]) / (p[1] - p[0]) * (pressure - p[0])
    above = t[-1] + (t[-1] - t[-2]) / (p[-1] - p[-2]) * (pressure - p[-1])
    inside = xp.interp(pressure, p, t)
    return xp.where(pressure < p[0], below, xp.where(pressure > p[-1], above, inside))


def get_layer_mixture(mass, cmb_mass, core_mantle_mass, layer_mixtures, icb_mass=0.0):
    """Determine the per-layer mixture based on enclosed mass (purely geometric).

    Parameters
    ----------
    mass : float
        Enclosed mass at the current radial shell [kg].
    cmb_mass : float
        Core-mantle boundary mass [kg].
    core_mantle_mass : float
        Core + mantle mass [kg].
    layer_mixtures : dict
        Per-layer LayerMixture objects, e.g.
        ``{"core": LayerMixture(...), "mantle": LayerMixture(...)}``.
    icb_mass : float
        Inner-core mass [kg]: shells below it take ``layer_mixtures['inner_core']``; 0 (the
        default) gives no inner core.

    Returns
    -------
    LayerMixture
        Mixture for this shell.
    """
    # Use a small relative tolerance for boundary comparisons to avoid
    # float-precision misassignment when a mesh node lands exactly at
    # the CMB or core-mantle boundary.
    rtol = 1e-12
    if mass < cmb_mass * (1.0 - rtol):
        if mass < icb_mass * (1.0 - rtol) and 'inner_core' in layer_mixtures:
            return layer_mixtures['inner_core']
        return layer_mixtures['core']
    elif 'ice_layer' in layer_mixtures and mass >= core_mantle_mass * (1.0 - rtol):
        return layer_mixtures['ice_layer']
    else:
        return layer_mixtures['mantle']


# Define the coupled ODEs for the structure model
def coupled_odes(
    radius,
    y,
    cmb_mass,
    core_mantle_mass,
    layer_mixtures,
    interpolation_cache,
    material_dictionaries,
    temperature,
    solidus_func,
    liquidus_func,
    mushy_zone_factors=None,
    condensed_rho_min=CONDENSED_RHO_MIN_DEFAULT,
    condensed_rho_scale=CONDENSED_RHO_SCALE_DEFAULT,
    binodal_T_scale=BINODAL_T_SCALE_DEFAULT,
    volatile_profile=None,
    icb_mass=0.0,
):
    """Calculate derivatives of mass, gravity, and pressure w.r.t. radius.

    Parameters
    ----------
    radius : float
        Current radius [m].
    y : array-like
        State vector [mass, gravity, pressure].
    cmb_mass : float
        Core-mantle boundary mass [kg].
    core_mantle_mass : float
        Core + mantle mass [kg].
    layer_mixtures : dict
        Per-layer LayerMixture objects.
    interpolation_cache : dict
        Cache for interpolation functions.
    material_dictionaries : dict
        EOS registry dict keyed by EOS identifier string.
    temperature : float
        Temperature at current radius [K].
    solidus_func : callable or None
        Solidus melting curve interpolation function.
    liquidus_func : callable or None
        Liquidus melting curve interpolation function.
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors. Dict keyed by EOS name, a single
        float (for the unified PALEOS and Chabrier tables; 1.0 for others), or
        None (default 1.0 for all).
    condensed_rho_min : float
        Sigmoid center for phase-aware suppression (kg/m^3).
    condensed_rho_scale : float
        Sigmoid width for phase-aware suppression (kg/m^3).
    binodal_T_scale : float
        Binodal sigmoid width in K for H2 miscibility suppression.
    volatile_profile : VolatileProfile or None
        Phi-aware mantle profile from the partition-law hook. Applied
        only to the mantle layer; the core and ice layers ignore it.
    icb_mass : float
        Inner-core mass [kg] of a two-layer core (see :func:`get_layer_mixture`).

    Returns
    -------
    list
        Derivatives [dM/dr, dg/dr, dP/dr].
    """
    # Unpack the state vector
    mass, gravity, pressure = y

    # Determine per-layer mixture for the current enclosed mass
    mixture = get_layer_mixture(mass, cmb_mass, core_mantle_mass, layer_mixtures, icb_mass)

    # Past the surface (P <= 0) zero derivatives keep the trial state finite; the
    # pressure-zero event locates the downcrossing inside the step that reaches it.
    if pressure <= 0 or np.isnan(pressure):
        logger.debug(f'Nonphysical pressure encountered: P={pressure} Pa at radius={radius} m')
        return [0.0, 0.0, 0.0]

    # Apply the phi-aware profile only inside the mantle: the core and
    # ice layers do not partition volatiles. get_layer_mixture returns the
    # 'mantle' entry for mantle shells, so gate on that same key.
    profile_for_shell = (
        volatile_profile
        if (volatile_profile is not None and mixture is layer_mixtures.get('mantle'))
        else None
    )

    # Calculate density at the current radius, using pressure from y
    current_density = calculate_mixed_density(
        pressure,
        temperature,
        mixture,
        material_dictionaries,
        solidus_func,
        liquidus_func,
        interpolation_cache,
        mushy_zone_factors,
        condensed_rho_min,
        condensed_rho_scale,
        binodal_T_scale,
        volatile_profile=profile_for_shell,
    )

    # An EOS failure (None or non-finite density) at P > 0 stops the integration:
    # NaN derivatives make the step fail, and the stop is a failed solve.
    if current_density is None or not np.isfinite(current_density):
        return [np.nan, np.nan, np.nan]

    # Define the ODEs for mass, gravity and pressure
    dMdr = 4 * np.pi * radius**2 * current_density
    # At r=0 the 2g/r term is singular; use the analytic limit dg/dr = 4πGρ/3
    # (L'Hopital on g(r) = GM(r)/r^2 with M ~ r^3 near the center).
    dgdr = (
        4 * np.pi * G * current_density - 2 * gravity / radius
        if radius > 0
        else (4.0 / 3.0) * np.pi * G * current_density
    )
    dPdr = -current_density * gravity

    # Return the derivatives
    return [dMdr, dgdr, dPdr]


def solve_structure(
    layer_mixtures,
    cmb_mass,
    core_mantle_mass,
    radii,
    adaptive_radial_fraction,
    relative_tolerance,
    absolute_tolerance,
    maximum_step,
    material_dictionaries,
    interpolation_cache,
    y0,
    solidus_func,
    liquidus_func,
    temperature_function=None,
    mushy_zone_factors=None,
    condensed_rho_min=CONDENSED_RHO_MIN_DEFAULT,
    condensed_rho_scale=CONDENSED_RHO_SCALE_DEFAULT,
    binodal_T_scale=BINODAL_T_SCALE_DEFAULT,
    use_jax=False,
    temperature_arrays=None,
    volatile_profile=None,
    surface_pressure=0.0,
    icb_mass=0.0,
    core_temperature_arrays=None,
):
    """Solve the coupled ODEs for the planetary structure model.

    Handles the special case for temperature-dependent EOS where the radial
    grid is split into two parts for better handling of large step sizes
    towards the surface.

    Parameters
    ----------
    layer_mixtures : dict
        Per-layer LayerMixture objects, e.g.
        ``{"core": LayerMixture(...), "mantle": LayerMixture(...)}``.
    cmb_mass : float
        Mass at the core-mantle boundary [kg].
    core_mantle_mass : float
        Core + mantle mass [kg].
    radii : numpy.ndarray
        Radial grid points [m].
    adaptive_radial_fraction : float
        Fraction of the radial grid points after which the step of the adaptive
        integrator is limited to `maximum_step`; numpy path with a T-dependent
        EOS only.
    relative_tolerance : float
        Relative tolerance for solve_ivp.
    absolute_tolerance : float
        Absolute tolerance for solve_ivp.
    maximum_step : float
        Maximum integration step size [m].
    material_dictionaries : dict
        EOS registry dict keyed by EOS identifier string.
    interpolation_cache : dict
        Cache for interpolation functions.
    y0 : array-like
        Initial conditions [mass, gravity, pressure] at center.
    solidus_func : callable or None
        Solidus melting curve interpolation function.
    liquidus_func : callable or None
        Liquidus melting curve interpolation function.
    temperature_function : callable or None
        Function returning temperature [K]. Signature: ``f(r, P) -> T``
        where ``r`` is radius in m and ``P`` is pressure in Pa. The JAX path
        needs its attribute ``axis``, 'radius' or 'pressure': the one variable
        that T depends on. Without it the solve runs on numpy.
    temperature_arrays : tuple[ndarray, ndarray] or None
        Optional ``(r_arr, T_arr)`` for an explicit r-indexed T profile,
        ``r_arr`` ascending. Consumed only with ``use_jax=True``: by the JAX
        path, and by the numpy solve that replaces it after a fallback,
        which then ignores ``temperature_function``. See ``jax_eos.wrapper``
        docstring for when to prefer this over the callable form.
    core_temperature_arrays : tuple[ndarray, ndarray] or None
        Checked core temperature table ``(P_arr, T_arr)`` [Pa, K] of ``solver.main``: at
        enclosed mass below ``cmb_mass`` the temperature is ``core_temperature(P)``, on the
        JAX path and on numpy.
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors. Dict keyed by EOS name, a single
        float (for the unified PALEOS and Chabrier tables; 1.0 for others), or
        None (default 1.0 for all).
    condensed_rho_min : float
        Sigmoid center for phase-aware suppression (kg/m^3).
    condensed_rho_scale : float
        Sigmoid width for phase-aware suppression (kg/m^3).
    binodal_T_scale : float
        Binodal sigmoid width in K for H2 miscibility suppression.
    surface_pressure : float, optional
        Target surface pressure [Pa], passed to ``pad_after_stop``.
    icb_mass : float, optional
        Inner-core mass [kg] of a two-layer core; 0 gives none.

    Returns
    -------
    tuple
        (mass_enclosed, gravity, pressure) arrays at each radial grid point.
        Past a stop in the integration they are padded by ``pad_after_stop``.

    Notes
    -----
    A non-finite density at P > 0 fails the solve where the integrator samples
    it (NaN derivatives stop the integration) or, in ``zalmoxis.solver``, where
    a grid node lies in it; a region thinner than the steps and between nodes
    can pass unseen. A stop at P <= max(``SURFACE_STOP_P_FRACTION`` * P_c,
    ``surface_pressure``) is padded as the surface. After
    ``MAX_NONFINITE_RHS`` non-finite right-hand sides in one ``solve_ivp`` call every
    further one is NaN, so a solve that creeps along the edge of a failed
    region ends.
    """
    if use_jax and temperature_arrays is not None:  # invalid arrays raise here, on both paths
        temperature_function = temperature_from_arrays(temperature_arrays)

    # JAX fast path — dispatch to the diffrax-based implementation when
    # requested. Falls back to numpy path on any ValueError (unsupported
    # config: 3-layer ice, unsupported mixtures, a mantle in neither the
    # unified nor the 2-phase PALEOS representation, unsupported
    # volatile profiles, etc.). Logged at warning; callers observe the
    # same return contract either way. A volatile_profile is supported
    # when it carries exactly one active paleos_unified volatile (the
    # phi-blended wet mantle); profiles outside that envelope (H2
    # binodal, miscibility, multi-volatile) raise ValueError inside the
    # wrapper and land on numpy.
    if use_jax and not interpolation_cache.get('_jax_fell_back'):
        try:
            from .jax_eos.wrapper import solve_structure_via_jax

            return solve_structure_via_jax(
                layer_mixtures=layer_mixtures,
                cmb_mass=cmb_mass,
                core_mantle_mass=core_mantle_mass,
                radii=radii,
                adaptive_radial_fraction=adaptive_radial_fraction,
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
                maximum_step=maximum_step,
                material_dictionaries=material_dictionaries,
                interpolation_cache=interpolation_cache,
                y0=y0,
                solidus_func=solidus_func,
                liquidus_func=liquidus_func,
                temperature_function=temperature_function,
                temperature_arrays=temperature_arrays,
                core_temperature_arrays=core_temperature_arrays,
                mushy_zone_factors=mushy_zone_factors,
                condensed_rho_min=condensed_rho_min,
                condensed_rho_scale=condensed_rho_scale,
                binodal_T_scale=binodal_T_scale,
                volatile_profile=volatile_profile,
                surface_pressure=surface_pressure,
            )
        except ValueError as exc:
            interpolation_cache['_jax_fell_back'] = True  # numpy for the rest of this main()
            logger.warning(
                'JAX solve_structure fell back to numpy path: %s',
                exc,
            )

    uses_Tdep = any_component_is_tdep(layer_mixtures)

    # Terminal event: stop integration when pressure crosses zero.
    # Without this, the ODE solver grinds with tiny step sizes in the
    # zero-derivative region returned by coupled_odes() for P <= 0.
    def _pressure_zero(r, y, *args):
        return y[2]  # pressure component

    _pressure_zero.terminal = True
    _pressure_zero.direction = -1  # trigger on positive → negative crossing

    nonfinite = [0]  # non-finite right-hand sides in the current solve_ivp call

    core_tf = getattr(temperature_function, 'core', None)  # the core table of a layered T

    def _temperature(r, y):
        if core_temperature_arrays is not None and is_core(y[0], cmb_mass):
            return float(core_temperature(y[2], core_temperature_arrays))
        if core_tf is not None and is_core(y[0], cmb_mass):
            return core_tf(r, y[2])
        return temperature_function(r, y[2]) if temperature_function else 300

    def _ode_rhs(r, y):
        if nonfinite[0] >= MAX_NONFINITE_RHS:
            return [np.nan, np.nan, np.nan]
        dydr = coupled_odes(
            r,
            y,
            cmb_mass,
            core_mantle_mass,
            layer_mixtures,
            interpolation_cache,
            material_dictionaries,
            _temperature(r, y),
            solidus_func,
            liquidus_func,
            mushy_zone_factors,
            condensed_rho_min,
            condensed_rho_scale,
            binodal_T_scale,
            volatile_profile=volatile_profile,
            icb_mass=icb_mass,
        )
        nonfinite[0] += not np.all(np.isfinite(dydr))
        return dydr

    # scipy takes a NaN first step, and then never ends, if the RHS fails at the centre.
    if not np.all(np.isfinite(_ode_rhs(radii[0], y0))):
        empty = np.empty(0)
        return pad_after_stop(radii, empty, empty, empty, y0, y0[2], surface_pressure)

    if uses_Tdep:
        # Split the radial grid into two parts for better handling of large step sizes
        radial_split_index = max(
            1, min(len(radii) - 1, int(adaptive_radial_fraction * len(radii)))
        )

        # Solve the ODEs in two parts, first part with default max_step (adaptive)
        sol1 = solve_ivp(
            _ode_rhs,
            (radii[0], radii[radial_split_index - 1]),
            y0,
            t_eval=radii[:radial_split_index],
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            method='RK45',
            events=_pressure_zero,
        )

        sol_end, max_step_end = sol1, np.inf
        # If sol1 stopped (pressure-zero event or step-size failure), skip sol2
        if sol1.status != 0:
            mass_enclosed, gravity, pressure = np.reshape(sol1.y, (3, -1))
        else:
            # Second part with user-defined max_step
            nonfinite[0] = 0
            sol2 = solve_ivp(
                _ode_rhs,
                (radii[radial_split_index - 1], radii[-1]),
                sol1.y[:, -1],
                t_eval=radii[radial_split_index - 1 :],
                rtol=relative_tolerance,
                atol=absolute_tolerance,
                max_step=maximum_step,
                method='RK45',
                events=_pressure_zero,
            )
            sol_end, max_step_end = sol2, maximum_step

            # Concatenate the two solutions
            y2 = np.reshape(sol2.y, (3, -1))  # empty if the first step fails
            mass_enclosed, gravity, pressure = np.concatenate(
                [sol1.y[:, :-1], y2 if y2.size else sol1.y[:, -1:]], axis=1
            )
    else:
        # Single integration with fixed temperature (300 K for Seager+2007)
        sol = solve_ivp(
            _ode_rhs,
            (radii[0], radii[-1]),
            y0,
            t_eval=radii,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            method='RK45',
            events=_pressure_zero,
        )
        sol_end, max_step_end = sol, np.inf

        # scipy returns empty lists when the first step fails before radii[1].
        mass_enclosed, gravity, pressure = np.reshape(sol.y, (3, -1))

    # Pad to full length if the integration stopped before the outermost radial
    # grid point (pressure-zero event, or a step-size failure).
    n = len(mass_enclosed)
    while n < len(radii):
        if sol_end.status == 1:
            y_stop = sol_end.y_events[0][-1]
        else:
            y_stop = [mass_enclosed[-1], gravity[-1], pressure[-1]] if n else y0
            # The failure lies between radii[n - 1] and radii[n]; re-integrate only that shell
            # to find where it stops (scipy never ends a step from a non-finite RHS).
            stalled = nonfinite[0] == 0  # the solve ended with a finite RHS throughout
            nonfinite[0] = 0
            if n and np.all(np.isfinite(_ode_rhs(radii[n - 1], y_stop))):
                tail = solve_ivp(
                    _ode_rhs,
                    (radii[n - 1], radii[n]),
                    y_stop,
                    rtol=relative_tolerance,
                    atol=absolute_tolerance,
                    max_step=max_step_end,
                    method='RK45',
                    events=_pressure_zero,
                )
                y_stop = tail.y[:, -1]  # at a terminal event this is the event state
                if tail.status == 0 and n == len(radii) - 1:
                    # The re-integration passed the last shell: its end state completes the profile.
                    return tuple(
                        np.append(a, v)
                        for a, v in zip((mass_enclosed, gravity, pressure), y_stop)
                    )
                passed = tail.status == 0 and stalled and nonfinite[0] == 0
                if passed and not stop_is_surface(y_stop, y0[2], surface_pressure):
                    # a step stall, not a stop: the shell passed, so go on from radii[n]
                    nonfinite[0] = 0
                    sol_end = solve_ivp(
                        _ode_rhs,
                        (radii[n], radii[-1]),
                        y_stop,
                        t_eval=radii[n:],
                        rtol=relative_tolerance,
                        atol=absolute_tolerance,
                        max_step=max_step_end,
                        method='RK45',
                        events=_pressure_zero,
                    )
                    rest = np.reshape(sol_end.y, (3, -1))
                    rest = rest if rest.size else np.reshape(y_stop, (3, 1))
                    mass_enclosed, gravity, pressure = (
                        np.concatenate([a, v])
                        for a, v in zip((mass_enclosed, gravity, pressure), rest)
                    )
                    n = len(mass_enclosed)
                    continue
        mass_enclosed, gravity, pressure = pad_after_stop(
            radii, mass_enclosed, gravity, pressure, y_stop, y0[2], surface_pressure
        )
        break

    return mass_enclosed, gravity, pressure
