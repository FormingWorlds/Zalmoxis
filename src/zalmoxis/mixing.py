"""Multi-material volume-additive mixing for layered planet models.

Provides:
- ``LayerMixture``: container for a layer's EOS components and mass fractions.
- ``parse_layer_components()``: parse config strings into LayerMixture.
- ``parse_all_layer_mixtures()``: parse all layers.
- ``calculate_mixed_density()``: harmonic-mean density from multiple EOS.
- ``is_dissolved_h2()``, ``check_volatile_profile()``, ``add_dissolved_h2()``: H2 held by a
  ``VolatileProfile``.
- ``get_mixed_nabla_ad()``: mass-weighted adiabatic gradient from multiple EOS.
- ``any_component_is_tdep()``: check if any component uses T-dependent EOS.

Imports
-------
- ``eos``: ``calculate_density``, ``calculate_density_batch``,
  ``_get_paleos_unified_nabla_ad``, ``_compute_paleos_dtdp``, ``get_tabulated_eos``
- ``binodal``: ``h2_silicate_weight``, ``gupta2025_suppression_weight``
- ``constants``: ``TDEP_EOS_NAMES``
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Real

import numpy as np

from .binodal import gupta2025_suppression_weight, h2_silicate_weight
from .constants import CONDENSED_RHO_MIN_DEFAULT, CONDENSED_RHO_SCALE_DEFAULT, TDEP_EOS_NAMES
from .eos.core_alloy import alloy_density, alloy_density_batch, is_alloy_mixture, split_alloy

logger = logging.getLogger('fwl.' + __name__)

# All unified PALEOS EOS names whose density blend applies mushy_zone_factor
# through this dict. The two-phase variants (PALEOS-2phase, PALEOS-API-2phase)
# are absent by design: their density comes from separate solid/liquid
# tables, not a blended interpolation.
_PALEOS_UNIFIED_NAMES = frozenset(
    {
        'PALEOS:iron',
        'PALEOS:MgSiO3',
        'PALEOS:H2O',
        'PALEOS-API:iron',
        'PALEOS-API:MgSiO3',
        'PALEOS-API:H2O',
        'Chabrier:H',
    }
)

# 2-phase mantle EOS names (separate solid and liquid tables). Their density
# blend uses the solidus/liquidus functions, so mushy_zone_factor reaches them
# through those curves.
_PALEOS_2PHASE_NAMES = frozenset(
    {
        'PALEOS-2phase:MgSiO3',
        'PALEOS-2phase:MgSiO3-highres',
        'PALEOS-API-2phase:MgSiO3',
    }
)

# TOML per-material mushy_zone_factor override key for each unified PALEOS
# name. The bare PALEOS keys predate PALEOS-API and Chabrier support and
# stay as-is so existing TOML files keep working.
_PALEOS_UNIFIED_TOML_KEYS = {
    'PALEOS:iron': 'mushy_zone_factor_iron',
    'PALEOS:MgSiO3': 'mushy_zone_factor_MgSiO3',
    'PALEOS:H2O': 'mushy_zone_factor_H2O',
    'PALEOS-API:iron': 'mushy_zone_factor_paleos_api_iron',
    'PALEOS-API:MgSiO3': 'mushy_zone_factor_paleos_api_MgSiO3',
    'PALEOS-API:H2O': 'mushy_zone_factor_paleos_api_H2O',
    'Chabrier:H': 'mushy_zone_factor_chabrier_H',
}

# Component-type sets for binodal matching
_SILICATE_EOS_NAMES = frozenset(
    {
        'PALEOS:MgSiO3',
        'PALEOS-API:MgSiO3',
        'WolfBower2018:MgSiO3',
        'RTPress100TPa:MgSiO3',
        'PALEOS-2phase:MgSiO3',
        'PALEOS-2phase:MgSiO3-highres',
        'PALEOS-API-2phase:MgSiO3',
    }
)
_H2_EOS_NAMES = frozenset({'Chabrier:H'})
_H2O_EOS_NAMES = frozenset({'PALEOS:H2O', 'Seager2007:H2O'})

# H2 dissolved in the mantle, from the volumes of Gilmore & Stixrude (2026, Nature 650, 60).
# Below the pressure floor [Pa] its volume is held; the mass fraction is the end of their data.
DISSOLVED_H2_P_FLOOR = 2.0e9
DISSOLVED_H2_W_MAX = 0.17

# Default binodal sigmoid width (K). Controls the smooth transition at
# the miscibility boundary. 50 K gives a ~200 K transition zone.
BINODAL_T_SCALE_DEFAULT = 50.0

# Per-component condensed_rho_min defaults (kg/m^3).
# The sigmoid center for phase-aware suppression is the critical density
# of each volatile. Components not listed here use the global default
# (CONDENSED_RHO_MIN_DEFAULT = 322 kg/m^3, the H2O critical density).
# These are physical constants, not user-tunable parameters.
_COMPONENT_RHO_MIN = {
    'Chabrier:H': 30.0,  # H2 critical density ~31 kg/m^3
    'PALEOS:H2O': 322.0,  # H2O critical density
    'Seager2007:H2O': 322.0,
}

# Per-component condensed_rho_scale defaults (kg/m^3).
# Narrower transitions for lighter volatiles.
_COMPONENT_RHO_SCALE = {
    'Chabrier:H': 10.0,  # narrow transition for H2
}


def _get_mushy_zone_factor(eos_name, mushy_zone_factors):
    """Look up the mushy zone factor for a specific EOS.

    Parameters
    ----------
    eos_name : str
        EOS identifier string, e.g. ``"PALEOS:iron"``.
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors. If a dict, looks up by ``eos_name``
        and falls back to 1.0 for missing keys. If a float, returns
        that value directly (backward compat). If None, returns 1.0.

    Returns
    -------
    float
        Mushy zone factor for this EOS. Always 1.0 for non-PALEOS EOS.
    """
    if eos_name not in _PALEOS_UNIFIED_NAMES:
        return 1.0
    if mushy_zone_factors is None:
        return 1.0
    if isinstance(mushy_zone_factors, (int, float)):
        return float(mushy_zone_factors)
    return mushy_zone_factors.get(eos_name, 1.0)


@dataclass
class LayerMixture:
    """A layer composed of one or more EOS materials with mass fractions.

    Parameters
    ----------
    components : list of str
        EOS identifier strings, e.g. ``["PALEOS:MgSiO3", "PALEOS:H2O"]``.
    fractions : list of float
        Mass fractions corresponding to each component. Must sum to 1.0.
    """

    components: list[str] = field(default_factory=list)
    fractions: list[float] = field(default_factory=list)

    def __post_init__(self):
        if len(self.components) == 0:
            raise ValueError('LayerMixture: must have at least one component.')
        if len(self.components) != len(self.fractions):
            raise ValueError(
                f'LayerMixture: components ({len(self.components)}) and '
                f'fractions ({len(self.fractions)}) must have the same length.'
            )
        total = sum(self.fractions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f'LayerMixture: fractions sum to {total:.6f}, not 1.0.')

    def is_single(self) -> bool:
        """True if this mixture contains exactly one component."""
        return len(self.components) == 1

    def primary(self) -> str:
        """Return the dominant (highest fraction) EOS identifier."""
        idx = int(np.argmax(self.fractions))
        return self.components[idx]

    def update_fractions(self, new_fractions: list[float]) -> None:
        """Update mass fractions at runtime (called by PROTEUS/CALLIOPE).

        Parameters
        ----------
        new_fractions : list of float
            New mass fractions, must have same length as components
            and sum to 1.0 (within tolerance 1e-6).

        Raises
        ------
        ValueError
            If length mismatch or fractions don't sum to 1.0.
        """
        if len(new_fractions) != len(self.components):
            raise ValueError(
                f'Expected {len(self.components)} fractions, got {len(new_fractions)}.'
            )
        if any(f < 0 for f in new_fractions):
            raise ValueError(f'Mass fractions must be non-negative, got {new_fractions}.')
        total = sum(new_fractions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f'Fractions must sum to 1.0, got {total:.8f}.')
        self.fractions = list(new_fractions)

    def has_tdep(self) -> bool:
        """True if any component uses a T-dependent EOS."""
        return any(c in TDEP_EOS_NAMES for c in self.components)


def parse_layer_components(config_value: str) -> LayerMixture:
    """Parse a layer EOS config string into a LayerMixture.

    Formats
    -------
    Single material (backward compat)::

        "PALEOS:iron"  ->  LayerMixture(["PALEOS:iron"], [1.0])

    Multi-material with mass fractions::

        "PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15"
        ->  LayerMixture(["PALEOS:MgSiO3", "PALEOS:H2O"], [0.85, 0.15])

    Parameters
    ----------
    config_value : str
        Layer EOS config string from TOML.

    Returns
    -------
    LayerMixture

    Raises
    ------
    ValueError
        If no components are found, one is listed more than once, or fractions are invalid.
    """
    if not config_value or not config_value.strip():
        raise ValueError('Empty EOS config string.')

    segments = config_value.split('+')
    components = []
    fractions = []

    for seg in segments:
        eos_name, frac = _parse_single_component(seg)
        if not eos_name:
            raise ValueError(f'Empty EOS name in component: {seg!r}')
        components.append(eos_name)
        fractions.append(frac)

    if not components:
        raise ValueError(f'No components parsed from: {config_value!r}')

    if len(set(components)) != len(components):
        raise ValueError(f'A component more than once in {config_value!r}')
    if not all(math.isfinite(f) for f in fractions):
        raise ValueError(f'A mass fraction in {config_value!r} is not finite: {fractions}')

    # Normalize fractions if needed
    total = sum(fractions)
    if len(components) > 1 and abs(total - 1.0) > 1e-6:
        logger.warning(
            f'Mass fractions sum to {total:.6f}, normalizing to 1.0. '
            f'Components: {components}, fractions: {fractions}'
        )
        fractions = [f / total for f in fractions]
    elif len(components) == 1:
        fractions = [1.0]

    if any(f < 0 for f in fractions):
        raise ValueError(f'Negative mass fraction in {config_value!r}: {fractions}')

    return LayerMixture(components=components, fractions=fractions)


def parse_all_layer_mixtures(
    layer_eos_config: dict[str, str],
) -> dict[str, LayerMixture]:
    """Parse all layers in layer_eos_config into LayerMixture objects.

    Parameters
    ----------
    layer_eos_config : dict
        Per-layer EOS config, e.g.
        ``{"core": "PALEOS:iron", "mantle": "PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15"}``.

    Returns
    -------
    dict
        Per-layer LayerMixture objects, keyed by layer name.
    """
    return {
        layer: parse_layer_components(eos_str)
        for layer, eos_str in layer_eos_config.items()
        if eos_str
    }


def any_component_is_tdep(
    layer_mixtures: dict[str, LayerMixture],
) -> bool:
    """Check if any component in any layer uses a T-dependent EOS.

    Parameters
    ----------
    layer_mixtures : dict
        Per-layer LayerMixture objects.

    Returns
    -------
    bool
    """
    return any(mix.has_tdep() for mix in layer_mixtures.values())


def _condensed_weight(
    rho, rho_min=CONDENSED_RHO_MIN_DEFAULT, rho_scale=CONDENSED_RHO_SCALE_DEFAULT
):
    """Smooth sigmoid weight: 1 for dense (condensed), ~0 for light (vapor).

    Used in multi-component mixtures to suppress gas-like contributions
    to the harmonic-mean density and nabla_ad. Single-component layers
    are not affected (they bypass this function via the fast path).

    Parameters
    ----------
    rho : float
        Component density in kg/m^3.
    rho_min : float
        Sigmoid center in kg/m^3. Default 322 (H2O critical density).
    rho_scale : float
        Sigmoid transition width in kg/m^3. Default 50. Must be positive;
        zero produces NaN at rho=rho_min (validated at config load time).

    Returns
    -------
    float
        Weight in [0, 1]. ~1 for condensed phases, ~0 for vapor.
    """
    arg = -(rho - rho_min) / rho_scale
    arg = max(min(arg, 500.0), -500.0)
    return 1.0 / (1.0 + math.exp(arg))


def _condensed_weight_batch(rho_arr, rho_min, rho_scale):
    """Vectorized sigmoid weight for arrays of densities.

    Parameters
    ----------
    rho_arr : numpy.ndarray
        1D array of densities in kg/m^3.
    rho_min : float
        Sigmoid center in kg/m^3.
    rho_scale : float
        Sigmoid width in kg/m^3.

    Returns
    -------
    numpy.ndarray
        1D array of weights in [0, 1].
    """
    arg = np.clip(-(rho_arr - rho_min) / rho_scale, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(arg))


def _binodal_factor(eos_name, w_i, mixture, pressure, temperature, T_scale, fractions=None):
    """Compute combined binodal suppression for an H2 component.

    Checks the H2 component against all relevant partner components
    in the mixture:

    - H2 + silicate (MgSiO3): Gilmore & Stixrude (2026) binodal
    - H2 + H2O: Gupta et al. (2025), Eq. A7 at the local composition

    Returns the minimum (most restrictive) suppression weight across
    all applicable binodals. For non-H2 components, returns 1.0.

    Parameters
    ----------
    eos_name : str
        EOS identifier of the component being evaluated.
    w_i : float
        Mass fraction of the component.
    mixture : LayerMixture
        Full layer mixture (needed to identify partner components).
    pressure : float
        Pressure in Pa.
    temperature : float
        Temperature in K.
    T_scale : float
        Binodal sigmoid width in K.
    fractions : sequence of float, optional
        Local mass fractions of the components, those of ``mixture`` by default.

    Returns
    -------
    float
        Suppression weight in [0, 1]. 1.0 if no binodal applies.
    """
    if eos_name not in _H2_EOS_NAMES:
        return 1.0

    sigma = 1.0
    local = mixture.fractions if fractions is None else fractions
    for partner, w_p in zip(mixture.components, local):
        if w_p <= 0:
            continue
        if partner in _SILICATE_EOS_NAMES:
            sigma = min(
                sigma,
                h2_silicate_weight(pressure, temperature, w_i, w_p, T_scale),
            )
        if partner in _H2O_EOS_NAMES:
            sigma = min(
                sigma,
                gupta2025_suppression_weight(pressure, temperature, w_i, w_p, T_scale),
            )
    return sigma


def is_dissolved_h2(eos_name, volatile_profile):
    """Tell whether a component is H2 that a ``VolatileProfile`` holds in the melt or the solid.

    Parameters
    ----------
    eos_name : str
        EOS identifier of the component.
    volatile_profile : VolatileProfile or None
        Per-phase volatile mass fractions of the mantle.

    Returns
    -------
    bool
        False for any other component, for H2 the profile does not list, and for a
        ``global_miscibility`` profile, whose H2 content follows the binodal.
    """
    return (
        eos_name in _H2_EOS_NAMES
        and volatile_profile is not None
        and not volatile_profile.global_miscibility
        and (eos_name in volatile_profile.w_liquid or eos_name in volatile_profile.w_solid)
    )


def check_volatile_profile(volatile_profile, mantle=None, warn=True):
    """Check a ``VolatileProfile`` against the mantle mixture, and warn above the simulated
    range of dissolved H2.

    Parameters
    ----------
    volatile_profile : VolatileProfile or None
        Per-phase volatile mass fractions of the mantle. The primary silicate is the remainder
        of each phase, so a value listed for it is not used.
    mantle : LayerMixture or None
        Mixture of the mantle, which must hold the primary silicate and every volatile of the
        profile, and each component once; None skips this check.
    warn : bool
        False for a trial profile, whose H2 content is not that of the returned structure.

    Raises
    ------
    ValueError
        If a volatile fraction of the melt or the solid is not a number in [0, 1], if the
        volatiles of a phase sum to more than 1, or if ``mantle`` lacks a component of the
        profile or holds one twice.

    Notes
    -----
    Above ``DISSOLVED_H2_W_MAX`` (17 wt%) no simulated volume of a melt with H2 exists; the
    additive volumes are used there too, and one warning says so.
    """
    if volatile_profile is None:
        return
    primary = volatile_profile.primary_component
    held, w_h2 = {primary}, 0.0
    for phase in (volatile_profile.w_liquid, volatile_profile.w_solid):
        volatiles = {eos: w for eos, w in phase.items() if eos != primary}
        for eos, w in volatiles.items():
            if isinstance(w, bool) or not isinstance(w, Real) or not 0.0 <= w <= 1.0:
                raise ValueError(
                    f'The {eos} mass fraction of a mantle phase must be in [0, 1], got {w!r}'
                )
        if sum(volatiles.values()) > 1.0 + 1e-9:
            raise ValueError(
                f'The volatile mass fractions of a phase sum to more than 1: {volatiles}'
            )
        held |= {eos for eos, w in volatiles.items() if w > 0}
        w_h2 = max(w_h2, *(volatiles.get(eos, 0.0) for eos in _H2_EOS_NAMES))
    if mantle is not None:
        lost = sorted(held - set(mantle.components))
        if lost:
            raise ValueError(f'{lost} of the volatile profile not in the mantle mixture')
        if len(set(mantle.components)) < len(mantle.components):
            raise ValueError(f'Mantle component listed more than once: {mantle.components}')
    if warn and w_h2 > DISSOLVED_H2_W_MAX:
        logger.warning(
            'The mantle holds up to %.1f wt%% dissolved H2; volumes of melts with H2 are '
            'simulated up to 17 wt%% only.',
            100.0 * w_h2,
        )


def add_dissolved_h2(w_h2, v_h2, w_rest, v_rest, xp=np):
    """Add dissolved H2 to the weighted sums of the other components of a mixture.

    The others fill the mass that the H2 leaves, ``1 - w_h2``: a vapour weight below 1 on water
    then changes the shares of the others only, and the H2 keeps its mass fraction.

    Parameters
    ----------
    w_h2, v_h2 : float or array
        Mass fraction of dissolved H2 and its volume per kg of mixture [m^3/kg].
    w_rest, v_rest : float or array
        Sums over the other components of weighted fraction and weighted fraction over density.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    tuple
        Both sums with the H2; their ratio is the mixture density [kg/m^3]. Without H2 they are
        ``w_rest`` and ``v_rest``.
    """
    both = (w_h2 > 0) & (w_rest > 0)
    scale = xp.where(both, (1.0 - w_h2) / xp.where(both, w_rest, 1.0), 1.0)
    return w_h2 + scale * w_rest, v_h2 + scale * v_rest


def calculate_mixed_density(
    pressure,
    temperature,
    mixture,
    material_dictionaries,
    solidus_func,
    liquidus_func,
    interpolation_functions,
    mushy_zone_factors=None,
    condensed_rho_min=CONDENSED_RHO_MIN_DEFAULT,
    condensed_rho_scale=CONDENSED_RHO_SCALE_DEFAULT,
    binodal_T_scale=BINODAL_T_SCALE_DEFAULT,
    volatile_profile=None,
):
    """Compute volume-additive mixed density for a layer mixture.

    For a single component, delegates directly to ``calculate_density()``.
    For multiple components, evaluates each independently at (P, T) and
    returns a suppressed harmonic mean where each component is weighted
    by the product of:

    1. A density-based sigmoid (``_condensed_weight``): suppresses
       gas-like components by density.
    2. A binodal sigmoid (``_binodal_factor``): suppresses H2 when it
       is thermodynamically immiscible with its partner (below the
       binodal temperature). Only applies to H2 components in mixtures
       with silicate or water.

    H2 that ``volatile_profile`` holds in the mantle (``is_dissolved_h2``) has no
    weight. With its mass fraction ``w`` and the density ``rho_rest`` of the
    weighted mean of the other components, ``1/rho = (1 - w)/rho_rest + w v``:
    ``v`` is the volume of free H2 at the local temperature and at the local
    pressure or ``DISSOLVED_H2_P_FLOOR``, whichever is higher.

    Notes
    -----
    The suppressed harmonic mean does not conserve mass: when a component
    is suppressed (sigma near 0), its mass is excluded from the structural
    calculation. This is physically equivalent to treating vapor-phase
    volatiles as having negligible structural contribution. The
    approximation is valid when suppressed components are at low density
    (vapor/gas) and do not contribute meaningfully to hydrostatic support.

    Parameters
    ----------
    pressure : float
        Pressure in Pa.
    temperature : float
        Temperature in K.
    mixture : LayerMixture
        Layer mixture specification.
    material_dictionaries : dict
        EOS registry.
    solidus_func : callable or None
        Solidus melting curve function.
    liquidus_func : callable or None
        Liquidus melting curve function.
    interpolation_functions : dict
        Interpolation cache.
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors. Dict keyed by EOS name, a single
        float (applied to all), or None (default 1.0 for all).
    condensed_rho_min : float
        Sigmoid center for phase-aware suppression (kg/m^3).
    condensed_rho_scale : float
        Sigmoid width for phase-aware suppression (kg/m^3).
    binodal_T_scale : float
        Binodal sigmoid width in K. Controls the smooth transition at
        the miscibility boundary. Default 50 K.
    volatile_profile : VolatileProfile or None, optional
        Per-shell phi-aware mass fractions. When provided and the
        mixture is multi-component, the per-component ``w_i`` used in
        the harmonic mean is taken from
        ``volatile_profile.apply_to_mixture(mixture, phi)`` where
        ``phi`` is the local melt fraction from the solidus / liquidus
        curves. When ``None`` (default), ``mixture.fractions`` is used,
        which reproduces the existing uniform-spread behavior.

    Returns
    -------
    float or None
        Mixed density in kg/m^3, or None if all components are gas-like.
    """
    from .eos import calculate_density

    # Fast path: single component (no suppression)
    if mixture.is_single():
        mzf = _get_mushy_zone_factor(mixture.components[0], mushy_zone_factors)
        return calculate_density(
            pressure,
            material_dictionaries,
            mixture.components[0],
            temperature,
            solidus_func,
            liquidus_func,
            interpolation_functions,
            mzf,
        )

    if is_alloy_mixture(mixture):
        base, w = split_alloy(mixture)
        mzf = _get_mushy_zone_factor(base, mushy_zone_factors)
        rho_fe = calculate_density(
            pressure,
            material_dictionaries,
            base,
            temperature,
            solidus_func,
            liquidus_func,
            interpolation_functions,
            mzf,
        )
        return alloy_density(rho_fe, w, pressure, temperature)

    # Per-shell fractions: phi-blended through the partition-law hook
    # when a profile is provided, otherwise the bulk LayerMixture
    # fractions (existing uniform-spread behavior).
    if volatile_profile is not None:
        phi = compute_melt_fraction(pressure, temperature, solidus_func, liquidus_func)
        fractions = volatile_profile.apply_to_mixture(mixture, phi)
    else:
        fractions = mixture.fractions

    # Multi-component suppressed harmonic mean; dissolved H2 is held apart
    w_eff_sum = 0.0
    inv_rho_sum = 0.0
    w_h2 = v_h2 = 0.0
    for eos_name, w_i in zip(mixture.components, fractions):
        if w_i <= 0:
            continue
        mzf = _get_mushy_zone_factor(eos_name, mushy_zone_factors)
        dissolved = is_dissolved_h2(eos_name, volatile_profile)
        rho_i = calculate_density(
            max(pressure, DISSOLVED_H2_P_FLOOR) if dissolved else pressure,
            material_dictionaries,
            eos_name,
            temperature,
            solidus_func,
            liquidus_func,
            interpolation_functions,
            mzf,
        )
        if rho_i is None or not np.isfinite(rho_i) or rho_i <= 0:
            # A None density is a table coverage gap, not vapour (low but finite
            # density): skipping the component would hide it, so the mixture fails.
            return None
        if dissolved:
            w_h2, v_h2 = w_h2 + w_i, v_h2 + w_i / rho_i
            continue
        # Per-component sigmoid center and width: each volatile has its own
        # critical density. Fall back to the global config value if not listed.
        rho_min_i = _COMPONENT_RHO_MIN.get(eos_name, condensed_rho_min)
        rho_scale_i = _COMPONENT_RHO_SCALE.get(eos_name, condensed_rho_scale)
        sigma_i = _condensed_weight(rho_i, rho_min_i, rho_scale_i)
        sigma_i *= _binodal_factor(
            eos_name, w_i, mixture, pressure, temperature, binodal_T_scale, fractions
        )
        w_eff = w_i * sigma_i
        if w_eff <= 0:
            continue
        w_eff_sum += w_eff
        inv_rho_sum += w_eff / rho_i

    if w_h2 > 0:
        w_eff_sum, inv_rho_sum = map(
            float, add_dissolved_h2(w_h2, v_h2, w_eff_sum, inv_rho_sum)
        )
    if w_eff_sum <= 0 or inv_rho_sum <= 0:
        return None
    return w_eff_sum / inv_rho_sum


def calculate_mixed_density_batch(
    pressures,
    temperatures,
    mixture,
    material_dictionaries,
    solidus_func,
    liquidus_func,
    interpolation_functions,
    mushy_zone_factors=None,
    condensed_rho_min=CONDENSED_RHO_MIN_DEFAULT,
    condensed_rho_scale=CONDENSED_RHO_SCALE_DEFAULT,
    binodal_T_scale=BINODAL_T_SCALE_DEFAULT,
    frozen_sigma=None,
    volatile_profile=None,
):
    """Vectorized mixed density for a batch of (P, T) points in one layer.

    The rule of ``calculate_mixed_density`` at each point, also for dissolved H2.

    Parameters
    ----------
    pressures : numpy.ndarray
        1D array of pressures in Pa.
    temperatures : numpy.ndarray
        1D array of temperatures in K.
    mixture : LayerMixture
        Layer mixture specification (same for all points in the batch).
    material_dictionaries : dict
        EOS registry.
    solidus_func : callable or None
        Solidus melting curve function.
    liquidus_func : callable or None
        Liquidus melting curve function.
    interpolation_functions : dict
        Interpolation cache.
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors.
    condensed_rho_min : float
        Global sigmoid center fallback (kg/m^3).
    condensed_rho_scale : float
        Global sigmoid width fallback (kg/m^3).
    binodal_T_scale : float
        Binodal sigmoid width in K.
    frozen_sigma : dict or None
        Pre-computed per-component sigmoid weights (keyed by EOS name,
        values are 1D arrays of shape (n,)). When provided, overrides
        the sigmoid computation to stabilize the Picard density iteration
        for volatile-extended mantles.
    volatile_profile : VolatileProfile or None, optional
        Per-shell phi-aware mass fractions. When provided and the
        mixture is multi-component, the per-component fraction is a
        1D array (one value per shell) built from
        ``volatile_profile.apply_to_mixture(mixture, phi)`` with a
        per-shell melt fraction ``phi`` from the solidus / liquidus
        curves. When ``None`` (default), the scalar ``mixture.fractions``
        is broadcast over the batch, reproducing the existing
        uniform-spread behavior.

    Returns
    -------
    numpy.ndarray
        1D array of densities in kg/m^3. NaN where lookup fails or all
        components are suppressed.
    """
    from .eos import calculate_density_batch

    n = len(pressures)

    # Fast path: single component (no suppression)
    if mixture.is_single():
        mzf = _get_mushy_zone_factor(mixture.components[0], mushy_zone_factors)
        return calculate_density_batch(
            pressures,
            temperatures,
            material_dictionaries,
            mixture.components[0],
            solidus_func,
            liquidus_func,
            interpolation_functions,
            mzf,
        )

    if is_alloy_mixture(mixture):
        base, w = split_alloy(mixture)
        mzf = _get_mushy_zone_factor(base, mushy_zone_factors)
        rho_fe = calculate_density_batch(
            pressures,
            temperatures,
            material_dictionaries,
            base,
            solidus_func,
            liquidus_func,
            interpolation_functions,
            mzf,
        )
        return alloy_density_batch(rho_fe, w, pressures, temperatures)

    # Per-shell fractions: when a volatile_profile is provided, evaluate
    # phi(P_j, T_j) per shell and apply the phi-blend; otherwise broadcast
    # the bulk LayerMixture fractions across the batch.
    if volatile_profile is not None:
        per_shell_fractions = np.empty((len(mixture.components), n))
        for j in range(n):
            phi_j = compute_melt_fraction(
                pressures[j], temperatures[j], solidus_func, liquidus_func
            )
            fracs_j = volatile_profile.apply_to_mixture(mixture, phi_j)
            per_shell_fractions[:, j] = fracs_j
    else:
        per_shell_fractions = None

    # Multi-component: evaluate each component, then suppressed harmonic mean; dissolved H2 apart
    w_eff_sum = np.zeros(n)
    inv_rho_sum = np.zeros(n)
    w_h2, v_h2 = np.zeros(n), np.zeros(n)
    any_invalid = np.zeros(n, dtype=bool)

    for k, (eos_name, w_i_bulk) in enumerate(zip(mixture.components, mixture.fractions)):
        if per_shell_fractions is not None:
            w_i = per_shell_fractions[k]
            # Skip components whose phi-blend is identically zero across
            # the whole batch (e.g., a strong-partition rule with phi=0
            # everywhere when melt curves are missing).
            if not np.any(w_i > 0):
                continue
        else:
            w_i = w_i_bulk
            if w_i <= 0:
                continue
        mzf = _get_mushy_zone_factor(eos_name, mushy_zone_factors)
        dissolved = is_dissolved_h2(eos_name, volatile_profile)
        rho_i = calculate_density_batch(
            np.maximum(pressures, DISSOLVED_H2_P_FLOOR) if dissolved else pressures,
            temperatures,
            material_dictionaries,
            eos_name,
            solidus_func,
            liquidus_func,
            interpolation_functions,
            mzf,
        )
        # Mark shells where a component that they hold has an invalid density
        bad = ~np.isfinite(rho_i) | (rho_i <= 0)
        any_invalid |= bad & (w_i > 0)
        if dissolved:
            w_h2 = w_h2 + w_i
            v_h2 = v_h2 + w_i / np.where(bad, 1.0, rho_i)
            continue

        # Per-component sigmoid (use frozen weights if provided)
        if frozen_sigma is not None and eos_name in frozen_sigma:
            sigma_i = frozen_sigma[eos_name].copy()
        else:
            rho_min_i = _COMPONENT_RHO_MIN.get(eos_name, condensed_rho_min)
            rho_scale_i = _COMPONENT_RHO_SCALE.get(eos_name, condensed_rho_scale)
            sigma_i = _condensed_weight_batch(np.where(bad, 1.0, rho_i), rho_min_i, rho_scale_i)

            # Binodal suppression (scalar per shell, only for H2 components)
            if eos_name in _H2_EOS_NAMES:
                for j in range(n):
                    if not bad[j]:
                        # Fractions of this shell, or of the bulk mixture without a profile
                        shell = (
                            mixture.fractions
                            if per_shell_fractions is None
                            else per_shell_fractions[:, j]
                        )
                        sigma_i[j] *= _binodal_factor(
                            eos_name,
                            shell[k],
                            mixture,
                            pressures[j],
                            temperatures[j],
                            binodal_T_scale,
                            shell,
                        )

        w_eff = w_i * sigma_i
        w_eff = np.where(bad, 0.0, w_eff)

        ok = w_eff > 0
        w_eff_sum += np.where(ok, w_eff, 0.0)
        inv_rho_sum += np.where(ok, w_eff / np.where(ok, rho_i, 1.0), 0.0)

    w_eff_sum, inv_rho_sum = add_dissolved_h2(w_h2, v_h2, w_eff_sum, inv_rho_sum)
    result = np.where(
        (w_eff_sum > 0) & (inv_rho_sum > 0) & ~any_invalid,
        w_eff_sum / np.where(inv_rho_sum > 0, inv_rho_sum, 1.0),
        np.nan,
    )
    return result


def get_mixed_nabla_ad(
    pressure,
    temperature,
    mixture,
    material_dictionaries,
    interpolation_functions,
    solidus_func=None,
    liquidus_func=None,
    mushy_zone_factors=None,
    condensed_rho_min=CONDENSED_RHO_MIN_DEFAULT,
    condensed_rho_scale=CONDENSED_RHO_SCALE_DEFAULT,
    binodal_T_scale=BINODAL_T_SCALE_DEFAULT,
    precomputed_densities=None,
):
    """Compute mass-fraction-weighted nabla_ad for a mixture.

    For a single component, returns that component's nabla_ad directly.
    For multiple components, computes a weighted average where each
    component's contribution is scaled by the same sigmoid suppression
    used for density. This prevents vapor-phase components from
    contributing their (typically large) nabla_ad to the mixture.

    Components that do not support nabla_ad (e.g., Seager2007) are skipped
    and their fraction is redistributed among T-dependent components.

    Parameters
    ----------
    pressure : float
        Pressure in Pa.
    temperature : float
        Temperature in K.
    mixture : LayerMixture
        Layer mixture specification.
    material_dictionaries : dict
        EOS registry.
    interpolation_functions : dict
        Interpolation cache.
    solidus_func : callable or None
        Solidus function (for PALEOS-2phase).
    liquidus_func : callable or None
        Liquidus function (for PALEOS-2phase).
    mushy_zone_factors : dict or float or None
        Per-EOS mushy zone factors. Dict keyed by EOS name, a single
        float (applied to all), or None (default 1.0 for all).
    condensed_rho_min : float
        Sigmoid center for phase-aware suppression (kg/m^3).
    condensed_rho_scale : float
        Sigmoid width for phase-aware suppression (kg/m^3).
    binodal_T_scale : float
        Binodal sigmoid width in K for H2 miscibility suppression.
        Default 50 K.
    precomputed_densities : dict or None
        Optional pre-computed per-component densities, keyed by EOS name.
        When provided, skips the ``calculate_density()`` call for the
        sigmoid weight computation, avoiding redundant EOS table lookups
        when density was already computed in ``calculate_mixed_density()``.

    Returns
    -------
    float or None
        Dimensionless adiabatic gradient, or None if no component provides it.

    Notes
    -----
    Suppressing a vapor component's nabla_ad means the temperature profile
    ignores the volatile. This is consistent with the density suppression
    (both treat the vapor as structurally absent) but differs from reality
    where vapor affects heat transport. This is a known limitation.
    """
    from .eos import calculate_density

    if mixture.is_single():
        return _nabla_ad_for_component(
            mixture.components[0],
            pressure,
            temperature,
            material_dictionaries,
            interpolation_functions,
            solidus_func,
            liquidus_func,
        )

    if is_alloy_mixture(mixture):  # light elements keep the iron adiabat
        return _nabla_ad_for_component(
            split_alloy(mixture)[0],
            pressure,
            temperature,
            material_dictionaries,
            interpolation_functions,
            solidus_func,
            liquidus_func,
        )

    # Multi-component weighted average with condensed-phase suppression
    weighted_sum = 0.0
    weight_total = 0.0

    for eos_name, w_i in zip(mixture.components, mixture.fractions):
        if w_i <= 0:
            continue
        # Use pre-computed density if available, otherwise compute it
        if precomputed_densities is not None and eos_name in precomputed_densities:
            rho_i = precomputed_densities[eos_name]
        else:
            mzf = _get_mushy_zone_factor(eos_name, mushy_zone_factors)
            rho_i = calculate_density(
                pressure,
                material_dictionaries,
                eos_name,
                temperature,
                solidus_func,
                liquidus_func,
                interpolation_functions,
                mzf,
            )
        if rho_i is not None and np.isfinite(rho_i) and rho_i > 0:
            rho_min_i = _COMPONENT_RHO_MIN.get(eos_name, condensed_rho_min)
            rho_scale_i = _COMPONENT_RHO_SCALE.get(eos_name, condensed_rho_scale)
            sigma_i = _condensed_weight(rho_i, rho_min_i, rho_scale_i)
            sigma_i *= _binodal_factor(
                eos_name, w_i, mixture, pressure, temperature, binodal_T_scale
            )
        else:
            sigma_i = 0.0
        w_eff = w_i * sigma_i
        if w_eff <= 0:
            continue
        nabla = _nabla_ad_for_component(
            eos_name,
            pressure,
            temperature,
            material_dictionaries,
            interpolation_functions,
            solidus_func,
            liquidus_func,
        )
        if nabla is not None and np.isfinite(nabla) and nabla >= 0:
            weighted_sum += w_eff * nabla
            weight_total += w_eff

    if weight_total <= 0:
        return None

    # Renormalize by actual weight of contributing components
    return weighted_sum / weight_total


def _nabla_ad_for_component(
    eos_name,
    pressure,
    temperature,
    material_dictionaries,
    interpolation_functions,
    solidus_func,
    liquidus_func,
):
    """Get nabla_ad for a single EOS component.

    Routes to the appropriate lookup based on EOS type.

    Parameters
    ----------
    eos_name : str
        EOS identifier string (e.g. ``"PALEOS:MgSiO3"``).
    pressure : float
        Pressure in Pa.
    temperature : float
        Temperature in K.
    material_dictionaries : dict
        EOS registry.
    interpolation_functions : dict
        Interpolation cache.
    solidus_func : callable or None
        Solidus function (for PALEOS-2phase). None for other EOS types.
    liquidus_func : callable or None
        Liquidus function (for PALEOS-2phase). None for other EOS types.

    Returns
    -------
    float or None
        Dimensionless adiabatic gradient, or None if the EOS does not
        support nabla_ad (e.g. Seager2007, Analytic).
    """
    from .eos import (
        _compute_paleos_dtdp,
        _get_paleos_unified_nabla_ad,
    )

    if eos_name not in TDEP_EOS_NAMES:
        return None

    mat = material_dictionaries.get(eos_name, {})

    # PALEOS-API live tabulation: materialise cached .dat on first touch so the
    # downstream format==paleos_unified / paleos branches apply unchanged.
    from .eos.dispatch import _is_paleos_api

    if _is_paleos_api(mat):
        from .eos.paleos_api_cache import resolve_registry_entry

        resolve_registry_entry(mat)

    if mat.get('format') == 'paleos_unified':
        return _get_paleos_unified_nabla_ad(pressure, temperature, mat, interpolation_functions)

    if eos_name in _PALEOS_2PHASE_NAMES:
        # Convert dT/dP back to nabla_ad = (dT/dP) * P / T
        if pressure <= 0 or temperature <= 0:
            return None
        dtdp = _compute_paleos_dtdp(
            pressure,
            temperature,
            mat,
            solidus_func,
            liquidus_func,
            interpolation_functions,
        )
        if dtdp is not None and dtdp > 0:
            return dtdp * pressure / temperature
        return None

    # WolfBower2018 / RTPress100TPa: use adiabat_grad_file
    # These provide dT/dP, not nabla_ad. Convert.
    from .eos import get_tabulated_eos

    grad_file = mat.get('melted_mantle', {}).get('adiabat_grad_file')
    if grad_file is None:
        return None
    dtdp_dict = {'melted_mantle': {'eos_file': grad_file}}
    dtdp = get_tabulated_eos(
        pressure, dtdp_dict, 'melted_mantle', temperature, interpolation_functions
    )
    if dtdp is not None and dtdp > 0 and pressure > 0 and temperature > 0:
        return dtdp * pressure / temperature
    return None


@dataclass
class VolatileProfile:
    """Per-phase volatile mass fractions for phi(r)-weighted blending.

    At each radius, the local volatile mass fraction is:
        w_i(r) = phi * w_liquid[i] + (1 - phi) * w_solid[i]
    where phi is the local melt fraction from the melting curves.

    The primary silicate mass fraction is computed as:
        w_sil(r) = 1 - sum(w_i(r) for all volatiles)

    When ``global_miscibility`` is enabled, binodal-controlled species
    (H2, H2O) have their mass fractions set by the binodal phase diagram
    instead of the melt-fraction blend:

    - **Above binodal** (miscible): w_H2(r) = x_interior[species]
    - **Below binodal** (immiscible): w_H2(r) = 0 (expelled to gas phase)

    Parameters
    ----------
    w_liquid : dict
        Mass fractions in the liquid phase, keyed by EOS component name.
        Example: ``{"PALEOS:H2O": 0.02, "Chabrier:H": 0.001}``.
    w_solid : dict
        Mass fractions in the solid phase, keyed by EOS component name.
    primary_component : str
        EOS name of the primary (silicate) component whose fraction
        is computed as the remainder (1 - sum of volatiles).
    x_interior : dict
        Interior mass fractions for binodal-controlled species, solved
        by mass conservation. Keyed by EOS name. Example:
        ``{"Chabrier:H": 0.03}``. Only used when ``global_miscibility``
        is True. Species not in this dict use the standard phi-blend.
    global_miscibility : bool
        If True, binodal-controlled species use x_interior values above
        the binodal and zero below it. If False (default), all species
        use the standard phi-blend.
    """

    w_liquid: dict[str, float] = field(default_factory=dict)
    w_solid: dict[str, float] = field(default_factory=dict)
    primary_component: str = 'PALEOS:MgSiO3'
    x_interior: dict[str, float] = field(default_factory=dict)
    global_miscibility: bool = False

    def _is_above_binodal(self, eos_name, pressure, temperature):
        """Check if conditions are above the binodal for a species.

        Parameters
        ----------
        eos_name : str
            EOS identifier of the species to check.
        pressure : float
            Local pressure [Pa].
        temperature : float
            Local temperature [K].

        Returns
        -------
        bool
            True if the species is miscible at these conditions.
        """
        from .binodal import (
            gupta2025_critical_temperature,
            h2_silicate_weight,
        )

        if eos_name == 'Chabrier:H':
            # H2-MgSiO3 binodal: use suppression weight > 0.5 as threshold
            x_int = self.x_interior.get(eos_name, 0.0)
            if x_int <= 0:
                return False
            w_sil = 1.0 - x_int
            sigma = h2_silicate_weight(pressure, temperature, x_int, w_sil, T_scale=50.0)
            return sigma > 0.5

        if eos_name in ('PALEOS:H2O', 'Seager2007:H2O'):
            # H2-H2O binodal: compare T to critical temperature
            P_GPa = pressure * 1e-9
            T_crit = gupta2025_critical_temperature(P_GPa)
            if T_crit is None:
                return True  # Cannot determine: assume miscible
            T_crit = max(T_crit, 647.0)  # Floor at H2O critical point
            return temperature > T_crit

        return True  # Unknown species: assume miscible (no suppression)

    def blend(self, phi: float) -> dict[str, float]:
        """Compute blended mass fractions at a given melt fraction.

        Uses the standard phi-weighted blend for all species. Does not
        account for binodal physics. Use ``blend_with_binodal`` when
        ``global_miscibility`` is True.

        Parameters
        ----------
        phi : float
            Local melt fraction, clamped to [0, 1].

        Returns
        -------
        dict
            Mass fractions keyed by EOS component name, summing to 1.0.
            Includes the primary silicate component.
        """
        phi = max(0.0, min(1.0, phi))
        result = {}
        total_vol = 0.0

        # Get all volatile components (union of liquid and solid keys)
        all_keys = {*self.w_liquid, *self.w_solid} - {self.primary_component}
        for key in all_keys:
            w_liq = self.w_liquid.get(key, 0.0)
            w_sol = self.w_solid.get(key, 0.0)
            w = phi * w_liq + (1.0 - phi) * w_sol
            if w > 0:
                result[key] = w
                total_vol += w

        # Primary component gets the remainder
        result[self.primary_component] = max(0.0, 1.0 - total_vol)
        return result

    def apply_to_mixture(self, mixture, phi: float) -> list[float]:
        """Compute blended fractions compatible with a LayerMixture.

        Maps the blended mass fractions onto the mixture's component
        ordering. Components managed by this profile (present in w_liquid
        or w_solid) that blend to zero are set to 0.0. Only components
        completely outside the profile keep their original fraction. The fractions are then
        scaled to a sum of 1, except that of dissolved H2 (``is_dissolved_h2``).

        Parameters
        ----------
        mixture : LayerMixture
            The base mixture whose component ordering to follow.
        phi : float
            Local melt fraction [0, 1].

        Returns
        -------
        list of float
            Fractions in the same order as ``mixture.components``.
        """
        blended = self.blend(phi)
        managed = set(self.w_liquid.keys()) | set(self.w_solid.keys())
        managed.add(self.primary_component)
        fracs = []
        for comp in mixture.components:
            if comp in blended:
                fracs.append(blended[comp])
            elif comp in managed:
                # Managed by this profile but blended to zero
                fracs.append(0.0)
            else:
                # Unrelated component; keep original
                idx = mixture.components.index(comp)
                fracs.append(mixture.fractions[idx])

        # Normalize to 1.0; dissolved H2 keeps its fraction and the others share the rest
        held = [is_dissolved_h2(comp, self) for comp in mixture.components]
        w_h2 = sum(f for f, h2 in zip(fracs, held) if h2)
        total = sum(f for f, h2 in zip(fracs, held) if not h2)
        if total > 0:
            fracs = [f if h2 else f * (1.0 - w_h2) / total for f, h2 in zip(fracs, held)]
        return fracs

    def blend_with_binodal(
        self, phi: float, pressure: float, temperature: float
    ) -> dict[str, float]:
        """Compute blended mass fractions accounting for binodal physics.

        For species controlled by the binodal (listed in ``x_interior``):
        - Above binodal: mass fraction = x_interior[species]
        - Below binodal: mass fraction = 0 (expelled to gas phase)

        For all other species: standard phi-weighted blend (same as
        ``blend()``).

        Parameters
        ----------
        phi : float
            Local melt fraction, clamped to [0, 1].
        pressure : float
            Local pressure [Pa].
        temperature : float
            Local temperature [K].

        Returns
        -------
        dict
            Mass fractions keyed by EOS component name, summing to 1.0.
        """
        if not self.global_miscibility or not self.x_interior:
            return self.blend(phi)

        phi = max(0.0, min(1.0, phi))
        result = {}
        total_vol = 0.0

        # Get all volatile components
        all_keys = {*self.w_liquid, *self.w_solid} - {self.primary_component}

        for key in all_keys:
            if key in self.x_interior:
                # Binodal-controlled species
                if self._is_above_binodal(key, pressure, temperature):
                    w = self.x_interior[key]
                else:
                    w = 0.0
            else:
                # Standard phi-blend
                w_liq = self.w_liquid.get(key, 0.0)
                w_sol = self.w_solid.get(key, 0.0)
                w = phi * w_liq + (1.0 - phi) * w_sol

            if w > 0:
                result[key] = w
                total_vol += w

        # Primary component gets the remainder
        result[self.primary_component] = max(0.0, 1.0 - total_vol)
        return result

    def apply_to_mixture_with_binodal(
        self, mixture, phi: float, pressure: float, temperature: float
    ) -> list[float]:
        """Compute blended fractions with binodal physics for a LayerMixture.

        Like ``apply_to_mixture`` but uses ``blend_with_binodal`` instead
        of ``blend``.

        Parameters
        ----------
        mixture : LayerMixture
            The base mixture whose component ordering to follow.
        phi : float
            Local melt fraction [0, 1].
        pressure : float
            Local pressure [Pa].
        temperature : float
            Local temperature [K].

        Returns
        -------
        list of float
            Fractions in the same order as ``mixture.components``.
        """
        blended = self.blend_with_binodal(phi, pressure, temperature)
        managed = set(self.w_liquid.keys()) | set(self.w_solid.keys())
        managed.add(self.primary_component)
        fracs = []
        for comp in mixture.components:
            if comp in blended:
                fracs.append(blended[comp])
            elif comp in managed:
                fracs.append(0.0)
            else:
                idx = mixture.components.index(comp)
                fracs.append(mixture.fractions[idx])

        # Normalize to 1.0
        total = sum(fracs)
        if total > 0:
            fracs = [f / total for f in fracs]
        return fracs


_VALID_PARTITION_RULES = ('uniform', 'strong', 'D_const', 'solubility')


def apply_partition_rule(
    rule: str,
    X_bulk: dict[str, float],
    phi_avg: float,
    *,
    pressure: np.ndarray | None = None,
    temperature: np.ndarray | None = None,
    melt_fraction: np.ndarray | None = None,
    D_const: dict[str, float] | None = None,
    solubility_fn: Callable[..., float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Map a bulk interior inventory into per-phase mass fractions.

    This is the partition-law hook consumed upstream of
    ``VolatileProfile``. It maps a bulk mantle mass fraction
    ``X_bulk[species]`` and a mantle-averaged melt fraction ``phi_avg``
    into the ``(w_liquid, w_solid)`` pair that ``VolatileProfile``
    already accepts. The ``rule`` argument selects the physical
    prescription. In this revision, ``'uniform'`` and ``'strong'`` return
    numerical values; the remaining rules are reserved hooks that raise
    ``NotImplementedError`` until their physics is implemented.

    Parameters
    ----------
    rule : str
        Partition-law selector. One of:

        - ``'uniform'``: returns ``w_liquid = w_solid = X_bulk``, so the
          phi-blend collapses to a constant per-shell fraction. This
          reproduces the existing single-EOS-string mantle behavior.
        - ``'strong'``: strong-partition limit
          ``w_liquid = X_bulk / phi_avg``, ``w_solid = 0``.
        - ``'D_const'``: constant partition coefficient
          ``D = w_solid / w_liquid`` per species. Reserved hook; raises
          ``NotImplementedError``.
        - ``'solubility'``: pressure-dependent solubility callback
          (Henry-style or Bower-style). Reserved hook; raises
          ``NotImplementedError``.
    X_bulk : dict
        Bulk mantle mass fractions keyed by EOS component name
        (e.g., ``{'PALEOS:H2O': 0.15}``). For the existing single
        EOS-string format these come from the fractions encoded in
        the mantle string itself.
    phi_avg : float
        Mass-weighted mantle-averaged melt fraction in ``[0, 1]``.
        Only consumed by rules other than ``'uniform'``.
    pressure : numpy.ndarray, optional
        Radial pressure profile [Pa] for solubility-style rules.
        Ignored by ``'uniform'`` and ``'strong'``.
    temperature : numpy.ndarray, optional
        Radial temperature profile [K] for solubility-style rules.
        Ignored by ``'uniform'`` and ``'strong'``.
    melt_fraction : numpy.ndarray, optional
        Radial melt-fraction profile ``phi(r)`` for per-shell rules.
        Ignored by the bulk-averaged rules.
    D_const : dict, optional
        Per-species constant partition coefficient
        ``D_i = w_solid / w_liquid``, consumed by the ``'D_const'``
        rule.
    solubility_fn : callable, optional
        Pressure-dependent solubility callback consumed by the
        ``'solubility'`` rule.

    Returns
    -------
    tuple of dict
        ``(w_liquid, w_solid)``, each keyed by EOS component name and
        compatible with ``VolatileProfile``.

    Raises
    ------
    NotImplementedError
        If ``rule`` is ``'D_const'`` or ``'solubility'``: reserved hooks,
        not implemented yet. The hook signature is stable.
    ValueError
        If ``rule`` is not in ``_VALID_PARTITION_RULES``.

    Notes
    -----
    The strong-partition rule, ``w_liquid = X_bulk / phi_avg``, is
    satisfied by an outer self-consistency loop on ``phi_avg`` that
    mirrors the binodal-miscibility loop in
    ``zalmoxis.solver.solve_miscible_interior``: the structure solve
    is repeated until the mass-weighted average melt fraction returned
    by the solve matches the ``phi_avg`` used to build ``w_liquid``,
    to a documented tolerance. The bulk inventory ``X_bulk`` is read
    from the fractions already encoded in the mantle EOS string
    (e.g., ``'PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15'`` becomes
    ``X_bulk = {'PALEOS:H2O': 0.15}``), so no new TOML key is needed
    to specify it.

    The mass-fraction bound ``w_liquid <= 1`` requires
    ``phi_avg >= sum(X_bulk)``. The rule falls back to the uniform-
    spread path below an internal floor ``_STRONG_PARTITION_PHI_SAFETY
    * sum(X_bulk.values())``, so volatile fractions never approach
    saturation in the most-molten shells.
    """
    if rule == 'uniform':
        return dict(X_bulk), dict(X_bulk)

    if rule == 'strong':
        # Strong-partition limit: volatile mass lives entirely in the
        # silicate melt. Mass conservation reduces to phi_avg * w_liquid
        # = X_bulk; we invert. The floor is set by the mass-fraction
        # bound w_liquid <= 1 (i.e., phi_avg >= sum(X_bulk)), padded
        # by _STRONG_PARTITION_PHI_SAFETY.
        effective_floor = strong_partition_phi_floor(X_bulk)
        if phi_avg < effective_floor:
            logger.warning(
                "partition_rule='strong': phi_avg=%.4g is below the floor "
                '%.4g (1.01*sum(X_bulk)); falling back to the uniform-spread '
                'path for this evaluation.',
                phi_avg,
                effective_floor,
            )
            return dict(X_bulk), dict(X_bulk)
        w_liquid = {k: v / phi_avg for k, v in X_bulk.items()}
        w_solid = dict.fromkeys(X_bulk, 0.0)
        return w_liquid, w_solid

    if rule in ('D_const', 'solubility'):
        raise NotImplementedError(f"partition_rule '{rule}' is reserved; not implemented yet.")

    raise ValueError(
        f"Unknown partition_rule '{rule}'. Valid options: {_VALID_PARTITION_RULES}."
    )


_VOLATILE_EOS_NAMES = _H2_EOS_NAMES | _H2O_EOS_NAMES

# Safety factor that sets the strong-partition phi_avg floor.
#
# The strong-partition rule sets w_liquid = X_bulk / phi_avg. The
# mass-fraction bound w_liquid <= 1 then requires
# phi_avg >= sum(X_bulk). We add a 1% headroom purely to keep the
# division away from the w_liquid = 1 singularity; the bound is
# numerical, not physical, so the floor sits just above sum(X_bulk).
# Below the resulting floor the rule falls back to the uniform-spread
# path so the structure solve stays well-conditioned.
_STRONG_PARTITION_PHI_SAFETY = 1.01


def strong_partition_phi_floor(X_bulk: dict[str, float]) -> float:
    """Return the strong-partition ``phi_avg`` fallback floor.

    The floor is ``_STRONG_PARTITION_PHI_SAFETY * sum(X_bulk)``. Below it
    the strong rule falls back to the uniform spread (see
    ``apply_partition_rule``). This is the single source of truth for the
    floor so callers (e.g., ``solve_strong_partition``) can detect the
    fallback without duplicating the constant.
    """
    return _STRONG_PARTITION_PHI_SAFETY * sum(X_bulk.values())


def split_mantle_volatile_inventory(
    mixture: LayerMixture,
) -> tuple[dict[str, float], str]:
    """Split a mantle ``LayerMixture`` into bulk volatiles and primary silicate.

    Identifies each component as a volatile (``Chabrier:H``, ``PALEOS:H2O``,
    ``Seager2007:H2O``) or as the primary silicate (``PALEOS:MgSiO3`` and
    related). Volatile mass fractions populate ``X_bulk``; the silicate
    becomes the primary component for ``VolatileProfile``.

    Parameters
    ----------
    mixture : LayerMixture
        Mantle layer mixture parsed from the EOS string.

    Returns
    -------
    X_bulk : dict
        Bulk mantle mass fractions of volatile species, keyed by EOS name.
        Empty when the mantle is pure silicate.
    primary : str
        EOS name of the primary silicate component.

    Raises
    ------
    ValueError
        If the mantle has no silicate, more than one silicate, or any
        component that is neither a recognized silicate nor a recognized
        volatile (H2 / H2O).
    """
    X_bulk: dict[str, float] = {}
    primary: str | None = None
    for comp, frac in zip(mixture.components, mixture.fractions):
        if comp in _VOLATILE_EOS_NAMES:
            if frac > 0:
                X_bulk[comp] = frac
        elif comp in _SILICATE_EOS_NAMES:
            if primary is not None:
                raise ValueError(
                    f'Mantle has more than one silicate component: '
                    f'{primary!r} and {comp!r}. The partition-law path '
                    f'expects a single primary silicate.'
                )
            primary = comp
        else:
            recognized_silicates = ', '.join(sorted(_SILICATE_EOS_NAMES))
            recognized_volatiles = ', '.join(sorted(_VOLATILE_EOS_NAMES))
            raise ValueError(
                f'Mantle component {comp!r} is neither a recognized silicate '
                f'({recognized_silicates}) nor a recognized volatile '
                f'({recognized_volatiles}). Extend the classification sets '
                f'in zalmoxis.mixing if a new species needs to plug in.'
            )

    if primary is None:
        raise ValueError(
            'Mantle has no silicate component. The partition-law path '
            'requires exactly one primary silicate.'
        )
    return X_bulk, primary


def build_partition_profile(
    mantle_mixture: LayerMixture,
    rule: str,
    phi_avg: float,
) -> tuple[VolatileProfile | None, dict[str, float], str]:
    """Build a ``VolatileProfile`` from a mantle ``LayerMixture``.

    Wraps :func:`split_mantle_volatile_inventory` and
    :func:`apply_partition_rule` so callers can go from a parsed mantle
    EOS string directly to a ``VolatileProfile`` for the chosen rule.

    Parameters
    ----------
    mantle_mixture : LayerMixture
        Mantle layer mixture (e.g., from ``parse_layer_components`` on
        ``'PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15'``).
    rule : str
        Partition-law selector (see :func:`apply_partition_rule`).
    phi_avg : float
        Mass-weighted mantle-averaged melt fraction in ``[0, 1]``.

    Returns
    -------
    profile : VolatileProfile or None
        ``None`` when the mantle has no volatile components (nothing to
        partition); callers fall back to the existing single-EOS-string
        path in that case.
    X_bulk : dict
        Bulk mantle volatile mass fractions.
    primary : str
        Primary silicate EOS name.
    """
    X_bulk, primary = split_mantle_volatile_inventory(mantle_mixture)
    if not X_bulk:
        return None, X_bulk, primary
    w_liquid, w_solid = apply_partition_rule(rule, X_bulk, phi_avg)
    profile = VolatileProfile(
        w_liquid=w_liquid,
        w_solid=w_solid,
        primary_component=primary,
    )
    return profile, X_bulk, primary


def compute_melt_fraction(pressure, temperature, solidus_func, liquidus_func):
    """Compute local melt fraction phi from melting curves.

    Parameters
    ----------
    pressure : float
        Local pressure [Pa].
    temperature : float
        Local temperature [K].
    solidus_func : callable or None
        P [Pa] -> T_solidus [K].
    liquidus_func : callable or None
        P [Pa] -> T_liquidus [K].

    Returns
    -------
    float
        Melt fraction phi, clamped to [0, 1]. Returns 0.5 if melting
        curves are not available.
    """
    if solidus_func is None or liquidus_func is None:
        return 0.5

    T_sol = solidus_func(pressure)
    T_liq = liquidus_func(pressure)

    if T_sol is None or T_liq is None:
        return 0.5
    if not np.isfinite(T_sol) or not np.isfinite(T_liq):
        return 0.5
    if T_liq <= T_sol:
        return 1.0 if temperature > T_sol else 0.0

    phi = (temperature - T_sol) / (T_liq - T_sol)
    return max(0.0, min(1.0, float(phi)))


def _parse_single_component(s: str) -> tuple[str, float]:
    """Parse one component string into (eos_name, fraction).

    Examples
    --------
    >>> _parse_single_component("PALEOS:MgSiO3:0.85")
    ('PALEOS:MgSiO3', 0.85)
    >>> _parse_single_component("PALEOS:iron")
    ('PALEOS:iron', 1.0)
    >>> _parse_single_component("Analytic:SiC")
    ('Analytic:SiC', 1.0)
    """
    parts = s.strip().split(':')
    if len(parts) >= 3:
        try:
            frac = float(parts[-1])
            eos_name = ':'.join(parts[:-1])
            return eos_name, frac
        except ValueError:
            pass
    return s.strip(), 1.0
