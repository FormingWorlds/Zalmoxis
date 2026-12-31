"""Configuration loading, parsing, and validation for Zalmoxis.

Handles TOML config file selection, EOS config parsing (new and legacy formats),
parameter validation, material dictionary loading, and melting curve setup.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import sys

import toml

from . import get_zalmoxis_root
from .constants import (
    CONDENSED_RHO_MIN_DEFAULT,
    CONDENSED_RHO_SCALE_DEFAULT,
    MAX_BAND_EXCESS_DEFAULT,
    TDEP_EOS_NAMES,
    earth_mass,
)
from .eos import get_solidus_liquidus_functions
from .eos.core_alloy import ALLOY_PREFIX, IRON_SIDES, is_alloy_mixture, split_alloy
from .eos.mantle_melting_curve import check_mantle_melting_curve, get_mantle_melting_curve
from .eos.temperature import _T_MAX, _T_MIN_CMB, _is_real
from .eos_analytic import USER_SELECTABLE_MATERIALS
from .eos_properties import EOS_REGISTRY
from .eos_vinet import VALID_VINET_KEYS
from .melting_curves import VALID_IRON_MELTING, derive_solidus_from_liquidus
from .mixing import (
    _PALEOS_2PHASE_NAMES,
    _PALEOS_UNIFIED_NAMES,
    _PALEOS_UNIFIED_TOML_KEYS,
    _SILICATE_EOS_NAMES,
    BINODAL_T_SCALE_DEFAULT,
    _parse_single_component,
    parse_layer_components,
)

logger = logging.getLogger('fwl.' + __name__)

# Mapping from legacy global EOS choice strings to per-layer config dicts
LEGACY_EOS_MAP = {
    'Tabulated:iron/silicate': {
        'core': 'Seager2007:iron',
        'mantle': 'Seager2007:MgSiO3',
    },
    'Tabulated:iron/Tdep_silicate': {
        'core': 'Seager2007:iron',
        'mantle': 'WolfBower2018:MgSiO3',
    },
    'Tabulated:water': {
        'core': 'Seager2007:iron',
        'mantle': 'Seager2007:MgSiO3',
        'ice_layer': 'Seager2007:H2O',
    },
}

VALID_TABULATED_EOS = {
    'Seager2007:iron',
    'Seager2007:MgSiO3',
    'WolfBower2018:MgSiO3',
    'RTPress100TPa:MgSiO3',
    'PALEOS-2phase:MgSiO3',
    'PALEOS-2phase:MgSiO3-highres',
    'Seager2007:H2O',
    'PALEOS:iron',
    'PALEOS:MgSiO3',
    'PALEOS:H2O',
    'Chabrier:H',
} | set(IRON_SIDES)
CORE_LAYERS = ('core', 'inner_core')
NEWTON_LIQUIDUS = (
    "core_liquidus needs outer_solver = 'picard' (the Zalmoxis default; PROTEUS defaults to "
    'newton and must set picard): a newton probe solves one outer pass, with no profile of a '
    'previous pass for the liquidus rule; with newton use inner_core_mass_fraction'
)
CMB_LIQUIDUS = (
    "core_liquidus needs a core temperature profile: temperature_mode = 'adiabatic_from_cmb' "
    'carries the surface temperature through the core, so the liquidus rule would read the '
    'surface temperature as the core temperature; use inner_core_mass_fraction or give the '
    'core T as core_temperature_arrays'
)

# WolfBower2018 tables are valid up to ~1 TPa. The Brent pressure solver with
# out-of-bounds clamping handles mantle pressures exceeding the table boundary
# for planets up to ~7 M_earth. Beyond this mass, deep-mantle pressures are far
# enough above the table ceiling that clamped densities become unreliable.
WOLFBOWER2018_MAX_MASS_EARTH = 7.0

# RTPress100TPa melt table extends to 100 TPa, matching the Seager2007 iron
# range. The solid table is still WolfBower2018 (1 TPa, clamped), but at high
# temperatures the mantle is predominantly molten, so the solid table limitation
# is less constraining. Safe up to ~50 M_earth.
RTPRESS100TPA_MAX_MASS_EARTH = 50.0

# PALEOS MgSiO3 tables extend to 100 TPa for both solid and liquid phases.
# Safe up to ~50 M_earth (same pressure ceiling as RTPress100TPa).
PALEOS_MAX_MASS_EARTH = 50.0

# Unified PALEOS tables (iron, MgSiO3, H2O) extend to 100 TPa.
PALEOS_UNIFIED_MAX_MASS_EARTH = 50.0


def parse_eos_config(eos_section):
    """Parse [EOS] TOML section into per-layer EOS dict.

    Info
    -----
    Supports new per-layer format (core/mantle/ice_layer fields) and legacy
    format (choice field) for backward compatibility.

    Parameters
    ----------
    eos_section : dict
        The [EOS] section from the TOML config.

    Returns
    -------
    dict
        Per-layer EOS config, e.g.
        {"core": "Seager2007:iron", "mantle": "WolfBower2018:MgSiO3"}.
    """
    # New format: per-layer fields present
    if 'core' in eos_section:
        if 'mantle' not in eos_section:
            raise ValueError(
                "EOS config has 'core' but missing 'mantle'. "
                "Both 'core' and 'mantle' are required."
            )
        layer_eos = {
            'core': eos_section['core'],
            'mantle': eos_section['mantle'],
        }
        water = eos_section.get('ice_layer', '')
        if water:
            layer_eos['ice_layer'] = water
        if eos_section.get('inner_core', ''):
            layer_eos['inner_core'] = eos_section['inner_core']
        return layer_eos

    # Legacy format: expand 'choice' field
    choice = eos_section.get('choice', '')
    if choice in LEGACY_EOS_MAP:
        return dict(LEGACY_EOS_MAP[choice])

    if choice == 'Analytic:Seager2007':
        layer_eos = {
            'core': f'Analytic:{eos_section.get("core_material", "iron")}',
            'mantle': f'Analytic:{eos_section.get("mantle_material", "MgSiO3")}',
        }
        water_mat = eos_section.get('water_layer_material', '')
        if water_mat:
            layer_eos['ice_layer'] = f'Analytic:{water_mat}'
        return layer_eos

    raise ValueError(
        f"Unknown EOS config. Set per-layer fields (core, mantle) or legacy 'choice'. "
        f'Got: {eos_section}'
    )


def _check_alloy_fractions(eos_str):
    """Require an explicit fraction on every component of a light-element core, sum 1."""
    fracs = []
    for seg in eos_str.split('+'):
        name, frac = _parse_single_component(seg)
        if name == seg.strip():
            raise ValueError(f'a light-element core needs an explicit fraction on {seg!r}')
        fracs.append(frac)
    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError(f'light-element core fractions must sum to 1, got {sum(fracs)!r}')


def validate_layer_eos(layer_eos_config):
    """Validate all per-layer EOS strings, including multi-material mixtures.

    Parameters
    ----------
    layer_eos_config : dict
        Per-layer EOS config from parse_eos_config().

    Raises
    ------
    ValueError
        If any layer EOS string or component is invalid.
    """
    for layer, eos_str in layer_eos_config.items():
        if ALLOY_PREFIX in eos_str:  # before the parser renormalises the fractions
            if layer not in CORE_LAYERS:
                raise ValueError(f"CoreAlloy components belong in the core, not in '{layer}'")
            _check_alloy_fractions(eos_str)
        mixture = parse_layer_components(eos_str)
        for comp in mixture.components:
            if comp in VALID_TABULATED_EOS or comp.startswith(ALLOY_PREFIX):
                continue
            if comp.startswith('Analytic:'):
                material_key = comp.split(':', 1)[1]
                if material_key not in USER_SELECTABLE_MATERIALS:
                    raise ValueError(
                        f"Invalid analytic material '{material_key}' "
                        f"in layer '{layer}'. "
                        f'Valid keys: {sorted(USER_SELECTABLE_MATERIALS)}'
                    )
                continue
            if comp.startswith('Vinet:'):
                material_key = comp.split(':', 1)[1]
                if material_key not in VALID_VINET_KEYS:
                    raise ValueError(
                        f"Invalid Vinet material '{material_key}' "
                        f"in layer '{layer}'. "
                        f'Valid keys: {sorted(VALID_VINET_KEYS)}'
                    )
                continue
            raise ValueError(
                f"Invalid EOS component '{comp}' in layer '{layer}'. "
                f'Valid tabulated: {sorted(VALID_TABULATED_EOS)}. '
                f'Valid analytic: Analytic:<material> with '
                f'{sorted(USER_SELECTABLE_MATERIALS)}. '
                f'Valid Vinet: Vinet:<material> with '
                f'{sorted(VALID_VINET_KEYS)}.'
            )
    _check_two_layer_core(layer_eos_config)


def _check_two_layer_core(layer_eos_config):
    """Each iron side belongs in its core layer and needs its partner layer: the liquid side as
    the only iron base of the outer core and the solid side as that of the inner core, in any
    component order; light elements belong in a core layer and pass ``split_alloy``.
    ``validate_config`` and ``main`` run it for callers that pass a dict."""
    mixes = {
        layer: parse_layer_components(eos) for layer, eos in layer_eos_config.items() if eos
    }
    for layer, mix in mixes.items():
        if is_alloy_mixture(mix):
            if layer not in CORE_LAYERS:
                raise ValueError(f"CoreAlloy components belong in the core, not in '{layer}'")
            split_alloy(mix)
    comps = {layer: mix.components for layer, mix in mixes.items()}
    for layer, names in comps.items():
        for side, home in zip(IRON_SIDES, CORE_LAYERS):
            if side in names and layer != home:
                raise ValueError(f"{side} belongs in '{home}', not in '{layer}'")
    bases = {
        layer: [c for c in names if not c.startswith(ALLOY_PREFIX)]
        for layer, names in comps.items()
        if layer in CORE_LAYERS
    }
    if 'inner_core' not in bases:
        if IRON_SIDES[0] in bases.get('core', []):
            raise ValueError(
                f"a core on {IRON_SIDES[0]} needs an 'inner_core' on {IRON_SIDES[1]}"
            )
        return
    for layer, side in zip(CORE_LAYERS, IRON_SIDES):
        if bases.get(layer) != [side]:
            raise ValueError(
                f"the '{layer}' of a two-layer core needs the {side} base alone, "
                f'got {bases.get(layer)}'
            )


def _check_icb_rule(config_params, core_table=False):
    """An inner core takes its boundary from exactly one of core_liquidus (an iron melting curve
    name, or a callable T_liq(P) [K]) and inner_core_mass_fraction; a one-layer core takes
    neither. ``core_table`` is True when the caller gives the core T as a table
    (``core_temperature_arrays``), which the CMB-anchored adiabat then does not set."""
    liq = config_params.get('core_liquidus') or ''
    frac = config_params.get('inner_core_mass_fraction')
    if callable(liq):  # T_liq(P) [K] of the outer core, from a caller such as PROTEUS
        liq = 'callable'
    elif not isinstance(liq, str) or (liq and liq not in VALID_IRON_MELTING):
        raise ValueError(
            f'core_liquidus must be one of {sorted(VALID_IRON_MELTING)} or empty, got {liq!r}'
        )
    if frac is not None and (
        isinstance(frac, bool) or not isinstance(frac, numbers.Real) or not 0.0 <= frac <= 1.0
    ):
        raise ValueError(f'inner_core_mass_fraction must be a number in [0, 1], got {frac!r}')
    if (config_params.get('layer_eos_config') or {}).get('inner_core'):
        if bool(liq) == (frac is not None):
            raise ValueError(
                'a two-layer core needs exactly one of core_liquidus and '
                'inner_core_mass_fraction'
            )
        if liq and config_params.get('outer_solver') == 'newton':
            raise ValueError(NEWTON_LIQUIDUS)
        cmb = config_params.get('temperature_mode') == 'adiabatic_from_cmb'
        if liq and cmb and not core_table:
            raise ValueError(CMB_LIQUIDUS)
    elif liq or frac is not None:
        raise ValueError('core_liquidus and inner_core_mass_fraction need an inner_core layer')


def band_limit(config_params):
    """Return ``max_band_excess`` in K.

    Parameters
    ----------
    config_params : dict
        Configuration; ``max_band_excess`` defaults to ``MAX_BAND_EXCESS_DEFAULT``.

    Returns
    -------
    float
        The limit.

    Raises
    ------
    ValueError
        If the value is a bool, not a number, not finite, or below 0.
    """
    value = config_params.get('max_band_excess', MAX_BAND_EXCESS_DEFAULT)
    try:
        limit = float('nan') if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        limit = float('nan')
    if not (math.isfinite(limit) and limit >= 0):
        raise ValueError(
            f'max_band_excess must be a finite number >= 0, got {value!r} K. A converged '
            f"mantle node further than this beyond a table's valid temperature band fails "
            f'the solve.'
        )
    return limit


def validate_config(config_params):
    """Validate all configuration parameters for physical and logical consistency.

    Checks parameter types, ranges, and cross-parameter constraints. Raises
    ValueError with a clear message explaining the problem and how to fix it,
    rather than letting the solver produce incorrect results.

    Parameters
    ----------
    config_params : dict
        Configuration parameters from load_zalmoxis_config().

    Raises
    ------
    ValueError
        If any parameter is invalid or parameters are incompatible.
    """
    # ── Planet mass ──────────────────────────────────────────────────
    planet_mass = config_params['planet_mass']
    planet_mass_mearth = planet_mass / earth_mass
    if planet_mass <= 0:
        raise ValueError(
            f'planet_mass must be positive, got {planet_mass_mearth:.4f} M_earth. '
            f'Set planet_mass > 0 in [InputParameter].'
        )

    if planet_mass_mearth < 0.1:
        logger.warning(
            f'planet_mass = {planet_mass_mearth:.4f} M_earth is below the validated '
            f'range (0.1-50 M_earth). Results may be unreliable at very low masses.'
        )
    if planet_mass_mearth > 50:
        logger.warning(
            f'planet_mass = {planet_mass_mearth:.1f} M_earth exceeds the validated '
            f'range (0.1-50 M_earth). PALEOS tables extend to 100 TPa '
            f'(~50 M_earth). Beyond this, EOS extrapolation may be unreliable.'
        )

    # ── Mass fractions ──────────────────────────────────────────────
    cmf = config_params['core_mass_fraction']
    mmf = config_params['mantle_mass_fraction']
    layer_eos_config = config_params['layer_eos_config']
    _check_two_layer_core(layer_eos_config)
    _check_icb_rule(config_params)

    if cmf <= 0 or cmf > 1:
        raise ValueError(
            f'core_mass_fraction must be in (0, 1], got {cmf}. '
            f'A planet requires a nonzero core.'
        )

    if mmf < 0 or mmf >= 1:
        raise ValueError(
            f'mantle_mass_fraction must be in [0, 1), got {mmf}. '
            f'Use 0 for a 2-layer model where the mantle fills the remainder.'
        )

    if cmf + mmf > 1.0:
        raise ValueError(
            f'core_mass_fraction ({cmf}) + mantle_mass_fraction ({mmf}) = {cmf + mmf} > 1.0. '
            f'The sum of mass fractions cannot exceed 1.'
        )

    # 3-layer model requires mantle_mass_fraction > 0
    has_ice = 'ice_layer' in layer_eos_config
    if has_ice and mmf <= 0:
        raise ValueError(
            f'3-layer model (ice_layer = "{layer_eos_config["ice_layer"]}") requires '
            f'mantle_mass_fraction > 0, but got {mmf}. '
            f'Set mantle_mass_fraction > 0 in [AssumptionsAndInitialGuesses], '
            f'or remove ice_layer from [EOS] for a 2-layer model.'
        )

    if not has_ice and mmf > 0:
        raise ValueError(
            f'mantle_mass_fraction = {mmf} > 0 but no ice_layer EOS is set. '
            f'For a 2-layer model, set mantle_mass_fraction = 0 '
            f'(mantle fills the remainder 1 - core_mass_fraction). '
            f'For a 3-layer model, set ice_layer to a valid EOS string.'
        )

    # 3-layer models with H2O ice at high surface temperature
    if has_ice:
        ice_eos = layer_eos_config.get('ice_layer', '')
        ice_has_h2o = 'H2O' in ice_eos
        temperature_mode_raw = config_params['temperature_mode']
        surface_temp_raw = config_params['surface_temperature']
        if ice_has_h2o and temperature_mode_raw != 'isothermal' and surface_temp_raw >= 647:
            ice_frac = 1.0 - cmf - mmf
            raise ValueError(
                f'3-layer model with H2O ice layer at surface_temperature = '
                f'{surface_temp_raw} K >= 647 K (H2O critical point). '
                f'Pure H2O at T >= T_crit is vapor/supercritical at low pressure '
                f'and cannot support a hydrostatic ice shell. '
                f'The solver will diverge to unphysical radii '
                f'(ice fraction = {ice_frac:.1%}). '
                f'Options: (1) use isothermal mode with T_surf < 647 K for '
                f'3-layer models, or (2) represent water as a mixing component '
                f'in the mantle (e.g., mantle = "PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15") '
                f'where the phase-aware suppression handles the vapor phase.'
            )

    # ── Temperature parameters ──────────────────────────────────────
    temperature_mode = config_params['temperature_mode']
    valid_modes = ('isothermal', 'linear', 'prescribed', 'adiabatic', 'adiabatic_from_cmb')
    if temperature_mode not in valid_modes:
        raise ValueError(
            f"Unknown temperature_mode '{temperature_mode}'. Valid options: {valid_modes}."
        )

    # ── Phase-aware volatile partitioning ───────────────────────────
    partition_rule = config_params.get('partition_rule', 'uniform')
    valid_partition_rules = ('uniform', 'strong', 'D_const', 'solubility')
    if partition_rule not in valid_partition_rules:
        raise ValueError(
            f"Unknown partition_rule '{partition_rule}'. "
            f'Valid options: {valid_partition_rules}.'
        )

    surface_temp = config_params['surface_temperature']
    center_temp = config_params['center_temperature']

    adiabatic = temperature_mode in ('adiabatic', 'adiabatic_from_cmb')
    if not (_is_real(surface_temp) and 0 < surface_temp < math.inf) or (
        adiabatic and surface_temp > _T_MAX
    ):
        cap = f' and at most {_T_MAX:g} K in {temperature_mode!r} mode' if adiabatic else ''
        raise ValueError(
            f'surface_temperature must be positive and finite{cap}, got {surface_temp!r}. '
            f'Temperatures must be in Kelvin.'
        )

    if surface_temp > 5000:
        logger.warning(
            f'surface_temperature = {surface_temp} K exceeds the validated range '
            f'(300-5000 K). The PALEOS tables extend to 100,000 K, but the '
            f'adiabatic solver has only been validated up to 5000 K surface temperature.'
        )

    if temperature_mode in ('linear', 'adiabatic', 'adiabatic_from_cmb') and center_temp <= 0:
        raise ValueError(
            f"center_temperature must be positive for '{temperature_mode}' mode, "
            f'got {center_temp} K. Temperatures must be in Kelvin.'
        )

    if temperature_mode == 'adiabatic_from_cmb':
        cmb_temp = config_params.get('cmb_temperature', 0)
        if not (_is_real(cmb_temp) and _T_MIN_CMB <= cmb_temp <= _T_MAX):
            raise ValueError(
                f'cmb_temperature must be positive, from {_T_MIN_CMB:g} to {_T_MAX:g} K, for '
                f"'adiabatic_from_cmb' mode, got {cmb_temp!r}. Set planet.tcmb_init in PROTEUS "
                'config.'
            )

    if temperature_mode == 'linear' and center_temp <= surface_temp:
        logger.warning(
            f'center_temperature ({center_temp} K) <= surface_temperature ({surface_temp} K) '
            f'in linear mode. The temperature gradient will be zero or negative '
            f'(temperature decreases inward). This is physically unusual.'
        )

    # Adiabatic mode requires at least one T-dependent EOS component
    all_components = set()
    for v in layer_eos_config.values():
        if v:
            m = parse_layer_components(v)
            all_components.update(m.components)
    uses_Tdep = bool(all_components & TDEP_EOS_NAMES)

    if temperature_mode in ('adiabatic', 'adiabatic_from_cmb') and not uses_Tdep:
        raise ValueError(
            f"'{temperature_mode}' temperature mode requires at least one T-dependent EOS layer, "
            f'but none found in {layer_eos_config}. '
            f'T-dependent EOS options: {sorted(TDEP_EOS_NAMES)}. '
            f"Use 'isothermal' or 'linear' mode with T-independent EOS."
        )

    # ── Mushy zone factor ───────────────────────────────────────────
    mushy_zone_factor = config_params.get('mushy_zone_factor', 1.0)

    if mushy_zone_factor < 0 or mushy_zone_factor > 1.0:
        raise ValueError(
            f'mushy_zone_factor must be in [0, 1.0], got {mushy_zone_factor}. '
            f'1.0 = no mushy zone (sharp phase boundary). '
            f'< 1.0 = solidus at this fraction of the liquidus temperature.'
        )

    if mushy_zone_factor < 0.7:
        raise ValueError(
            f'mushy_zone_factor = {mushy_zone_factor} is below the minimum of 0.7. '
            f'Values below 0.7 produce unphysically wide mushy zones that can '
            f'cause solver instabilities. Use a value in [0.7, 1.0].'
        )

    # mushy_zone_factor < 1.0 only makes sense with unified PALEOS tables or
    # with PALEOS-2phase/PALEOS-API-2phase materials on the PALEOS-liquidus
    # curve, whose solidus is derived from it. WolfBower2018, RTPress100TPa
    # and 2-phase materials on other curves stay mzf-independent.
    has_mzf_capable_eos = bool(all_components & _PALEOS_UNIFIED_NAMES) or (
        bool(all_components & _PALEOS_2PHASE_NAMES)
        and config_params.get('rock_liquidus') == _PALEOS_LIQUIDUS_ID
    )
    if mushy_zone_factor < 1.0 and not has_mzf_capable_eos:
        raise ValueError(
            f'mushy_zone_factor = {mushy_zone_factor} < 1.0 but no mzf-capable '
            f'EOS is configured. The mushy zone factor only applies to unified '
            f'PALEOS tables ({", ".join(sorted(_PALEOS_UNIFIED_NAMES))}) and to '
            f'PALEOS-2phase/PALEOS-API-2phase materials with '
            f"rock_liquidus = '{_PALEOS_LIQUIDUS_ID}' "
            f'({", ".join(sorted(_PALEOS_2PHASE_NAMES))}). '
            f'For WolfBower2018 or RTPress100TPa, phase routing is controlled '
            f'by the rock_solidus/rock_liquidus melting curves instead.'
        )

    # ── Per-EOS mushy zone factors ──────────────────────────────────
    mushy_zone_factors = config_params.get('mushy_zone_factors', {})
    _eos_to_key = _PALEOS_UNIFIED_TOML_KEYS
    for eos_name, config_key in _eos_to_key.items():
        mzf = mushy_zone_factors.get(eos_name, 1.0)
        if mzf < 0 or mzf > 1.0:
            raise ValueError(
                f'{config_key} must be in [0, 1.0], got {mzf}. '
                f'1.0 = no mushy zone. '
                f'< 1.0 = solidus at this fraction of the liquidus temperature.'
            )
        if mzf < 0.7:
            raise ValueError(
                f'{config_key} = {mzf} is below the minimum of 0.7. '
                f'Values below 0.7 produce unphysically wide mushy zones that can '
                f'cause solver instabilities. Use a value in [0.7, 1.0].'
            )
        if mzf < 1.0 and eos_name not in all_components:
            raise ValueError(
                f'{config_key} = {mzf} < 1.0 but {eos_name} is not configured '
                f'in any layer. Per-material mushy zone overrides only apply '
                f'to materials that are actually used.'
            )

    # ── Condensed-phase suppression ─────────────────────────────────
    condensed_rho_min = config_params.get('condensed_rho_min', CONDENSED_RHO_MIN_DEFAULT)
    condensed_rho_scale = config_params.get('condensed_rho_scale', CONDENSED_RHO_SCALE_DEFAULT)

    if condensed_rho_min <= 0:
        raise ValueError(
            f'condensed_rho_min must be positive, got {condensed_rho_min} kg/m^3. '
            f'This is the sigmoid center for phase-aware mixing suppression. '
            f'Typical value: 300 (near H2O critical density 322 kg/m^3).'
        )

    if condensed_rho_scale <= 0:
        raise ValueError(
            f'condensed_rho_scale must be positive, got {condensed_rho_scale} kg/m^3. '
            f'This is the sigmoid width for phase-aware mixing suppression. '
            f'Typical value: 50 kg/m^3.'
        )

    binodal_T_scale = config_params.get('binodal_T_scale', BINODAL_T_SCALE_DEFAULT)
    if binodal_T_scale <= 0:
        raise ValueError(
            f'binodal_T_scale must be positive, got {binodal_T_scale} K. '
            f'This is the sigmoid width for H2 miscibility suppression. '
            f'Typical value: 50 K.'
        )

    band_limit(config_params)

    # ── Numerical parameters ────────────────────────────────────────
    num_layers = config_params['num_layers']
    if num_layers < 10:
        raise ValueError(
            f'num_layers must be >= 10, got {num_layers}. '
            f'Fewer than 10 radial grid points cannot resolve the structure.'
        )

    if num_layers > 10000:
        raise ValueError(
            f'num_layers = {num_layers} is excessively large. '
            f'Values above 10000 cause very slow convergence with no accuracy gain. '
            f'Typical values: 100-500.'
        )

    # ── Numerical solver params (optional, validated only if provided) ──
    # These parameters have mass-adaptive defaults inside solver._solve().
    # When provided explicitly, validate that they are physically sensible.

    if 'adaptive_radial_fraction' in config_params:
        arf = config_params['adaptive_radial_fraction']
        if arf <= 0 or arf >= 1:
            raise ValueError(
                f'adaptive_radial_fraction must be in (0, 1), got {arf}. '
                f'Typical value: 0.98. This fraction of the radial domain uses '
                f'adaptive ODE stepping; the remainder uses fixed steps.'
            )

    for param in (
        'tolerance_outer',
        'tolerance_inner',
        'relative_tolerance',
        'absolute_tolerance',
    ):
        if param in config_params:
            val = config_params[param]
            if val <= 0:
                raise ValueError(f'{param} must be positive, got {val}.')

    for param in ('max_iterations_outer', 'max_iterations_inner', 'max_iterations_pressure'):
        if param in config_params:
            val = config_params[param]
            if val < 1:
                raise ValueError(f'{param} must be >= 1, got {val}.')

    if 'maximum_step' in config_params:
        maximum_step = config_params['maximum_step']
        if maximum_step <= 0:
            raise ValueError(
                f'maximum_step must be positive, got {maximum_step} m. '
                f'This is the max radial step size for the ODE integrator.'
            )

    # ── Pressure solver ─────────────────────────────────────────────
    target_sp = config_params['target_surface_pressure']
    if target_sp <= 0:
        raise ValueError(
            f'target_surface_pressure must be > 0, got {target_sp} Pa: with 0 every '
            f'stop in the structure integration is a pressure root. '
            f'Default is 101325 Pa (1 atm).'
        )

    if 'pressure_tolerance' in config_params:
        ptol = config_params['pressure_tolerance']
        if ptol <= 0:
            raise ValueError(f'pressure_tolerance must be positive, got {ptol} Pa.')

    if 'max_center_pressure_guess' in config_params:
        max_pcg = config_params['max_center_pressure_guess']
        if max_pcg <= 0:
            raise ValueError(f'max_center_pressure_guess must be positive, got {max_pcg} Pa.')

    # ── EOS-specific cross-checks ───────────────────────────────────
    # Melting curves only needed for EOS that use external phase routing
    needs_mc = bool(all_components & _NEEDS_MELTING_CURVES)
    if needs_mc:
        rock_solidus = config_params.get('rock_solidus', '')
        rock_liquidus = config_params.get('rock_liquidus', '')
        if not rock_solidus or not rock_liquidus:
            raise ValueError(
                'The configured EOS requires melting curves for phase routing, '
                'but rock_solidus or rock_liquidus is empty. '
                "Set both in [EOS]. Example: rock_solidus = 'Monteux16-solidus', "
                "rock_liquidus = 'Monteux16-liquidus-A-chondritic'."
            )

    # ── Multi-material mixing checks ────────────────────────────────
    for layer, eos_str in layer_eos_config.items():
        mixture = parse_layer_components(eos_str)

        # Fraction validation
        if len(mixture.components) > 1:
            for i, frac in enumerate(mixture.fractions):
                if frac < 0:
                    raise ValueError(
                        f'Negative mass fraction {frac} for component '
                        f"'{mixture.components[i]}' in layer '{layer}'."
                    )
            total = sum(mixture.fractions)
            if abs(total - 1.0) > 1e-4:
                raise ValueError(
                    f"Mass fractions in layer '{layer}' sum to {total:.6f}, "
                    f'not 1.0. Components: {mixture.components}, '
                    f'fractions: {mixture.fractions}.'
                )

        # Warn about mixing T-dependent and T-independent EOS
        tdep_comps_in_layer = [c for c in mixture.components if c in TDEP_EOS_NAMES]
        tindep_comps = [c for c in mixture.components if c not in TDEP_EOS_NAMES]
        if tdep_comps_in_layer and tindep_comps:
            # Only warn for non-Analytic T-independent components
            tindep_tabulated = [
                c
                for c in tindep_comps
                if not c.startswith(('Analytic:', 'Vinet:', ALLOY_PREFIX))
            ]
            if tindep_tabulated:
                logger.warning(
                    f"Layer '{layer}' mixes T-dependent EOS "
                    f'({tdep_comps_in_layer}) with T-independent EOS '
                    f'({tindep_tabulated}). The T-independent components '
                    f'will use a fixed 300 K internally, which may be '
                    f'inconsistent with the adiabatic temperature profile.'
                )

    # ── EOS-layer compatibility ─────────────────────────────────────
    # Core should use iron-type EOS
    core_eos = layer_eos_config.get('core', '')
    core_mix = parse_layer_components(core_eos) if core_eos else None
    if core_mix:
        iron_keywords = {'iron', 'Fe'}
        for comp in core_mix.components:
            comp_material = comp.split(':')[-1] if ':' in comp else comp
            if not any(kw in comp_material for kw in iron_keywords):
                if not comp.startswith(('Analytic:', 'Vinet:', ALLOY_PREFIX)):
                    logger.warning(
                        f"Core EOS component '{comp}' does not appear to be "
                        f'an iron EOS. Core is typically iron (Fe). '
                        f'Proceeding anyway.'
                    )

    # H2O mixing fraction checks
    for layer in ('mantle', 'core'):
        eos_str = layer_eos_config.get(layer, '')
        if not eos_str:
            continue
        mix = parse_layer_components(eos_str)
        h2o_in_layer = any('H2O' in c for c in mix.components)
        if not h2o_in_layer:
            continue
        h2o_frac = sum(f for c, f in zip(mix.components, mix.fractions) if 'H2O' in c)
        if h2o_frac > 0.30:
            logger.warning(
                f"Layer '{layer}' has {h2o_frac * 100:.0f}% H2O, which exceeds "
                f'the validated range (0-30%). The solver has been tested up to '
                f'30% H2O by mass. Higher fractions may converge but are not '
                f'validated. Consider using a 3-layer model with a separate '
                f'ice layer for water-dominated compositions.'
            )

    # ── H2O-dominated mantle at low temperature ─────────────────────
    # H2O is vapor/supercritical at surface pressure when T > 647 K,
    # and the volume-additive mixing model cannot handle an all-vapor
    # mantle. Reject H2O-dominated mantles at adiabatic T_surf where
    # the solver will diverge.
    for layer in ('mantle',):
        eos_str = layer_eos_config.get(layer, '')
        if not eos_str:
            continue
        mix = parse_layer_components(eos_str)
        h2o_frac = sum(f for c, f in zip(mix.components, mix.fractions) if 'H2O' in c)
        has_silicate = any(c in _SILICATE_EOS_NAMES for c in mix.components)
        if h2o_frac > 0.5 and not has_silicate and temperature_mode != 'isothermal':
            raise ValueError(
                f'Mantle is {h2o_frac * 100:.0f}% H2O with no silicate component. '
                f'At adiabatic/linear temperatures, H2O is vapor at surface '
                f'pressure and cannot support hydrostatic structure in the '
                f'volume-additive mixing model. Options: (1) add a silicate '
                f'component (e.g., "PALEOS:MgSiO3:0.50+PALEOS:H2O:0.50"), '
                f'(2) use a 3-layer model with a separate ice layer, or '
                f'(3) use isothermal mode with T < 647 K.'
            )

    # ── Pure Chabrier:H mantle (no condensed anchor) ────────────────
    for layer in ('mantle',):
        eos_str = layer_eos_config.get(layer, '')
        if not eos_str:
            continue
        mix = parse_layer_components(eos_str)
        if mix.is_single() and mix.components[0] == 'Chabrier:H':
            raise ValueError(
                'Pure Chabrier:H mantle is not supported. H2 is a gas at '
                'surface pressure and cannot form a condensed layer on its '
                'own. Use H2 as a mixing component in a silicate mantle, '
                'e.g., mantle = "PALEOS:MgSiO3:0.97+Chabrier:H:0.03".'
            )

    # ── H2 fraction warnings ───────────────────────────────────────
    for layer in ('mantle',):
        eos_str = layer_eos_config.get(layer, '')
        if not eos_str:
            continue
        mix = parse_layer_components(eos_str)
        h2_frac = sum(f for c, f in zip(mix.components, mix.fractions) if c == 'Chabrier:H')
        if h2_frac > 0.20:
            logger.warning(
                f"Layer '{layer}' has {h2_frac * 100:.0f}% H2 by mass. "
                f'The solver has been validated up to 20% H2. Higher '
                f'fractions may converge but are outside the tested range.'
            )

    # ── DEBUG profile dump folder ──────────────────────────────────
    if 'debug_profile_dir' in config_params:
        folder = config_params['debug_profile_dir']
        if not isinstance(folder, str | os.PathLike):
            raise ValueError(f'debug_profile_dir must be a folder path, got {folder!r}.')
        if not os.fspath(folder) or (not isinstance(folder, str) and os.fspath(folder) == '.'):
            raise ValueError('debug_profile_dir must not be empty; leave it out for no dump.')
        if not os.path.isdir(folder):
            raise ValueError(
                f'debug_profile_dir {os.fspath(folder)!r} is not an existing folder.'
            )
    if 'output_dir' in config_params:
        _check_folder('output_dir', config_params['output_dir'])


def _check_folder(key, folder):
    """Raise ValueError unless ``folder`` names an existing, writable folder (str or PathLike)."""
    if not isinstance(folder, str | os.PathLike):
        raise ValueError(f'{key} must be a folder path, got {folder!r}.')
    if not os.fspath(folder) or (not isinstance(folder, str) and os.fspath(folder) == '.'):
        raise ValueError(f'{key} must not be empty; leave it out for the default folder.')
    if not os.path.isdir(folder):
        raise ValueError(f'{key} {os.fspath(folder)!r} is not an existing folder.')
    if not os.access(folder, os.W_OK | os.X_OK):  # a new file needs write and search
        raise ValueError(f'{key} {os.fspath(folder)!r} is not writable.')


def choose_config_file(temp_config_path=None):
    """
    Function to choose the configuration file to run the main function.

    Info
    -----
    The function will first check if a temporary configuration file is provided.
    If not, it will check if the -c flag is provided in the command line arguments.
    If the -c flag is provided, the function will read the configuration file path from the next argument.
    If no temporary configuration file or -c flag is provided, the function will read the default configuration file.

    Parameters
    ----------
    temp_config_path : str, optional
        Path to a temporary configuration file. If provided, this file will be used instead of the default or -c specified config.

    Returns
    -------
    dict
        The loaded configuration parameters from the chosen config file.
    """

    # Load the configuration file either from terminal (-c flag) or default path
    if temp_config_path:
        try:
            config = toml.load(temp_config_path)
            logger.info(f'Reading temporary config file from: {temp_config_path}')
        except FileNotFoundError:
            logger.error(f'Error: Temporary config file not found at {temp_config_path}')
            sys.exit(1)
    elif '-c' in sys.argv:
        index = sys.argv.index('-c')
        try:
            config_file_path = sys.argv[index + 1]
            config = toml.load(config_file_path)
            logger.info(f'Reading config file from: {config_file_path}')
        except IndexError:
            logger.error('Error: -c flag provided but no config file path specified.')
            sys.exit(1)  # Exit with error code
        except FileNotFoundError:
            logger.error(f'Error: Config file not found at {config_file_path}')
            sys.exit(1)
    else:
        config_default_path = os.path.join(get_zalmoxis_root(), 'input', 'default.toml')
        try:
            config = toml.load(config_default_path)
            logger.info(f'Reading default config file from {config_default_path}')
        except FileNotFoundError:
            logger.info(f'Error: Default config file not found at {config_default_path}')
            sys.exit(1)

    return config


def load_zalmoxis_config(temp_config_path=None):
    """Load and return configuration parameters for the Zalmoxis model.

    Returns
    -------
    dict
        All relevant configuration parameters.
    """
    config = choose_config_file(temp_config_path)

    # Parse per-layer EOS config (supports both new and legacy formats)
    layer_eos_config = parse_eos_config(config['EOS'])
    validate_layer_eos(layer_eos_config)

    # Melting curve config (defaults for backward compat with old TOML files)
    eos_section = config['EOS']
    rock_solidus = eos_section.get('rock_solidus', 'Stixrude14-solidus')
    rock_liquidus = eos_section.get('rock_liquidus', 'Stixrude14-liquidus')
    mushy_zone_factor = eos_section.get('mushy_zone_factor', 1.0)
    condensed_rho_min = eos_section.get('condensed_rho_min', CONDENSED_RHO_MIN_DEFAULT)
    condensed_rho_scale = eos_section.get('condensed_rho_scale', CONDENSED_RHO_SCALE_DEFAULT)
    binodal_T_scale = eos_section.get('binodal_T_scale', BINODAL_T_SCALE_DEFAULT)
    partition_rule = eos_section.get('partition_rule', 'uniform')
    max_band_excess = eos_section.get('max_band_excess', MAX_BAND_EXCESS_DEFAULT)

    # Build per-EOS mushy_zone_factors dict. Only include materials that are
    # actually configured in a layer; unused materials default to 1.0 so that
    # a global mushy_zone_factor < 1.0 does not trigger the validation check
    # for materials absent from the model.
    _configured_eos = set()
    for v in layer_eos_config.values():
        if v:
            _configured_eos.update(parse_layer_components(v).components)
    mushy_zone_factors = {}
    for paleos_name, toml_key in _PALEOS_UNIFIED_TOML_KEYS.items():
        if paleos_name in _configured_eos:
            # Material is in use: apply per-material override or global default
            mushy_zone_factors[paleos_name] = eos_section.get(toml_key, mushy_zone_factor)
        else:
            # Material not in use: default to 1.0 (no mushy zone)
            mushy_zone_factors[paleos_name] = eos_section.get(toml_key, 1.0)

    config_params = {
        'planet_mass': config['InputParameter']['planet_mass'] * earth_mass,
        'core_mass_fraction': config['AssumptionsAndInitialGuesses']['core_mass_fraction'],
        'mantle_mass_fraction': config['AssumptionsAndInitialGuesses']['mantle_mass_fraction'],
        'temperature_mode': config['AssumptionsAndInitialGuesses']['temperature_mode'],
        'surface_temperature': config['AssumptionsAndInitialGuesses']['surface_temperature'],
        'center_temperature': config['AssumptionsAndInitialGuesses']['center_temperature'],
        'temp_profile_file': config['AssumptionsAndInitialGuesses']['temperature_profile_file'],
        'layer_eos_config': layer_eos_config,
        'rock_solidus': rock_solidus,
        'rock_liquidus': rock_liquidus,
        'core_liquidus': eos_section.get('core_liquidus', ''),
        'inner_core_mass_fraction': config['AssumptionsAndInitialGuesses'].get(
            'inner_core_mass_fraction'
        ),
        'mushy_zone_factor': mushy_zone_factor,
        'mushy_zone_factors': mushy_zone_factors,
        'condensed_rho_min': condensed_rho_min,
        'condensed_rho_scale': condensed_rho_scale,
        'binodal_T_scale': binodal_T_scale,
        'partition_rule': partition_rule,
        'max_band_excess': max_band_excess,
        'num_layers': config['Calculations']['num_layers'],
        'target_surface_pressure': config.get('PressureAdjustment', {}).get(
            'target_surface_pressure',
            101325,
        ),
        'data_output_enabled': config['Output'].get('data_enabled', True),
        'plotting_enabled': config['Output'].get('plots_enabled', False),
    }
    if 'output_dir' in config['Output']:
        config_params['output_dir'] = config['Output']['output_dir']

    # Numerical solver params are optional in the TOML. If present, include
    # them so they override the mass-adaptive defaults in solver._solve().
    _iter = config.get('IterativeProcess', {})
    _pres = config.get('PressureAdjustment', {})
    _optional_iter_keys = [
        'max_iterations_outer',
        'tolerance_outer',
        'max_iterations_inner',
        'tolerance_inner',
        'relative_tolerance',
        'absolute_tolerance',
        'maximum_step',
        'adaptive_radial_fraction',
        'max_center_pressure_guess',
        'outer_solver',
        'wall_timeout',
    ]
    for key in _optional_iter_keys:
        if key in _iter:
            config_params[key] = _iter[key]
    _optional_pres_keys = ['pressure_tolerance', 'max_iterations_pressure']
    for key in _optional_pres_keys:
        if key in _pres:
            config_params[key] = _pres[key]

    if 'debug_profile_dir' in config['Output']:
        config_params['debug_profile_dir'] = config['Output']['debug_profile_dir']

    # Validate all parameters for physical and logical consistency
    validate_config(config_params)

    return config_params


def load_material_dictionaries():
    """Load and return the material properties dictionaries.

    Returns
    -------
    dict
        EOS registry keyed by EOS identifier string (e.g.
        ``"Seager2007:iron"``, ``"PALEOS:MgSiO3"``).
    """
    return dict(EOS_REGISTRY)


# EOS names that need external melting curves for solid/liquid phase routing.
# Unified PALEOS tables do not need external melting curves (phase boundary
# is extracted from the table's phase column).
_NEEDS_MELTING_CURVES = {
    'WolfBower2018:MgSiO3',
    'RTPress100TPa:MgSiO3',
} | _PALEOS_2PHASE_NAMES

# Melting-curve identifier whose solidus is derived as mushy_zone_factor times
# the liquidus, as in the coupled PROTEUS solver (see
# load_zalmoxis_solidus_liquidus_functions in proteus.interior_struct.zalmoxis).
# PALEOS 2-phase materials honor mushy_zone_factor only on this curve;
# WolfBower2018/RTPress100TPa keep the configured curves and ignore it.
_PALEOS_LIQUIDUS_ID = 'PALEOS-liquidus'


def load_solidus_liquidus_functions(
    layer_eos_config,
    solidus_id='Stixrude14-solidus',
    liquidus_id='Stixrude14-liquidus',
    mushy_zone_factor=1.0,
):
    """Load solidus and liquidus functions if any layer uses an EOS that needs them.

    Unified PALEOS tables (PALEOS:iron, PALEOS:MgSiO3, PALEOS:H2O) are
    T-dependent but derive their phase boundary from the table itself, so
    they do not need external melting curves.

    PALEOS-2phase and PALEOS-API-2phase materials honor
    ``mushy_zone_factor`` only when ``liquidus_id`` is ``'PALEOS-liquidus'``:
    the solidus is then derived as ``T_sol = T_liq * mushy_zone_factor`` and
    ``solidus_id`` is ignored. This is the derivation the coupled PROTEUS
    solver uses for the same materials. With any other ``liquidus_id`` the
    configured curves are used as-is and ``mushy_zone_factor`` has no effect,
    as for WolfBower2018 and RTPress100TPa.

    Parameters
    ----------
    layer_eos_config : dict
        Per-layer EOS config.
    solidus_id : str
        Solidus melting curve identifier. Ignored when the liquidus is
        ``'PALEOS-liquidus'`` and a PALEOS 2-phase material is configured.
    liquidus_id : str
        Liquidus melting curve identifier.
    mushy_zone_factor : float
        Solidus-to-liquidus temperature ratio, in [0.7, 1.0]. Used only for
        PALEOS 2-phase materials with ``liquidus_id='PALEOS-liquidus'``.

    Returns
    -------
    tuple or None
        (solidus_func, liquidus_func) if needed, else None.

    Raises
    ------
    ValueError
        When ``mantle_melting_curve`` is not ``'paleos'`` and the layers or ``liquidus_id`` do
        not use it, or the selected tables do not fit it
        (:func:`zalmoxis.eos.mantle_melting_curve.check_mantle_melting_curve`).
    """
    check_mantle_melting_curve()
    all_comps, rock = set(), set()
    for layer, v in layer_eos_config.items():
        if v:
            m = parse_layer_components(v)
            all_comps.update(m.components)
            if layer == 'mantle':
                rock = {c for c in m.components if 'MgSiO3' in c}
    on_curve = rock and rock <= _PALEOS_2PHASE_NAMES and liquidus_id == _PALEOS_LIQUIDUS_ID
    if get_mantle_melting_curve() != 'paleos' and not on_curve:
        raise ValueError(
            f"mantle_melting_curve = '{get_mantle_melting_curve()}' needs a mantle of the 2-phase "
            f"PALEOS tables ('PALEOS-2phase:MgSiO3') with rock_liquidus = '{_PALEOS_LIQUIDUS_ID}', "
            f'not the layers {layer_eos_config} with rock_liquidus = {liquidus_id!r}'
        )
    if all_comps & _PALEOS_2PHASE_NAMES and liquidus_id == _PALEOS_LIQUIDUS_ID:
        if solidus_id != 'Stixrude14-solidus':
            logger.warning(
                'rock_solidus=%r is not used for a PALEOS 2-phase mantle with '
                "rock_liquidus='PALEOS-liquidus': the solidus is derived as "
                'mushy_zone_factor * liquidus (mushy_zone_factor=%.3g).',
                solidus_id,
                mushy_zone_factor,
            )
        _, liquidus_func = get_solidus_liquidus_functions(liquidus_id=_PALEOS_LIQUIDUS_ID)
        solidus_func = derive_solidus_from_liquidus(liquidus_func, mushy_zone_factor)
        return (solidus_func, liquidus_func)
    if all_comps & _NEEDS_MELTING_CURVES:
        solidus_func, liquidus_func = get_solidus_liquidus_functions(solidus_id, liquidus_id)
        return (solidus_func, liquidus_func)
    return None
