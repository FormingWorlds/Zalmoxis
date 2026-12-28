# Configuration file

!!! info "Standalone vs PROTEUS-coupled mode"
    This page documents the TOML schema used by **standalone** Zalmoxis (`python -m zalmoxis`).
    Inside the PROTEUS framework, none of the sections below (`[InputParameter]`, `[AssumptionsAndInitialGuesses]`, `[EOS]`, `[Calculations]`, `[IterativeProcess]`, `[PressureAdjustment]`, `[Output]`) are read.
    PROTEUS configures Zalmoxis through its own `[interior_struct]` and `[interior_struct.zalmoxis]` blocks; see [Coupling to PROTEUS](proteus_coupling.md).
    The EOS-identifier table below (`PALEOS:iron`, `WolfBower2018:MgSiO3`, etc.) is still authoritative for both modes; only the surrounding TOML scaffolding differs.

Zalmoxis uses [TOML](https://toml.io/en/) to structure its configuration file. The default is `default.toml` in the `input/` directory.

The configuration file defines all parameters needed to run the planetary interior structure model: planet properties, equation of state (EOS) selection for each structural layer, numerical solver settings, and output options. The sections below document each parameter.

## Configuration sections

### `InputParameter`

Defines the basic input for the planetary model.

| Parameter | Type | Unit | Validated range | Description |
|---|---|---|---|---|
| `planet_mass` | float | Earth masses | 0.1 to 50 | Total planet mass ($M_\oplus = 5.972 \times 10^{24}$ kg). The solver has been validated across this range with all EOS options. PALEOS tables extend to 100 TPa, which corresponds to ~50 $M_\oplus$ central pressure. Masses outside this range produce a warning. |

### `AssumptionsAndInitialGuesses`

Initial guesses and assumptions for the planetary structure.

| Parameter | Type | Unit | Validated range | Description |
|---|---|---|---|---|
| `core_mass_fraction` | float | -- | 0.01 to 0.999 | Core mass as a fraction of total mass. Also used in the Noack & Lasbleis (2020)[^cite-noack2020] scaling relation for the initial radius guess. Earth: ~0.325. Extreme values (pure iron at 0.999, pure rock at 0.01) converge. |
| `mantle_mass_fraction` | float | -- | 0 to 0.99 | Mantle mass as a fraction of total mass. Set to 0 for a 2-layer model where the mantle fills the remainder (1 - `core_mass_fraction`). Must be > 0 when using a 3-layer model with an ice layer. |
| `temperature_mode` | string | -- | -- | Temperature profile type. One of: `"isothermal"`, `"linear"`, `"prescribed"`, `"adiabatic"`. See [Temperature profiles](#temperature-profiles). A fifth mode, `"adiabatic_from_cmb"`, anchors the adiabat at the CMB; PROTEUS sets it and passes `cmb_temperature` in the configuration dict, because a TOML file cannot set `cmb_temperature`. The config check refuses a `cmb_temperature` outside 100 to 100000 K. |
| `surface_temperature` | float | K | 300 to 5000 | Surface temperature. Used when `temperature_mode` is `"isothermal"`, `"linear"` or `"adiabatic"`, and in `"adiabatic_from_cmb"` as the temperature of the core nodes. Validated across 300-5000 K for all compositions. Values above 5000 K produce a warning. The config check refuses a value that is not a positive, finite number (a TOML `true` included) in every mode, and a value above 100000 K in the modes `"adiabatic"` and `"adiabatic_from_cmb"`. |
| `center_temperature` | float | K | -- | Central temperature. Used when `temperature_mode` is `"linear"` or `"adiabatic"` (initial guess). The adiabat solver determines the actual center temperature self-consistently. |
| `temperature_profile_file` | string | -- | -- | Filename (relative to `input/`) containing a prescribed radial temperature profile. Used when `temperature_mode` is `"prescribed"`. |
| `inner_core_mass_fraction` | float | -- | 0 to 1 | Inner-core mass over core mass of a two-layer core (`inner_core` set). Exclusive with `core_liquidus`: a two-layer core takes exactly one of the 2, a one-layer core neither. A value that is not a number in $[0, 1]$ is refused. Unset by default. See [two-layer core](../Explanations/mixing.md#two-layer-core). |

#### Temperature profiles

Temperature profiles are only relevant when using a temperature-dependent EOS (i.e., `WolfBower2018:MgSiO3`, `RTPress100TPa:MgSiO3`, `PALEOS-2phase:MgSiO3`, `PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`, or `Chabrier:H`). For all other EOS choices, a fixed 300 K is assumed internally and these parameters are ignored.

- **`"isothermal"`**: Constant temperature equal to `surface_temperature` at all radii.
- **`"linear"`**: Linear interpolation from `center_temperature` at $r = 0$ to `surface_temperature` at $r = R$.
- **`"prescribed"`**: Reads a temperature profile from `temperature_profile_file`. The file must contain one temperature value per line (in K), ordered from center to surface, with the same number of entries as `num_layers`.
- **`"adiabatic"`**: Computes the adiabatic temperature profile by integrating adiabatic gradients from the EOS, starting at `surface_temperature` and integrating inward. The initial guess is a linear profile between `surface_temperature` and `center_temperature`. Once a pass on this linear profile meets the mass within `max(tolerance_outer, 1e-3)`, the solve blends the temperature to the adiabat in 4 steps of 0.25, one per outer pass, and it accepts only a result on the full adiabat (blend 1); with `outer_solver = "newton"` the Newton root on the linear profile seeds this blend. **Requires at least one T-dependent EOS layer.** For `WolfBower2018` and `RTPress100TPa`, pre-tabulated $(dT/dP)_S$ gradient files are used. For `PALEOS-2phase`, the dimensionless adiabatic gradient $\nabla_{\mathrm{ad}}$ is read from separate solid/liquid tables and converted via $dT/dP = \nabla_{\mathrm{ad}} \cdot T/P$, with phase-aware weighting using the configured solidus and liquidus curves. For unified PALEOS tables (`PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`), $\nabla_{\mathrm{ad}}$ is read directly from the single table (all stable phases included), and no external melting curves are needed. The adiabat is parameterized as $T(P)$ internally, so the bracket search of the Brent pressure solver stays thermodynamically consistent. For T-independent EOS layers (e.g., `Seager2007:iron` core), temperature is held constant (isothermal) through that layer. With `PALEOS:iron`, the core follows its own adiabat.
- **`"adiabatic_from_cmb"`** (PROTEUS only): anchors the adiabat at `cmb_temperature` at the first mantle node and integrates outward; the core nodes keep `surface_temperature`. See [How the adiabat is integrated](../Explanations/adiabat_integration.md).

---

### `EOS`

Specifies the equation of state for each structural layer. Each layer is configured independently using a `"<source>:<composition>"` string.

```toml
[EOS]
core      = "Seager2007:iron"
mantle    = "WolfBower2018:MgSiO3"
ice_layer = ""  # Empty string = 2-layer model
```

**Fields:**

| Field | Required | Description |
|---|---|---|
| `core` | Yes | EOS for the innermost layer (iron core). |
| `mantle` | Yes | EOS for the mantle layer. |
| `ice_layer` | No | EOS for an outer volatile layer. If empty or omitted, the model uses a 2-layer structure (core + mantle). If set, the model uses a 3-layer structure and `mantle_mass_fraction` must be > 0 in `[AssumptionsAndInitialGuesses]`. In an adiabatic temperature mode the adiabat is cut at the mantle and ice boundary. Above the boundary the ice layer follows its own adiabatic gradient; with an EOS without temperature dependence, such as `Seager2007:H2O`, it holds one temperature ([layer boundaries inside a node segment](../Explanations/adiabat_integration.md#layer-boundaries-inside-a-node-segment)). |
| `inner_core` | No | EOS of the inner core of a two-layer core, on `PALEOS-API-2phase:iron-solid` with optional `CoreAlloy` components. If set, `core` is the outer core, with `PALEOS-API-2phase:iron-liquid` as its only iron base, in any order of the components. A liquid side in a core without an inner core, a layer on the wrong side or a component other than the iron side and `CoreAlloy` elements is refused with a `ValueError`, from the TOML loader, `validate_config` and `main`. On the solid side, `CoreAlloy` elements give one warning per process, and `CoreAlloy:H-Luo` is refused ([limits](../Explanations/mixing.md#limits)). The JAX structure path refuses an `inner_core` layer; a two-layer core is solved on the numpy path. Empty by default: a one-layer core. See [two-layer core](../Explanations/mixing.md#two-layer-core). |
| `core_liquidus` | No | Iron melting curve that sets the inner-core boundary of a two-layer core where the liquid of the outer core reaches it (on an adiabat, the outer-core adiabat continued below the ICB with the liquid side; on a given profile, the profile): `"Anzellini13-iron"` or `"Sinmyo19-iron"`. A caller can set a callable `T_liq(P)` \[K\] instead. Exclusive with `inner_core_mass_fraction`; needs `outer_solver = "picard"`, the Zalmoxis default (PROTEUS defaults to newton). A Newton probe solves 1 outer pass, with no profile of a previous pass, so `outer_solver = "newton"` is refused, also when a caller skips `validate_config`; a Newton solve takes `inner_core_mass_fraction` only. `temperature_mode = "adiabatic_from_cmb"` is refused too: it carries the surface temperature through the core, so the liquidus rule would read the surface temperature as the core temperature. `main` accepts it when a caller passes a [core temperature table](../Explanations/proteus_coupling.md#core-temperature-from-the-caller), since the table then sets the core temperature; `validate_config` does not see the table and refuses it. A named curve with `CoreAlloy` elements in the outer core gives a warning ([composition](../Explanations/mixing.md#composition)). A temperature or a liquidus that is not finite on a core node is refused with a `ValueError`. Empty by default. |

#### Naming convention

All EOS identifiers follow the format `<source>:<composition>`, where:

- **`<source>`** identifies the data source or method: `Seager2007` (tabulated), `WolfBower2018` (tabulated, temperature-dependent), `RTPress100TPa` (extended T-dependent melt table), `PALEOS-2phase` (T-dependent with separate solid/liquid tables), `PALEOS` (unified T-dependent table with all stable phases), or `Analytic` (closed-form fit, no data files needed).
- **`<composition>`** identifies the material: `iron`, `MgSiO3`, `MgFeSiO3`, `H2O`, `graphite`, `SiC`.

#### Multi-material mixing

A single layer can contain multiple materials mixed by volume additivity. Use `+` to combine materials with mass fractions:

```toml
mantle = "PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15"
```

Rules:

- Components are separated by `+`.
- Each component uses the format `<source>:<composition>:<mass_fraction>`.
- If the fraction is omitted (single-material backward compat), it defaults to 1.0.
- Mass fractions must sum to 1.0 (automatically normalized if not). A fraction that is not finite, or a component listed twice in a layer, raises `ValueError`.
- Any EOS type can be mixed with any other (tabulated + analytic, T-dependent + T-independent).
- Density is computed via a **phase-aware suppressed harmonic mean**: each component is weighted by a smooth sigmoid function of its density before entering the harmonic mean. This prevents non-condensed volatiles (vapor, supercritical gas) from dominating the mixture. See the [mixing documentation](../Explanations/mixing.md) for the physics.
- [Hydrogen dissolved in the mantle](../Explanations/mixing.md#hydrogen-dissolved-in-the-mantle) has no such weight: it counts with its full mass fraction. This is the H$_2$ of a volatile profile, which `"strong"` makes from the EOS string ([partition rule](#volatile-partition-rule)); with `"uniform"`, H$_2$ keeps the weight.
- For mixtures where all components are well above the sigmoid center (iron at $\rho > 7000$, MgSiO$_3$ at $\rho > 2500$ kg/m$^3$), the suppression is negligible and the result is identical to the standard harmonic mean.
- For adiabatic mode, $\nabla_{\mathrm{ad}}$ uses the fractions of the EOS string with the sigmoid weights, also for dissolved H$_2$.
- Mixing fractions can be updated at runtime by PROTEUS/CALLIOPE without re-parsing the config.

!!! warning "Mixing T-dependent with T-independent EOS"
    Mixing a T-dependent EOS (e.g., `PALEOS:MgSiO3`) with a T-independent EOS (e.g., `Seager2007:H2O`) in the same layer is allowed but physically inconsistent: the T-independent component uses a fixed 300 K internally while the T-dependent component uses the adiabatic temperature. A warning is logged when this occurs.

!!! note "Phase-aware suppression of non-condensed volatiles"
    At high surface temperatures ($T_\mathrm{surf} > 2000$ K), H$_2$O in the mantle may be in vapor or low-density supercritical phase near the surface. The phase-aware suppression automatically excludes these low-density states from the structural density calculation, preventing unphysically inflated radii. The suppression is controlled by `condensed_rho_min` and `condensed_rho_scale` (see [Phase-aware mixing parameters](#phase-aware-mixing-parameters-multi-material-only) below).

#### Available EOS options

| EOS string | Source | Composition | Temperature | Data files required | Notes |
|---|---|---|---|---|---|
| `Seager2007:iron` | Seager et al. (2007)[^cite-seager2007] | Fe (epsilon phase) | Fixed 300 K | Yes | Vinet EOS + Thomas-Fermi-Dirac (TFD), tabulated $\rho(P)$. |
| `Seager2007:MgSiO3` | Seager et al. (2007)[^cite-seager2007] | MgSiO3 perovskite | Fixed 300 K | Yes | 4th-order Birch-Murnaghan + DFT, tabulated $\rho(P)$. |
| `Seager2007:H2O` | Seager et al. (2007)[^cite-seager2007] | Water ice (phases VII, VIII, X) | Fixed 300 K | Yes | Experimental + DFT, tabulated $\rho(P)$. |
| `WolfBower2018:MgSiO3` | Wolf & Bower (2018)[^cite-wolf2018] | MgSiO3 (melt + solid) | T-dependent | Yes | RTpress EOS with phase-aware melting (solid EOS derived from Mosenfelder et al. (2009)[^cite-mosenfelder2009]). **Limited to $\leq 7\,M_\oplus$** (table max ~1 TPa; out-of-bounds pressures clamped; $T$ outside 0 to 16500 K raises an error; beyond the valid $T$ band of a pressure the band-edge density, see EOS physics). Requires `temperature_mode` configuration. Uses the solidus and liquidus curves of Monteux et al. (2016)[^cite-monteux2016]. |
| `RTPress100TPa:MgSiO3` | Extended RTpress melt table | MgSiO3 (melt + solid) | T-dependent | Yes | Extended melt EOS to 100 TPa ($P$: $10^3$ to $10^{14}$ Pa, $T$: 400 to 50000 K). Solid phase uses the solid table of `WolfBower2018:MgSiO3`, derived from Mosenfelder et al. (2009)[^cite-mosenfelder2009] (clamped at 1 TPa, band-edge fill as for `WolfBower2018:MgSiO3`). **Limited to $\leq 50\,M_\oplus$**. Requires `temperature_mode` configuration. |
| `PALEOS-2phase:MgSiO3` | PALEOS (Zenodo 25242964, v2.0.0) | MgSiO3 (solid + liquid) | T-dependent | Yes | Separate solid and liquid tables providing density and $\nabla_{\mathrm{ad}}$ (P: 1 bar to 100 TPa, T: 100 to 100000 K, 150 ppd log-uniform grid). Enables phase-aware adiabatic temperature profiles using nabla_ad from both phases. **Limited to $\leq 50\,M_\oplus$**. Requires `temperature_mode` configuration. |
| `PALEOS:iron` | PALEOS (Zenodo 24929219, v2.0.0) | Fe (5 phases) | T-dependent | Yes | Unified single-file table with all stable Fe phases (alpha-bcc, delta-bcc, gamma-fcc, epsilon-hcp, liquid). P: 1 bar to 100 TPa, T: 100 to 100000 K. Phase boundary encoded in table. **Limited to $\leq 50\,M_\oplus$**. Enables T-dependent core with its own adiabat. |
| `PALEOS:MgSiO3` | PALEOS (Zenodo 24929219, v2.0.0) | MgSiO3 (6 phases) | T-dependent | Yes | Unified single-file table with all stable MgSiO3 phases (3 pyroxene, bridgmanite, postperovskite, liquid). P: 1 bar to 100 TPa, T: 100 to 100000 K. Phase boundary encoded in table. **Limited to $\leq 50\,M_\oplus$**. |
| `PALEOS:H2O` | PALEOS (Zenodo 24929219, v2.0.0) | H2O (7 EOS) | T-dependent | Yes | Unified single-file table with all stable H2O phases (ice Ih to X, liquid, vapor, superionic). P: 0.1 Pa to 100 TPa, T: 100 to 100000 K. Phase boundary encoded in table. **Limited to $\leq 50\,M_\oplus$**. Use as `ice_layer` for 3-layer models. |
| `PALEOS-API-2phase:iron-solid` | PALEOS, made on first use from the installed package | Fe (solid phases) | T-dependent | No (needs the PALEOS package) | Solid iron of the PALEOS phase diagram on every node, the metastable solid above melting. P: 1 bar to 100 TPa, T: 300 to 100000 K, 150 points per decade, one pair per PALEOS version and build key, each side read as a unified table. The base of the inner core of a two-layer core. No value where the solid iron of PALEOS does not converge: on the default grid above about 2830 K below 0.1 GPa, 2960 K at 1 GPa, 3400 K at 5 GPa, 5310 K at 10 GPa and 6790 K at 20 GPa. A core node outside the box of its side table, or where the table has no finite value, fails the accepted solve (`core_table_box`); an inner core of a small, hot planet can lie there. |
| `PALEOS-API-2phase:iron-liquid` | PALEOS, made on first use from the installed package | Fe (liquid, Luo et al. (2024)[^cite-luo2024]) | T-dependent | No (needs the PALEOS package) | PALEOS liquid iron on every node, the metastable liquid below melting. Same box and grid as the solid side. The base of the outer core of a two-layer core; a core on it needs an `inner_core`. |
| `Chabrier:H` | Chabrier et al. (2019)[^cite-chabrier2019] | Pure H$_2$ (molecular, atomic, ionized) | T-dependent | Yes | DirEOS2021 table for pure hydrogen. Grid: 121 $\times$ 441 ($\log T$, $\log P$), $T = 100$ to $10^8$ K, $P = 1$ Pa to $10^{22}$ Pa. Provides $\rho$, $\nabla_{\mathrm{ad}}$, $c_p$, $c_v$, $\alpha$, and phase identifier. Loaded through the same `paleos_unified` reader. Use as a mixing component in the mantle (e.g., `"PALEOS:MgSiO3:0.97+Chabrier:H:0.03"`) for sub-Neptune interiors. **No standalone mass limit** (pressure range far exceeds any planet). In H$_2$ dissociation zones ($T \sim 3000$ to $30000$ K), $\nabla_{\mathrm{ad}}$ is clamped at 0.100 in the source tables. |
| `Analytic:iron` | Seager et al. (2007)[^cite-seager2007] Table 3 | Fe (epsilon) | Fixed 300 K | No | Modified polytrope: $\rho(P) = \rho_0 + c \cdot P^n$. |
| `Analytic:MgSiO3` | Seager et al. (2007)[^cite-seager2007] Table 3 | MgSiO3 perovskite | Fixed 300 K | No | Modified polytrope. |
| `Analytic:MgFeSiO3` | Seager et al. (2007)[^cite-seager2007] Table 3 | (Mg,Fe)SiO3 | Fixed 300 K | No | Modified polytrope. |
| `Analytic:H2O` | Seager et al. (2007)[^cite-seager2007] Table 3 | Water ice | Fixed 300 K | No | Modified polytrope. |
| `Analytic:graphite` | Seager et al. (2007)[^cite-seager2007] Table 3 | C (graphite) | Fixed 300 K | No | Modified polytrope. |
| `Analytic:SiC` | Seager et al. (2007)[^cite-seager2007] Table 3 | Silicon carbide | Fixed 300 K | No | Modified polytrope. |
| `Vinet:iron_smith2018` | Smith et al. (2018)[^cite-smith2018], p. 453 | Fe (epsilon, isentrope) | None | No | Vinet fit to data from 58 GPa to 1.4 TPa, extrapolated outside. Density multiplied by 0.875 for heat, melting and light elements. |
| `Vinet:iron` | Boujibar et al. (2020)[^cite-boujibar2020] Table 1 | solid Fe | None | No | Vinet fit, density multiplied by 0.875. |
| `Vinet:iron_whiteli` | White & Li (2025)[^cite-white2025], script `dif_constR.m` | Fe | None | No | Vinet fit, density multiplied by 0.875. |
| `Vinet:iron_liquid` | Boujibar et al. (2020) Table 1 | liquid Fe | None | No | Vinet fit without a multiplier, so denser than the 3 options above at the pressures of a planet core. |

The 4 iron fits differ by up to 86 km in the radius of a 1 $M_\oplus$ planet with a 32.5% core and a `Vinet:MgSiO3` mantle. [Vinet fits to compression experiments](../Explanations/eos_physics.md#vinet-fits-to-compression-experiments) gives their numbers and limits; [`zalmoxis.eos_vinet`](../Reference/api/zalmoxis.eos_vinet.md) lists the silicate options.

**Analytic EOS details.** The analytic options use the modified polytropic fit from Seager et al. (2007, Eq. 11, Table 3)[^cite-seager2007]:

$$\rho(P) = \rho_0 + c \cdot P^n$$

where $\rho_0$ is the zero-pressure density, $c$ and $n$ are fitted constants. This approximation is valid for $P < 10^{16}$ Pa and reproduces the full tabulated EOS to 2 to 12% accuracy across all planetary pressures. The analytic EOS requires no external data files, making it useful for quick exploration and testing.

**Temperature-dependent EOS.** Three families of T-dependent EOS are available:

1. **Separate solid/liquid tables** (`WolfBower2018:MgSiO3`, `RTPress100TPa:MgSiO3`, `PALEOS-2phase:MgSiO3`): use separate $\rho(P, T)$ grids for solid and melt phases, with linear melt-fraction interpolation between external solidus and liquidus melting curves.
2. **Unified PALEOS tables** (`PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`): single file per material containing all stable phases. The thermodynamically stable phase at each $(P, T)$ is encoded in the table, and the phase boundary (liquidus) is extracted automatically. No external melting curves needed. A configurable `mushy_zone_factor` controls the width of an artificial mushy zone below the liquidus.
3. **Chabrier H/He tables** (`Chabrier:H`): EOS of Chabrier et al. (2019)[^cite-chabrier2019], from the June 2021 release of its tables (DirEOS2021). Same 10-column format as unified PALEOS. Intended for use as a mixing component in sub-Neptune mantles, combined with binodal (miscibility) suppression.

When any T-dependent EOS is assigned to any layer, the `temperature_mode`, `surface_temperature`, and `center_temperature` parameters in `[AssumptionsAndInitialGuesses]` become active.

#### Mushy zone factor

| Field | Required | Default | Description |
|---|---|---|---|
| `mushy_zone_factor` | No | `1.0` | Global default cryoscopic depression factor for all unified PALEOS tables. Controls the width of the artificial mushy (mixed solid+liquid) zone below the liquidus extracted from the table. Valid range: [0.7, 1.0]. `1.0` = no mushy zone (sharp phase boundary). `< 1.0` = solidus at this fraction of the liquidus temperature ($T_\mathrm{sol} = T_\mathrm{liq} \times f$). Relevant for `PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`, and for a two-phase mantle (below the table). |
| `mushy_zone_factor_iron` | No | global value | Per-material override for `PALEOS:iron`. Same range and semantics as `mushy_zone_factor`. Only validated when `PALEOS:iron` is configured. |
| `mushy_zone_factor_MgSiO3` | No | global value | Per-material override for `PALEOS:MgSiO3`. |
| `mushy_zone_factor_H2O` | No | global value | Per-material override for `PALEOS:H2O`. |
| `mushy_zone_factor_chabrier_H` | No | global value | Per-material override for the `Chabrier:H` component. Same range and semantics as `mushy_zone_factor`. Only validated when `Chabrier:H` is present as a mixing component of a layer (a pure `Chabrier:H` layer is not supported). |

**What the factor does.** In the mushy zone, the density is volume-averaged between the solid-side and the liquid-side table values. A factor of `0.8` gives a mushy zone similar to the Stixrude (2014)[^cite-stixrude2014] cryoscopic depression. Values below 0.7 are rejected, because unphysically wide mushy zones cause solver instabilities.

**Two-phase mantle.** For a two-phase mantle (`PALEOS-2phase:MgSiO3`, `PALEOS-2phase:MgSiO3-highres` or `PALEOS-API-2phase:MgSiO3`) the factor applies only with `rock_liquidus = "PALEOS-liquidus"`, which sets the solidus to `mushy_zone_factor * liquidus`.
With any other liquidus a value below 1.0 is rejected, unless a unified PALEOS table (for example a `PALEOS:iron` core) is also configured.
The two-phase mantle then uses its configured curves, and the factor has no effect on it.

Per-material overrides take precedence over the global default. If a per-material key is absent, the global `mushy_zone_factor` is used for that material. This allows independent control of phase boundary widths, for example using a wider mushy zone for silicate (`0.8`) while keeping a sharp boundary for iron (`1.0`):

```toml
mushy_zone_factor          = 1.0   # global default
mushy_zone_factor_MgSiO3   = 0.8   # wider mushy zone for silicate only
```

#### Table band limit

| Field | Required | Default | Unit | Description |
|---|---|---|---|---|
| `max_band_excess` | No | `200.0` | K | Largest distance of a mantle node of the converged profile beyond the valid $T$ band of a regular-grid table it reads (`WolfBower2018:MgSiO3`, and the solid table of `RTPress100TPa:MgSiO3`). Beyond it the result has `converged = False` and `converged_bands = False`; within it the band-edge value is used and the result reports the excess. Must be >= 0. See [EOS physics](../Explanations/eos_physics.md). |

#### Phase-aware mixing parameters (multi-material only)

These parameters control the smooth sigmoid suppression that prevents non-condensed volatile components from dominating the harmonic-mean density in multi-material layers.
They have no effect on single-material layers.
See the [mixing documentation](../Explanations/mixing.md) for the physics.

| Field | Required | Default | Unit | Description |
|---|---|---|---|---|
| `condensed_rho_min` | No | `322.0` | kg/m$^3$ | Sigmoid center density. The default is the H$_2$O critical density (322 kg/m$^3$ at 647 K, 22.1 MPa). Components with density well below this are progressively excluded from the harmonic mean. For `Chabrier:H`, the code uses a per-component value of 30 kg/m$^3$ automatically (the H$_2$ critical density), so this global setting does not need to be changed for sub-Neptune models. For future volatiles (CO$_2$ ~470, NH$_3$ ~225, He ~70), this parameter serves as the fallback. |
| `condensed_rho_scale` | No | `50.0` | kg/m$^3$ | Sigmoid transition width. Smaller values produce a sharper cutoff; larger values a more gradual transition. The sigmoid goes from $\sigma = 0.02$ to $\sigma = 0.98$ over a density range of approximately $8 \times$ `condensed_rho_scale`. |

Both parameters must be positive. The validation rejects non-positive values at config load time.

#### Volatile partition rule

| Field | Required | Default | Description |
|---|---|---|---|
| `partition_rule` | No | `"uniform"` | Where the volatiles of the mantle EOS string go. `"uniform"`: the same fraction in every shell, without a volatile profile. `"strong"`: all in the melt, none in the solid; the run repeats the structure solve until the melt fraction of the mantle stays the same. `"D_const"` and `"solubility"` are reserved and raise `NotImplementedError`. |

`partition_rule` is a key of the `[EOS]` section. [Phase-aware volatile partitioning](../Explanations/mixing.md#phase-aware-volatile-partitioning) explains the rules, and the [tutorial](../Tutorials/dissolved_hydrogen.md) runs a planet with `"strong"`.

#### Binodal (miscibility) suppression parameters (H2-containing mixtures only)

H$_2$ that a volatile profile dissolves in the mantle (`partition_rule = "strong"`, or a coupled PROTEUS run) counts in full, without the weights of this section ([Hydrogen dissolved in the mantle](../Explanations/mixing.md#hydrogen-dissolved-in-the-mantle)).

When `Chabrier:H` is mixed with silicate or water components in another way, an additional binodal (miscibility) suppression determines whether H$_2$ participates in the harmonic mean at each $(P, T)$ point.
Zalmoxis evaluates each [phase boundary](../Explanations/binodal.md) at the local composition.

- For silicate it uses Gilmore & Stixrude (2026)[^cite-gilmore2026], with the 10 GPa curve at higher pressures. The law of Rogers et al. (2025)[^cite-rogers2025] is available for [comparisons in Python](../Tutorials/hydrogen_boundary.md).
- For water it uses Eq. A7 of Gupta et al. (2025)[^cite-gupta2025] with a minimum boundary temperature of 647 K.

When both partners occur in a layer the smaller weight applies.

| Field | Required | Default | Unit | Description |
|---|---|---|---|---|
| `binodal_T_scale` | No | `50.0` | K | Positive sigmoid width for binodal suppression. Controls how sharply H$_2$ is excluded below the miscibility boundary. With the default of 50 K, the sigmoid goes from $\sigma = 0.02$ to $\sigma = 0.98$ over a temperature range of approximately 400 K. Smaller values produce a sharper transition. Has no effect on layers without `Chabrier:H` components. |

!!! note "Per-component density suppression"
    When `Chabrier:H` is present in a mixture without a volatile profile, the density-based sigmoid (controlled by `condensed_rho_min` and `condensed_rho_scale`) and the binodal sigmoid are combined multiplicatively: $\sigma_{\mathrm{total}} = \sigma_{\mathrm{density}} \times \sigma_{\mathrm{binodal}}$. H$_2$ uses a per-component `condensed_rho_min` of 30 kg/m$^3$ (near the H$_2$ critical density) and `condensed_rho_scale` of 10 kg/m$^3$ internally, regardless of the global config values. The global `condensed_rho_min` and `condensed_rho_scale` still apply to other volatile components (e.g., H$_2$O at 322 kg/m$^3$) in the same mixture.

#### Melting curve selection

The `rock_solidus` and `rock_liquidus` fields control which melting curves are used for phase routing (solid/mixed/liquid) in temperature-dependent EOS layers that use separate solid/liquid tables (`WolfBower2018`, `RTPress100TPa`, `PALEOS-2phase`). Unified PALEOS tables derive their phase boundary from the table itself and ignore these fields.

| Field | Required | Default | Description |
|---|---|---|---|
| `rock_solidus` | No | `"Monteux16-solidus"` | Solidus melting curve identifier. The `default.toml` sets Monteux16; if the key is absent, the code falls back to `"Stixrude14-solidus"` for backward compatibility with old TOML files. |
| `rock_liquidus` | No | `"Monteux16-liquidus-A-chondritic"` | Liquidus melting curve identifier. Same fallback logic: absent key defaults to `"Stixrude14-liquidus"`. |

**Available melting curves:**

| Identifier | Type | Source | Notes |
|---|---|---|---|
| `Monteux16-solidus` | Analytic | Monteux et al. (2016)[^cite-monteux2016] Eqs. 10/12 | Default. Piecewise Simon-Glatzel; below the A-chondritic liquidus up to about 490 GPa. |
| `Stixrude14-solidus` | Analytic | Stixrude (2014)[^cite-stixrude2014] Eqs. 1.9+1.10 | Power law with cryoscopic depression ($x_0 = 0.79$). Valid at all $P$. |
| `Monteux16-liquidus-A-chondritic` | Analytic | Monteux et al. (2016)[^cite-monteux2016] Eqs. 11/13 | Default. A-chondritic composition. Above the solidus up to about 490 GPa. |
| `Monteux16-liquidus-F-peridotitic` | Analytic | Monteux et al. (2016)[^cite-monteux2016] Eqs. 11/13 | F-peridotitic composition. Above the solidus up to about 660 GPa. |
| `Stixrude14-liquidus` | Analytic | Stixrude (2014)[^cite-stixrude2014] Eq. 1.9 | Simon-like power law for pure MgSiO$_3$. Valid at all $P$. Liquidus always above solidus (constant ratio). |
| `PALEOS-liquidus` | Analytic | Belonoshko et al. (2005)[^cite-belonoshko2005] / Fei et al. (2021)[^cite-fei2021] | Piecewise Simon-Glatzel fit: Belonoshko et al. (2005)[^cite-belonoshko2005] ($P < 2.55$ GPa) / Fei et al. (2021)[^cite-fei2021] ($P \geq 2.55$ GPa). This is the melting curve used internally by the PALEOS unified MgSiO$_3$ table. Use it with `PALEOS-2phase:MgSiO3` for consistency with the unified table's phase boundary. Valid at all $P$. |
| `Monteux600-solidus-tabulated` | Tabulated | Liquidus of Monteux et al. (2016)[^cite-monteux2016] Eqs. 11/13 (A-chondritic) minus 600 K | Legacy. Returns NaN outside table range ($P > 999$ GPa). |
| `Monteux600-liquidus-tabulated` | Tabulated | Monteux et al. (2016)[^cite-monteux2016] Eqs. 11/13 (A-chondritic) | Legacy. Returns NaN outside table range. |

Monteux et al. (2016)[^cite-monteux2016] fit their solidus and liquidus to experiments on mantle-like material up to core-mantle boundary pressures. Evaluating their Eqs. 10 to 13 beyond that range with `monteux16_solidus` and `monteux16_liquidus` in `src/zalmoxis/melting_curves.py` gives a solidus above the A-chondritic liquidus from about 490 GPa and above the F-peridotitic liquidus from about 660 GPa. The Stixrude (2014)[^cite-stixrude2014] power laws avoid this issue entirely: the cryoscopic depression produces a constant solidus/liquidus ratio, guaranteeing liquidus > solidus at all pressures. Old TOML files without `rock_solidus`/`rock_liquidus` fields use the Stixrude14 defaults.

!!! warning "Mass limits for temperature-dependent EOS"
    **WolfBower2018:MgSiO3**: Tables cover pressures up to ~1 TPa. For planets above ~2 $M_\oplus$, deep-mantle pressures begin to exceed this limit. The Brent pressure solver with out-of-bounds clamping handles this gracefully up to $7\,M_\oplus$. Beyond $7\,M_\oplus$, clamped densities become unreliable and the code raises a `ValueError`. Use `RTPress100TPa:MgSiO3` or `PALEOS-2phase:MgSiO3` for higher-mass planets with a temperature-dependent mantle.

    **RTPress100TPa:MgSiO3**: The extended melt table covers pressures up to 100 TPa, enabling modeling of super-Earths up to ~$50\,M_\oplus$. The solid-phase table remains limited to 1 TPa (clamped at boundary), but at the high temperatures typical of massive planets the mantle is predominantly molten, so this limitation is less constraining.

    **PALEOS-2phase:MgSiO3**: Both solid and liquid tables extend to 100 TPa, limited to $\leq 50\,M_\oplus$. The tables have NaN gaps at certain (P, T) corners where the thermodynamic solver did not converge (30% fill for liquid, 56% for solid). Per-cell temperature clamping with nearest-neighbor fallback handles these gaps transparently. In adiabatic mode, the T(P) parameterization ensures the Brent pressure solver never queries outside the valid domain.

    **Unified PALEOS** (`PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`): All extend to 100 TPa, limited to $\leq 50\,M_\oplus$. These are unified single-file tables that contain all stable phases for each material. The phase boundary is extracted from the table's phase column at load time. The same per-cell clamping and nearest-neighbor fallback apply. `PALEOS:iron` makes the iron core T-dependent, following its own adiabat.

For guidance on when to use tabulated vs. analytic EOS, see the [EOS physics explanation](../Explanations/eos_physics.md).

#### Configuration examples

**1. Full PALEOS adiabatic planet (recommended)**: T-dependent core + mantle with unified tables. This is the default configuration.
```toml
[AssumptionsAndInitialGuesses]
temperature_mode      = "adiabatic"
surface_temperature   = 3000
center_temperature    = 6000

[EOS]
core              = "PALEOS:iron"
mantle            = "PALEOS:MgSiO3"
ice_layer         = ""
mushy_zone_factor = 1.0   # 1.0 = sharp phase boundary from table
```
The iron core follows its own adiabat using $\nabla_{\mathrm{ad}}$ from the iron table. No external melting curves are needed.

**2. 3-layer water world with PALEOS** (T-dependent core + mantle + ice):
```toml
[AssumptionsAndInitialGuesses]
core_mass_fraction   = 0.25
mantle_mass_fraction = 0.50
temperature_mode     = "adiabatic"
surface_temperature  = 300       # Must be < 647 K for H2O ice layer
center_temperature   = 6000

[EOS]
core              = "PALEOS:iron"
mantle            = "PALEOS:MgSiO3"
ice_layer         = "PALEOS:H2O"
mushy_zone_factor = 1.0
```
Note: `surface_temperature` must be below 647 K (H$_2$O critical point) for three-layer models with H$_2$O ice. At higher temperatures, use multi-material mixing in the mantle instead (see example 3).

**3. Hydrated mantle** (iron core + mixed silicate-water mantle, phase-aware mixing):
```toml
[AssumptionsAndInitialGuesses]
temperature_mode      = "adiabatic"
surface_temperature   = 2000
center_temperature    = 6000

[EOS]
core                = "PALEOS:iron"
mantle              = "PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15"
ice_layer           = ""
condensed_rho_min   = 322.0   # H2O critical density; adjust for other volatiles
condensed_rho_scale = 50.0
```
The mantle is 85% MgSiO$_3$ and 15% H$_2$O by mass. Each component's density and phase are evaluated independently from the PALEOS table. At depth (high $P$), both components are condensed and mixed via the standard harmonic mean. Near the surface (low $P$), H$_2$O transitions to vapor/supercritical gas and is smoothly suppressed by the sigmoid weighting, preventing unphysical radius inflation.

**4. Sub-Neptune with dissolved H$_2$** (iron core + mixed silicate-H$_2$ mantle, binodal suppression):
```toml
[InputParameter]
planet_mass               = 5

[AssumptionsAndInitialGuesses]
core_mass_fraction        = 0.25
temperature_mode          = "adiabatic"
surface_temperature       = 2000
center_temperature        = 10000

[EOS]
core                = "PALEOS:iron"
mantle              = "PALEOS:MgSiO3:0.97+Chabrier:H:0.03"
ice_layer           = ""
condensed_rho_min   = 322.0    # still needed for any H2O components in other layers
condensed_rho_scale = 50.0
binodal_T_scale     = 50.0     # H2-silicate miscibility sigmoid width (K)
```
The mantle is 97% MgSiO$_3$ and 3% H$_2$ by mass, representing a sub-Neptune with a miscible interior where H$_2$ is dissolved into the magma. The [binodal model](../Explanations/binodal.md) of Gilmore & Stixrude (2026) determines the miscibility boundary: above the binodal temperature (about 3460 K at 1 GPa and 2540 K from 10 GPa on), H$_2$ is miscible and contributes to the structural density. Below the binodal, H$_2$ is phase-separated and smoothly excluded. The per-component `condensed_rho_min` for H$_2$ (30 kg/m$^3$) is set automatically.

**5. Earth-like rocky planet** (Seager cold model, iron core + silicate mantle, 2-layer):
```toml
[EOS]
core      = "Seager2007:iron"
mantle    = "Seager2007:MgSiO3"
ice_layer = ""
```

**6. Hot rocky planet** (Wolf & Bower T-dependent mantle, 2-layer):
```toml
[EOS]
core      = "Seager2007:iron"
mantle    = "WolfBower2018:MgSiO3"
ice_layer = ""
```
Requires `temperature_mode`, `surface_temperature`, and `center_temperature` to be set in `[AssumptionsAndInitialGuesses]`.

**7. Water-rich planet** (3-layer Seager model, iron core + silicate mantle + water ice):
```toml
[AssumptionsAndInitialGuesses]
core_mass_fraction   = 0.25
mantle_mass_fraction = 0.50
# ...

[EOS]
core      = "Seager2007:iron"
mantle    = "Seager2007:MgSiO3"
ice_layer = "Seager2007:H2O"
```
Note: `mantle_mass_fraction` must be > 0 for a 3-layer model.

**8. Carbon planet / exotic compositions** (iron core + SiC or graphite mantle):
```toml
[EOS]
core      = "Analytic:iron"
mantle    = "Analytic:SiC"
ice_layer = ""
```

Other exotic mantles: `Analytic:graphite`, `Analytic:MgFeSiO3`.

**9. Mixed-EOS model** (tabulated core + analytic mantle):
```toml
[EOS]
core      = "Seager2007:iron"
mantle    = "Analytic:MgSiO3"
ice_layer = ""
```
Mixing tabulated and analytic EOS across layers is fully supported.

**10. Pure iron sphere** (single-composition edge case, core fills entire planet):
```toml
[AssumptionsAndInitialGuesses]
core_mass_fraction   = 1.0
mantle_mass_fraction = 0
# ...

[EOS]
core      = "Analytic:iron"
mantle    = "Analytic:iron"
ice_layer = ""
```
Both `core` and `mantle` must be set even for a single-composition model. The mantle EOS is still evaluated but occupies zero mass.

**11. Two-layer core** (solid iron inner core, liquid Fe-S outer core, ICB on the Anzellini melting curve):
```toml
[EOS]
core          = "PALEOS-API-2phase:iron-liquid:0.8615+CoreAlloy:S:0.1385"
inner_core    = "PALEOS-API-2phase:iron-solid"
core_liquidus = "Anzellini13-iron"
```
See [two-layer core](../Explanations/mixing.md#two-layer-core) for the physics and the [tutorial](../Tutorials/two_layer_core.md) for a run.

#### Validated parameter ranges

The solver has been systematically tested across 293 configurations spanning 9 test suites. The table below summarizes the validated ranges where convergence is reliable:

| Parameter | Validated range | Notes |
|---|---|---|
| Planet mass | 0.1 to 50 $M_\oplus$ | All standard compositions converge. EOS-specific limits apply (WolfBower2018 $\leq 7\,M_\oplus$, all others $\leq 50\,M_\oplus$). |
| Core mass fraction | 0.01 to 0.999 | Extreme values (pure iron, pure rock) converge at isothermal 300 K. |
| H$_2$O mixing fraction | 0 to 30% by mass | In mantle, using multi-material format. All fractions converge at 2000-3000 K surface temperature. Fractions above 30% produce a warning. |
| H$_2$ mixing fraction | 0 to 20% by mass | In mantle via `Chabrier:H`. Fractions above 20% produce a warning. Pure `Chabrier:H` mantle (without a condensed partner) is rejected. |
| Surface temperature | 300 to 5000 K | All compositions converge. 300 K uses isothermal mode; 1000-5000 K uses adiabatic mode. |
| Mushy zone factor | 0.7 to 1.0 | Per-material overrides validated independently. Values below 0.7 are rejected. |
| Three-layer ice fraction | any | **Only with $T_\mathrm{surf} < 647$ K** (H$_2$O critical point). See warning below. |

!!! note "Per-EOS table limits are the canonical reference"
    The mass limits in the **Available EOS options** table (`WolfBower2018:MgSiO3` $\leq 7\,M_\oplus$; all PALEOS, RTPress100TPa, and Chabrier:H entries up to $50\,M_\oplus$) are the canonical thermodynamic constraints, set by the pressure ceiling of each tabulated EOS. The validated-range row above ("Planet mass: 0.1 to 50 $M_\oplus$") is a downstream consequence of those table ceilings combined with solver convergence testing across 293 configurations. If a per-EOS limit and the validator-side limit ever appear to conflict (e.g., when a new EOS is added), the per-EOS table value takes precedence.

!!! warning "H$_2$O-dominated mantles"
    Mantles with more than 50% H$_2$O by mass and no silicate component are rejected in adiabatic and linear temperature modes. At these temperatures, H$_2$O is vapor at surface pressure and cannot support hydrostatic structure in the volume-additive mixing model. Options: add a silicate component, use a 3-layer model with a separate ice layer, or use isothermal mode with $T < 647$ K.

!!! warning "Pure Chabrier:H mantle"
    A mantle consisting entirely of `Chabrier:H` (100% H$_2$) is rejected. H$_2$ is a gas at surface pressure and cannot form a condensed layer on its own. Use H$_2$ as a mixing component in a silicate mantle, e.g., `mantle = "PALEOS:MgSiO3:0.97+Chabrier:H:0.03"`.

!!! danger "Three-layer models require cold surfaces"
    Three-layer models with an H$_2$O ice layer (`ice_layer = "PALEOS:H2O"`) are only valid when `surface_temperature` is below the H$_2$O critical temperature (647 K). At higher temperatures, H$_2$O is vapor or supercritical gas at the surface, not condensed ice. The solver will reject configurations with H$_2$O ice layers at $T_\mathrm{surf} \geq 647$ K.

    To model water-bearing planets at high surface temperatures (magma ocean stage), represent water as a **mixing component in the mantle** instead:
    ```toml
    mantle = "PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15"
    ```
    The phase-aware suppression automatically handles the vapor-to-condensed transition with depth. This is the recommended approach for PROTEUS coupled simulations during the hot phase.

!!! note "Density-inverted architectures"
    Configurations where a lighter material sits below a denser one (e.g., `core = "PALEOS:MgSiO3"`, `mantle = "PALEOS:iron"`) are physically unstable and fail pressure convergence. The Brent solver cannot bracket 1 atm surface pressure for these configurations. Mass and density converge, but the surface pressure boundary condition cannot be satisfied.

#### Legacy configuration (backward compatibility)

The previous single-field `choice` syntax is still recognized and auto-expanded to the per-layer format:

| Legacy `choice` value | Expands to |
|---|---|
| `"Tabulated:iron/silicate"` | `core = "Seager2007:iron"`, `mantle = "Seager2007:MgSiO3"` |
| `"Tabulated:iron/Tdep_silicate"` | `core = "Seager2007:iron"`, `mantle = "WolfBower2018:MgSiO3"` |
| `"Tabulated:water"` | `core = "Seager2007:iron"`, `mantle = "Seager2007:MgSiO3"`, `ice_layer = "Seager2007:H2O"` |
| `"Analytic:Seager2007"` | Per-layer analytic EOS from `core_material`, `mantle_material`, `water_layer_material` fields |

Example of the old format (still works but deprecated):
```toml
[EOS]
choice = "Tabulated:iron/silicate"
```

Example of the old analytic format (still works but deprecated):
```toml
[EOS]
choice               = "Analytic:Seager2007"
core_material        = "iron"
mantle_material      = "MgSiO3"
water_layer_material = ""
```

New configurations should use the per-layer format. The legacy format may be removed in a future version.

---

### `Calculations`

Numerical grid settings.

| Parameter | Type | Unit | Description |
|---|---|---|---|
| `num_layers` | int | -- | Number of radial grid points. Higher values increase resolution and accuracy at the cost of computation time. Default: 150. |

---

### `IterativeProcess`

Controls the three nested iteration loops (outer mass convergence, inner density convergence, Brent pressure solver) and the ODE solver tolerances.

| Parameter | Type | Unit | Default | Description |
|---|---|---|---|---|
| `max_iterations_outer` | int | -- | 50 | Maximum iterations for the outer loop (total mass convergence). |
| `tolerance_outer` | float | -- | 1e-3 | Relative tolerance for outer loop convergence ($\lvert M_\mathrm{calc} - M_\mathrm{target} \rvert / M_\mathrm{target}$). |
| `max_iterations_inner` | int | -- | 50 | Maximum iterations for the inner loop (density profile convergence). |
| `tolerance_inner` | float | -- | 1e-4 | Relative tolerance for inner loop density convergence. |
| `relative_tolerance` | float | -- | 1e-5 | Relative tolerance for `solve_ivp` (ODE integrator). |
| `absolute_tolerance` | float | -- | 1e-6 | Absolute tolerance for `solve_ivp`. |
| `maximum_step` | float | m | $0.004\,R_\mathrm{est}$ | Maximum radial step size for `solve_ivp`. The default scales with the planet mass: $R_\mathrm{est} = 6335.439\,\mathrm{km}\,(M/M_\oplus)^{0.282}$, so the step is 25.3 km at 1 $M_\oplus$. |
| `adaptive_radial_fraction` | float | -- | 0.98 | Fraction (0 to 1) of the radial domain where `solve_ivp` uses adaptive stepping before switching to fixed steps. Active for all T-dependent EOS. |
| `max_center_pressure_guess` | float | Pa | $10\,P_\mathrm{c,est}$ | Upper bound on the Brent solver's pressure bracket ($P_{\mathrm{high}}$). This caps the *central* pressure (at the center of the iron core, which uses the Seager2007 EOS valid to $10^{16}$ Pa), not the mantle pressure directly. The default scales with the planet mass, $P_\mathrm{c,est} = 365\,\mathrm{GPa}\,(M/M_\oplus)^{0.87}$: 3.65 TPa at 1 $M_\oplus$, above the WolfBower2018 table ceiling (~1 TPa), because it limits the core center, not the mantle. However, higher central pressures produce higher mantle pressures at the CMB, so capping $P_c$ indirectly prevents deep-mantle pressures from exceeding the WB2018 table by too much. Only active when `WolfBower2018:MgSiO3` is used; not needed for pure-Seager runs. |

#### Guidance on reasonable parameter ranges

The default values work well for Earth-mass planets with the default EOS. For other configurations:

- **Super-Earths (1 to 10 $M_\oplus$):** The defaults generally suffice. For masses above ~5 $M_\oplus$, consider tightening `tolerance_outer` to 1e-4 and increasing `num_layers` to 200 to 300. The Brent pressure solver converges in 20 to 36 evaluations regardless of planet mass.
- **Sub-Earths (< 1 $M_\oplus$):** May converge faster. Defaults are conservative.
- **Temperature-dependent EOS (`WolfBower2018:MgSiO3`):** Limited to $\leq 7\,M_\oplus$. If convergence is slow, try a smaller `maximum_step` than its default (25.3 km at 1 $M_\oplus$) and ensuring `adaptive_radial_fraction` is close to 1.0 (e.g., 0.98 to 0.99). The `max_center_pressure_guess` caps the Brent solver's upper bracket to prevent deep-mantle pressures from exceeding the WolfBower2018 table by too much. The default (19.8 TPa at 7 $M_\oplus$) is sufficient for planets up to 7 $M_\oplus$.
- **Extended T-dependent EOS (`RTPress100TPa:MgSiO3`):** Limited to $\leq 50\,M_\oplus$. The melt table extends to 100 TPa so `max_center_pressure_guess` capping is not applied. For very massive planets (>10 $M_\oplus$), consider increasing `num_layers` to 200 to 300 and tightening `tolerance_outer`.
- **Analytic EOS:** Convergence is typically fast and robust. Looser tolerances and fewer layers are usually sufficient for exploration.
- **3-layer models:** Adding an ice layer increases the number of density discontinuities. Consider increasing `num_layers` to 200+ for smooth profiles.

---

### `PressureAdjustment`

Controls the Brent root-finding solver that determines the central pressure.
The solver searches with `brentq` for the central pressure $P_c$ at which the surface pressure after ODE integration equals the target; `pressure_tolerance` is the accept test of the profile at the root it returns.
Before this test, a root that misses the target by more than $0.1 P_\mathrm{target}$ can get a second Brent solve on its nearest sign pair ([padded accepts](../Explanations/process_flow.md#padded-accepts)).
The retry after an unconverged Picard solve runs with 0.1 times `pressure_tolerance`.
See the [process flow documentation](../Explanations/process_flow.md#pressure-solver-brents-method) for details on the algorithm.

| Parameter | Type | Unit | Default | Description |
|---|---|---|---|---|
| `target_surface_pressure` | float | Pa | 101325 | Target pressure at the planetary surface, > 0. Default is 1 atm. |
| `pressure_tolerance` | float | Pa | 1e9 | Accept test of the pressure solve: the profile at the Brent root passes when $\lvert P_\mathrm{surface} - P_\mathrm{target} \rvert$ is below this value. A padded profile (integration stopped before the outer radius) has $P_\mathrm{surface} = 0$ and passes for any target below this value; the solve replaces a padded root by a reached one only within $P_\mathrm{target}$ of the target ([padded accepts](../Explanations/process_flow.md#padded-accepts)). |
| `max_iterations_pressure` | int | -- | 200 | Maximum number of function evaluations for the Brent solver. Typical convergence requires 20 to 36 evaluations. |

---

### `Output`

Controls what the model writes after a run.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `data_enabled` | bool | true | Write the computed radial profiles (radius, density, gravity, pressure, temperature, enclosed mass) to a text file in the output folder. |
| `plots_enabled` | bool | false | Generate profile plots after the run. |
| `debug_profile_dir` | string | not set | Existing folder for the iteration pressure and density profiles of a `DEBUG` run. Not set: no profile file (the command-line run uses its output folder, `output_dir`). `load_zalmoxis_config` and `validate_config` raise `ValueError` on a wrong type, an empty string or `Path('')`, or a missing folder. |
| `output_dir` | string | absent | Output folder: an existing, writable folder for the profiles, the mass-radius summary, the plots and the log of `python -m zalmoxis`. A relative path is taken from the working directory, and `~` is not expanded. Absent: `output/` of the Zalmoxis root, created on the first run. An empty string, a folder that does not exist and a folder in which no file can be made (no write or search permission) raise `ValueError`; the log of such a refused config goes to `output/` of the Zalmoxis root, or to stderr with a warning when that folder cannot take it. |

Convergence diagnostics are controlled by the Python logging level. Set `logging.getLogger('fwl.zalmoxis').setLevel(logging.DEBUG)` to see per-iteration convergence info; with `debug_profile_dir` set, the run also writes the iteration pressure and density profiles.

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy and Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
[^cite-mosenfelder2009]: J. L. Mosenfelder, P. D. Asimow, D. J. Frost, D. C. Rubie, T. J. Ahrens, *[The MgSiO$_3$ system at high pressure: Thermodynamic properties of perovskite, postperovskite, and melt from global inversion of shock and static compression data](https://doi.org/10.1029/2008JB005900)*, Journal of Geophysical Research: Solid Earth, 114, B01203, 2009. [SciX](https://scixplorer.org/abs/2009JGRB..114.1203M/abstract).
[^cite-chabrier2019]: G. Chabrier, S. Mazevet, F. Soubiran, *[A new equation of state for dense hydrogen-helium mixtures](https://doi.org/10.3847/1538-4357/aaf99f)*, The Astrophysical Journal, 872, 51, 2019. [SciX](https://scixplorer.org/abs/2019ApJ...872...51C/abstract).
[^cite-stixrude2014]: L. Stixrude, *[Melting in super-earths](https://doi.org/10.1098/rsta.2013.0076)*, Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 372, 20130076, 2014. [SciX](https://scixplorer.org/abs/2014RSPTA.37230076S/abstract).
[^cite-rogers2025]: J. G. Rogers, E. D. Young, H. E. Schlichting, *[Redefining interiors and envelopes: hydrogen-silicate miscibility and its consequences for the structure and evolution of sub-Neptunes](https://doi.org/10.1093/mnras/staf1940)*, Monthly Notices of the Royal Astronomical Society, 544, 3496-3511, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.544.3496R/abstract).
[^cite-gupta2025]: A. Gupta, L. Stixrude, H. E. Schlichting, *[The miscibility of hydrogen and water in planetary atmospheres and interiors](https://doi.org/10.3847/2041-8213/adb631)*, The Astrophysical Journal Letters, 982, L35, 2025. [SciX](https://scixplorer.org/abs/2025ApJ...982L..35G/abstract).
[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..140M/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-luo2024]: H. Luo, C. Dorn, J. Deng, *[The interior as the dominant water reservoir in super-Earths and sub-Neptunes](https://doi.org/10.1038/s41550-024-02347-z)*, Nature Astronomy, 8, 1399-1407, 2024. [SciX](https://scixplorer.org/abs/2024NatAs...8.1399L/abstract).

[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026. [SciX](https://scixplorer.org/abs/2026Natur.650...60G/abstract).
[^cite-boujibar2020]: A. Boujibar, P. Driscoll, Y. Fei, *[Super-Earth internal structures and initial thermal states](https://doi.org/10.1029/2019JE006124)*, Journal of Geophysical Research: Planets, 125, e2019JE006124, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506124B/abstract).
[^cite-smith2018]: R. F. Smith, D. E. Fratanduono, D. G. Braun, T. S. Duffy, J. K. Wicks, P. M. Celliers, S. J. Ali, A. Fernandez-Pañella, R. G. Kraus, D. C. Swift, G. W. Collins, J. H. Eggert, *[Equation of state of iron under core conditions of large rocky exoplanets](https://doi.org/10.1038/s41550-018-0437-9)*, Nature Astronomy, 2, 452-458, 2018. [SciX](https://scixplorer.org/abs/2018NatAs...2..452S/abstract).
[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
