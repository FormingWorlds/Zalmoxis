# Equations of State

This page documents the physics of each EOS family available in Zalmoxis.
For a summary of EOS identifiers and their validity ranges, see the [model overview](model.md#valid-per-layer-eos-identifiers).
For configuration syntax and examples, see the [configuration guide](../How-to/configuration.md#eos).

---

## PALEOS (Iron, MgSiO3, H2O)

The PALEOS tables (`PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`) are the standard EOS in Zalmoxis. PALEOS is described in Attia et al. (2026)[^cite-attia2026] and developed at [github.com/maraattia/PALEOS](https://github.com/maraattia/PALEOS); the tables used by Zalmoxis are distributed via [Zenodo record 10.5281/zenodo.19000315](https://doi.org/10.5281/zenodo.19000315), which resolves to the newest release; Zalmoxis pins the unified iron, MgSiO3, and H2O tables to v2.0.0 ([10.5281/zenodo.24929219](https://doi.org/10.5281/zenodo.24929219)) and the two-phase MgSiO3 tables to v2.0.0 ([10.5281/zenodo.25242964](https://doi.org/10.5281/zenodo.25242964)) through the fwl-io shared manifest.
Each material is contained in a single file with all thermodynamically stable phases: iron has 5 phases (alpha-bcc, delta-bcc, gamma-fcc, epsilon-hcp, liquid), MgSiO$_3$ has 6 phases (3 pyroxene polymorphs, bridgmanite, post-perovskite, liquid), and H$_2$O has 7 EOS (ice Ih through X, liquid, vapor, superionic). [Reference data](../Reference/data.md#columns-and-grid-of-the-paleos-tables) lists the columns, the units and the grid.

For bridgmanite and post-perovskite the default correction [raises the entropy](bridgmanite_entropy.md) of the files and changes the heat capacity. Its Debye temperature comes from a mineral data set; laboratory calorimetry is the check.

**Single-table architecture.** The density at any $(P, T)$ is obtained by a single interpolation on the table, which already provides the stable-phase value.
No external solidus/liquidus curves or separate solid/liquid files are needed.
This eliminates the phase-routing complexity required by the two-phase and WolfBower EOS families.

**Mass limit.** All three tables extend to 100 TPa, supporting planets up to ~50 $M_\oplus$.

### How melting changes the density

**Phase boundary.** The PALEOS MgSiO$_3$ liquidus has a well-defined analytic functional form: a piecewise Simon-Glatzel fit using Belonoshko et al. (2005)[^cite-belonoshko2005] below 2.55 GPa and Fei et al. (2021)[^cite-fei2021] above, with the crossover pressure chosen for continuity.
This analytic liquidus is implemented as `paleos_liquidus(P)` in `melting_curves.py` and is a melting curve that a two-phase mantle can use. The lookups in a unified table do not call it.
At load time, the code extracts the liquidus from the phase column (for each pressure row, the lowest temperature where the phase is `liquid`). The density uses this curve only in a mushy zone ($f < 1$ below) and within the pressure range of the curve.

The liquidus serves as the basis for an optional mushy zone controlled by the `mushy_zone_factor` parameter (global default) or per-material overrides (`mushy_zone_factor_iron`, `mushy_zone_factor_MgSiO3`, `mushy_zone_factor_H2O`):

- $f = 1.0$ (default): no mushy zone; the density and $\nabla_{\mathrm{ad}}$ come directly from the table (sharp phase transition).
- $f < 1.0$: a synthetic solidus is defined at $T_{\mathrm{sol}} = f \times T_{\mathrm{liq}}$. The code keeps $T_{\mathrm{sol}}$ at least 1 K below and $T_{\mathrm{liq}}$ 1 K above the extracted curve, so that each lookup stays on its side of the phase boundary. Between $T_{\mathrm{sol}}$ and $T_{\mathrm{liq}}$, density is computed from volume-additive mixing of specific volumes (density inverses) between the solid-side value at $T_{\mathrm{sol}}$ and the liquid-side value at $T_{\mathrm{liq}}$, weighted by the melt fraction $\phi = (T - T_{\mathrm{sol}}) / (T_{\mathrm{liq}} - T_{\mathrm{sol}})$. The adiabatic gradient $\nabla_{\mathrm{ad}}$ is read from the table at $(P, T)$: `mushy_zone_factor` acts on the density only.

Each PALEOS material can have its own mushy zone width. Per-material overrides take precedence over the global default. This is useful when mixing materials with different phase transition characteristics (e.g., a wider mushy zone for MgSiO$_3$ with a sharp boundary for iron).

### How the gradient sets the temperature

**Adiabatic gradient.** All three tables include the dimensionless adiabatic gradient $\nabla_{\mathrm{ad}} = (d \ln T / d \ln P)_S$.
In an adiabatic mode the temperature profile integrates $d \ln T / d \ln P = \nabla_{\mathrm{ad}}$ from the surface inward or from the CMB outward; [How the adiabat is integrated](adiabat_integration.md) describes the step and its accuracy.
In the `adiabatic` temperature mode each material follows its own adiabat: a `PALEOS:iron` core takes $\nabla_{\mathrm{ad}}$ from the iron table. In `adiabatic_from_cmb` the adiabat starts at the CMB and covers only the layers above the core.

**Grid coverage.** Some cells at corners of the $P$-$T$ domain are missing where the thermodynamic solver did not converge.
Per-cell temperature clamping restricts queries to the valid data range at each pressure, and a nearest-neighbor fallback handles remaining NaN results near the ragged domain boundary.
In adiabatic mode, the temperature is parameterized as $T(P)$ rather than $T(r)$, ensuring that the Brent pressure solver always evaluates thermodynamically consistent $(P, T)$ pairs within the valid table domain.

---

## Chabrier H/He (Pure H$_2$)

The `Chabrier:H` EOS provides temperature- and pressure-dependent properties for pure molecular hydrogen from the EOS of Chabrier et al. (2019)[^cite-chabrier2019], in the June 2021 release of its tables (DirEOS2021).
The table covers all H$_2$ regimes: molecular, dissociated atomic, and ionized.

**Grid.** 121 $\times$ 441 points ($\log T$, $\log P$): $T = 100$ to $10^8$ K, $P = 1$ Pa to $10^{22}$ Pa (53,361 grid points).

**Format.** Converted to the same 10-column PALEOS-compatible format (P, T, $\rho$, $u$, $s$, $c_p$, $c_v$, $\alpha$, $\nabla_{\mathrm{ad}}$, phase_id) and loaded through the same `paleos_unified` reader.
The derivations are:

- $\alpha$ (thermal expansivity): exact from the table.
- $c_p$: derived as $P \alpha / (\rho \, \nabla_{\mathrm{ad}})$.
- $c_v$: from the Mayer relation.

**$\nabla_{\mathrm{ad}}$ clamping.** In the H$_2$ dissociation zone ($T \sim 3000$ to $30{,}000$ K, $P \sim 0.1$ to $1000$ GPa), the source tables clamp $\nabla_{\mathrm{ad}}$ at a floor of 0.100.
This affects 17.6% of H table grid points.
The clamping makes $c_p$ unreliable in this region (it is derived from $\nabla_{\mathrm{ad}}$), but Zalmoxis uses $\nabla_{\mathrm{ad}}$ directly for adiabat integration, so this limitation does not affect the structure solver.

**Negative $\alpha$ and $c_p$.** Approximately 30% of the physical domain has negative thermal expansivity ($\alpha < 0$) and consequently negative $c_p$.
These are physical: H$_2$ contracts upon heating in regions where dissociation or ionization absorb enthalpy faster than thermal expansion adds volume.
Zalmoxis uses $\nabla_{\mathrm{ad}}$ for adiabat integration and $\rho(P, T)$ for structure, so negative $c_p$ does not affect the solver.

**Intended use.** `Chabrier:H` is designed as a mixing component in sub-Neptune mantle layers (e.g., `"PALEOS:MgSiO3:0.97+Chabrier:H:0.03"`), not as a standalone layer EOS.
When mixed with silicate or water, [binodal (miscibility) suppression](binodal.md) determines whether the H$_2$ component participates in the structural density at each $(P, T)$ point.

**Additional tables.** The data directory also contains tables for pure He, from Chabrier et al. (2019)[^cite-chabrier2019], and three H/He mixtures at different helium mass fractions ($Y = 0.275, 0.292, 0.297$), from Chabrier & Debras (2021)[^cite-chabrier2021].
These are not currently registered in the EOS registry but are available for future use.

---

## PALEOS-2phase (MgSiO3 only)

The `PALEOS-2phase:MgSiO3` EOS provides MgSiO$_3$ as separate solid and liquid table files generated by PALEOS (Attia et al. (2026); [Zenodo record 25242964](https://zenodo.org/records/25242964), v2.0.0).
The table format and grid structure are identical to the main PALEOS tables.
With `set_melt_heat('twostate')` Zalmoxis [calculates the melt](melt_heat.md) of these tables from a free energy; the default reads the melt of the files.

Unlike the main PALEOS tables, `PALEOS-2phase` requires external melting curves for phase routing.
Configurable solidus and liquidus curves (see [Melting curve selection](../How-to/configuration.md#melting-curve-selection)) determine the phase at each $(P, T)$.

!!! info "Which EOS families need an external melting curve"
    The unified PALEOS tables (`PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O`) and `Chabrier:H` carry their own phase information in the table's stable-phase column and do **not** require an external solidus or liquidus file. They derive their phase boundary from the table at load time.

    The two-phase EOS families (`PALEOS-2phase:MgSiO3`, `WolfBower2018:MgSiO3`, `RTPress100TPa:MgSiO3`) ship as separate solid and liquid tables and **do** require external melting curves loaded via the configurable `rock_solidus` and `rock_liquidus` fields (or via `melting_dir` in the PROTEUS coupling layer). Phase routing uses these curves to compute melt fraction in the mushy zone.

    The Seager et al. (2007)[^cite-seager2007] and Analytic families are evaluated at fixed 300 K and have no phase boundary at all.
Both density and $\nabla_{\mathrm{ad}}$ follow the same three-regime structure:

- **Below the solidus** ($T \le T_{\mathrm{sol}}$): density and $\nabla_{\mathrm{ad}}$ from the solid table.
- **Above the liquidus** ($T \ge T_{\mathrm{liq}}$): density and $\nabla_{\mathrm{ad}}$ from the liquid table.
- **Mushy zone** ($T_{\mathrm{sol}} < T < T_{\mathrm{liq}}$): the melt fraction is $\phi = (T - T_{\mathrm{sol}}) / (T_{\mathrm{liq}} - T_{\mathrm{sol}})$. The density comes from adding the specific volumes of the 2 phases, both read at the actual temperature $T$: $1/\rho = s/\rho_{\mathrm{liquid}} + (1 - s)/\rho_{\mathrm{solid}}$. The weight $s = \phi^2 (3 - 2\phi)$ is 0 at the solidus and 1 at the liquidus like $\phi$, but its slope is zero there, so the density has no kink at either curve. The adiabatic gradient is weighted with $\phi$ itself: $(1 - \phi) \nabla_{\mathrm{ad,solid}} + \phi \, \nabla_{\mathrm{ad,liquid}}$.

The default analytic curves of Monteux et al. (2016)[^cite-monteux2016] are defined for all pressures, eliminating the NaN-at-boundary issue of the legacy tabulated curves.

**Where the curves cross.** The Monteux et al. (2016) solidus and A-chondritic liquidus cross at 492 GPa. The core-mantle boundary of a planet of 3 Earth masses (376 GPa) does not reach this pressure, that of 4 Earth masses (518 GPa) does. These 2 values are the pressure at the radius that encloses the core mass, for an iron core with 0.325 of the planet mass and a dry `PALEOS-2phase:MgSiO3` mantle on an adiabat with 3000 K at the surface. At higher pressures the fitted solidus lies above the fitted liquidus, and there is no mushy zone. The density is then that of the solid at or below the solidus and that of the melt above it, on the numpy and on the JAX path, because the solidus is the temperature of the first melt. The melt fraction of a wet mantle follows the same rule. The adiabatic gradient takes the solid table there at every temperature.

**Grid coverage.** The PALEOS-2phase tables have missing cells at domain corners (solid table: 65% filled, liquid table: 44% filled), handled by the same per-cell clamping and nearest-neighbor fallback as the unified tables.

**Mass limit.** Both solid and liquid tables extend to 100 TPa, supporting planets up to ~50 $M_\oplus$.

**When to use.** `PALEOS:MgSiO3` is the default and recommended choice.
Use `PALEOS-2phase:MgSiO3` when you need explicit control over the solidus/liquidus curves independently of the table's internal phase boundary.

---

## Legacy EOS families

The following EOS families predate the PALEOS tables. They remain fully supported for backward compatibility and for specific use cases (cold 300 K models, comparison with published mass-radius relations, exotic compositions).

### Seager et al. (2007) Tabulated EOS

The tabulated EOS from Seager et al. (2007) provides $\rho(P)$ at 300 K for iron (Fe $\epsilon$-phase), MgSiO$_3$ perovskite, and water ice.
The tables are constructed by merging two regimes:

- **Low pressure** ($P \lesssim 200$ GPa): Vinet EOS for iron, fourth-order Birch-Murnaghan EOS for MgSiO$_3$ and water ice, fitted to experimental data and DFT calculations.
- **High pressure** ($P \gtrsim 10^4$ GPa): Thomas-Fermi-Dirac (TFD) theory, which becomes exact in the limit of fully ionized, degenerate electron gas.

The two regimes are smoothly joined in the intermediate range.

**Limitations.** The tabulated EOS is evaluated at a fixed temperature of 300 K and does not account for thermal pressure, phase transitions (e.g., post-perovskite), compositional gradients, or partial melting.
It is appropriate for cold, fully solidified structure models.

### Wolf & Bower (2018) Temperature-Dependent EOS

The `WolfBower2018:MgSiO3` EOS implements the RTpress (Reciprocal Transform pressure) framework from Wolf & Bower (2018)[^cite-wolf2018], providing $\rho(P, T)$ for MgSiO$_3$ in both the solid and liquid phases.
The solid-phase EOS is derived from Mosenfelder et al. (2009)[^cite-mosenfelder2009].

The phase boundaries are the curves that `rock_solidus` and `rock_liquidus` name; `default.toml` takes those of Monteux et al. (2016)[^cite-monteux2016].
At each radial shell, the code evaluates the local melt fraction:

$$
f_{\mathrm{melt}} = \frac{T - T_{\mathrm{sol}}}{T_{\mathrm{liq}} - T_{\mathrm{sol}}}
$$

Three phase regimes are distinguished:

- **Solid** ($T \le T_{\mathrm{sol}}$, $f_{\mathrm{melt}} \le 0$): density from the solid-state EOS table.
- **Melt** ($T \ge T_{\mathrm{liq}}$, $f_{\mathrm{melt}} \ge 1$): density from the liquid-state EOS table.
- **Mixed / mush** ($T_{\mathrm{sol}} < T < T_{\mathrm{liq}}$): the solid and the liquid density are both read at the local $(P, T)$. The mixed density is computed from volume-additive mixing of their specific volumes (density inverses), with the smoothstep weight $s = f_{\mathrm{melt}}^2 (3 - 2 f_{\mathrm{melt}})$ of the melt fraction:

$$
\rho_{\mathrm{mixed}} = \left[ (1 - s) \, \rho_{\mathrm{solid}}^{-1} + s \, \rho_{\mathrm{liquid}}^{-1} \right]^{-1}
$$

**Mass limit.** Tables cover pressures up to ~1 TPa.
Out-of-bounds pressures are clamped to the table edge, which is acceptable up to $7\,M_\oplus$.
Beyond $7\,M_\oplus$, the code raises a `ValueError`.
Use PALEOS or RTPress100TPa for higher-mass planets.

**Valid band.** At each pressure the tables hold a band of valid temperatures; outside it the files carry a fill density of $10^{-15}$ kg m$^{-3}$ (56% of the melt table and 23% of the solid table).
For a temperature outside the table axis, 0 to 16500 K, the lookup logs an error and gives no density. Inside the planet this stops the solve with a `StructureSolveError`; at trial pressures near the surface the solve can still converge.
Before it interpolates, Zalmoxis replaces the fill cells of each pressure row by the row's nearest valid value along $T$, so a query never returns a fill value and the density at fixed $T$ does not fall with pressure.
Below and above a row's band the density is that of the nearer band edge.
For material hotter than the band this overestimates the density by about $\alpha\,\Delta T\,\rho$: for the melt table about 23% per 1000 K above the edge near 1 bar (edge at 3815 K), 7.3% at 1 GPa, 5.5% at 10 GPa, 1.6% at 100 GPa and 0.5% at 500 GPa.
Near 1 bar the density falls ever faster towards the edge (13% per 1000 K over the last 500 K of the band, 23% over the last 17 K step), so the linear figure is a lower bound there.
For material colder than the band it underestimates the density by the same measure: for the melt table about 6.7% per 1000 K below the edge near 1 bar (edge at 1008 K), 5.5% at 1 GPa, 2.6% at 10 GPa, 2.2% at 100 GPa and 1.3% at 500 GPa.
The adiabatic gradient table `adiabat_temp_grad_melt.dat` takes the same row fill, so beyond the band $(dT/dP)_S$ keeps its edge value and $\nabla_{\mathrm{ad}} = (dT/dP)_S\,P/T$ varies as $1/T$; above the band this makes a hot adiabat too shallow.
The hot edge of the melt band rises more slowly with pressure than the liquidus, which crosses it at 462 GPa for `Stixrude14-liquidus`, 544 GPa for `Monteux16-liquidus-F-peridotitic` and 712 GPa for `Monteux16-liquidus-A-chondritic`; at higher pressures all of the liquid field lies above the melt band.
The `Stixrude14` power laws fall to about 6 K at 1 bar: below 7.3 GPa the solidus and below 4.5 GPa the liquidus lie under the cold edge of the melt band, so mushy and molten nodes there that are colder than the edge read the cold-edge value.

**Band check.** At the end of each `main()` call, Zalmoxis checks every mantle node of the final profile, the surface included, against the band of each table the solve read there: the solid table below the liquidus, the melt table above the solidus, and the gradient table at the start node of each segment that the adiabat integration stepped, when the solve computed the adiabat. The midpoint substeps between nodes, and the read at $10^5$ Pa of a segment whose start node lies below that pressure, are not checked.
The excess at a node is the distance outside each pressure row's band weighted by the row's bilinear weight, as the density is.
The result holds, per table, the number of nodes outside the band and the largest excess in K (`table_band_excess`), and one warning per call names the tables.
When a node lies more than `max_band_excess` (default 200 K) beyond a band, the result has `converged = False` and `converged_bands = False`; the other convergence flags keep their values, so a caller can tell a band failure from a numerical one. `converged_bands` is None when no node was checked.
The outer loops of `solve_miscible_interior` and `solve_strong_partition` stop on it as on any failed structure solve.
For the melt table, 200 K above the hot edge is a density bias of about 4.7% at 1 bar (a lower bound, see above), 1.5% at 1 GPa, 1.1% at 10 GPa and 0.3% at 100 GPa; a surface node of the mantle sits close to the P = 0 row (edge 3815 K), so with the default limit a surface temperature above about 4015 K fails. This 4015 K applies to the surface node only. An inner node takes the adiabat from 1 bar and can lie further beyond its band. At a surface temperature of 3871 K the nodes near 0.8 GPa lie up to 108 K beyond the band, against 56 K at a node at the surface temperature. So the limit can be reached below 4015 K.

### RTPress100TPa Extended Melt EOS

The `RTPress100TPa:MgSiO3` EOS extends the WolfBower2018 melt phase coverage from 1 TPa to 100 TPa ($P$: $10^3$ to $10^{14}$ Pa, $T$: 400 to 50,000 K), enabling temperature-dependent modeling up to ~50 $M_\oplus$.

The solid-phase EOS remains the Wolf & Bower (2018) table (valid to 1 TPa, clamped at boundary), with the band-edge fill and the band check described above.
The extended melt table is not a regular grid and has no fill cells; above its local maximum temperature a query takes that maximum.
At the high internal temperatures typical of massive rocky planets, the mantle is predominantly molten, so the solid table limitation is less constraining.
The same `rock_solidus` and `rock_liquidus` curves determine the phase.

**Mass limit.** 50 $M_\oplus$. Unlike WolfBower2018, the central pressure is not capped by `max_center_pressure_guess`.

### Analytic Modified Polytrope (Seager et al. 2007)

The analytic EOS implements the modified polytropic fit from Seager et al. (2007), Table 3, Eq. 11:

$$
\rho(P) = \rho_0 + c \cdot P^n
$$

where $\rho$ is density in kg/m$^3$, $P$ is pressure in Pa, and $\rho_0$, $c$, $n$ are material-specific parameters.
This closed-form expression approximates the full merged Vinet/BME + TFD EOS without requiring tabulated data files.
Accuracy is 2 to 12% across all planetary pressures.
The fit is valid for $P < 10^{16}$ Pa.

Six materials are available:

| Material key | Compound | $\rho_0$ (kg/m$^3$) | $c$ (kg m$^{-3}$ Pa$^{-n}$) | $n$ |
|---|---|---|---|---|
| `iron` | Fe ($\epsilon$) | 8300 | 0.00349 | 0.528 |
| `MgSiO3` | MgSiO$_3$ perovskite | 4100 | 0.00161 | 0.541 |
| `MgFeSiO3` | (Mg,Fe)SiO$_3$ | 4260 | 0.00127 | 0.549 |
| `H2O` | Water ice (VII/VIII/X) | 1460 | 0.00311 | 0.513 |
| `graphite` | C (graphite) | 2250 | 0.00350 | 0.514 |
| `SiC` | Silicon carbide | 3220 | 0.00172 | 0.537 |

The analytic EOS assumes 300 K and no phase transitions.
It is useful for quick exploration, testing, and exotic compositions (graphite, SiC, MgFeSiO$_3$) that have no tabulated counterpart.

## Vinet fits to compression experiments

Which iron density does a `Vinet:` core use, and how far do the experiments support it?
Of the 4 iron fits, `Vinet:iron_smith2018` follows the iron measured from 58 GPa to 1.4 TPa. All 4 ignore temperature; 3 of them lower the density by a constant 12.5% for a hot core with light elements.

A fit gives the pressure $P$ at a compression $f = (\rho_0/\rho)^{1/3}$, where $\rho$ is the density and $\rho_0$ the density at zero pressure:

$$
P(f) = 3 K_0 f^{-2} (1 - f) \exp\left[\tfrac{3}{2}(K_0' - 1)(1 - f)\right]
$$

$K_0$ is the bulk modulus at zero pressure, the resistance to compression, and $K_0'$ is its change with pressure. Zalmoxis solves this equation for $\rho$ and applies the multiplier of the option. The [parameter tables](../Reference/api/zalmoxis.eos_vinet.md) give the numbers and the source of each option.

**The multiplier 0.875.** White & Li (2025)[^cite-white2025] (p. 3) lower the density of cold solid iron by 12.5%: about 2% for melting, 4% for the expansion from 300 to 5000 K and 6.5% for light elements. At 365 GPa, about the pressure at the centre of the Earth, the fit of Smith et al. (2018)[^cite-smith2018] gives 14195 kg/m$^3$, and the code uses 12421 kg/m$^3$.

**Limits.**

- *The data cover 58 GPa to 1.4 TPa; outside this range the fit is an extrapolation*, without a warning. A planet with a 32.5% core reaches 1.4 TPa at its centre at about 4 $M_\oplus$. At 0.1 $M_\oplus$ and below, the whole core lies below 58 GPa.
- *A small part of the heat is counted twice* in `iron_smith2018`; [the Validation case](../Validation/equation_of_state.md#iron-fits-against-the-measured-isentrope) gives its size.
- *`Vinet:iron` does not follow the measured isentrope.* Without the multiplier it is 9% too dense at 1.4 TPa.
- *`Vinet:iron_liquid` is a model choice, not a measured liquid.* Boujibar et al. (2020)[^cite-boujibar2020] based it on data for a solid alloy of iron with 7 wt% silicon (Wicks et al., 2018)[^cite-wicks2018]. It has no multiplier, so in the code it is denser than the solid options. Its density difference from the solid options is not the density change on melting.
- *`Vinet:iron_whiteli` starts from the density of iron at room conditions*, not from that of the dense hexagonal (hcp) form in a core.

**Where this is checked.** [Iron fits against the measured isentrope](../Validation/equation_of_state.md#iron-fits-against-the-measured-isentrope). The [iron core tutorial](../Tutorials/iron_core.md) compares the 4 options in a planet.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-chabrier2019]: G. Chabrier, S. Mazevet, F. Soubiran, *[A new equation of state for dense hydrogen-helium mixtures](https://doi.org/10.3847/1538-4357/aaf99f)*, The Astrophysical Journal, 872, 51, 2019. [SciX](https://scixplorer.org/abs/2019ApJ...872...51C/abstract).
[^cite-chabrier2021]: G. Chabrier, F. Debras, *[A new equation of state for dense hydrogen-helium mixtures. II. Taking into account hydrogen-helium interactions](https://doi.org/10.3847/1538-4357/abfc48)*, The Astrophysical Journal, 917, 4, 2021. [SciX](https://scixplorer.org/abs/2021ApJ...917....4C/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..140M/abstract).
[^cite-mosenfelder2009]: J. L. Mosenfelder, P. D. Asimow, D. J. Frost, D. C. Rubie, T. J. Ahrens, *[The MgSiO$_3$ system at high pressure: Thermodynamic properties of perovskite, postperovskite, and melt from global inversion of shock and static compression data](https://doi.org/10.1029/2008JB005900)*, Journal of Geophysical Research: Solid Earth, 114, B01203, 2009. [SciX](https://scixplorer.org/abs/2009JGRB..114.1203M/abstract).
[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
[^cite-boujibar2020]: A. Boujibar, P. Driscoll, Y. Fei, *[Super-Earth internal structures and initial thermal states](https://doi.org/10.1029/2019JE006124)*, Journal of Geophysical Research: Planets, 125, e2019JE006124, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506124B/abstract).
[^cite-smith2018]: R. F. Smith, D. E. Fratanduono, D. G. Braun, T. S. Duffy, J. K. Wicks, P. M. Celliers, S. J. Ali, A. Fernandez-Pañella, R. G. Kraus, D. C. Swift, G. W. Collins, J. H. Eggert, *[Equation of state of iron under core conditions of large rocky exoplanets](https://doi.org/10.1038/s41550-018-0437-9)*, Nature Astronomy, 2, 452-458, 2018. [SciX](https://scixplorer.org/abs/2018NatAs...2..452S/abstract).
[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-wicks2018]: J. K. Wicks, R. F. Smith, D. E. Fratanduono, F. Coppari, R. G. Kraus, M. G. Newman, J. R. Rygg, J. H. Eggert, T. S. Duffy, *[Crystal structure and equation of state of Fe-Si alloys at super-Earth core conditions](https://doi.org/10.1126/sciadv.aao5864)*, Science Advances, 4, eaao5864, 2018. [SciX](https://scixplorer.org/abs/2018SciA....4.5864W/abstract).
