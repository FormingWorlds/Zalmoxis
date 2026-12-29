# Interior Structure Model

Zalmoxis solves the coupled ordinary differential equations (ODEs) of hydrostatic equilibrium for a differentiated planet with 2 to 4 layers of distinct composition:

- an iron core, which can be split into a solid inner core and a liquid outer core ([two-layer core](mixing.md#two-layer-core));
- a silicate mantle;
- an optional water or ice envelope.

Given a total planet mass, layer mass fractions, and a per-layer equation of state (EOS) specification, the code iteratively determines self-consistent radial profiles of pressure, density, gravity, and enclosed mass from the center to the surface.

Several EOS families are supported (see [Equations of State](eos_physics.md) for detailed physics):

- **[PALEOS](eos_physics.md#paleos-iron-mgsio3-h2o)** (Attia et al. (2026)[^cite-attia2026]; recommended): all stable phases per material in a single file, $T$-dependent with $\nabla_{\mathrm{ad}}$, up to 50 $M_\oplus$
- [PALEOS-2phase](eos_physics.md#paleos-2phase-mgsio3-only): separate solid/liquid tables with explicit melting curve control (MgSiO$_3$ only)
- [Seager et al. (2007)](eos_physics.md#seager-et-al-2007-tabulated-eos)[^cite-seager2007]: merged tabulated EOS at 300 K
- [Wolf & Bower (2018)](eos_physics.md#wolf-bower-2018-temperature-dependent-eos)[^cite-wolf2018]: temperature-dependent RTpress EOS ($\leq 7\,M_\oplus$)
- [RTPress100TPa](eos_physics.md#rtpress100tpa-extended-melt-eos): extended melt table to 100 TPa
- [Chabrier H/He](eos_physics.md#chabrier-hhe-pure-h_2): pure H$_2$ EOS for sub-Neptune interiors (use as mixing component)
- [Analytic polytrope](eos_physics.md#analytic-modified-polytrope-seager-et-al-2007): fast closed-form approximation, no data files
- [Vinet fits](eos_physics.md#vinet-fits-to-compression-experiments): iron and silicate fits to compression experiments, no data files, no temperature

Layers can contain [multiple materials mixed by volume additivity](mixing.md), with phase-aware suppression of non-condensed volatiles.

---

## Governing Equations

The internal structure model assumes hydrostatic and thermodynamic equilibrium within each layer.
Starting from the center and integrating outward, the code solves the following coupled ODEs using `scipy.integrate.solve_ivp` (explicit Runge-Kutta, RK45):

$$
\frac{dM}{dr} = 4 \pi r^2 \rho
$$

$$
\frac{dg}{dr} = 4 \pi G \rho - \frac{2g}{r}
$$

$$
\frac{dP}{dr} = -\rho \, g
$$

where $M(r)$ is the enclosed mass within radius $r$, $\rho(r)$ is the local density, $g(r)$ is the gravitational acceleration, $P(r)$ is the pressure, and $G$ is the gravitational constant.

The density $\rho(P)$ (or $\rho(P, T)$ when a temperature-dependent EOS is used) closes the system at each radial shell.

The integration starts at the centre with $M = 0$, $g = 0$ and a trial central pressure $P_c$.
The pressure solve then adjusts $P_c$ until the pressure at the outer radius $R$ equals the target surface pressure $P_t$, the surface boundary condition $P(R) = P_t$.
A trial $P_c$ that is too low lets the pressure reach 0 before $R$; the integration stops there, and the profile is padded with $P = 0$ up to $R$.
How the solve finds $P_c$, when it accepts a padded profile and how it refines such a root is explained in [Pressure solver](process_flow.md#pressure-solver-brents-method) and [Padded accepts](process_flow.md#padded-accepts).

---

## Per-Layer EOS Architecture

### Configuration format

Each structural layer is assigned its own EOS via a string of the form `"<source>:<composition>"` in the `[EOS]` section of the TOML configuration file:

```toml
[EOS]
core      = "PALEOS:iron"
mantle    = "PALEOS:MgSiO3"
ice_layer = ""   # empty = 2-layer model
```

Layer boundaries are determined by cumulative mass fractions: a radial shell belongs to the core when $M(r) < M_{\mathrm{core}}$, to the mantle when $M_{\mathrm{core}} \le M(r) < M_{\mathrm{core}} + M_{\mathrm{mantle}}$, and to the outer ice layer (if present) otherwise.
With the `[EOS]` key `inner_core` set, the core has 2 layers: a shell belongs to the inner core when $M(r) < M_\mathrm{ic}$, the inner-core mass. [Two-layer core](mixing.md#two-layer-core) explains where the inner-core boundary lies.
The function `get_layer_mixture()` in `structure_model.py` maps the enclosed mass at each integration step to the `LayerMixture` of the layer, which goes to `calculate_mixed_density()`.

The per-layer system allows arbitrary mixing of tabulated and analytic EOS across layers (for instance, an analytic iron core with a temperature-dependent silicate mantle) without modifying the solver.
`parse_eos_config()` also reads a single `choice` key: a preset name that expands to the EOS of each layer ([legacy configuration](../How-to/configuration.md#legacy-configuration-backward-compatibility)).

Each layer can also contain multiple materials mixed by volume additivity.
The config format uses `+` to combine materials with mass fractions: `"PALEOS:MgSiO3:0.85+PALEOS:H2O:0.15"`.
See the [multi-material mixing](mixing.md) page for the full mixing model, including the phase-aware density suppression that prevents non-condensed volatiles from dominating the mixture.
In the PROTEUS ecosystem, mixing fractions are set by CALLIOPE (solubility model) or PROTEUS (volatile trapping in the mantle) at runtime via `LayerMixture.update_fractions()`.

### Valid per-layer EOS identifiers

| Identifier | Source | Material | Temperature |
|---|---|---|---|
| **`PALEOS:iron`** | **PALEOS** | **Fe (5 phases)** | **$T$-dependent ($\leq 50\,M_\oplus$), includes $\nabla_{\mathrm{ad}}$** |
| **`PALEOS:MgSiO3`** | **PALEOS** | **MgSiO$_3$ (6 phases)** | **$T$-dependent ($\leq 50\,M_\oplus$), includes $\nabla_{\mathrm{ad}}$** |
| **`PALEOS:H2O`** | **PALEOS** | **H$_2$O (7 EOS)** | **$T$-dependent ($\leq 50\,M_\oplus$), includes $\nabla_{\mathrm{ad}}$** |
| `PALEOS-2phase:MgSiO3` | PALEOS (2-phase variant) | MgSiO$_3$ (solid + liquid) | $T$-dependent ($\leq 50\,M_\oplus$), includes $\nabla_{\mathrm{ad}}$ |
| `PALEOS-API-2phase:iron-solid` | PALEOS, tabulated by `zalmoxis.eos.paleos_api` from the installed PALEOS package | Fe, solid phases | $T$-dependent ($\leq 50\,M_\oplus$), inner core only |
| `PALEOS-API-2phase:iron-liquid` | PALEOS, tabulated by `zalmoxis.eos.paleos_api` from the installed PALEOS package | Fe, liquid | $T$-dependent ($\leq 50\,M_\oplus$), the outer core of a two-layer core |
| `Seager2007:iron` | Tabulated | Fe ($\epsilon$) | 300 K |
| `Seager2007:MgSiO3` | Tabulated | MgSiO$_3$ perovskite | 300 K |
| `Seager2007:H2O` | Tabulated | Water ice (VII/VIII/X) | 300 K |
| `WolfBower2018:MgSiO3` | Tabulated | MgSiO$_3$ (solid + melt) | $T$-dependent ($\leq 7\,M_\oplus$) |
| `RTPress100TPa:MgSiO3` | Tabulated | MgSiO$_3$ (solid + melt) | $T$-dependent ($\leq 50\,M_\oplus$) |
| `Chabrier:H` | Chabrier et al. (2019)[^cite-chabrier2019] | Pure H$_2$ (molecular, atomic, ionized) | $T$-dependent, $\nabla_{\mathrm{ad}}$ |
| `Analytic:<material>` | Analytic fit | Any of 6 materials | 300 K |

See [Equations of State](eos_physics.md) for detailed physics of each EOS family.

---

## Validity Ranges

### By EOS type

| EOS | Pressure range | Temperature | Max planet mass | Notes |
|-----|----------------|-------------|-----------------|-------|
| `Seager2007:iron` | 0 to $10^{16}$ Pa | 300 K (fixed) | ~50 $M_\oplus$ | Vinet + TFD |
| `Seager2007:MgSiO3` | 0 to $10^{16}$ Pa | 300 K (fixed) | ~50 $M_\oplus$ | 4th-order BME + DFT + TFD |
| `Seager2007:H2O` | 0 to $10^{16}$ Pa | 300 K (fixed) | ~50 $M_\oplus$ | Experimental + DFT + TFD |
| `WolfBower2018:MgSiO3` | 0 to $10^{12}$ Pa (1 TPa) | 0 to 16500 K | 7 $M_\oplus$ | RTpress; $P$ clamped at table edge, $T$ outside 0 to 16500 K gives no density and stops the solve; beyond the valid $T$ band of a pressure the band-edge density (see EOS physics) |
| `RTPress100TPa:MgSiO3` | $10^3$ to $10^{14}$ Pa (100 TPa) | 400 to 50,000 K | 50 $M_\oplus$ | Extended melt table; solid from WB2018 (clamped at 1 TPa, band-edge fill) |
| `PALEOS-2phase:MgSiO3` | 1 bar to 100 TPa | 100 to 100,000 K | 50 $M_\oplus$ | Solid + liquid with $\nabla_{\mathrm{ad}}$; 56%/30% grid fill |
| `PALEOS:iron` | 1 bar to 100 TPa | 100 to 100,000 K | 50 $M_\oplus$ | Unified 5-phase Fe with $\nabla_{\mathrm{ad}}$ |
| `PALEOS-API-2phase:iron-solid`, `-liquid` | 1 bar to 100 TPa (default side grid) | 300 to 100,000 K | 50 $M_\oplus$ | Solid and liquid side of Fe for a two-layer core, with $\nabla_{\mathrm{ad}}$ |
| `PALEOS:MgSiO3` | 1 bar to 100 TPa | 100 to 100,000 K | 50 $M_\oplus$ | Unified 6-phase MgSiO$_3$ with $\nabla_{\mathrm{ad}}$ |
| `PALEOS:H2O` | 0.1 Pa to 100 TPa | 100 to 100,000 K | 50 $M_\oplus$ | Unified 7-EOS H$_2$O with $\nabla_{\mathrm{ad}}$ |
| `Chabrier:H` | 1 Pa to $10^{22}$ Pa | 100 to $10^8$ K | 50 $M_\oplus$ | Pure H$_2$; use as mixing component only |
| `Analytic:*` | 0 to $10^{16}$ Pa | 300 K (fixed) | ~50 $M_\oplus$ | 2 to 12% accuracy vs. tabulated |
| `Vinet:iron_smith2018` | data from 58 GPa to 1.4 TPa; extrapolated outside, clamped at $10^{16}$ Pa | none | data end at about 4 $M_\oplus$ (32.5% core) | see [Vinet fits](eos_physics.md#vinet-fits-to-compression-experiments) for the other iron options |

### General limits

- **Mass range:** The model is designed for rocky and water-rich planets in the range $\sim 0.1$ to $50 \, M_{\oplus}$.
  Below $\sim 0.1 \, M_{\oplus}$, the assumption of hydrostatic equilibrium and the EOS parameterizations become unreliable.
  Above $\sim 50 \, M_{\oplus}$, the planet enters the gas-giant regime. The `Chabrier:H` EOS supports dissolved H$_2$ as a mixing component in the mantle, but Zalmoxis does not model a free H/He envelope as a separate structural layer.
- **Pressure range:** The Seager et al. (2007) tabulated and analytic EOS are valid up to $P \sim 10^{16}$ Pa ($10^{10}$ GPa), which exceeds central pressures for all planets within the supported mass range.
  The WolfBower2018 tables are limited to ~1 TPa; out-of-bounds pressures are clamped to the table edge (see [EOS Physics > Wolf & Bower 2018](eos_physics.md#wolf-bower-2018-temperature-dependent-eos)).
- **Temperature range, Wolf & Bower (2018) tables only:** The $P$-$T$ tables cover 0 to 16500 K. Out-of-bounds *pressures* are clamped to the table edge (see above), but *temperatures* are not: outside this grid the lookup logs an error and gives no density, and the solve stops with a `StructureSolveError`.
  The Seager et al. (2007) EOS (both tabulated and analytic) is evaluated at a fixed 300 K and carries no temperature dependence.
- **Composition:** Multi-material volume-additive mixing is supported within layers (see [Multi-material mixing](mixing.md)). Layer boundaries (inner core/outer core/mantle/ice) remain sharp. Non-condensed volatile components are smoothly suppressed to prevent unphysical density deflation.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-chabrier2019]: G. Chabrier, S. Mazevet, F. Soubiran, *[A new equation of state for dense hydrogen-helium mixtures](https://doi.org/10.3847/1538-4357/aaf99f)*, The Astrophysical Journal, 872, 51, 2019. [SciX](https://scixplorer.org/abs/2019ApJ...872...51C/abstract).
[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
