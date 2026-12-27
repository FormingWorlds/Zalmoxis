# Entropy of bridgmanite

Why does Zalmoxis raise the entropy of bridgmanite when it reads the PALEOS tables, and by how much?

The PALEOS tables of Attia et al. (2026)[^cite-attia2026] put the entropy of bridgmanite, the MgSiO$_3$ phase above 12 GPa in PALEOS, about 130 J kg$^{-1}$ K$^{-1}$ below both a mineral data set and laboratory calorimetry. The solid entropy then drops too far at 12 GPa, and the heat of melting of the deep mantle is about 17 % too large at 25 GPa.

Zalmoxis raises the entropy of bridgmanite and post-perovskite by an amount that depends only on temperature: 134 to 141 J kg$^{-1}$ K$^{-1}$ above 1000 K. The density does not change.

## Where the low entropy comes from

The atoms of a solid vibrate, and stiffer bonds give faster vibrations and less entropy. A Debye solid describes this with one number, the Debye temperature $\theta$: the higher $\theta$, the lower the entropy at a given temperature.

PALEOS takes bridgmanite from Wolf et al. (2015)[^cite-wolf2015], with $\theta = 1000$ K. That study measured volumes, and volumes say little about $\theta$: the fit gives $991 \pm 77$ K (p. 7470). Two other sources constrain the entropy better:

- **Calorimetry.** Akaogi et al. (2008)[^cite-akaogi2008] measured the heat capacity of bridgmanite at low temperature and integrated it. The entropy at 298 K and 1 bar is $57.9 \pm 0.3$ J mol$^{-1}$ K$^{-1}$ (Table 3, p. 292). A Debye solid with $\theta = 1000$ K has 44.7 in the same unit.
- **Phase equilibria.** Stixrude & Lithgow-Bertelloni (2024)[^cite-stixrude2024] fitted a set of mantle minerals to many measurements at once. Their Table C1 gives $\theta = 893 \pm 6$ K.

The correction takes $\theta$ from the phase equilibria. The calorimetry is the check: the corrected entropy at 298 K and 1 bar is 53.7 J mol$^{-1}$ K$^{-1}$, 7 % below the measured value ([validation](../Validation/bridgmanite_entropy.md#entropy-at-1-bar-against-calorimetry)).

## The correction

Zalmoxis replaces $\theta = 1000$ K by $\theta = 893$ K in one term of the free energy. With $f_\theta(T)$, the free energy in J kg$^{-1}$ of a Debye solid of MgSiO$_3$ at the temperature $T$ in K, without its zero-point part, the change is

$$
f(T) = f_{893}(T) - f_{1000}(T).
$$

All thermal properties follow from this one function:

- the entropy changes by $-\mathrm{d}f/\mathrm{d}T$;
- the heat capacities at constant pressure and at constant volume, $c_p$ and $c_v$, both change by $-T\,\mathrm{d}^2f/\mathrm{d}T^2$;
- the internal energy changes by $f - T\,\mathrm{d}f/\mathrm{d}T$.

The function does not depend on the pressure $P$, so the density $\rho$ and the thermal expansivity $\alpha$ keep their values. The adiabatic gradient $\nabla_\mathrm{ad} = \alpha P / (\rho c_p)$ follows the new heat capacity at each node of the table, and the structure solve interpolates these corrected values.

| Temperature \[K\] | Change of entropy \[J kg$^{-1}$ K$^{-1}$\] | Change of $c_p$ and $c_v$ \[J kg$^{-1}$ K$^{-1}$\] |
|---|---|---|
| 100 | 13 | 34.6 |
| 298 | 89 | 73.6 |
| 1000 | 135 | 11.8 |
| 1800 | 139 | 3.8 |
| 3000 | 140 | 1.4 |

Post-perovskite gets the same change, because PALEOS gives it a Debye temperature of 1000 K as well. Every other phase keeps the values of its table. The change covers all temperatures of the tables, from 100 K up: a change that started at 300 K would raise the entropy there by 90 J kg$^{-1}$ K$^{-1}$ in one step.

## What changes at 12 GPa

At 12 GPa PALEOS changes from pyroxene (high-pressure clinoenstatite) to bridgmanite. The denser phase has less entropy, so the solid entropy drops there.

<figure markdown="span">
  ![Entropy step at 12 GPa and its ratio to the volume step, against temperature](../assets/validation/brg_entropy_step.svg#only-light)
  ![Entropy step at 12 GPa and its ratio to the volume step, against temperature](../assets/validation/brg_entropy_step_dark.svg#only-dark)
  <figcaption>Left: the entropy of bridgmanite minus that of pyroxene at 12 GPa. Right: the entropy step divided by the volume step, the slope dP/dT of the phase boundary.</figcaption>
</figure>

At 2000 K, with both phases continued to 12 GPa, the step is -176 J kg$^{-1}$ K$^{-1}$ in the PALEOS file and -37 after the correction. Three mineral data sets give -31 to -63. This matters in a cooling mantle. SPIDER and Aragog carry entropy, so a large step at one pressure appears as a strong gradient that drives false heat flow.

In a PROTEUS run of 1 Earth mass with Aragog and the file entropy, the mantle between 8 and 12 GPa becomes solid while melt remains below it: at a melt fraction of 0.02, 16 % of the melt lies between 12 and 20 GPa. In the same run with the shifted entropy no melt remains there. These are 2 single runs, and the share depends on the planet and its atmosphere.

## What changes in the heat of melting

The heat of melting is $T_\mathrm{m}\,(s_\mathrm{liquid} - s_\mathrm{solid})$ at the melting temperature $T_\mathrm{m}$. The Clausius-Clapeyron relation gives the same heat from the melting curve and the 2 densities, without any entropy.

<figure markdown="span">
  ![Heat of melting of MgSiO3 from 13 to 135 GPa](../assets/validation/brg_heat_of_melting.svg#only-light)
  ![Heat of melting of MgSiO3 from 13 to 135 GPa](../assets/validation/brg_heat_of_melting_dark.svg#only-dark)
  <figcaption>Heat of melting from the entropies of the tables, and from the slope of the PALEOS melting curve.</figcaption>
</figure>

At 25 GPa the relation gives 3.83 MJ kg$^{-1}$, the file 4.48 and Zalmoxis 3.95.

## What changes in the structure

A higher heat capacity gives a smaller adiabatic gradient, so for one surface temperature the lower mantle and the core are cooler. In the tutorial [Integrate an adiabat and check its step size](../Tutorials/adiabat_integration.md), at a fixed pressure profile, with a surface temperature of 2515 K, the centre is 6687 K in place of 6706 K. In a solve of `input/default.toml`, with 3000 K at the surface, the centre temperature changes by 1.1 K and the radius by 5 m. Such a solve does not resolve the effect, because this is less than the scatter that the default mass tolerance allows between 2 solves of one planet ([15 K at the centre](../Validation/thermal_state.md#centre-temperature-over-round-off-starts), measured with 2515 K at the surface).

## Limits

- **Above about 40 GPa the heat of melting stays too high.** It is 8 % above Clausius-Clapeyron at 40 GPa and 37 % at 100 GPa (54 % with the file). The rest comes from the liquid, the melting curve or the densities.
- **A false heat flow stays.** Aragog computes conduction from the entropy gradient, and the remaining step gives about 6 mW m$^{-2}$ at 12 GPa in a mantle of uniform temperature (20 with the file).
- **Cold, strongly compressed bridgmanite is outside the validity.** The change does not depend on pressure, but $\theta$ rises with compression. Above 1000 K $c_p$ changes by at most 1.1 % up to 350 GPa and 1.4 % up to 1.7 TPa. At 300 K and TPa pressures the added heat capacity is too large.
- **The Debye temperature is uncertain.** Akaogi et al. (2008) derive $912 \pm 3$ K from their own data. With 912 K in place of 893 K the change at 1800 K is 26 J kg$^{-1}$ K$^{-1}$ smaller, 113 in place of 139.
- **The structure adiabat does not contain the step.** It follows $\nabla_\mathrm{ad}$, which has no entry for a phase change. See [the adiabat across 12 GPa](#the-structure-adiabat-across-12-gpa).
- **The Gibbs energies of 2 phases do not meet at their boundary.** At 25 GPa the melt lies 0.82 MJ kg$^{-1}$ above the solid in the files and 1.31 with the correction. At 12 GPa and 2000 K bridgmanite lies 1.86 MJ kg$^{-1}$ below pyroxene in the files and 2.10 with the correction. Take a heat of melting or of a phase change from the entropies, not from the internal energies.
- **The pressure of the phase change stays.** Bridgmanite starts at 12 GPa in PALEOS, and at more than 20 GPa in mineral data, where other phases lie between pyroxene and bridgmanite.

### The structure adiabat across 12 GPa

Rock that is compressed through 12 GPa at constant entropy must warm, because bridgmanite has less entropy than pyroxene. The adiabat of the structure solve does not warm there: it integrates $\nabla_\mathrm{ad}$ of the phase on each side. Below the boundary it is too cold by:

| Temperature above the boundary \[K\] | Too cold, corrected entropy \[K\] | Too cold, PALEOS file \[K\] |
|---|---|---|
| 1000 | 62 | 183 |
| 1500 | 66 | 238 |
| 2000 | 54 | 271 |

This needs rock that is not fully molten at 12 GPa. For an adiabat from the surface this means a surface temperature below about 2800 K; with the 3000 K of `input/default.toml` the rock is liquid there.

### How the entropy step affects SPIDER

SPIDER needs the corrected entropy. With the file entropy, the solid entropy at the solidus falls by 84 J kg$^{-1}$ K$^{-1}$ between 2 SPIDER nodes at 12 GPa (1 Earth mass, 40 nodes). SPIDER treats this as a stable layer without convection or mixing. In the one PROTEUS run with this setup the mantle above the layer warmed from 2500 to 3750 K, and the run stalled at a melt fraction of 0.32. In the same run with the corrected entropy no output has this layer.

## Which entropy a run uses

The choice holds for the whole Python process and for every table that is read after it ([API](../Reference/api/zalmoxis.eos.paleos_overlay.md)):

```python
from zalmoxis.eos.paleos_overlay import set_brg_entropy

set_brg_entropy('paleos')   # every table read after this line has the entropy of its file
```

The default is `'debye893'`, the corrected entropy. PROTEUS uses the default, unless its version has the field `interior_struct.zalmoxis.brg_entropy`, which then sets the option. With `debye893`, Zalmoxis reads the entropy of 4 reference states before it corrects a table. If all 4 have the PALEOS v2 entropy, it corrects the table. If all 4 have the higher entropy, it uses the table as it is. Any other table with bridgmanite stops with a `StaleTableError`.

The 4 states do not prove that a whole table is of one kind. The tables that Zalmoxis downloads are safe, because their checksum is checked. A table of your own that is corrected only in part can pass, and some of its states then get the change twice or not at all.

**Where this is checked.** [Entropy of bridgmanite](../Validation/bridgmanite_entropy.md) compares the entropy, the step and the heat of melting with these sources.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-wolf2015]: A. S. Wolf, J. M. Jackson, P. Dera, V. B. Prakapenka, *[The thermal equation of state of (Mg, Fe)SiO$_3$ bridgmanite (perovskite) and implications for lower mantle structures](https://doi.org/10.1002/2015JB012108)*, Journal of Geophysical Research: Solid Earth, 120, 7460-7489, 2015. [SciX](https://scixplorer.org/abs/2015JGRB..120.7460W/abstract).
[^cite-akaogi2008]: M. Akaogi, H. Kojitani, T. Morita, H. Kawaji, T. Atake, *[Low-temperature heat capacities, entropies and high-pressure phase relations of MgSiO$_3$ ilmenite and perovskite](https://doi.org/10.1007/s00269-008-0222-x)*, Physics and Chemistry of Minerals, 35, 287-297, 2008. [SciX](https://scixplorer.org/abs/2008PCM....35..287A/abstract).
[^cite-stixrude2024]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - III: the role of iron](https://doi.org/10.1093/gji/ggae126)*, Geophysical Journal International, 237, 1699-1733, 2024. [SciX](https://scixplorer.org/abs/2024GeoJI.237.1699S/abstract).
