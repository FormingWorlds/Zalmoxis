# When hydrogen mixes with silicate or water

Which part of a planet can hold hydrogen in one fluid with its neighbours?
At a given pressure and composition, the binodal is the temperature that separates one fluid from two.
Above this temperature the mixture is homogeneous.
Below it, fluids of different compositions can coexist.

Zalmoxis uses this boundary to weight the hydrogen contribution to density.
A prescribed inventory of [hydrogen dissolved in the mantle](mixing.md#hydrogen-dissolved-in-the-mantle) counts in full.
The model here applies to a uniform mixture, or to a volatile profile that uses `global_miscibility`.

## How does a phase boundary change density?

Hydrogen can have a high density and still separate from silicate.
Zalmoxis therefore multiplies the [density weight](mixing.md) by a second weight for miscibility.
If both silicate and water occur in the same layer, the smaller miscibility weight applies.

Let $T$ be the local temperature, $T_\mathrm{b}$ the binodal temperature and $\Delta T$ the transition width, all in K.
The miscibility weight is

$$
\sigma = \frac{1}{1+\exp[(T_\mathrm{b}-T)/\Delta T]} .
$$

At the boundary the weight is one half.
With the default width of 50 K, the weight rises from about 0.02 to 0.98 over 400 K.
A small weight reduces the hydrogen contribution to the volume and mass in the local density average.
It does not transfer hydrogen to the atmosphere or calculate the mass that remains in solution.
[Hydrogen shared between melt and gas](hydrogen_saturation.md) does both for a planet with a given mass of hydrogen.

**Where this is checked.** [Phase boundaries](../Validation/miscibility.md). The [volume of dissolved hydrogen](../Validation/equation_of_state.md#volume-of-h2-dissolved-in-silicate-melt) has no such weight and is checked separately.

## How much hydrogen does the silicate mixture contain?

The answer depends on the units used to count silicate.
Gilmore & Stixrude (2026)[^cite-gilmore2026] count one MgO and one SiO$_2$ per MgSiO$_3$.
For comparison, Rogers et al. (2025)[^cite-rogers2025] count one MgSiO$_3$.

Let $w$ be the hydrogen mass fraction in the binary pair.
The molar masses $M_\mathrm{H_2}$ and $M_\mathrm{sil}$ refer to molecular hydrogen and MgSiO$_3$, in kg/mol.
For $u$ units per MgSiO$_3$, the hydrogen mole fraction is

$$
x=\frac{w/M_\mathrm{H_2}}{w/M_\mathrm{H_2}+u(1-w)/M_\mathrm{sil}}.
$$

At 1% hydrogen by mass, $x$ is about 0.201 for $u=2$ and 0.335 for $u=1$.
The [Python function](../Reference/api/zalmoxis.binodal.md) takes a mass fraction so the choice of law also selects the composition scale.

**Where this is checked.** [Fluid simulations](../Validation/miscibility.md#one-fluid-or-two-in-the-simulations).

## How does the code find the silicate boundary?

Two fluids in equilibrium have equal chemical potentials for both components.
A straight line tangent to the molar Gibbs energy at two compositions gives this condition.
The contact points are the hydrogen-poor and hydrogen-rich compositions.

The model uses Eq. 8 of Gilmore & Stixrude (2026) or Eq. 7 of Rogers et al. (2025).
Let $G$ be the molar Gibbs energy of mixing in J/mol, $R$ the gas constant in J/(mol K) and $P$ pressure in GPa.
The parameters $A$ and $B$ set the interaction energy in J/mol and $\tau$ sets its temperature scale in K.
The table lists $A$ and $B$ in kJ/mol, so multiply them by 1000 before use.

$$
G=RT[x\ln x+(1-x)\ln(1-x)]
  +x(1-x)[A(1-x)+Bx]\left(1-\frac{T}{\tau}-\frac{P}{35\,\mathrm{GPa}}\right).
$$

| Law | $u$ | $A$ (kJ/mol) | $B$ (kJ/mol) | $\tau$ (K) |
|---|---:|---:|---:|---:|
| `gilmore2026` (default) | 2 | 75 | 424 | 4400 |
| `rogers2025` | 1 | -6.26 | 786 | 4670 |

For a fixed difference in $\ln[x/(1-x)]$ between fluids, equal slopes give the temperature.
Equal tangent intercepts then determine the compositions.
The code checks both chemical potentials and the stability of each fluid.
At the critical point the two compositions coincide.

Only the combination $(1-P/(35\,\mathrm{GPa}))/T$ varies with pressure and temperature in $G/(RT)$.
The code can therefore tabulate the boundary at zero pressure and multiply its temperature by $1-P/(35\,\mathrm{GPa})$.

**Where this is checked.** [A second solution from the lower convex hull](../Validation/miscibility.md#two-ways-to-find-the-coexisting-fluids).

## How does water differ from silicate?

For water, pressure can favour separation.
The critical pressure is the lowest pressure at which two fluids can coexist at a given temperature for positive excess volume.
Each composition has its own boundary.

Gupta et al. (2025)[^cite-gupta2025] use the H$_2$ mole fraction $x$ in H$_2$ and H$_2$O.
Their dimensionless asymmetry parameter $\lambda$ sets the transformed fraction $y=x/[x+\lambda(1-x)]$.
In this variable the two compositions are $y$ and $1-y$.

The interaction energy $W=W_H-TW_S+P W_V(T)$ is in J/mol.
Here $W_H$ is the enthalpy in J/mol, $W_S$ the entropy in J/(mol K), and $W_V$ the volume coefficient in J/(mol GPa).
Eq. A7 gives the boundary where

$$
W = RT\,\frac{\ln[(1-y)/y]}{1-2y}.
$$

At $y=1/2$ the ratio tends to 2, which gives the critical curve in Eq. A8.
At 2000 K the critical pressure is 7.74 GPa.
For $x=0.6$, separation starts at 9.95 GPa.
The calculation uses the median parameters in Table 1 and the temperature dependence in Eqs. A5 and A6.

**Where this is checked.** [Water at fixed composition](../Validation/miscibility.md#hydrogen-and-water-at-fixed-composition).

## Where do the models apply?

These laws describe fluids.
The code can evaluate a weight in a cold mantle, but the laws do not predict the solubility of hydrogen in a solid.

- The default silicate law holds the value at 10 GPa for larger pressures. The simulations span 1.41 to 10.42 GPa. Below their range the code extrapolates.
- The comparison law follows the printed pressure term and gives zero boundary temperature at and above 35 GPa.
- The water weight uses a minimum boundary temperature of 647 K. Below 300 K the weight of a binary water mixture is zero. This prescription does not locate a freezing curve.
- A negative pressure, a mass fraction outside 0 to 1, a temperature of zero or less, or an unknown law stops the calculation with a `ValueError`. The configuration needs a positive `binodal_T_scale`, while the Python functions also take a width of zero for a sharp boundary.
- A pure component has no binary separation boundary. Its miscibility weight is one.
- The density weight of a hydrogen and water pair uses its composition. The mass balance of a volatile profile classifies water with the critical curve, also when the profile prescribes hydrogen. The two can differ: for 1 wt% water and 3 wt% H$_2$ at 10 GPa and 1588 K, the weight of this pair is 1, but the water does not count as miscible, because the critical temperature is 2184 K. In a shell with silicate, the silicate boundary near 2540 K still keeps this hydrogen out of the density.

**Where this is checked.** [Limits of the measured compositions](../Validation/miscibility.md#hydrogen-content-of-the-melt).

## Configuration

Set the positive width in the [equation of state configuration](../How-to/configuration.md#binodal-miscibility-suppression-parameters-h2-containing-mixtures-only).
The layer composition selects the partners automatically.

```toml
[EOS]
mantle = "PALEOS:MgSiO3:0.97+Chabrier:H:0.03"
binodal_T_scale = 50.0
```

The [worked profile](../Tutorials/hydrogen_boundary.md) locates the boundary in depth.
The [validation cases](../Validation/miscibility.md) compare both laws and show the limits of the melt compositions.

[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026. [SciX](https://scixplorer.org/abs/2026Natur.650...60G/abstract).
[^cite-gupta2025]: A. Gupta, L. Stixrude, H. E. Schlichting, *[The miscibility of hydrogen and water in planetary atmospheres and interiors](https://doi.org/10.3847/2041-8213/adb631)*, The Astrophysical Journal Letters, 982, L35, 2025. [SciX](https://scixplorer.org/abs/2025ApJ...982L..35G/abstract).
[^cite-rogers2025]: J. G. Rogers, E. D. Young, H. E. Schlichting, *[Redefining interiors and envelopes: hydrogen-silicate miscibility and its consequences for the structure and evolution of sub-Neptunes](https://doi.org/10.1093/mnras/staf1940)*, Monthly Notices of the Royal Astronomical Society, 544, 3496-3511, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.544.3496R/abstract).
