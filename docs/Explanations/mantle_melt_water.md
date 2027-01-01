# Water in the melt of the mantle

At which temperature does a mantle start to crystallise when its melt holds water?

At a lower one than a dry mantle. Water goes into the melt and hardly into the crystals, and a diluted melt freezes at a lower temperature, as salt water does. With 4 wt% of water in the melt, the [melting curve of a MgSiO$_3$ mantle](mantle_melting_curve.md) falls by 136 K at 1 bar and by 271 K at 135 GPa. A cooling mantle with water therefore starts to crystallise at a lower temperature, and at the same melt fraction it is colder.

The option `mantle_melt_water` lowers the liquidus, the temperature above which the rock is fully molten, by this amount. You set it in Python ([how](#how-to-select-the-water-content)), not in the config file. It takes the mass of the water per mass of the melt with its water, in wt%. The default is 0, which leaves every curve and every table as it is.

## The law

Crystals and melt are in balance when the silicate has the same chemical potential in both. Dissolved water dilutes the silicate of the melt and lowers its chemical potential. The balance then moves to a lower temperature,

$$
T_\mathrm{wet}(P) = \frac{T_\mathrm{dry}(P)}{1 + \lambda / \Delta S(P)}, \qquad \lambda = -\frac{R}{M} \ln\left(1 - x_\mathrm{OH}\right),
$$

with

- $T_\mathrm{dry}$, the liquidus without water, from the melting curve `'equilibrium'`;
- $\Delta S$, the entropy of melting in J kg$^{-1}$ K$^{-1}$: the entropy of the melt minus that of the solid;
- $\lambda$, the entropy that 1 kg of silicate gains when it is diluted;
- $R$, the gas constant, and $M = 59$ g mol$^{-1}$, the mean mass of 1 mol of oxides in a silicate melt;
- $x_\mathrm{OH}$, the share of OH among the moles of OH and silicate. Each H$_2$O gives 2 OH.

This is Eq. 13 and 14 of Hirschmann et al. (2009)[^cite-hirschmann2009] for an ideal mixture.

**Example.** 100 g of melt with 4 wt% of water hold 0.444 mol of OH and 96 g, or 1.627 mol, of silicate. Then $x_\mathrm{OH} = 0.214$ and $\lambda = 34.0$ J kg$^{-1}$ K$^{-1}$. At 135 GPa $\Delta S$ is 711 J kg$^{-1}$ K$^{-1}$, so the liquidus falls from 5932 to 5661 K.

## The entropy of melting comes from the tables

Hirschmann et al. (2009) use a constant $\Delta S$ of 400 J kg$^{-1}$ K$^{-1}$ for the upper mantle. In the tables of melt and solid $\Delta S$ changes with pressure, and Zalmoxis follows them: with straight lines in $\ln(1 + P/10\,\mathrm{GPa})$ between 9 pressures from 0 to 1700 GPa. This fit gives 424 J kg$^{-1}$ K$^{-1}$ at 1 bar, 503 at 25 GPa and 711 at 135 GPa. It falls to 529 at 1700 GPa and stays there at higher pressures. It is within 4.5 % of the tables up to 1700 GPa. A constant 400 would lower the liquidus at 135 GPa by 465 K in place of 271 K.

## How far the curve falls

The table gives $\lambda$ and, at 4 pressures, how far the liquidus falls.

| Water \[wt%\] | $\lambda$ \[J kg$^{-1}$ K$^{-1}$\] | 1 bar \[K\] | 25 GPa \[K\] | 60 GPa \[K\] | 135 GPa \[K\] |
|---|---|---|---|---|---|
| 1 | 9.0 | 38 | 53 | 63 | 74 |
| 2 | 17.7 | 73 | 102 | 122 | 144 |
| 4 | 34.0 | 136 | 190 | 230 | 271 |
| 8 | 63.5 | 239 | 336 | 411 | 487 |
| 15 | 108.3 | 372 | 531 | 658 | 784 |
| 24 | 158.0 | 497 | 717 | 901 | 1079 |
| 36 | 217.6 | 621 | 906 | 1155 | 1391 |

The solidus is the temperature below which the rock is fully solid. In a two-phase mantle it is `mushy_zone_factor` times the liquidus, so it falls by the same share. The figure compares the law with melting runs of peridotite, a mantle rock, by Tenner et al. (2012)[^cite-tenner2012].

<figure markdown="span">
  ![Fall of the melting temperature of peridotite at 3.5 GPa against the water in the melt](../assets/validation/mantle_melt_water_peridotite.svg#only-light)
  ![Fall of the melting temperature of peridotite at 3.5 GPa against the water in the melt](../assets/validation/mantle_melt_water_peridotite_dark.svg#only-dark)
  <figcaption>Fall of the melting temperature at 3.5 GPa. Dots: melting runs of peridotite. Full line: the law of the code. Dashed line: the law with water as molecules.</figcaption>
</figure>

## What changes in the heat of melting

A mantle that cools from the liquidus to the solidus must lose the heat of melting. SPIDER and Aragog, 2 codes that follow this cooling, read pressure-entropy tables. In these tables the heat follows from the entropies of melt and solid. So the tables need the entropy of a diluted melt, and Zalmoxis adds $\lambda$ to every melt state. Density, heat capacity and the solid stay as they are.

With 4 wt% of water the heat of melting falls by 7 % at 1 bar and by 5 % at 135 GPa, because both the liquidus and the solidus are colder. Without $\lambda$ it would fall by 11 % and 8 %.

## Colder melt than in the PALEOS file

The PALEOS file of the melt ends at a lowest temperature at each pressure, at 0.50 to 0.68 of the liquidus without water. With water the liquidus is colder, and above 12 wt% a part of the melt of a partly molten mantle would be colder than the file near 20 GPa. Zalmoxis therefore calculates the melt at colder temperatures too, from the same [free energy](melt_heat.md). At each pressure it goes down to the share of the wet liquidus at which the file ends for the dry one. With 36 wt% of water the solidus at 20 GPa is 1511 K, 309 K below the end of the file. From the one to the other the density rises by 2 %, the heat capacity by 6 %, and the entropy falls by 14 %.

Without water, no state is added.

## How to select the water content

The option needs the two-phase mantle `PALEOS-2phase:MgSiO3`; the default mantle stops with a `StaleTableError` ([why](melt_heat.md#how-to-select-the-melt)). A structure solve also needs `rock_liquidus = "PALEOS-liquidus"` in the config ([melting curve selection](../How-to/configuration.md#melting-curve-selection)).

Call 4 functions in Python before Zalmoxis reads the first table or curve ([API](../Reference/api/zalmoxis.eos.mantle_melt_water.md)):

```python
from zalmoxis.eos.mantle_melt_water import set_mantle_melt_water
from zalmoxis.eos.mantle_melting_curve import set_mantle_melting_curve
from zalmoxis.eos.melt_overlay import set_melt_heat
from zalmoxis.eos.paleos_overlay import set_brg_entropy

set_brg_entropy('debye893')               # the default
set_melt_heat('twostate')
set_mantle_melting_curve('equilibrium')
set_mantle_melt_water(4.0)                # wt% of the melt with its water
```

The choice holds for the whole Python process, and the order of the calls is free. After the calls, take the liquidus from `zalmoxis.melting_curves.mantle_liquidus()` and derive the solidus from it. The last step of the tutorial [Build the SPIDER P-S tables](../Tutorials/spider_tables.md#step-9-water-in-the-melt) builds tables with water. No key of the Zalmoxis config file selects the water content.

- 0 and every value from 0.01 to 40 wt% are accepted. Another value stops with a `ValueError`.
- Above 15 wt% Zalmoxis logs a warning, because no liquidus of MgSiO$_3$ is measured there.
- Above 24 wt% it logs 2 more warnings: how much the law puts the melting temperature too high, and how much the heat of melting of the tables is too high ([limits](#limits)). The function `known_errors` returns these sentences.
- The structure solve, the entropy adiabat and the export of the pressure-entropy tables stop with a `ValueError` when the curve is not `'equilibrium'`, when their liquidus was read for another water content, or when their solidus is not the same share, at most 1, of the liquidus at each pressure. Read the curves again after each call that changes an option: without water and with the curve `'paleos'` these functions accept any curve.
- This export also stops when $\Delta S$ of its melt and solid differs from the law by more than 6 %. This happens for tables that reach beyond about 2060 GPa. The structure solve does not compare $\Delta S$ with the tables, so do not use the option for a planet with a higher pressure in the mantle.

## What the option assumes

- **All water is OH.** If the law counted the water as H$_2$O molecules, the curve would fall too little. That form misses 13 of 49 samples of MgSiO$_3$ by more than 50 K. The form with OH misses 1 sample by more than 50 K.
- **The crystals hold no water.**
- **One water content holds at every pressure and at every time.** In a planet the melt that remains becomes wetter while the mantle crystallises. The option does not follow this. Choose the content for the stage that matters.
- **Water changes no density, heat capacity or viscosity.** Water that a structure solve [mixes into the mantle](mixing.md) changes the density and is a separate setting. Zalmoxis does not take the water content of one from the other.

## Limits

- **Above 13 GPa the law is hardly tested.** Samples of MgSiO$_3$ test it at 6 and 13 GPa, and runs of peridotite at 3.5 GPa. Between 14 and 25 GPa there are experiments on mantle rock with large errors of the water content. We know of no melting point with a known water content at higher pressures. In the lower mantle the law rests on the ideal mixture and on $\Delta S$ of the tables.
- **Above 24 wt% the curve is too hot at 14 to 24 GPa.** In 10 experiments of Kawamoto (2004)[^cite-kawamoto2004] with 24 to 40 wt% mantle rock melts at a lower temperature than the law gives, by 164 K in the mean and 225 K at most ([all experiments](../Validation/mantle_melt_water.md#mantle-rock-with-up-to-60-wt-of-water)). In 7 experiments of Litasov & Ohtani (2002)[^cite-litasov2002] at 19.5 to 25 GPa with 2 to 10 wt% the law falls too far instead, by 85 K in the mean.
- **The law keeps $\Delta S$ of the dry liquidus.** In the tables $\Delta S$ is smaller at a lower temperature. The temperature at which the Gibbs energies of the diluted melt and the solid of the tables are equal is therefore lower than the law:

    | Water \[wt%\] | 25 GPa \[K\] | 135 GPa \[K\] |
    |---|---|---|
    | 4 | 5 | 11 |
    | 8 | 17 | 31 |
    | 24 | 89 | 141 |
    | 36 | 152 | 232 |

- **Water lowers the heat of melting of the tables too little.** With 25 to 36 wt% the heat is 2 to 8 % higher below 800 GPa than the enthalpies of melt and solid give, and at most 1.2 % higher with 8 wt%. The cause is the limit above: the curve is too hot, so the melt at the liquidus and the solid at the solidus are too hot. At 1400 GPa, the deepest mantle of 8 Earth masses, the heat is 14 % too high with 36 wt%.
- **The melt of a very wet mantle is colder than every simulation of the melt.** The coldest simulated state behind the melt of the tables has 2200 K. Without water the solidus is below this temperature up to 22 GPa, and with 36 wt% up to 39 GPa. No data test the density, the entropy and the heat capacity of the melt there.
- **Between 13 and 24 wt% the law is too strong for peridotite at 3.5 GPa.** It is within 38 K of 12 runs with less than 13 wt% and falls up to 91 K too far for 4 runs with 16.5 to 23.4 wt%.
- **1 sample of MgSiO$_3$ does not fit.** At 13 GPa and 1700 $^\circ$C a sample with 11.9 wt% held no crystals, 171 K below the curve.
- **Liquidus and solidus fall by the same share.** In a rock with a fixed amount of water, the first melt holds most of the water, so the true solidus falls further.

**Where this is checked.** [Water in the melt of the mantle](../Validation/mantle_melt_water.md) compares the law with melting runs, with its source paper and with the heat of melting.

[^cite-hirschmann2009]: M. M. Hirschmann, T. Tenner, C. Aubaud, A. C. Withers, *[Dehydration melting of nominally anhydrous mantle: The primacy of partitioning](https://doi.org/10.1016/j.pepi.2009.04.001)*, Physics of the Earth and Planetary Interiors, 176, 54-68, 2009.
[^cite-kawamoto2004]: T. Kawamoto, *[Hydrous phase stability and partial melt chemistry in H$_2$O-saturated KLB-1 peridotite up to the uppermost lower mantle conditions](https://doi.org/10.1016/j.pepi.2003.06.003)*, Physics of the Earth and Planetary Interiors, 143-144, 387-395, 2004.
[^cite-litasov2002]: K. Litasov, E. Ohtani, *[Phase relations and melt compositions in CMAS-pyrolite-H$_2$O system up to 25 GPa](https://doi.org/10.1016/S0031-9201(02)00152-8)*, Physics of the Earth and Planetary Interiors, 134, 105-127, 2002.
[^cite-tenner2012]: T. J. Tenner, M. M. Hirschmann, M. Humayun, *[The effect of H$_2$O on partial melting of garnet peridotite at 3.5 GPa](https://doi.org/10.1029/2011GC003942)*, Geochemistry, Geophysics, Geosystems, 13, Q03016, 2012.
