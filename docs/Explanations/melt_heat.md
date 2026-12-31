# Heat of the MgSiO$_3$ melt

How much heat does a silicate melt hold, and why does Zalmoxis offer a second MgSiO$_3$ melt next to that of the PALEOS tables?

Zalmoxis can calculate the melt from its own free energy, with the option `'twostate'`. A mantle at the liquidus has less heat to lose before it is solid when it has this melt, except near 1 bar, where both melts have nearly the same entropy. The default, `'paleos'`, reads the melt from the table files.

The reason is the heat capacity. The melt in the PALEOS tables of Attia et al. (2026)[^cite-attia2026] has $6.5\,R$ per atom at 1 bar and 1831 K. Values from calorimetry are 4.25 (Lange & Navrotsky (1992)[^cite-lange1992]) and 4.32 (Stebbins et al. (1984)[^cite-stebbins1984]). In the lower mantle the entropy of melting with the PALEOS melt is 2.5 to $2.8\,R$ per atom. Simulations of 3 groups give 1.0 to 1.7 (Stixrude & Karki (2005)[^cite-stixrude2005], De Koker & Stixrude (2009)[^cite-dekoker2009], Deng et al. (2023)[^cite-deng2023]). Here $R$ is the gas constant, and $R$ per atom is 414 J kg$^{-1}$ K$^{-1}$ for MgSiO$_3$. The liquidus is the temperature above which the mantle rock is fully molten. Zalmoxis has several curves for it. Every number on a liquidus on this page belongs to the curve [`PALEOS-liquidus`](../How-to/configuration.md#melting-curve-selection); another curve gives other numbers.

## Why the melt of the files has a higher heat capacity

PALEOS takes the melt from Luo & Deng (2025)[^cite-luo2025]. They simulated 60 states of the melt between 2200 and 14000 K with ab initio molecular dynamics, which computes the forces between the atoms from quantum mechanics. To these states they fitted the free energy $F(V, T)$ of Wolf & Bower (2018)[^cite-wolf2018], with the volume per atom $V$ and the temperature $T$. Every property of the melt follows from this one function.

This free energy fixes how the heat capacity changes with temperature. At constant volume it is

$$
c_v = \tfrac{3}{2} k + \frac{m\,b(V)}{T_0} \left(\frac{T}{T_0}\right)^{m-1}
$$

per atom, with the Boltzmann constant $k$, $T_0 = 3000$ K, an energy $b(V)$ and $m = 0.6$. The second term falls with temperature as $T^{-0.4}$, so a melt with enough heat capacity at 5000 K has too much at 2000 K. The simulated energies do not follow this: on the coldest isotherm, 2200 K, they lie on average 140 meV per atom above the energies that the published constants give (1 meV per atom is 4.8 kJ kg$^{-1}$).

## The added 2-level term

Zalmoxis adds one term to the free energy of Wolf & Bower (2018):

$$
F_2 = -c\,k\,T \ln\left(1 + \mathrm{e}^{-D/T}\right), \qquad c = c_0 \left(\frac{V}{V_0}\right)^{x_c}, \qquad D = D_0 \left(\frac{V}{V_0}\right)^{x_D}.
$$

Here $V_0 = 13.72$ Å$^3$ is the reference volume of the part of Wolf & Bower (2018), and $x_c$ and $x_D$ are fitted exponents. The term describes $c$ places per atom that are either in a low state or in a state higher by the energy $k D$. The places take up heat only while they change from one state to the other:

- far below the temperature $D$ all are in the low state, and the heat capacity of the term is 0;
- near $T = 0.4\,D$ it has its maximum, $0.44\,c\,k$;
- far above $D$ both states are equally full, the heat capacity goes back to 0, and the entropy of the term ends at $c\,k \ln 2$.

The heat capacity can therefore rise and then fall. The fit gives $c_0 = 4.04$ and $D_0 = 13888$ K, and the gap $D$ grows when the melt is compressed.

**This term is our choice, and we know of no paper that uses it for this melt.** It is a convenient form with a bounded heat capacity. The fit does not show that the melt has 2 states.

Every column of the liquid table follows from the one free energy: pressure $P = -\partial F/\partial V$, entropy $s = -\partial F/\partial T$, internal energy $u = F + T s$, and from these the density, the thermal expansivity, both heat capacities and the adiabatic gradient. The columns therefore obey the laws of thermodynamics together.

## How the constants were made

The free energy has 16 constants. The exponent $m = 0.6$ keeps its published value. A least-squares fit gives the other 15 from:

- the energy and the pressure of the 60 simulated states, with errors of 20 meV per atom, and of 0.5 GPa and 1 % of the pressure;
- the volume of the melt at 1 bar from 1673 to 2100 K, from the density model of Lange (1997)[^cite-lange1997];
- **the heat capacity at 1 bar and 1831 K, as $4.4 \pm 0.2\,R$ per atom**, which includes both values from calorimetry;
- the target that a dense liquid exists at 1 bar up to 5300 K, near the 5322 K of the published constants; with the fitted constants it exists up to 5298.7 K.

The heat capacity at 1 bar is therefore partly an input and not a prediction. The [validation page](../Validation/melt_heat.md) says which cases are independent of the fit.

The entropy and the internal energy need a zero. The entropy of melting at 1 bar and 1831 K is that of PALEOS, 41.99 J mol$^{-1}$ K$^{-1}$, so both melts have the entropy 3202 J kg$^{-1}$ K$^{-1}$ there. The internal energy gives melt and PALEOS solid the same Gibbs energy at this point.

## What changes on the liquidus

| Pressure \[GPa\] | Liquidus \[K\] | Entropy, `'paleos'` | Entropy, `'twostate'` | $c_p$, `'paleos'` | $c_p$, `'twostate'` |
|---|---|---|---|---|---|
| 0.0001 | 1831 | 3202 | 3202 | 2698 | 1725 |
| 25 | 3834 | 4533 | 4122 | 2395 | 1993 |
| 135 | 5944 | 4762 | 4312 | 2292 | 2191 |
| 1000 | 10004 | 4596 | 4118 | 2319 | 2387 |

Entropy and heat capacity $c_p$ at constant pressure are in J kg$^{-1}$ K$^{-1}$. The density changes by 0.9 % at 1 GPa and by at most 0.6 % between 5 and 1000 GPa. The heat capacity is not lower everywhere: at 1 bar between 4100 and 5160 K it is up to 6 % higher than that of the PALEOS melt.

<figure markdown="span">
  ![Entropy of melting of bridgmanite on the liquidus against pressure](../assets/validation/melt_heat_entropy_of_melting.svg#only-light)
  ![Entropy of melting of bridgmanite on the liquidus against pressure](../assets/validation/melt_heat_entropy_of_melting_dark.svg#only-dark)
  <figcaption>Entropy of melting on <code>PALEOS-liquidus</code> with both melts, and the values of 3 groups of simulations. The dashed line is the value that the slope of this curve needs (see Limits).</figcaption>
</figure>

The heat of melting is the entropy of melting times the melting temperature. The [entropy of bridgmanite](bridgmanite_entropy.md) is here the default one. At 25 GPa the calculated melt gives 2.37 MJ kg$^{-1}$ in place of 3.95 with the PALEOS melt. At 135 GPa it gives 4.18 in place of 6.85.

## What changes in a planet

A melt with less heat capacity warms more when it is compressed. An adiabat that starts at 3000 K at 1 bar reaches 5334 K at 135 GPa in place of 5193 K.

The planet of this example has 1 Earth mass, 3000 K at the surface, a core of 32.5 % of the mass (`PALEOS:iron`), the mantle `PALEOS-2phase:MgSiO3`, the liquidus `PALEOS-liquidus`, a solidus at 0.8 times the liquidus (`mushy_zone_factor = 0.8`), and the other physical settings of `input/default.toml`. With the calculated melt its centre is 160 K warmer and its radius 10 km larger. These are means of 5 solves with each melt, whose surface temperatures are 3000 K and the next 4 floating-point numbers; the 25 pairs of one solve with each melt give 157 to 163 K and 8.6 to 11.2 km.

In the pressure-entropy tables for SPIDER and Aragog, the liquidus lies nearer to the solidus. The last step of the tutorial [Build the SPIDER P-S tables](../Tutorials/spider_tables.md#step-7-a-melt-with-less-heat) prints both.

The entropy on the liquidus has its maximum at 142 GPa (145 GPa with the PALEOS melt) and falls above it. By default the [written liquidus](ps_tables.md#liquidus-entropy-plateau) stays level there, so the melt at the written liquidus is too hot. With the calculated melt the error is larger: 149 K in place of 133 K at the top of tables up to 350 GPa, and 2103 K in place of 1833 K at the top of tables up to 2400 GPa. With `liquidus_curve='exact'` and the resolution that PROTEUS uses (1350 pressures, 280 entropies) the melt table gives the liquidus of both melts within 0.2 K at its pressures and within 1.2 K between them.

## How to select the melt

Call `set_melt_heat` in Python before Zalmoxis reads the first table ([API](../Reference/api/zalmoxis.eos.melt_overlay.md)):

```python
from zalmoxis.eos.melt_overlay import set_melt_heat

set_melt_heat('twostate')   # for every table read after this line
```

The choice holds for the whole Python process. No key of the Zalmoxis config file selects it, so `python -m zalmoxis` uses `'paleos'`.

The option needs the solid and the liquid table as 2 files, the mantle `PALEOS-2phase:MgSiO3`. The default mantle, the unified table `PALEOS:MgSiO3`, holds the melting curve of the PALEOS melt, so Zalmoxis stops with a `StaleTableError` when a run reads it with `'twostate'`. An export accepts it as the first argument when both 2-phase files are given, because it then takes no entropy from it; `compute_surface_entropy` and `compute_entropy_adiabat` need the 2 melting curves too. It is never accepted in the place of the solid or the liquid file. The [API page](../Reference/api/zalmoxis.eos.melt_overlay.md) lists the liquid tables that the option accepts.

Zalmoxis calculates the melt on the nodes of the liquid table when it reads the table, which takes about 3 s once per process. The files on disk do not change. With [water in the melt](mantle_melt_water.md) the entropy of every melt state rises by the entropy of dilution.

## Where the melt has no value

A liquid that is hot and at low pressure expands until it is no longer a dense liquid. At 1 bar this happens at about 5300 K. Above this temperature the free energy has a dense liquid only above a pressure that rises with temperature.

- 54 of the 182398 states of the PALEOS table have no dense liquid, all at 5329 K and below 0.031 GPa. They have no value, and Zalmoxis logs their number.
- A structure solve stops with a `StructureInvariantError` when a melt node of the accepted mantle lies outside the table. With `'paleos'` it uses the nearest state.
- A pressure-entropy export for SPIDER and Aragog fills such a node from its neighbour and writes 0 for it in the file `valid_mask_melt.dat`, as for every other missing state.
- **The pressure-temperature tables for Aragog have no such mask.** They hold the number 1e-15 at every missing state, also for the PALEOS melt. At low pressure they start above 5248 K with both melts. They start above 5329 K from 0.013 GPa with the PALEOS melt, and from 0.031 GPa with the calculated melt. The grid that PROTEUS uses for 1 Earth mass (200 pressures up to 350 GPa, 200 temperatures) has the same missing nodes with both melts.
- The pressure-entropy export looks for the hottest state of each pressure at 50 temperatures between the liquidus and the highest temperature of its first argument, so a table can end below the hottest melt. At 1 bar the melt has values up to 5248 K, and the tables of the [tutorial](../Tutorials/spider_tables.md) end near 4870 K.

## Limits

- **The melt does not fit the slope of `PALEOS-liquidus` below about 80 GPa.** The Clausius-Clapeyron relation gives the entropy of melting from the 2 densities and the slope of the melting curve. On this curve, which follows Fei et al. (2021)[^cite-fei2021] above 2.55 GPa, the calculated melt is below this value by 36 % at 25 GPa, 26 % at 60 GPa and 8 % at 135 GPa. The PALEOS melt, with its own densities, is above its value by 3 %, 17 % and 52 %. The simulations have melting curves of their own. A [colder melting curve](mantle_melting_curve.md) removes this misfit above 25 GPa.
- **No measurement tests the heat capacity at 1 bar between 2500 and 4000 K.** It rises there from 4.3 to $5.6\,R$ per atom.
- **Calorimetry gives the heat capacity at 1 bar to about $0.2\,R$ per atom.** Both values are sums of oxide values, and the error of MgO alone is 0.18 for the value of Stebbins et al. (1984). The mean energies of the simulated states at 2200 and 3000 K agree with both values within this error ([validation](../Validation/melt_heat.md#cold-states-predicted-from-calorimetry)).
- **The entropy of melting can still be too high.** The values of Deng et al. (2023) are lower by 0.1 to $0.5\,R$ per atom.
- **Shock data do not all agree.** The calculated melt is on average 870 K colder than shocked glass (1380 K with the PALEOS melt), and it is too light for shocked enstatite ([validation](../Validation/melt_heat.md#shocked-melt)).
- **Above 1161 GPa both melts are an extrapolation.** This is the highest pressure of the 60 simulated states. Use the calculated melt from 1 bar to this pressure.
- **On the liquidus, melt and solid do not have the same Gibbs energy.** On a true melting curve the 2 energies are equal. Here they agree at 1 bar, where the energy of the melt is fixed. From there to 12 GPa the calculated melt lies up to 0.47 MJ kg$^{-1}$ below the solid. Near 12 GPa the solid table changes from pyroxene to bridgmanite, and its Gibbs energy falls by about 2 MJ kg$^{-1}$. In nature the energies of 2 phases are equal where one changes to the other; the 2 parts of the table [do not fit together](bridgmanite_entropy.md) in this way. Above 12 GPa the melt therefore lies above the solid, by 1.83 MJ kg$^{-1}$ at 25 GPa (1.31 with the PALEOS melt). The 2 energies cross near 1.71 TPa (0.40 TPa with the PALEOS melt), and at higher pressures the melt lies below the solid again. Take a heat of melting from the entropies, not from the internal energies.
- **The tidal rheology of PROTEUS keeps the melt of the file** ([Coupling to PROTEUS](proteus_coupling.md#eos-table-generation)).

**Where this is checked.** [Heat of the MgSiO$_3$ melt](../Validation/melt_heat.md) compares the melt with simulations, calorimetry, shock data and a second script.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-lange1992]: R. A. Lange, A. Navrotsky, *[Heat capacities of Fe$_2$O$_3$-bearing silicate liquids](https://doi.org/10.1007/BF00310746)*, Contributions to Mineralogy and Petrology, 110, 311-320, 1992. [SciX](https://scixplorer.org/abs/1992CoMP..110..311L/abstract).
[^cite-stebbins1984]: J. F. Stebbins, I. S. E. Carmichael, L. K. Moret, *[Heat capacities and entropies of silicate liquids and glasses](https://doi.org/10.1007/BF00381840)*, Contributions to Mineralogy and Petrology, 86, 131-148, 1984. [SciX](https://scixplorer.org/abs/1984CoMP...86..131S/abstract).
[^cite-dekoker2009]: N. de Koker, L. Stixrude, *[Self-consistent thermodynamic description of silicate liquids, with application to shock melting of MgO periclase and MgSiO$_3$ perovskite](https://doi.org/10.1111/j.1365-246X.2009.04142.x)*, Geophysical Journal International, 178, 162-179, 2009. [SciX](https://scixplorer.org/abs/2009GeoJI.178..162D/abstract).
[^cite-stixrude2005]: L. Stixrude, B. Karki, *[Structure and Freezing of MgSiO$_3$ Liquid in Earth's Lower Mantle](https://doi.org/10.1126/science.1116952)*, Science, 310, 297-299, 2005. [SciX](https://scixplorer.org/abs/2005Sci...310..297S/abstract).
[^cite-deng2023]: J. Deng, H. Niu, J. Hu, M. Chen, L. Stixrude, *[Melting of MgSiO$_3$ determined by machine learning potentials](https://doi.org/10.1103/PhysRevB.107.064103)*, Physical Review B, 107, 064103, 2023. [SciX](https://scixplorer.org/abs/2023PhRvB.107f4103D/abstract).
[^cite-luo2025]: H. Luo, J. Deng, *[Thermophysical States of MgSiO$_3$ Liquid up to Terapascal Pressures: Implications for Magma Oceans in Super-Earths and Sub-Neptunes](https://doi.org/10.1029/2024JE008678)*, Journal of Geophysical Research: Planets, 130, e2024JE008678, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008678L/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
[^cite-lange1997]: R. A. Lange, *[A revised model for the density and thermal expansivity of K$_2$O-Na$_2$O-CaO-MgO-Al$_2$O$_3$-SiO$_2$ liquids from 700 to 1900 K: extension to crustal magmatic temperatures](https://doi.org/10.1007/s004100050345)*, Contributions to Mineralogy and Petrology, 130, 1-11, 1997. [SciX](https://scixplorer.org/abs/1997CoMP..130....1L/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
