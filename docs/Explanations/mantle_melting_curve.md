# Melting curve of a MgSiO$_3$ mantle

At which temperature is a mantle of MgSiO$_3$ fully molten, and why does Zalmoxis offer a second curve for this temperature?

This temperature is the liquidus, also called the melting curve on this page. It sets when a magma ocean starts to crystallise, and how much heat the ocean must lose. The option `'equilibrium'` gives a curve that is colder than the default below 150 GPa. It agrees better with melting experiments and, above 21.64 GPa, with the heat of melting in the tables.

The default, `'paleos'`, is a published curve: Belonoshko et al. (2005)[^cite-belonoshko2005] below 2.55 GPa and Fei et al. (2021)[^cite-fei2021] above. The new curve is colder by 297 K at 5 GPa, by 942 K at 21.64 GPa, where the difference is largest, and by 11 K at 135 GPa.

There are 2 reasons for a second curve:

- **The published curve is hotter than the samples that melted in the laboratory.** It misses 17 measured melting points from 1 bar to 16.5 GPa by 447 K and 19 points from 26 to 62.3 GPa by 614 K (root mean square).
- **Its slope does not fit the heat of melting in the tables.** Melt and solid have one Gibbs energy on a true melting curve. The slope of the curve then follows from the volume and the entropy of melting. With the [calculated melt](melt_heat.md) (`melt_heat = 'twostate'`) the tables hold 36 % less heat of melting at 25 GPa than the slope of the published curve needs.

## What is the new curve?

| Pressure | Liquidus | Source |
|---|---|---|
| below 21.64 GPa | $T = 1831\,\mathrm{K}\,\left(1 + P/2.613\,\mathrm{GPa}\right)^{1/5.478}$ | fit to 13 measured melting points |
| 21.64 to 150 GPa | $T = 6108.6\,\mathrm{K}\;\exp\left(a_1 x + a_2 x^2 + a_3 x^3 + a_4 x^4\right)$, $x = \ln(P/150\,\mathrm{GPa})$ | equal Gibbs energies in the tables |
| above 150 GPa | the published curve | Fei et al. (2021) |

The constants are $a_1 = 0.273855$, $a_2 = -0.0362974$, $a_3 = 0.0167075$ and $a_4 = -0.000749866$. The table rounds the constants of the first row. All digits stand as `_EQ_LOW_A_GPA`, `_EQ_LOW_C` and `_EQ_COEFFS` in `src/zalmoxis/melting_curves.py`, and [`equilibrium_liquidus`](../Reference/api/zalmoxis.melting_curves.md) evaluates the law. With all digits the parts meet within 0.001 K. The slope rises from 21 to 79 K per GPa at 21.64 GPa and falls from 11.2 to 10.6 K per GPa at 150 GPa.

## How the tables give the curve from 21.64 to 150 GPa

A solid melts at the temperature where the solid and its melt have the same Gibbs energy per mass,

$$
G = u + \frac{P}{\rho} - T s,
$$

with the internal energy $u$, the pressure $P$, the density $\rho$, the temperature $T$ and the entropy $s$. The tables of melt and bridgmanite hold $u$, $\rho$ and $s$, so this temperature follows from the tables alone, except for 1 number. The internal energies of the 2 tables start at different zeros, and the difference of the zeros is not known.

One point of a known melting curve gives this number. Zalmoxis takes the point at 150 GPa and 6108.6 K from Fei et al. (2021). The melt lies there 2.2984 MJ kg$^{-1}$ above the bridgmanite. At each lower pressure the liquidus is the temperature at which the difference has this value again.

The choice of 150 GPa is ours. Bridgmanite is the solid of the tables on the liquidus up to 154 GPa, where post-perovskite follows, so the point lies near the end of its range. Fei et al. (2021) took this law from 2 older data sets, the laser-heating points of Zerr & Boehler (1993)[^cite-zerr1993] up to 62 GPa and shock data below 180 GPa, and from their own shock state at 500 GPa. They read this state as the start of melting, but cannot exclude that the solid only became softer. If it holds melt and solid, its temperature is about 8350 K, and the lower of their 2 laws follows, which Zalmoxis uses.

The polynomial in the table above is a fit to these temperatures. It is within 0.31 K of them.

## Why measurements set the curve below 21.64 GPa

Below 21.64 GPa the same rule would give a wrong answer. The solid table changes from pyroxene to bridgmanite at 12 GPa. In nature other minerals lie between them, for example a garnet (Kato & Kumazawa (1985)[^cite-kato1985]), and the tables do not have them.

The curve is therefore a fit to 13 melting points between 0.54 and 16.5 GPa. They are from Boyd et al. (1964)[^cite-boyd1964], Presnall & Gasparik (1990)[^cite-presnall1990] and Shen & Lazor (1995)[^cite-shen1995]. The form is the law of Simon and Glatzel, with 1831 K at 1 bar. The fit takes the values from the database of Dong et al. (2025)[^cite-dong2025].

The database does not agree with the tables of the 3 papers everywhere. We take 16 points in this range from the papers; the database has 13 of them. 7 of the 13 are colder in the database, by up to 50 K, and the 2 points of Shen & Lazor (1995) have other pressures there. To see if this matters, we fit the same law to the 16 points of the papers; a point with a narrower range of temperature counts more. This new fit is hotter than the curve by at most 15 K, at 21.64 GPa. That is half of the error of 30 K that Presnall & Gasparik (1990) give for their points, so the curve keeps its constants.

21.64 GPa is the pressure at which the 2 parts cross.

## How much colder is the new curve?

| Pressure \[GPa\] | `'paleos'` \[K\] | `'equilibrium'` \[K\] | Heat of melting, `'paleos'` | Heat of melting, `'equilibrium'` |
|---|---|---|---|---|
| 25 | 3834 | 3000 | 2.37 | 1.52 |
| 60 | 4814 | 4549 | 3.22 | 2.88 |
| 100 | 5497 | 5428 | 3.82 | 3.72 |
| 135 | 5944 | 5932 | 4.18 | 4.16 |

The heat of melting is in MJ kg$^{-1}$: the entropy of melting of the tables, with the calculated melt, times the liquidus temperature. At 25 GPa it is 36 % smaller on the colder curve, because both the temperature and the entropy of melting are lower there. This number compares the 2 curves; the 36 % at the top of this page compares the tables with the slope of the published curve.

<figure markdown="span">
  ![The 2 melting curves and measured melting points from 20 to 145 GPa](../assets/validation/mantle_melting_curve_points.svg#only-light)
  ![The 2 melting curves and measured melting points from 20 to 145 GPa](../assets/validation/mantle_melting_curve_points_dark.svg#only-dark)
  <figcaption>The 2 liquidus curves and measured melting points of MgSiO<sub>3</sub>. Triangles that point down are samples that held liquid, so the true curve lies below them.</figcaption>
</figure>

At 5 GPa the liquidus is 2226 K in place of 2523 K. With a two-phase mantle the solidus is `mushy_zone_factor` times the liquidus, so it moves with the curve. A mantle that cools then starts to crystallise at a lower temperature, and at the same melt fraction it is colder. [Water in the melt](mantle_melt_water.md) lowers this liquidus and its solidus further.

## How to select the curve

Call 3 functions in Python before Zalmoxis reads the first table or curve ([API](../Reference/api/zalmoxis.eos.mantle_melting_curve.md)):

```python
from zalmoxis.eos.mantle_melting_curve import set_mantle_melting_curve
from zalmoxis.eos.melt_overlay import set_melt_heat
from zalmoxis.eos.paleos_overlay import set_brg_entropy

set_brg_entropy('debye893')               # the default
set_melt_heat('twostate')
set_mantle_melting_curve('equilibrium')
```

The choice holds for the whole Python process, and the order of the 3 calls is free. No key of the Zalmoxis config file selects the curve, so `python -m zalmoxis` uses `'paleos'`. In a config the name of the curve stays `rock_liquidus = "PALEOS-liquidus"`: this name gives the curve that the process has selected. The last step of the tutorial [Build the SPIDER P-S tables](../Tutorials/spider_tables.md#step-8-a-colder-melting-curve) builds tables with it.

Zalmoxis stops with a `ValueError` where the curve does not belong to the tables of a run:

- `set_melt_heat` is not `'twostate'` or `set_brg_entropy` is not `'debye893'`. The curve comes from these 2 tables. With the melt of the files the Gibbs energies are equal at a temperature 1271 K higher at 25 GPa, with the bridgmanite of the files 631 K higher, and with both 1474 K higher.
- A part of the silicate mantle is not a 2-phase PALEOS table, or `rock_liquidus` is not `"PALEOS-liquidus"`. The unified table `PALEOS:MgSiO3` holds the published curve in its phase column. This check runs when Zalmoxis reads the curves for a config.
- A Python program gives the structure solver or the export of P-S tables another liquidus than the selected one. Take the curve from `zalmoxis.melting_curves.mantle_liquidus()` after the 3 calls: a function that was read before keeps its curve.
- An export of P-S tables uses the default `liquidus_curve='flat'`. Its fit has 20 points and does not follow the change of slope at 21.64 GPa. Use `liquidus_curve='exact'`.

With `use_jax = true` the structure solver reads the curve from a grid in $\log P$. With this option the grid has 4096 points in place of 256, which keeps the error at the change of slope below 1 K. Without `use_jax` the solver calls the curve itself.

## Limits

- **Below 21.64 GPa the curve is a fit to measurements.** At 16 GPa the tables hold 73 % less heat of melting than the slope of the curve needs, and no curve through the measurements repairs this.
- **At 25 GPa the curve is uncertain by about 400 K.** This is not a statistical error but the effect of 2 assumed changes: 300 K in the temperature at 150 GPa, or 10 % in the volume of melting. The numbers are on the [Validation page](../Validation/mantle_melting_curve.md#the-curve-from-the-gibbs-energies).
- **8 of 9 samples that held liquid lie below the curve,** by 32 to 556 K. 7 of them, at 39 to 73 GPa, are from Okuda et al. (2024)[^cite-okuda2024], who assume an error of 10 % in temperature. 6 of these 7 lie within this error, the one at 73 GPa (556 K) does not. The curve can still be too hot there. The other one, at 21 GPa, is 34 K below the curve, less than its error of 50 K.
- **From 80 to 140 GPa the curve lies about 700 K above 4 measured points** of Pierru et al. (2022)[^cite-pierru2022]. The published curve does so too, because both follow Fei et al. (2021) near 150 GPa.
- **The solidus is an assumption and not a measurement.** Pure MgSiO$_3$ melts at 1 temperature, except below about 0.13 GPa (Presnall & Gasparik 1990), where it melts over an interval (20 K at 1 bar). The factor 0.8 between solidus and liquidus stands for a mantle rock.
- **The entropy of the solidus falls in 3 places:** by 23 J kg$^{-1}$ K$^{-1}$ at 8 GPa, by 35 at 12 GPa, where the solid of the table becomes bridgmanite, and by 15 near 147 GPa.

**Where this is checked.** [Melting curve of a MgSiO$_3$ mantle](../Validation/mantle_melting_curve.md) compares the curve with measured melting points, with the Gibbs energies of the tables and with the Clausius-Clapeyron relation.

[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-kato1985]: T. Kato, M. Kumazawa, *[Garnet phase of MgSiO$_3$ filling the pyroxene-ilmenite gap at very high temperature](https://doi.org/10.1038/316803a0)*, Nature, 316, 803-805, 1985.
[^cite-boyd1964]: F. R. Boyd, J. L. England, B. T. C. Davis, *[Effects of pressure on the melting and polymorphism of enstatite, MgSiO$_3$](https://doi.org/10.1029/JZ069i010p02101)*, Journal of Geophysical Research, 69, 2101-2109, 1964.
[^cite-presnall1990]: D. C. Presnall, T. Gasparik, *[Melting of enstatite (MgSiO$_3$) from 10 to 16.5 GPa and the forsterite (Mg$_2$SiO$_4$)-majorite (MgSiO$_3$) eutectic at 16.5 GPa: Implications for the origin of the mantle](https://doi.org/10.1029/JB095iB10p15771)*, Journal of Geophysical Research: Solid Earth, 95, 15771-15777, 1990.
[^cite-shen1995]: G. Shen, P. Lazor, *[Measurement of melting temperatures of some minerals under lower mantle pressures](https://doi.org/10.1029/95JB01864)*, Journal of Geophysical Research: Solid Earth, 100, 17699-17713, 1995.
[^cite-dong2025]: J. Dong, G.-D. Mardaru, P. D. Asimow, L. P. Stixrude, R. A. Fischer, *[Structure and Melting of Fe, MgO, SiO$_2$, and MgSiO$_3$ in Planets: Database, Inversion, and Phase Diagram](https://doi.org/10.3847/PSJ/adc717)*, The Planetary Science Journal, 6, 103, 2025.
[^cite-okuda2024]: Y. Okuda, K. Hirose, K. Ohta, S. Kawaguchi-Imada, K. Oka, *[Electrical Conductivity of Dense MgSiO$_3$ Melt Under Static Compression](https://doi.org/10.1029/2024GL109741)*, Geophysical Research Letters, 51, e2024GL109741, 2024.
[^cite-pierru2022]: R. Pierru, L. Pison, A. Mathieu, E. Gardés, G. Garbarino, M. Mezouar, L. Hennet, D. Andrault, *[Solidus melting of pyrolite and bridgmanite: Implication for the thermochemical state of the Earth's interior](https://doi.org/10.1016/j.epsl.2022.117770)*, Earth and Planetary Science Letters, 595, 117770, 2022.
[^cite-zerr1993]: A. Zerr, R. Boehler, *[Melting of (Mg, Fe)SiO$_3$-Perovskite to 625 Kilobars: Indication of a High Melting Temperature in the Lower Mantle](https://doi.org/10.1126/science.262.5133.553)*, Science, 262, 553-555, 1993.
