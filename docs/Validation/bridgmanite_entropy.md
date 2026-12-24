# Entropy of bridgmanite

## What this page checks

This page checks the entropy that Zalmoxis gives to 2 solid phases of MgSiO$_3$, bridgmanite and post-perovskite. The tables of the PALEOS equation of state (EOS) hold an entropy for them that is too low, and Zalmoxis raises it when it reads the tables ([why](../Explanations/bridgmanite_entropy.md)). Validation means that a test reads the real tables with Zalmoxis and compares them with a source that PALEOS did not use: mineral data sets, laboratory calorimetry, or a law of thermodynamics. SPIDER and Aragog follow the entropy of the mantle in time, so a wrong solid entropy changes the heat that freezing releases and the heat flow across 12 GPa, where bridgmanite starts in PALEOS. In the first 4 plots solid lines with marks show the values with the entropy that Zalmoxis uses, and dotted lines those with the entropy of the PALEOS file. Each case below says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details". The [overview](index.md) lists every case of the Validation pages.

## Entropy against a mineral data set

**Why this check exists.** The correction could have the wrong sign, the wrong size or the wrong mass unit, or could reach the wrong phase. The entropy of the lower mantle would then be off by 100 J kg$^{-1}$ K$^{-1}$ or more.

**What it tests.** The test reads the entropy $s$ of bridgmanite at 28 points from 12.1 to 100 GPa and 1000 to 2500 K, and of post-perovskite at 6 points: 1000 to 3000 K at 135 GPa, and 3500 K at 140 GPa. It subtracts the entropy $s_\mathrm{ref}$ of a mineral data set at the same pressure and temperature. The difference must stay within 20 J kg$^{-1}$ K$^{-1}$ for bridgmanite and within 40 for post-perovskite.

**How we know the right answer.** Stixrude & Lithgow-Bertelloni (2024)[^cite-stixrude2024] fitted one thermodynamic model to laboratory data of many mantle minerals: volumes, heat capacities, sound speeds and phase boundaries. The software BurnMan computes the entropy from their parameters. The Debye temperature of the correction, 893 K, comes from the same data set. The check is therefore independent for the effect of pressure, for the other terms of the entropy and for post-perovskite, but not for the Debye temperature of bridgmanite. The next case uses calorimetry instead.

**Why it matters.** This entropy sets the solidus of the tables for SPIDER and Aragog at every pressure above 12 GPa.

![Entropy difference to the mineral data set, for bridgmanite against pressure and for post-perovskite against temperature](../assets/validation/brg_entropy_difference.svg#only-light){ width="85%" }
![Entropy difference to the mineral data set, for bridgmanite against pressure and for post-perovskite against temperature](../assets/validation/brg_entropy_difference_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The y-axis is $s - s_\mathrm{ref}$ in J kg$^{-1}$ K$^{-1}$. The left panel shows bridgmanite against pressure at 1000 K and 2500 K, the right panel post-perovskite against temperature. A pass means that the solid lines stay between the 2 thin grey lines, the limits. Bridgmanite lies between -5 and +14, post-perovskite between +34 and +36. The dotted lines, the PALEOS file, lie 98 to 144 below the data set; the test asserts more than 85. It also checks bridgmanite at 1500 and 2000 K, which the plot leaves out.

??? info "Test details"
    - Reference: Stixrude & Lithgow-Bertelloni (2024), computed with BurnMan 3.2.0; the values are in `tests/validation/data/slb_mgsio3_entropy.csv`.
    - Tolerance: 20 J kg$^{-1}$ K$^{-1}$ (bridgmanite), 40 J kg$^{-1}$ K$^{-1}$ (post-perovskite). The entropy of the PALEOS file must miss the data set by more than 85 at each point, which shows that the test tells the 2 entropies apart.
    - Test id: `tests/test_brg_entropy_real.py::test_bridgmanite_and_post_perovskite_entropy_match_the_2024_mineral_data` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_brg_entropy_real.py`

## Entropy at 1 bar against calorimetry

**Why this check exists.** The first case shares its Debye temperature with the correction. Measured heat capacities test this number without any mineral model.

**What it tests.** The test takes the entropy of bridgmanite at 298.15 K and compares it with the measured entropy at 1 bar. The PALEOS table holds bridgmanite only above 12 GPa. The test therefore adds the entropy that bridgmanite gains when its pressure falls from 12 GPa to 1 bar, the integral of $\alpha/\rho$ over pressure, with $\alpha$ the thermal expansivity and $\rho$ the density. The test fits the inverse, $\rho/\alpha$, of the table between 12 and 40 GPa, because it is close to a parabola in pressure, continues the fit to 1 bar, and integrates its inverse. The result must lie within 5 J mol$^{-1}$ K$^{-1}$ (50 J kg$^{-1}$ K$^{-1}$) of the measured value. This limit is our choice, about 9 % of the entropy and about 16 times the error of the measurement; the file entropy, 13.2 below, fails it.

**How we know the right answer.** Akaogi et al. (2008)[^cite-akaogi2008] measured the heat capacity of bridgmanite from 1.9 to 302 K in a calorimeter. The integral of the heat capacity over $\ln T$ is the entropy: $57.9 \pm 0.3$ J mol$^{-1}$ K$^{-1}$ at 298 K (Table 3, p. 292). A second value checks the step from 12 GPa to 1 bar: with the PALEOS file it gives 44.70, and a Debye solid with the PALEOS Debye temperature of 1000 K has 44.71.

**Why it matters.** The entropy of a solid is an integral of its heat capacity, which a calorimeter measures. The data behind the PALEOS bridgmanite are volumes, which constrain the entropy only weakly.

![Entropy difference to calorimetry at 1 bar from 298 to 2000 K](../assets/validation/brg_entropy_1_bar.svg#only-light){ width="75%" }
![Entropy difference to calorimetry at 1 bar from 298 to 2000 K](../assets/validation/brg_entropy_1_bar_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the temperature in K. The y-axis is the entropy minus the measured one, $s - s_\mathrm{measured}$, in J kg$^{-1}$ K$^{-1}$. The test asserts the first point, at 298 K: it must lie inside the bar, the limit. Zalmoxis lies 42 below the measurement there (53.66 J mol$^{-1}$ K$^{-1}$, 7 % low), the PALEOS file 131 below, and the test asserts its value, 44.70 J mol$^{-1}$ K$^{-1}$. The points at higher temperature are context, not measurements: a fit of the heat capacity from the same paper (Table 5, p. 294) continues the measured entropy. The fit holds to about 1000 K (p. 295); above that the comparison is an extrapolation. The difference goes from -42 at 298 K to +15 at 2000 K. The PALEOS file stays 124 to 154 below.

**Known limit.** Akaogi et al. (2008) derive a Debye temperature of $912 \pm 3$ K from their data (Table 3). A correction with 912 K in place of 893 K is 26 J kg$^{-1}$ K$^{-1}$ smaller at 1800 K, 113 in place of 139.

??? info "Test details"
    - Reference: Akaogi et al. (2008), Tables 3 and 5.
    - Tolerance: 5 J mol$^{-1}$ K$^{-1}$ at 298.15 K; the PALEOS file must give 44.70 within 0.05.
    - Test id: `tests/test_brg_entropy_real.py::test_bridgmanite_entropy_at_1_bar_matches_the_calorimetry` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_brg_entropy_real.py`

## Entropy step at 12 GPa

**Why this check exists.** The correction moves bridgmanite and leaves pyroxene as it is. The 2 phases meet at 12 GPa, so a wrong correction shows directly in the entropy step between them.

**What it tests.** The test takes the entropy step $\Delta s$ and the volume step $\Delta v$ from pyroxene (high-pressure clinoenstatite) to bridgmanite at 12 GPa, at 1000, 1500, 2000 and 2500 K. It continues each phase to 12 GPa from its own side, linearly in log pressure. The ratio $\Delta s/\Delta v$ must lie between 0.2 and 1.7 MPa/K.

**How we know the right answer.** The Clausius-Clapeyron relation says that this ratio is the slope $\mathrm{d}P/\mathrm{d}T$ of the boundary between 2 phases in equilibrium. Three mineral data sets, Stixrude & Lithgow-Bertelloni (2011)[^cite-stixrude2011], Stixrude & Lithgow-Bertelloni (2022)[^cite-stixrude2022] and Stixrude & Lithgow-Bertelloni (2024)[^cite-stixrude2024], give 0.46 to 1.64 MPa/K for the same 2 phases at the same points. The limits enclose the 3 sets.

**Why it matters.** SPIDER and Aragog compute heat flow from entropy gradients. An entropy step that is too large acts as a false gradient in every mesh cell near 12 GPa.

![Entropy step at 12 GPa and its ratio to the volume step, against temperature](../assets/validation/brg_entropy_step.svg#only-light){ width="85%" }
![Entropy step at 12 GPa and its ratio to the volume step, against temperature](../assets/validation/brg_entropy_step_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The x-axes are the temperature in K. The left panel shows $\Delta s$ in J kg$^{-1}$ K$^{-1}$, the right panel $\Delta s/\Delta v$ in MPa/K. Dashed lines are the 3 data sets of Stixrude & Lithgow-Bertelloni (SLB with the year). A pass means that the solid line and the dashed lines in the right panel stay between the 2 thin grey lines, and that the dotted line stays above 3 MPa/K. Zalmoxis falls from 1.60 at 1000 K to 0.32 at 2500 K; the PALEOS file gives 4.48 to 3.36.

**Known limit.** In PALEOS the boundary at 12 GPa is a fixed line and not computed from the 2 entropies, so the correction does not move it.

??? info "Test details"
    - Reference: Stixrude & Lithgow-Bertelloni (2011), Stixrude & Lithgow-Bertelloni (2022) and Stixrude & Lithgow-Bertelloni (2024), computed with BurnMan 3.2.0.
    - Tolerance: $0.2 < \Delta s/\Delta v < 1.7$ MPa/K at the 4 temperatures; the PALEOS file must give more than 3 MPa/K.
    - Test id: `tests/test_brg_entropy_real.py::test_boundary_slope_at_12_gpa_lies_in_the_range_of_3_mineral_data_sets` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_brg_entropy_real.py`

## Heat of melting at 25 GPa

**Why this check exists.** The correction raises the entropy of the solid and leaves the melt as it is. It therefore lowers the heat of melting, and this could make a good value worse.

**What it tests.** The heat of melting from the 2 tables is $T_\mathrm{m}(s_\mathrm{liquid} - s_\mathrm{solid})$ at the melting temperature $T_\mathrm{m}$. At 25 GPa it must agree within 5 % with the heat of melting from the Clausius-Clapeyron relation, $T_\mathrm{m}\,\Delta v / (\mathrm{d}T_\mathrm{m}/\mathrm{d}P)$, with $\Delta v$ the volume of the liquid minus that of the solid.

**How we know the right answer.** The relation is exact for melting in equilibrium. It uses the PALEOS melting curve, that of Fei et al. (2021)[^cite-fei2021] at this pressure, and the 2 PALEOS densities. No entropy enters, so the correction does not change it.

**Why it matters.** The heat of melting is the heat that a magma ocean must lose to freeze.

![Heat of melting from the table entropies and from the Clausius-Clapeyron relation, 13 to 135 GPa](../assets/validation/brg_heat_of_melting.svg#only-light){ width="75%" }
![Heat of melting from the table entropies and from the Clausius-Clapeyron relation, 13 to 135 GPa](../assets/validation/brg_heat_of_melting_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the heat of melting in MJ/kg. The line without marks is the Clausius-Clapeyron relation. The test asserts the point at 25 GPa: it must lie inside the bar, the limit. Zalmoxis gives 3.95 there, the relation 3.83 and the PALEOS file 4.48, which must miss the relation by more than 15 %. The other pressures are context.

**Known limit.** Above about 40 GPa the heat of melting is too high in both cases. Zalmoxis lies 8 % above the relation at 40 GPa, 37 % at 100 GPa and 52 % at 135 GPa; the PALEOS file 22 %, 54 % and 71 %.

??? info "Test details"
    - Reference: the Clausius-Clapeyron relation with the PALEOS melting curve and densities.
    - Tolerance: 5 % at 25 GPa; the PALEOS file must lie more than 15 % too high.
    - Test id: `tests/test_brg_entropy_real.py::test_heat_of_melting_at_25_gpa_follows_clausius_clapeyron` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_brg_entropy_real.py`

## One free energy behind all changed properties

**Why this check exists.** The correction changes 5 properties of a table: the entropy, the 2 heat capacities, the internal energy and the adiabatic gradient. If one of them follows another formula, the table breaks the laws of thermodynamics, and energy appears or disappears when a cell heats or cools.

**What it tests.** All changes must be derivatives of one free energy $f(T)$: the entropy $s$ changes by $-\mathrm{d}f/\mathrm{d}T$, the heat capacities at constant pressure and volume, $c_p$ and $c_v$, by $-T\,\mathrm{d}^2f/\mathrm{d}T^2$, the internal energy by $f + T\Delta s$. The product $\nabla_\mathrm{ad} c_p$, with $\nabla_\mathrm{ad}$ the adiabatic gradient, must keep its value. The test takes every 40th temperature of the table, from its first one at 100 K up, and every pressure where one of the 2 phases is stable. Density and expansivity, and every property of every other phase, must keep the exact values of the file.

**How we know the right answer.** The test computes $f$ from the Debye formula with 893 K and 1000 K and differentiates it numerically. The code uses closed formulas for each property.

**Why it matters.** SPIDER and Aragog take the temperature, the heat capacity and the adiabatic gradient from different tables and rely on their consistency.

![Change of entropy and of heat capacity against temperature, from the code and from the free energy](../assets/validation/brg_entropy_free_energy.svg#only-light){ width="85%" }
![Change of entropy and of heat capacity against temperature, from the code and from the free energy](../assets/validation/brg_entropy_free_energy_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The x-axes are the temperature in K, on a log scale. The y-axes are the change of the entropy and of the heat capacities in J kg$^{-1}$ K$^{-1}$. The line is the numerical derivative of $f$; a point is the mean change of $s$ or $c_p$ over all pressures at one temperature. A pass means that the points lie on the line. The tolerance, 0.001 %, is too small to see, and the test applies it to every pressure and also to $c_v$ and the internal energy, which the plot leaves out.

??? info "Test details"
    - Reference: the Debye free energy, differentiated numerically with 5 points.
    - Tolerance: relative $10^{-5}$ on the changes of $s$, $c_p$, $c_v$ and $u$; relative $10^{-12}$ on $\nabla_\mathrm{ad} c_p$; exact equality with the file for density and expansivity and for all other phases.
    - Test id: `tests/test_brg_entropy_real.py::test_entropy_heat_capacity_and_energy_shift_follow_one_free_energy` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_brg_entropy_real.py`
    - Related unit tests in `tests/test_paleos_overlay.py`: the option, the limits of the Debye functions, and the stop at a table with unknown entropies.

[^cite-stixrude2024]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - III: the role of iron](https://doi.org/10.1093/gji/ggae126)*, Geophysical Journal International, 237, 1699-1733, 2024. [SciX](https://scixplorer.org/abs/2024GeoJI.237.1699S/abstract).
[^cite-akaogi2008]: M. Akaogi, H. Kojitani, T. Morita, H. Kawaji, T. Atake, *[Low-temperature heat capacities, entropies and high-pressure phase relations of MgSiO$_3$ ilmenite and perovskite](https://doi.org/10.1007/s00269-008-0222-x)*, Physics and Chemistry of Minerals, 35, 287-297, 2008. [SciX](https://scixplorer.org/abs/2008PCM....35..287A/abstract).
[^cite-stixrude2011]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - II. Phase equilibria](https://doi.org/10.1111/j.1365-246X.2010.04890.x)*, Geophysical Journal International, 184, 1180-1213, 2011. [SciX](https://scixplorer.org/abs/2011GeoJI.184.1180S/abstract).
[^cite-stixrude2022]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermal expansivity, heat capacity and bulk modulus of the mantle](https://doi.org/10.1093/gji/ggab394)*, Geophysical Journal International, 228, 1119-1149, 2022. [SciX](https://scixplorer.org/abs/2022GeoJI.228.1119S/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
