# Melting curve of a MgSiO$_3$ mantle

## What this page checks

This page checks the liquidus of the option `'equilibrium'` ([why](../Explanations/mantle_melting_curve.md)), the temperature above which the rock is fully molten. By default Zalmoxis uses the published curve, `'paleos'`: Belonoshko et al. (2005)[^cite-belonoshko2005] below 2.55 GPa and Fei et al. (2021)[^cite-fei2021] above. Validation means that a test runs the real code and compares the curve with measurements, with a law of thermodynamics or with the tables. A wrong liquidus changes the temperature at which a magma ocean starts to crystallise, and the heat that it must lose. The case of the lower mantle compares the curve with measurements that were not used for its fit; the case from 1 bar to 16.5 GPa uses mostly points of the fit. Each case says why it exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details"; the [overview](index.md) lists every case.

## Melting points from 1 bar to 16.5 GPa

**Why this check exists.** A wrong constant in the law of the low-pressure part would shift the temperature of the upper mantle. The published curve is too hot there, and the case shows by how much.

**What it tests.** The test takes 17 measured points from 1 bar to 16.5 GPa. Each measurement gives the highest temperature at which a sample still held solid and the lowest at which it was liquid, or a temperature and its error; the test uses the middle. It checks 4 things:

- The root mean square (rms) of the difference to the curve is below 30 K, the error that Presnall & Gasparik (1990)[^cite-presnall1990] give for their points.
- The published curve misses this limit.
- Up to 21.64 GPa the curve stays within 30 K of 2 other laws: a fit to the 16 points of the papers above 1 bar, and the law of Presnall & Gasparik (1990), $P = 2.61\,\mathrm{GPa}\,\left[(T/1832\,\mathrm{K})^{5.39} - 1\right]$.
- A fit to the 13 values from which the curve was made gives the curve again within 1 K.

**How we know the right answer.** Boyd et al. (1964)[^cite-boyd1964], Presnall & Gasparik (1990) and Shen & Lazor (1995)[^cite-shen1995] melted MgSiO$_3$ in the laboratory. The temperatures are those of their tables, and the point at 1 bar is the interval of 20 K over which MgSiO$_3$ melts there, measured by Bowen & Andersen (1914)[^cite-bowen1914] and quoted by Boyd et al. (1964). The curve starts at 1831 K: 1 K above the lower end of this interval and 19 K below the temperature at which the last crystals melt. The pressures of Shen & Lazor (1995) are those after heating plus 7 % of thermal pressure.

**Why it matters.** These pressures hold the last melt of a magma ocean that crystallises from below.

![Melting temperature against pressure up to 26 GPa, 2 curves and the measured points](../assets/validation/mantle_melting_curve_low_pressure.svg#only-light){ width="75%" }
![Melting temperature against pressure up to 26 GPa, 2 curves and the measured points](../assets/validation/mantle_melting_curve_low_pressure_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The axes are the pressure in GPa and the melting temperature in K. Dots are measurements in a press, diamonds in a cell with laser heating. A bar shows the range of 1 measurement: from the highest temperature with solid to the lowest with liquid, or a temperature with its error. The bars of Ito & Katsura (1992)[^cite-ito1992] include their error of 50 K. For Shen & Lazor (1995) the bar is only the fluctuation of the temperature. It leaves out their random error of 50 to 100 K and an error of at most 200 K from the emissivity at high pressure. A pass means that the full line (`'equilibrium'`) follows the 17 marks up to 16.5 GPa: its rms difference is 13 K, that of the dashed line (`'paleos'`) 447 K. The plot does not show the 2 other laws. The open triangle is a sample that held liquid, so the true curve lies below it. The marks above 16.5 GPa do not count here.

**Known limit.** The case is not independent, because the curve is a fit to 13 of these 17 points, with the values that the database of Dong et al. (2025)[^cite-dong2025] lists for them. For 7 of the 13 points these values are colder than in the papers, by up to 50 K. The fit to the 16 points is therefore hotter than the curve, by at most 15 K; in this fit a point with a narrower bar counts more. The law of Presnall & Gasparik (1990) is also hotter, by at most 17.5 K up to 16.5 GPa, where their points end, and by 20.3 K at 21.64 GPa. The curve lies inside 15 of the 17 bars; at 2.51 and 3.23 GPa it is less than 3 K below the bar. At 2.51 GPa the run at the lower end of the bar already held 10 % liquid, so the melting temperature there can be at this end.

??? info "Test details"
    - Reference: Boyd et al. (1964), Table 1 and p. 2103, 9 points; Presnall & Gasparik (1990), Table 1, liquidus of the column Boundary, 6 points, and the law on p. 15773; Shen & Lazor (1995), Table 4, 2 points at the pressure after heating plus 7 % of thermal pressure.
    - Tolerance: 30 K rms, and 30 K at each pressure to the 2 other laws; the published curve must miss both. The test pins the rms of both curves to 0.1 K and the largest difference to the 2 laws, 14.6 K and 20.3 K (17.5 K at 16.5 GPa), to 0.2 K. The fit to the 13 values agrees within 1 K, and its constants, 2.60499 GPa and 5.48512, are pinned to 1 part in 10 000.
    - Data: `tests/validation/data/mgsio3_melting_points.csv`, the values of the papers, and `mgsio3_melting_curve_fit.csv` in the same folder, the 13 values of the fit.
    - Test id: `tests/test_mantle_melting_curve.py::test_melting_points_at_low_pressure` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve.py`

## Melting points of the lower mantle

**Why this check exists.** Between 21.64 and 150 GPa the curve is no fit to melting points: it comes from 2 tables and 1 point at 150 GPa. A wrong constant in the code, or wrong tables behind the constants, can put the curve away from the melting experiments.

**What it tests.** 3 comparisons, each with a limit:

- 4 points of a press at 22 to 25 GPa: the rms difference is below 250 K;
- 19 points of cells with laser heating at 26 to 62.3 GPa: the rms difference is below 250 K;
- the slope of an unweighted straight line through 20 points, the 19 cell points and the press point at 25 GPa: it differs from the slope of the curve at the same pressures by less than 2.5 standard errors.

The published curve must fail all 3. A third curve must fail the first 2. It keeps the fit at low pressure and joins it to the published laws of Deng et al. (2023)[^cite-deng2023] and Fei et al. (2021), without the tables. It stands in the test file only.

The rms difference of the curve is 109 K for the press and 182 K for the cells; that of the published curve is 983 K and 614 K, that of the third curve 375 K and 293 K. The points rise by 45.2 K per GPa, with a standard error of 4.2. The slope of the curve is 0.5 standard errors away from this value, that of the published curve 4.2 and that of the third curve 1.8.

**How we know the right answer.** The press points are those of Ito & Katsura (1992). The cell points are those of Shen & Lazor (1995), Zerr & Boehler (1993)[^cite-zerr1993] and Pierru et al. (2022)[^cite-pierru2022]. No fit of ours uses them. The 19 cell points scatter by 173 K around their own straight line.

**Why it matters.** Most of the mantle of an Earth-mass planet lies at these pressures and above.

![Melting temperature against pressure from 20 to 145 GPa, 2 curves and the measured points](../assets/validation/mantle_melting_curve_points.svg#only-light){ width="75%" }
![Melting temperature against pressure from 20 to 145 GPa, 2 curves and the measured points](../assets/validation/mantle_melting_curve_points_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The axes, lines, dots, diamonds and bars are those of the first plot. Triangles that point up are the points of Pierru et al. (2022). Open triangles that point down are samples that held liquid, so the true curve lies below them. A pass means that the full line lies near the dots at 22 to 25 GPa and near the diamonds and the triangles that point up from 26 to 62.3 GPa. The dot at 20 GPa and the 3 diamonds between 22 and 25 GPa are in none of the 3 comparisons.

**Known limits.** The test records these facts, so that a change shows, but sets no limit for them:

- The point at 150 GPa that fixes the level of the curve is not fully independent of the measurements. It lies on the law of Fei et al. (2021), who used the points of Zerr & Boehler (1993) for this law. 11 of the 19 cell points are from Zerr & Boehler (1993).
- Without these 11 points the rms differences still separate the curves (207 K, 563 K for the published curve and 277 K for the third curve), but the slope decides nothing: the published curve then passes with 1.2 standard errors.
- The sources do not all have the same sample. Pierru et al. (2022) call the sample of Zerr & Boehler (1993) (Mg$_{0.88}$Fe$_{0.12}$)SiO$_3$; the database lists it as MgSiO$_3$.
- The curve lies inside the bar of Ito & Katsura (1992) at 22 GPa and 6 to 77 K above their bars at 23 to 25 GPa. It is 125 to 210 K below the 5 points of Shen & Lazor (1995) at 23.5 to 41.7 GPa, whose temperatures fluctuated by 120 to 300 K. The 4 of these points from 29 GPa on count in the rms limit of the cells, the point at 23.5 GPa does not.
- The curve lies above 5 more points: by 248 to 317 K above 3 points between 16.5 and 25 GPa, among them a point of Kato & Kumazawa (1985)[^cite-kato1985] at 20 GPa, and by 223 and 326 K above 2 points of Pierru et al. (2022) at 65.5 and 69.5 GPa.
- From 80 to 140 GPa the curve lies 710 K (rms) above 4 points of Pierru et al. (2022). The published curve lies 746 K above them.
- 8 of 9 samples that held liquid lie below the curve: that of Ito & Katsura (1992) at 21 GPa by 34 K, less than their error of 50 K, and the 7 samples of Okuda et al. (2024)[^cite-okuda2024] by 32 to 556 K. Okuda et al. (2024) assume an error of 10 % in temperature: 6 of their samples lie within it, that at 73 GPa (556 K) does not. The shock state of Akins et al. (2004)[^cite-akins2004] at 34 GPa lies above the curve.

??? info "Test details"
    - Reference: Ito & Katsura (1992), Table 1; Shen & Lazor (1995), Table 4, at the pressure after heating plus 7 % of thermal pressure; Pierru et al. (2022), Table 2; Zerr & Boehler (1993) from the database of Dong et al. (2025).
    - Tolerance: 250 K rms for the press and for the cells; 2.5 standard errors in the slope. The published curve must miss each limit, the third curve each rms limit.
    - Data: `tests/validation/data/mgsio3_melting_points.csv`.
    - Test id: `tests/test_mantle_melting_curve.py::test_melting_points_of_the_lower_mantle` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve.py`

## The curve from the Gibbs energies

**Why this check exists.** The code holds a polynomial, not the tables. If a table changes, or if somebody mistypes a constant, the polynomial no longer belongs to the tables.

**What it tests.** The test reads energy, density and entropy of melt and bridgmanite from the tables, as Zalmoxis reads them. At 241 pressures from 21.64 to 149.9 GPa it looks for the temperature at which the Gibbs energy of the melt minus that of the solid has its value at 150 GPa. The curve must be within 1 K of this temperature.

**How we know the right answer.** Two phases that melt into each other have the same Gibbs energy. The 2 tables have different zeros of the energy, so the test uses the difference at 150 GPa and 6108.6 K, 2.2984 MJ kg$^{-1}$, in place of 0.

**Why it matters.** The curve belongs to these 2 tables only. With another melt or another bridgmanite it would be a wrong curve.

![Curve of the code minus the temperature of equal Gibbs energies, against pressure](../assets/validation/mantle_melting_curve_gibbs.svg#only-light){ width="75%" }
![Curve of the code minus the temperature of equal Gibbs energies, against pressure](../assets/validation/mantle_melting_curve_gibbs_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the difference in K. A pass means that the line stays inside the grey band of 1 K; it reaches 0.31 K at 21.7 GPa. The small waves come from the linear interpolation between the nodes of the tables.

**Known limit.** The case checks the code, not the choice of the point at 150 GPa. The test records how much this choice matters: 300 K less or more at 150 GPa moves the curve at 25 GPa by -437 or +405 K. A volume of melting that is 10 % larger or smaller at each pressure, with the slope $\Delta v/\Delta s$ followed from 150 GPa down, moves it by -403 or +370 K. The test of the next case records the last 2 numbers.

??? info "Test details"
    - Reference: equal Gibbs energies on a melting curve (analytical), solved on the tables of Zenodo record 25242964.
    - Tolerance: 1 K. With the melt of the files the temperature at 25 GPa must be 1271 K higher, with their bridgmanite 631 K higher and with both 1474 K higher, each to 2 K. The Gibbs energy difference must be 2.2984 MJ kg$^{-1}$ to 100 J kg$^{-1}$.
    - Test id: `tests/test_mantle_melting_curve_real.py::test_the_curve_from_the_gibbs_energies` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve_real.py`

## Slope of the curve and heat of melting

**Why this check exists.** The slope of a melting curve and the heat of melting belong together. A curve with another slope says that the mantle holds more or less heat than the tables do.

**What it tests.** The Clausius-Clapeyron relation gives the entropy of melting that the slope needs, $\Delta s = \Delta v / (\mathrm{d}T/\mathrm{d}P)$, with the entropy of melting $\Delta s$ in J kg$^{-1}$ K$^{-1}$ and the change of volume on melting $\Delta v$ in m$^3$ kg$^{-1}$. The heat of melting is $T \Delta s$. At 25, 40, 60, 80, 100 and 135 GPa the entropy of melting of the tables must agree with this value within 2 %. At 1 bar the solid of the tables is pyroxene. There the tables ask for a slope of 133.2 K per GPa, and the curve must have it within 10 %. The test also follows the slope $\Delta v / \Delta s$ of the tables from 150 GPa down to 25 GPa and must arrive at the curve within 2 K.

**How we know the right answer.** The relation follows from equal Gibbs energies along the curve.

**Why it matters.** The heat of melting sets how long a magma ocean needs to crystallise.

![Heat of melting of the tables minus the heat that the slope needs, in percent, against pressure](../assets/validation/mantle_melting_curve_heat.svg#only-light){ width="75%" }
![Heat of melting of the tables minus the heat that the slope needs, in percent, against pressure](../assets/validation/mantle_melting_curve_heat_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is the heat of melting of the tables minus the heat that the slope needs, in percent of the second. A pass means that the full line above 21.64 GPa lies on 0. The dashed line is the published curve: the tables hold 36 % less heat than it needs at 25 GPa and 8 % less at 135 GPa. The lines have a gap at 21.64 GPa, where the slope of the new curve changes.

**Known limit.** From 12 to 21.64 GPa the full line lies at about -73 %. The curve is measured there, but the solid of the tables is bridgmanite, and nature has other minerals. The test pins the value at 16 GPa.

??? info "Test details"
    - Reference: the Clausius-Clapeyron relation (analytical).
    - Tolerance: 2 % from 25 to 135 GPa and 10 % at 1 bar. The published curve must miss by 35.7 % at 25 GPa and 7.6 % at 135 GPa, each to 0.5 %. With the melt of the files the new curve must miss by 55 to 66 %.
    - Test id: `tests/test_mantle_melting_curve_real.py::test_the_slope_needs_the_heat_of_the_tables` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve_real.py`

## Entropy along the curve

**Why this check exists.** SPIDER and Aragog follow the entropy of the mantle. A jump of the liquidus entropy from one pressure to the next would give 2 neighbouring cells a wrong melt fraction.

**What it tests.** The test reads the entropy of the melt along the curve from 1 to 150 GPa in steps of 0.02 GPa. No step may be above 5 J kg$^{-1}$ K$^{-1}$, and the entropy may not fall. A curve with a step of 200 K at 18 GPa must fail.

**How we know the right answer.** The melt table is smooth, and the 2 parts of the curve meet at 21.64 GPa, so the entropy must be continuous.

**Why it matters.** The melt fraction of a cell follows from its entropy between solidus and liquidus.

![Entropy of the melt on the liquidus and of the solid on the solidus against pressure](../assets/validation/mantle_melting_curve_entropy.svg#only-light){ width="95%" }
![Entropy of the melt on the liquidus and of the solid on the solidus against pressure](../assets/validation/mantle_melting_curve_entropy_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The x-axes are the pressure in GPa, the y-axes the entropy in J kg$^{-1}$ K$^{-1}$. The left panel is the melt on the liquidus, the right panel the solid on the solidus, which is 0.8 times the liquidus. A pass means that the full line on the left rises without a jump. Its slope changes at 21.64 GPa.

**Known limit.** On the right the full line falls 3 times: by 23 J kg$^{-1}$ K$^{-1}$ at 8 GPa, by 35 at 12 GPa and by 15 near 147 GPa. At 12 GPa the solid of the table becomes bridgmanite, and the [entropy of bridgmanite](bridgmanite_entropy.md) discusses this fall. All 3 belong to the solid table, and the test records them.

??? info "Test details"
    - Reference: continuity (self-consistency).
    - Tolerance: 5 J kg$^{-1}$ K$^{-1}$ per 0.02 GPa, no step below 0. The falls of the solidus entropy are 23.5, 34.9 and 15.4 J kg$^{-1}$ K$^{-1}$, each to 0.5, with their lowest values at 8.32, 12.04 and 146.78 GPa.
    - Test id: `tests/test_mantle_melting_curve_real.py::test_the_melt_entropy_along_the_curve` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve_real.py`

## Tables for SPIDER and Aragog with the curve

**Why this check exists.** SPIDER and Aragog do not read the curve. They read tables of pressure and entropy, and a table that was made with another curve or with too few points gives another melting temperature.

**What it tests.** The test writes the tables of a planet of 1 Earth mass, with 1350 pressures up to 350 GPa and 280 entropies. It then reads the temperature of the melt table at the liquidus and of the solid table at the solidus, at the pressures of the table, between them and at 21.64 GPa, where the slope of the curve changes. Both must agree with the curve within 5 K. The entropy of the liquidus must be more than 600 J kg$^{-1}$ K$^{-1}$ above that of the solidus.

**How we know the right answer.** The curve is the input of the tables, so the tables must give it back.

**Why it matters.** PROTEUS uses these tables for the whole life of the mantle.

![Temperature of the tables at the 2 phase boundaries minus the curve, against pressure](../assets/validation/mantle_melting_curve_ps_tables.svg#only-light){ width="75%" }
![Temperature of the tables at the 2 phase boundaries minus the curve, against pressure](../assets/validation/mantle_melting_curve_ps_tables_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is the temperature of the tables minus that of the curve, in K; each point is the largest difference in 2.5 GPa. The full line is the melt table at the liquidus, the dashed line the solid table at the solidus. A pass means that both lines stay between the dotted lines at -5 and 5. The peak at 21.64 GPa is the change of slope of the curve, which lies between 2 pressures of the table.

**Known limit.** The peak depends on the distance between 2 pressures of the tables and on how near one of them lies to 21.64 GPa. With 1350 pressures it is at most 4 K for the tables of planets of 0.5 to 10 Earth masses. With fewer pressures it grows, to about 30 K with 150, so keep 1350.

??? info "Test details"
    - Reference: the curve that the tables were made with (self-consistency).
    - Tolerance: 5 K; the largest difference is 2.18 K at the liquidus and 1.49 K at the solidus. The published curve must be more than 700 K away at 25 GPa.
    - Test id: `tests/test_mantle_melting_curve_real.py::test_the_ps_tables_hold_the_curve` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve_real.py`

## Every state between solidus and liquidus is in the tables

**Why this check exists.** The curve is colder than the published one. A melt or a solid at a lower temperature could lie outside the range of its table.

**What it tests.** At 2000 pressures from 1 bar to the end of the tables, and at 9 temperatures from 0.8 times the liquidus to the liquidus, the melt table and the solid table must both have a value.

**How we know the right answer.** A table either has a value at a state or not.

**Why it matters.** The structure solver stops when a melt node lies outside its table.

This case has no plot: its result is that 0 of 36000 reads miss.

??? info "Test details"
    - Reference: the range of the tables.
    - Tolerance: 0 states without a value. At 0.2 times the liquidus some of the 2000 states must have no value in the melt table, so the check can fail.
    - Test id: `tests/test_mantle_melting_curve_real.py::test_every_state_between_the_curves_is_in_the_tables` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve_real.py`

## The published curve stays as it is

**Why this check exists.** The option adds a branch to a function that every run calls. A run with the default must not change.

**What it tests.** At 20007 pressures, given as one array, the default curve must have the same bits as the law of the 2 papers, written again in the test. Given one by one, they must agree to $5 \times 10^{-16}$ of the value. Above 150 GPa both options must give the same bits. A second test checks the new curve: it has no step above 0.001 K at 21.64 and 150 GPa, it rises with pressure, and at 1 bar it equals the default within $10^{-6}$ K.

**How we know the right answer.** The test holds the law with its constants: Belonoshko et al. (2005), Eq. 2, and the lower law of Fei et al. (2021), p. 5.

**Why it matters.** Stored runs with the default stay comparable with new ones.

This case has no plot, because equal bits have no difference to draw.

??? info "Test details"
    - Reference: Belonoshko et al. (2005), Eq. 2; Fei et al. (2021), p. 5.
    - Tolerance: equal bits for the array. An exponent of 0.2600000000000001 in place of 0.26 must change them.
    - Test ids: `tests/test_mantle_melting_curve.py::test_the_default_is_bit_for_bit_the_law_in_use` and `::test_the_curve_is_continuous_and_rises` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melting_curve.py`

[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-bowen1914]: N. L. Bowen, O. Andersen, *[The binary system MgO-SiO$_2$](https://doi.org/10.2475/ajs.s4-37.222.487)*, American Journal of Science, s4-37, 487-500, 1914.
[^cite-boyd1964]: F. R. Boyd, J. L. England, B. T. C. Davis, *[Effects of pressure on the melting and polymorphism of enstatite, MgSiO$_3$](https://doi.org/10.1029/JZ069i010p02101)*, Journal of Geophysical Research, 69, 2101-2109, 1964.
[^cite-presnall1990]: D. C. Presnall, T. Gasparik, *[Melting of enstatite (MgSiO$_3$) from 10 to 16.5 GPa and the forsterite (Mg$_2$SiO$_4$)-majorite (MgSiO$_3$) eutectic at 16.5 GPa: Implications for the origin of the mantle](https://doi.org/10.1029/JB095iB10p15771)*, Journal of Geophysical Research: Solid Earth, 95, 15771-15777, 1990.
[^cite-shen1995]: G. Shen, P. Lazor, *[Measurement of melting temperatures of some minerals under lower mantle pressures](https://doi.org/10.1029/95JB01864)*, Journal of Geophysical Research: Solid Earth, 100, 17699-17713, 1995.
[^cite-dong2025]: J. Dong, G.-D. Mardaru, P. D. Asimow, L. P. Stixrude, R. A. Fischer, *[Structure and Melting of Fe, MgO, SiO$_2$, and MgSiO$_3$ in Planets: Database, Inversion, and Phase Diagram](https://doi.org/10.3847/PSJ/adc717)*, The Planetary Science Journal, 6, 103, 2025.
[^cite-ito1992]: E. Ito, T. Katsura, *[Melting of Ferromagnesian Silicates Under the Lower Mantle Conditions](https://doi.org/10.1029/GM067p0315)*, in High-Pressure Research: Application to Earth and Planetary Sciences, Geophysical Monograph Series, 67, 315-322, 1992.
[^cite-zerr1993]: A. Zerr, R. Boehler, *[Melting of (Mg, Fe)SiO$_3$-Perovskite to 625 Kilobars: Indication of a High Melting Temperature in the Lower Mantle](https://doi.org/10.1126/science.262.5133.553)*, Science, 262, 553-555, 1993.
[^cite-pierru2022]: R. Pierru, L. Pison, A. Mathieu, E. Gardés, G. Garbarino, M. Mezouar, L. Hennet, D. Andrault, *[Solidus melting of pyrolite and bridgmanite: Implication for the thermochemical state of the Earth's interior](https://doi.org/10.1016/j.epsl.2022.117770)*, Earth and Planetary Science Letters, 595, 117770, 2022.
[^cite-okuda2024]: Y. Okuda, K. Hirose, K. Ohta, S. Kawaguchi-Imada, K. Oka, *[Electrical Conductivity of Dense MgSiO$_3$ Melt Under Static Compression](https://doi.org/10.1029/2024GL109741)*, Geophysical Research Letters, 51, e2024GL109741, 2024.
[^cite-akins2004]: J. A. Akins, S.-N. Luo, P. D. Asimow, T. J. Ahrens, *[Shock-induced melting of MgSiO$_3$ perovskite and implications for melts in Earth's lowermost mantle](https://doi.org/10.1029/2004GL020237)*, Geophysical Research Letters, 31, L14612, 2004.
[^cite-kato1985]: T. Kato, M. Kumazawa, *[Garnet phase of MgSiO$_3$ filling the pyroxene-ilmenite gap at very high temperature](https://doi.org/10.1038/316803a0)*, Nature, 316, 803-805, 1985.
[^cite-deng2023]: J. Deng, H. Niu, J. Hu, M. Chen, L. Stixrude, *[Melting of MgSiO$_3$ determined by machine learning potentials](https://doi.org/10.1103/PhysRevB.107.064103)*, Physical Review B, 107, 064103, 2023. [SciX](https://scixplorer.org/abs/2023PhRvB.107f4103D/abstract).
