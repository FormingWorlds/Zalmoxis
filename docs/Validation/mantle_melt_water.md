# Water in the melt of the mantle

## What this page checks

This page checks the option `mantle_melt_water` ([why](../Explanations/mantle_melt_water.md)), which lowers the melting curve of a MgSiO$_3$ mantle by the water in its melt. The liquidus is the temperature above which the rock is fully molten. Validation means that a test runs the real code and compares it with a known answer. The answer comes from experiments, the paper of the law, thermodynamics or, in 2 cases, the tables and curves of the code. A wrong fall of the liquidus changes when a magma ocean starts to crystallise and how much heat it must lose. Each case says why it exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details"; the [overview](index.md) lists every case.

The law is $T_\mathrm{wet} = T_\mathrm{dry} / (1 + \lambda / \Delta S)$. Here $T_\mathrm{wet}$ is the liquidus with water and $T_\mathrm{dry}$ the one without, both in K. $\Delta S$ is the entropy of melting on the dry liquidus, and $\lambda$ is the entropy that 1 kg of silicate gains when water dilutes it, both in J kg$^{-1}$ K$^{-1}$. The water is given in wt%: 100 times the mass of the water over the mass of the melt with its water.

## The water contents of the source paper

**Why this check exists.** The entropy of dilution counts 2 OH for each H$_2$O. With 1 mol of solute for each H$_2$O the liquidus would fall too little.

**What it tests.** The test takes 4 falls of the melting temperature of mantle rock: 190, 170, 370 and 500 K at 2.8, 3.45, 7.2 and 13.4 GPa. For each fall it asks how much water is needed, with $\lambda$ from the code. As in the paper, $\Delta S$ is 400 J kg$^{-1}$ K$^{-1}$ and the dry temperature is that of dry peridotite, a mantle rock. The answers are 6.0, 5.0, 11.4 and 15.4 wt%. The case does not use the liquidus or $\Delta S(P)$ of the code.

**How we know the right answer.** Hirschmann et al. (2009)[^cite-hirschmann2009] give about 6, 5, 11.5 and 14.5 to 17 wt% for the same falls, from the same law.

**Why it matters.** The water content of a run is a number in wt%. This case shows that the number means the same as in the source paper.

![Water content that the law needs for 4 falls of the melting temperature, and the values of the source paper](../assets/validation/mantle_melt_water_source.svg#only-light){ width="75%" }
![Water content that the law needs for 4 falls of the melting temperature, and the values of the source paper](../assets/validation/mantle_melt_water_source_dark.svg#only-dark){ width="75%" }

**How to read the plot.** Each group of marks is 1 of the 4 falls, named by its pressure. The y-axis is the water in the melt in wt%. The dots are the values of the paper, and their bars show the limit of the test. The diamonds are the law of the code. A pass means that each diamond lies within its bar. The squares count water as molecules and lie more than 3 wt% too high.

??? info "Test details"
    - Reference: Hirschmann et al. (2009), Eq. 13 and 14 and p. 65 and 66.
    - Tolerance: 0.5 wt% for the first 3 values and 1.25 wt% for the last, which the paper gives as a range. Water as molecules must be more than 3 wt% too high.
    - Test id: `tests/test_mantle_melt_water.py::test_the_law_gives_the_water_contents_of_the_source` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water.py`

## Melting runs of MgSiO$_3$ with water

**Why this check exists.** The dry liquidus and the fall with water act together in a run. If one of them is far off, crystals and melt appear at wrong temperatures.

**What it tests.** In 49 samples MgSiO$_3$ was heated with 4.3 to 15.2 wt% of water, 35 samples at 6 GPa and 14 at 13 GPa. A sample that kept crystals was colder than the liquidus, a sample without crystals was hotter. The test asks for each sample if it lies on the right side of the wet curve. 43 samples do, 5 others miss the curve by 15 to 34 K, and 1 misses it by 171 K.

**How we know the right answer.** Novella et al. (2017)[^cite-novella2017] melted the samples in a multi-anvil press. The table of each experiment is in the PhD thesis of Novella (2013)[^cite-novella2013].

**Why it matters.** This is the rock and the kind of melt that the tables describe, so the case checks the curve that a run uses.

![Samples with and without crystals and the liquidus with and without water at 6 and 13 GPa](../assets/validation/mantle_melt_water_samples.svg#only-light){ width="95%" }
![Samples with and without crystals and the liquidus with and without water at 6 and 13 GPa](../assets/validation/mantle_melt_water_samples_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The x-axis is the water of the whole sample in wt%, the y-axis the temperature in $^\circ$C. Full dots held crystals, open dots held only melt. Crystals hold almost no water, so the melt beside them is wetter than the sample. Samples with the same pressure, water and temperature share 1 dot. The full line is the liquidus of the code: a sample with this water content loses its last crystal there. The dashed line, the liquidus without water, is context. The test passes with 43 samples on the right side of the full line. The other 6 held only melt and lie below it, 5 of them by 15 to 34 K and 1 by 171 K. 2 of them share a dot. For 11 samples at 6 GPa the temperature is an estimate from the heating power.

**Known limit.** At 13 GPa, 1700 $^\circ$C and 11.9 wt% a sample held no crystals, although it lies 171 K below the curve. The test names this sample and does not hide it in an average.

??? info "Test details"
    - Reference: Novella et al. (2017) and Tables 5.1 to 5.3 of the thesis. The data are in `tests/validation/data/mgsio3_water_melting.csv`.
    - Tolerance: 6 samples on the wrong side, 5 of them by at most 50 K, each miss to 1 K. The dry curve must miss 13 samples by more than 50 K, water as molecules 13, the fall that Katz et al. (2003)[^cite-katz2003] fitted 12, and 111 g for 1 mol of silicate 9.
    - Test id: `tests/test_mantle_melt_water.py::test_samples_with_and_without_crystals` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water.py`

## Melting runs of peridotite with water

**Why this check exists.** The case above cannot tell an error of the dry liquidus from an error of the fall. This case checks the fall alone.

**What it tests.** Tenner et al. (2012)[^cite-tenner2012] melted peridotite at 3.5 GPa with water. For 16 runs they give the water in the melt, and how much colder the run was than dry peridotite with the same share of melt. The test gives the dry temperature and the water content of each run to the law and compares the 2 falls. For the 12 runs with less than 13 wt% the law falls 4 K too far on average, and the largest difference is 38 K.

**How we know the right answer.** The water in each melt follows from the mass balance of the run. The fall is the temperature that Eq. 6 of Tenner et al. (2012) gives for dry peridotite with the same share of melt, minus the temperature of the run. Eq. 6 also corrects for the Mg number of the sample and for CO$_2$ in the melt.

**Why it matters.** Rock of a real mantle is not pure MgSiO$_3$. The case shows that the law also holds for its melt below 13 wt% of water.

![Fall of the melting temperature of peridotite at 3.5 GPa against the water in the melt](../assets/validation/mantle_melt_water_peridotite.svg#only-light){ width="75%" }
![Fall of the melting temperature of peridotite at 3.5 GPa against the water in the melt](../assets/validation/mantle_melt_water_peridotite_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the water in the melt in wt%, the y-axis the fall of the melting temperature in K. The dots are the 16 runs. The full line is the law of the code at the median dry temperature of the runs, so a dot can lie a little beside the line and still agree. The dashed line counts water as molecules. A pass means that the 12 runs below 13 wt% are off by less than 15 K on average and by less than 50 K each, and the other 4 by less than 100 K each.

**Known limit.** The 4 runs with 16.5 to 23.4 wt% fell less than the law says, by up to 91 K. At such water contents the law is too strong.

??? info "Test details"
    - Reference: Tenner et al. (2012), Table 5 and Eq. 6. The data are in `tests/validation/data/peridotite_water_melting.csv`.
    - Tolerance: below 13 wt% 15 K for the mean and 50 K for each run, above it 100 K for each run. No fall, the fall of Katz et al. (2003), water as molecules and 33.5 g for 1 mol of silicate must each miss both limits below 13 wt%.
    - Test id: `tests/test_mantle_melt_water.py::test_drop_of_the_melting_temperature_of_peridotite` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water.py`

## A melting run at 24 GPa

**Why this check exists.** The other melting runs end at 13 GPa, and most of a mantle has a higher pressure. Without this case a law with no fall at 24 GPa would pass.

**What it tests.** The test lowers 2480 $^\circ$C, the temperature at which bridgmanite melts at 24 GPa, with the law and 13 wt% of water. The law gives 2037 $^\circ$C.

**How we know the right answer.** In run S7705 of Xie et al. (2024)[^cite-xie2024] a melt with about 13 wt% of water lay beside bridgmanite and stishovite at 2100 $^\circ$C.

**Why it matters.** The liquidus in the lower mantle sets where the first crystals of a deep magma ocean form.

![Melting temperature of bridgmanite at 24 GPa against the water in the melt, and 1 melting run](../assets/validation/mantle_melt_water_24_gpa.svg#only-light){ width="75%" }
![Melting temperature of bridgmanite at 24 GPa against the water in the melt, and 1 melting run](../assets/validation/mantle_melt_water_24_gpa_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the water in the melt in wt%, the y-axis the melting temperature in $^\circ$C. The full line is the law of the code, the dashed line counts water as molecules, and the dot is the run. A pass means that the dot lies within 100 K of the full line.

**Known limit.** This case is weak. The melt is that of a peridotite, 2 kinds of crystals are present, and its water content is an estimate. We know of no melting point with a known water content at higher pressures.

??? info "Test details"
    - Reference: Xie et al. (2024), Table 1 and p. 5.
    - Tolerance: 100 K. No fall and water as molecules must miss it.
    - Test id: `tests/test_mantle_melt_water.py::test_the_wet_point_at_24_gpa` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water.py`

## Mantle rock with up to 60 wt% of water

**Why this check exists.** The melt of a wet planet can hold more water than in the cases above. The log names the error of the law above 24 wt%, and this case holds the numbers of that line.

**What it tests.** The test takes 90 experiments of 7 studies with up to 60 wt% of water in the melt, at 1 to 25 GPa. For each it compares the fall of the law with the measured fall. It calls the law directly, so it can go above the 40 wt% that a run accepts. The table gives the mean difference of each study in each pressure range. Below 0 the law falls too little. The line of the log uses only the 10 single experiments between 24 and 40 wt%. They come from both rows of Kawamoto (2004)[^cite-kawamoto2004], without the 2 experiments above 40 wt%, so no row has the mean of the log line.

| Study | Pressure \[GPa\] | Water \[wt%\] | Experiments | Law minus data \[K\] |
|---|---|---|---|---|
| Gaetani & Grove (1998)[^cite-gaetani1998] | 1 to 3 | 0 to 8 | 14 | 6 |
| Hall (1999)[^cite-hall1999] | 1.5 | 2 to 19 | 19 | 19 |
| Hall (1999)[^cite-hall1999] | 3 | 3 to 8 | 11 | -39 |
| Hirose & Kawamoto (1995)[^cite-hirose1995], Hirose (1997)[^cite-hirose1997] | 1 to 3 | 0 to 22 | 12 | -36 |
| Kawamoto & Holloway (1997)[^cite-kawamoto1997] | 5 to 7.5 | 46 to 57 | 4 | 101 |
| Kawamoto & Holloway (1997)[^cite-kawamoto1997] | 10 to 11 | 46 to 60 | 3 | -21 |
| Litasov & Ohtani (2002)[^cite-litasov2002] | 10 to 17 | 2 to 15 | 8 | -41 |
| Litasov & Ohtani (2002)[^cite-litasov2002] | 19.5 to 25 | 2 to 10 | 7 | 85 |
| Kawamoto (2004)[^cite-kawamoto2004] | 14 to 17 | 29 to 48 | 7 | -162 |
| Kawamoto (2004)[^cite-kawamoto2004] | 20 to 24 | 27 to 40 | 5 | -152 |

**How we know the right answer.** Hirschmann et al. (2009)[^cite-hirschmann2009] collected the experiments in their Fig. 10. We read the points from the figure 2 times, and the readings agree within 0.2 wt% and 2.5 K. The measured fall is the temperature at which dry rock has the same melt fraction, minus the temperature of the experiment.

**Why it matters.** A user of a very wet mantle must know in which direction the melting curve is wrong and by how much.

![Fall of the law minus the measured fall against the water in the melt, for 90 experiments on mantle rock](../assets/validation/mantle_melt_water_studies.svg#only-light){ width="75%" }
![Fall of the law minus the measured fall against the water in the melt, for 90 experiments on mantle rock](../assets/validation/mantle_melt_water_studies_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the water in the melt in wt%, the y-axis the fall of the law minus the measured fall in K. Each mark is 1 experiment, and its shape gives the pressure. On the line at 0 the law agrees with the experiment. Below this line the law falls too little, so its melting temperature is too high. The test passes when each mean is that of the table and, below 24 wt%, less than 90 K from 0. Between 24 and 40 wt% all 10 triangles must lie below 0, with the mean and the lowest value of the log line, -164 and -225 K, within 1.5 K.

**Known limit.** The water contents come from the missing part of a chemical analysis of the quenched melt or from a mass balance, both with a large error. The figure gives the pressure only as the range in the table, and the test takes its middle. The figure does not give the melt fractions. The law therefore starts from the solidus of dry peridotite, as the curves in the figure do. This temperature is too low for an experiment with much melt. If it were 100 K higher, the 10 experiments between 24 and 40 wt% would miss by 135 K in the mean in place of 164 K.

??? info "Test details"
    - Reference: Fig. 10 of Hirschmann et al. (2009), with the dry solidus of Hirschmann (2000)[^cite-hirschmann2000] and, at high pressure, of Eq. 2a of Hirschmann et al. (2009). The data are in `tests/validation/data/peridotite_water_studies.csv`.
    - Tolerance: 90 K for the mean of each study and pressure range with less than 24 wt%. Between 24 and 40 wt% the mean and the lowest value to 1.5 K, and each of the 10 experiments below 0. Water as molecules must miss these 10 by more than 300 K in the mean.
    - Test id: `tests/test_mantle_melt_water.py::test_mantle_rock_with_up_to_60_wt_pct_of_water` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water.py`

## The entropy of melting of the tables

**Why this check exists.** The law divides $\lambda$ by the entropy of melting $\Delta S$. The code holds $\Delta S$ as 9 numbers. If they do not belong to the tables, the liquidus falls by a wrong amount.

**What it tests.** At 1200 pressures from 1 bar to 1700 GPa the test takes the entropy of the melt minus that of the solid from the tables, on the dry liquidus. $\Delta S$ of the code must agree within 4.5 %. Below 400 GPa this error of the fit moves the liquidus by at most 6.5 K at 4 wt% and by 10.8 K at 8 wt%.

**How we know the right answer.** The 9 numbers of the code are a fit to the 2 tables that a run reads. The case checks that the numbers still belong to these tables. It does not compare them with a measurement.

**Why it matters.** A constant 400 J kg$^{-1}$ K$^{-1}$, which fits the upper mantle, would give a fall at 135 GPa that is 70 % too large.

![Entropy of melting of the tables and of the law against pressure](../assets/validation/mantle_melt_water_entropy.svg#only-light){ width="75%" }
![Entropy of melting of the tables and of the law against pressure](../assets/validation/mantle_melt_water_entropy_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the entropy of melting $\Delta S$ in J kg$^{-1}$ K$^{-1}$. The full line comes from the tables, the dashed line from the code. A pass means that the 2 lines lie on each other within 4.5 %. The dotted line is the constant 400 J kg$^{-1}$ K$^{-1}$. The steps between 10 and 22 GPa have 2 causes. The solid table changes from pyroxene to bridgmanite at 12 GPa, and the slope of the dry liquidus changes at 21.64 GPa.

**Known limit.** The law keeps $\Delta S$ of the dry liquidus also at lower temperatures, where $\Delta S$ of the tables is smaller. The curve is therefore hotter than the temperature at which the Gibbs energies of the diluted melt and the solid are equal. A second test finds this temperature in the tables. The curve is too hot by:

| Water \[wt%\] | 25 GPa \[K\] | 135 GPa \[K\] |
|---|---|---|
| 4 | 5 | 11 |
| 8 | 17 | 31 |
| 15 | 46 | 76 |
| 24 | 89 | 141 |
| 36 | 152 | 232 |

??? info "Test details"
    - Reference: the liquid table with `melt_heat = 'twostate'` and the solid table with `brg_entropy = 'debye893'` (self-consistency).
    - Tolerance: 4.5 % at each pressure; the largest and smallest error, 4.3 and -3.4 %, to 0.1 %. The constant value must miss by more than 40 %. The temperatures of the table above: 0.6 K.
    - Test id: `tests/test_mantle_melt_water_real.py::test_the_entropy_of_melting_is_that_of_the_tables`, `::test_the_curve_against_the_gibbs_energies_of_the_wet_tables` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water_real.py`

## The heat of melting with water

**Why this check exists.** The melt of the tables gains the entropy $\lambda$. Without it, or with the wrong sign, a mantle with water would hold too little heat.

**What it tests.** The heat of melting is here the heat that takes 1 kg from the solid at the solidus to the melt at the liquidus. The test calculates it in 2 ways at 10 pressures from 1 bar to 1400 GPa, the deepest mantle of 8 Earth masses, and for 1 to 40 wt% of water. The first way is that of SPIDER and Aragog: the mean temperature times the entropy step of the tables. The second way adds enthalpies. Up to 8 wt% both must fall with water by the same share. At 4 wt% the heat falls by 7 % at 1 bar and by 5 % at 135 GPa. At more water the first way falls too little. Above 24 wt% the test compares this error with stored values: the heat left of that of dry rock by the first way, over the same for the second way.

**How we know the right answer.** An ideal mixture has no heat of mixing. Its enthalpy is the sum of the enthalpies of its parts, so the heat follows from the enthalpies of melt and solid in the tables. The test takes the dry liquidus as the temperature at which the 2 phases balance, which gives the heat of melting there. From 21.64 to 150 GPa the liquidus was made in this way. At other pressures this is an assumption, and the errors below depend on it.

**Why it matters.** The heat of melting sets how long a magma ocean needs to crystallise.

![Change of the heat of melting with water at 1 bar and 135 GPa](../assets/validation/mantle_melt_water_heat.svg#only-light){ width="95%" }
![Change of the heat of melting with water at 1 bar and 135 GPa](../assets/validation/mantle_melt_water_heat_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The 2 panels show 1 bar and 135 GPa, 2 of the 10 pressures. The x-axis is the water in the melt in wt%, the y-axis the change of the heat of melting against dry rock in percent. The dots come from the tables, the full line from the enthalpies. A pass means that the dots lie on the full line up to 8 wt%, and above it by the known error at higher contents. The distance in the plot is in percentage points of the dry heat, so it is smaller than the errors below. The dashed line leaves out $\lambda$ and falls too far.

**Known limit.** Of the heat of dry rock, the tables keep too much: 2 to 8 % too much below 800 GPa with 25 to 36 wt% of water, and at most 1.2 % with 8 wt%. The law keeps the entropy of melting of the dry liquidus, so the curve is too hot, and so are the melt and the solid at the 2 ends of the interval. At 1400 GPa it is 14 % too much with 36 wt%.

The heat itself has another error, which dry rock has too. Without water the first way gives 6 to 7 % less heat than the enthalpies, because it melts the rock at 0.9 times the liquidus in the mean. With 36 wt% the heat is between 4 % too low and 6 % too high.

The test uses the states of melt and solid, not the written tables. At 7, 8 and 12 GPa the solid changes its structure, and a table blurs the jump of its entropy. For 36 wt%, 1350 pressures and 286 entropies to 350 GPa give each of the 2 errors within 0.5 percentage points of that of the states at 99.8 % of the pressures. A coarse table with 300 pressures and 120 entropies to 1400 GPa changes them between 5 and 15 GPa: the error of the heat itself by up to 4 points, that against dry rock by up to 3. The mean over all pressures changes by less than 0.1 points in both tables.

??? info "Test details"
    - Reference: the enthalpy of an ideal mixture (analytical).
    - Tolerance: 0.5 percentage points up to 2 wt%, 0.7 at 4 wt%, 1 at 8 wt%, 2.7 at 16 wt% and 4.5 at 24 wt%. At 25, 29, 36 and 40 wt% the error at each pressure must be the stored one within 0.5 points. The smallest and the largest error of the heat itself, at 0, 36 and 40 wt%: 0.2 points. Without $\lambda$ the heat must be 2.5 to 9 points too low at 4 and 8 wt%.
    - Test id: `tests/test_mantle_melt_water_real.py::test_the_heat_of_melting_falls_as_the_enthalpies_do` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water_real.py`

## Tables with water, and no change without it

**Why this check exists.** The tables for SPIDER and Aragog hold the liquidus as an entropy. A table that keeps the dry curve or the dry melt would put the crystals at a wrong place. A build with water must also leave no trace in a later build without water.

**What it tests.** The first test builds the tables with 0, 0.01, 8, 36 and again 0 wt% in one process.

- With water the written liquidus has the entropy of the diluted melt at the wet curve, within 0.1 J kg$^{-1}$ K$^{-1}$.
- At the entropy of the written solidus the solid table gives 0.8 times the temperature of this curve.
- The 14 files of the 2 builds with 0 wt% are equal byte for byte.

3 more tests check very wet melts:

- **Tables.** To 1400 GPa, with 25, 29, 36 and 40 wt%, every number is finite, and the melt has more entropy than the solid at each pressure. The liquidus file gives an entropy at each pressure. At this pressure and entropy the melt table must give the temperature of the wet liquidus within 1 %.
- **Colder melt.** The melt of the structure solve starts at the same share of the wet liquidus at which the PALEOS file starts for the dry one, or at 926 K where this share is colder. From there to the wet liquidus it has no gap. The test allows 1 temperature step of the table.
- **Partly molten planet.** A planet of 1 Earth mass with a partly molten mantle has a structure with 15, 24, 36 and 40 wt%. Without the [colder melt](../Explanations/mantle_melt_water.md#colder-melt-than-in-the-paleos-file) this solve stops near 20 GPa.

**How we know the right answer.** The expected entropy comes from the free energy of the melt plus $\lambda$, without the tables.

**Why it matters.** SPIDER and Aragog decide from these tables where the mantle is molten.

This case has no plot, because its main result is a set of equal files.

**Known limit.** The test compares 2 builds of the same code. A change of the code that alters both builds in the same way passes.

??? info "Test details"
    - Reference: the curve and the melt that the tables were made with (self-consistency).
    - Tolerance: 0.1 J kg$^{-1}$ K$^{-1}$ at 20 pressures, and 0.001 K for the solidus at every pressure. The dry tables must miss the check for 0.01 wt% by more than 0.19 J kg$^{-1}$ K$^{-1}$.
    - Test id: `tests/test_mantle_melt_water_real.py::test_the_written_tables_hold_the_wet_curve`, `::test_the_tables_of_a_very_wet_melt_for_8_earth_masses`, `::test_the_wet_melt_reaches_as_far_below_its_liquidus_as_the_dry_one`, `::test_a_partly_molten_mantle_has_a_structure` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water_real.py`

[^cite-hirschmann2009]: M. M. Hirschmann, T. Tenner, C. Aubaud, A. C. Withers, *[Dehydration melting of nominally anhydrous mantle: The primacy of partitioning](https://doi.org/10.1016/j.pepi.2009.04.001)*, Physics of the Earth and Planetary Interiors, 176, 54-68, 2009.
[^cite-hirschmann2000]: M. M. Hirschmann, *[Mantle solidus: Experimental constraints and the effects of peridotite composition](https://doi.org/10.1029/2000GC000070)*, Geochemistry, Geophysics, Geosystems, 1, 2000GC000070, 2000.
[^cite-gaetani1998]: G. A. Gaetani, T. L. Grove, *[The influence of water on melting of mantle peridotite](https://doi.org/10.1007/s004100050396)*, Contributions to Mineralogy and Petrology, 131, 323-346, 1998.
[^cite-hall1999]: L. Hall, *The effect of water on mantle melting*, PhD thesis, University of Bristol, 1999. Its data are taken from Hirschmann et al. (2009).
[^cite-hirose1995]: K. Hirose, T. Kawamoto, *[Hydrous partial melting of lherzolite at 1 GPa: The effect of H$_2$O on the genesis of basaltic magmas](https://doi.org/10.1016/0012-821X(95)00096-U)*, Earth and Planetary Science Letters, 133, 463-473, 1995.
[^cite-hirose1997]: K. Hirose, *[Melting experiments on lherzolite KLB-1 under hydrous conditions and generation of high-magnesian andesitic melts](https://doi.org/10.1130/0091-7613(1997)025%3C0042:MEOLKU%3E2.3.CO;2)*, Geology, 25, 42-44, 1997.
[^cite-kawamoto1997]: T. Kawamoto, J. R. Holloway, *[Melting temperature and partial melt chemistry of H$_2$O-saturated mantle peridotite to 11 gigapascals](https://doi.org/10.1126/science.276.5310.240)*, Science, 276, 240-243, 1997.
[^cite-kawamoto2004]: T. Kawamoto, *[Hydrous phase stability and partial melt chemistry in H$_2$O-saturated KLB-1 peridotite up to the uppermost lower mantle conditions](https://doi.org/10.1016/j.pepi.2003.06.003)*, Physics of the Earth and Planetary Interiors, 143-144, 387-395, 2004.
[^cite-litasov2002]: K. Litasov, E. Ohtani, *[Phase relations and melt compositions in CMAS-pyrolite-H$_2$O system up to 25 GPa](https://doi.org/10.1016/S0031-9201(02)00152-8)*, Physics of the Earth and Planetary Interiors, 134, 105-127, 2002.
[^cite-novella2017]: D. Novella, D. Dolejš, R. Myhill, M. G. Pamato, G. Manthilake, D. J. Frost, *[Melting phase relations in the systems Mg$_2$SiO$_4$-H$_2$O and MgSiO$_3$-H$_2$O and the formation of hydrous melts in the upper mantle](https://doi.org/10.1016/j.gca.2016.12.042)*, Geochimica et Cosmochimica Acta, 204, 68-82, 2017.
[^cite-novella2013]: D. Novella, *[The interaction between silicate minerals and C-O-H bearing melts in the Earth's mantle](https://epub.uni-bayreuth.de/1799)*, PhD thesis, Universität Bayreuth, 2013.
[^cite-katz2003]: R. F. Katz, M. Spiegelman, C. H. Langmuir, *[A new parameterization of hydrous mantle melting](https://doi.org/10.1029/2002GC000433)*, Geochemistry, Geophysics, Geosystems, 4, 1073, 2003.
[^cite-tenner2012]: T. J. Tenner, M. M. Hirschmann, M. Humayun, *[The effect of H$_2$O on partial melting of garnet peridotite at 3.5 GPa](https://doi.org/10.1029/2011GC003942)*, Geochemistry, Geophysics, Geosystems, 13, Q03016, 2012.
[^cite-xie2024]: L. Xie, M. Walter, T. Katsura, F. Xu, J. Wang, Y. Fei, *[Crystallization of a hydrous magma ocean in the shallow lower mantle](https://doi.org/10.1016/j.epsl.2024.118651)*, Earth and Planetary Science Letters, 633, 118651, 2024.
