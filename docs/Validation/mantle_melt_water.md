# Water in the melt of the mantle

## What this page checks

This page checks the option `mantle_melt_water` ([why](../Explanations/mantle_melt_water.md)), which lowers the melting curve of a MgSiO$_3$ mantle by the water in its melt. The liquidus is the temperature above which the rock is fully molten. Validation means that a test runs the real code and compares it with a known answer. The answer comes from experiments, the paper of the law, thermodynamics or, in 2 cases, the tables that the code reads. A wrong fall of the liquidus changes when a magma ocean starts to crystallise and how much heat it must lose. Each case says why it exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details"; the [overview](index.md) lists every case.

The law is $T_\mathrm{wet} = T_\mathrm{dry} / (1 + \lambda / \Delta S)$. Here $T_\mathrm{dry}$ is the liquidus without water, $\Delta S$ is the entropy of melting, and $\lambda$ is the entropy that 1 kg of silicate gains when water dilutes it.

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

## The entropy of melting of the tables

**Why this check exists.** The law divides $\lambda$ by the entropy of melting $\Delta S$. The code holds $\Delta S$ as 9 numbers. If they do not belong to the tables, the liquidus falls by a wrong amount.

**What it tests.** At 1200 pressures from 1 bar to 1700 GPa the test takes the entropy of the melt minus that of the solid from the tables, on the dry liquidus. $\Delta S$ of the code must agree within 4.5 %. Below 400 GPa this error of the fit moves the liquidus by at most 6.5 K at 4 wt% and by 10.8 K at 8 wt%. A separate test, `test_the_curve_against_the_gibbs_energies_of_the_wet_tables`, checks a second error: the law keeps $\Delta S$ of the dry liquidus also at lower temperatures. The curve is therefore hotter than the temperature at which the Gibbs energies of the 2 phases are equal, at 135 GPa by 11 K with 4 wt% and by 31 K with 8 wt%.

**How we know the right answer.** The 9 numbers of the code are a fit to the 2 tables that a run reads. The case checks that the numbers still belong to these tables. It does not compare them with a measurement.

**Why it matters.** A constant 400 J kg$^{-1}$ K$^{-1}$, which fits the upper mantle, would give a fall at 135 GPa that is 70 % too large.

![Entropy of melting of the tables and of the law against pressure](../assets/validation/mantle_melt_water_entropy.svg#only-light){ width="75%" }
![Entropy of melting of the tables and of the law against pressure](../assets/validation/mantle_melt_water_entropy_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the entropy of melting $\Delta S$ in J kg$^{-1}$ K$^{-1}$. The full line comes from the tables, the dashed line from the code. A pass means that the 2 lines lie on each other within 4.5 %. The dotted line is the constant 400 J kg$^{-1}$ K$^{-1}$. The steps between 10 and 22 GPa have 2 causes. The solid table changes from pyroxene to bridgmanite at 12 GPa, and the slope of the dry liquidus changes at 21.64 GPa.

??? info "Test details"
    - Reference: the liquid table with `melt_heat = 'twostate'` and the solid table with `brg_entropy = 'debye893'` (self-consistency).
    - Tolerance: 4.5 % at each pressure; the largest and smallest error, 4.3 and -3.4 %, to 0.1 %. The constant value must miss by more than 40 %.
    - Test id: `tests/test_mantle_melt_water_real.py::test_the_entropy_of_melting_is_that_of_the_tables` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water_real.py`

## The heat of melting with water

**Why this check exists.** The melt of the tables gains the entropy $\lambda$. Without it, or with the wrong sign, a mantle with water would hold too little heat.

**What it tests.** The heat of melting is here the heat that takes 1 kg from the solid at the solidus to the melt at the liquidus. The test calculates it in 2 ways at 7 pressures from 1 bar to 800 GPa and for 1 to 24 wt% of water. The first way is that of SPIDER and Aragog: the mean temperature times the entropy step of the tables. The second way adds enthalpies, from the dry tables alone. Both must fall with water by the same share. At 4 wt% the heat falls by 7 % at 1 bar and by 5 % at 135 GPa.

**How we know the right answer.** An ideal mixture has no heat of mixing. Its enthalpy is the sum of the enthalpies of its parts, so the heat follows from the heat capacities of the dry tables and the dry heat of melting.

**Why it matters.** The heat of melting sets how long a magma ocean needs to crystallise.

![Change of the heat of melting with water at 1 bar and 135 GPa](../assets/validation/mantle_melt_water_heat.svg#only-light){ width="95%" }
![Change of the heat of melting with water at 1 bar and 135 GPa](../assets/validation/mantle_melt_water_heat_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The 2 panels show 1 bar and 135 GPa, 2 of the 7 pressures. The x-axis is the water in the melt in wt%, the y-axis the change of the heat of melting against dry rock in percent. The dots come from the tables, the full line from the enthalpies. A pass means that the dots lie on the full line, within the limits in the box. The dashed line leaves out $\lambda$ and falls too far.

**Known limit.** Above 8 wt% the heat of the tables falls less than that of the enthalpies, by up to 3.0 percentage points at 24 wt% and 800 GPa. The mean temperature is a good measure only when the melting interval is not too far from that of dry rock.

??? info "Test details"
    - Reference: the enthalpy of an ideal mixture (analytical).
    - Tolerance: 0.5 percentage points up to 4 wt%, 1 at 8 wt% and 3.5 at 16 and 24 wt%. Without $\lambda$ the heat must be 2.5 to 7.8 points too low at 4 and 8 wt%.
    - Test id: `tests/test_mantle_melt_water_real.py::test_the_heat_of_melting_falls_as_the_enthalpies_do` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water_real.py`

## Tables with water, and no change without it

**Why this check exists.** The tables for SPIDER and Aragog hold the liquidus as an entropy. A table that keeps the dry curve or the dry melt would put the crystals at a wrong place. A build with water must also leave no trace in a later build without water.

**What it tests.** The test builds the tables with 0, 0.01, 8, 36 and again 0 wt% in one process. The option accepts at most 24 wt%, so the test raises this limit for itself. With water the written liquidus has the entropy of the diluted melt at the wet curve, within 0.1 J kg$^{-1}$ K$^{-1}$. At the entropy of the written solidus the solid table gives 0.8 times the temperature of this curve. The 14 files of the 2 builds with 0 wt% are equal byte for byte.

**How we know the right answer.** The expected entropy comes from the free energy of the melt plus $\lambda$, without the tables.

**Why it matters.** SPIDER and Aragog decide from these tables where the mantle is molten.

This case has no plot, because its result is a set of equal files.

??? info "Test details"
    - Reference: the curve and the melt that the tables were made with (self-consistency).
    - Tolerance: 0.1 J kg$^{-1}$ K$^{-1}$ at 20 pressures, and 0.001 K for the solidus at every pressure. The dry tables must miss the check for 0.01 wt% by more than 0.19 J kg$^{-1}$ K$^{-1}$.
    - Test id: `tests/test_mantle_melt_water_real.py::test_the_written_tables_hold_the_wet_curve` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_mantle_melt_water_real.py`

[^cite-hirschmann2009]: M. M. Hirschmann, T. Tenner, C. Aubaud, A. C. Withers, *[Dehydration melting of nominally anhydrous mantle: The primacy of partitioning](https://doi.org/10.1016/j.pepi.2009.04.001)*, Physics of the Earth and Planetary Interiors, 176, 54-68, 2009.
[^cite-novella2017]: D. Novella, D. Dolejš, R. Myhill, M. G. Pamato, G. Manthilake, D. J. Frost, *[Melting phase relations in the systems Mg$_2$SiO$_4$-H$_2$O and MgSiO$_3$-H$_2$O and the formation of hydrous melts in the upper mantle](https://doi.org/10.1016/j.gca.2016.12.042)*, Geochimica et Cosmochimica Acta, 204, 68-82, 2017.
[^cite-novella2013]: D. Novella, *[The interaction between silicate minerals and C-O-H bearing melts in the Earth's mantle](https://epub.uni-bayreuth.de/1799)*, PhD thesis, Universität Bayreuth, 2013.
[^cite-katz2003]: R. F. Katz, M. Spiegelman, C. H. Langmuir, *[A new parameterization of hydrous mantle melting](https://doi.org/10.1029/2002GC000433)*, Geochemistry, Geophysics, Geosystems, 4, 1073, 2003.
[^cite-tenner2012]: T. J. Tenner, M. M. Hirschmann, M. Humayun, *[The effect of H$_2$O on partial melting of garnet peridotite at 3.5 GPa](https://doi.org/10.1029/2011GC003942)*, Geochemistry, Geophysics, Geosystems, 13, Q03016, 2012.
[^cite-xie2024]: L. Xie, M. Walter, T. Katsura, F. Xu, J. Wang, Y. Fei, *[Crystallization of a hydrous magma ocean in the shallow lower mantle](https://doi.org/10.1016/j.epsl.2024.118651)*, Earth and Planetary Science Letters, 633, 118651, 2024.
