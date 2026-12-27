# Heat of the MgSiO$_3$ melt

## What this page checks

This page checks the MgSiO$_3$ melt that Zalmoxis calculates with the option `'twostate'` ([why](../Explanations/melt_heat.md)). No key of the config file selects the option. By default Zalmoxis uses the melt of the PALEOS tables of Attia et al. (2026)[^cite-attia2026], which comes from Luo & Deng (2025)[^cite-luo2025]; the plots show it as the option `'paleos'`. Validation means that a test runs the real code and compares the melt with simulations, with measurements, with a law of thermodynamics or with a second script. SPIDER and Aragog follow the entropy of the mantle in time, so a wrong melt changes the heat that a magma ocean must lose before it is solid.

**The cases are not all independent.** The constants of the melt come from a fit to the 60 states of the first case, to the density at 1 bar, to a heat capacity of $4.4 \pm 0.2\,R$ per atom at 1 bar, and to the target of a dense liquid at 1 bar up to 5300 K. The second case fits them again without the states that it predicts. The entropy of melting and the shock states did not enter the fit. The identities, the second script, the P-S tables and the melt of the files check the code, not the choice of the constants.

$R$ is the gas constant; $R$ per atom is 414 J kg$^{-1}$ K$^{-1}$ for MgSiO$_3$. The liquidus is the temperature above which the mantle rock is fully molten. Zalmoxis has several curves for it, and the tests take one by its name: every number on a liquidus on this page belongs to the curve [`PALEOS-liquidus`](../How-to/configuration.md#melting-curve-selection). Each case below says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details". The [overview](index.md) lists every case of the Validation pages.

## Energy and pressure of 60 simulated states

**Why this check exists.** A wrong sign, a missing term or a wrong constant in the free energy would change the energy of the melt everywhere. The test also shows how well this form of the free energy can follow the simulations.

**What it tests.** The test calculates the energy of the melt at the volume and the temperature of each simulated state, and its density at the pressure and the temperature of the state. An isotherm is the set of states at one temperature. The root mean square (rms) of the misfit must stay below:

- 20 meV per atom for the energy of all states;
- 30 meV per atom for the energy on each of the 7 isotherms;
- 1 % for the density of the 58 states above 1 GPa.

1 meV per atom is 4.8 kJ kg$^{-1}$.

**How we know the right answer.** Luo & Deng (2025) simulated these states with ab initio molecular dynamics and published the values[^cite-luo2025data]. The test reads them from Figshare when it runs, from the sheet `Figure 1` of the file `Data_summary.xlsx`. The single states are only there; the plots of this page show one summary for each isotherm.

**Why it matters.** The differences of these energies are the heat that the melt holds between 2 temperatures.

![Root mean square and range of the energy misfit of the 2 melts on each isotherm](../assets/validation/melt_heat_simulated_energy.svg#only-light){ width="85%" }
![Root mean square and range of the energy misfit of the 2 melts on each isotherm](../assets/validation/melt_heat_simulated_energy_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The x-axes are the temperature of the isotherm in K. The misfit is the energy of the melt minus that of the simulation, in meV per atom. The left panel shows its rms on each isotherm. The right panel shows its range, a bar from the lowest to the highest misfit on the isotherm, with the 2 melts side by side. The option `'paleos'` has the constants of Luo & Deng (2025), which the PALEOS table holds, and `'twostate'` those of the calculated melt. A pass means that the squares of `'twostate'` on the left lie below the dashed line at 30: the rms is 11 to 23 on the isotherms and 15.0 in total, and its bars end at -32.1 and 26.8. With the constants of Luo & Deng (2025) the rms is 62.6 in total and 142 at 2200 K.

**Known limit.** This case is not independent, because the constants are a fit to the same states. When Figshare does not answer, the test is skipped and names the reason.

??? info "Test details"
    - Reference: Luo & Deng (2025), Fig. 1, 60 states; the download has a fixed checksum.
    - Tolerance: energy 20 meV per atom rms in total and 30 on each isotherm; density 1 % rms above 1 GPa. The density rms, which the plot leaves out, is 0.77 % (0.96 % with the constants of Luo & Deng). Without the 2-level term the energy misfit must be above 100 meV per atom. One isotherm of the PALEOS table must have the density of the published constants within $10^{-5}$.
    - Test id: `tests/test_melt_heat_real.py::test_energy_and_pressure_of_the_60_simulated_states` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## Cold states predicted from calorimetry

**Why this check exists.** The heat capacity of the melt depends on the 2 coldest isotherms, 2200 and 3000 K, and on a measurement at 1 bar. If the 2 sources disagreed, one of them would be wrong and the fit would hide it.

**What it tests.** The test fits the constants again without the 4 states at 2200 K and the 6 at 3000 K, but with the heat capacity of $4.25\,R$ per atom at 1 bar from calorimetry. The melt of this fit must miss the mean energy of each cold isotherm by less than 20 meV per atom.

**How we know the right answer.** The heat capacity comes from the calorimetry of Lange & Navrotsky (1992)[^cite-lange1992], the energies from the simulations of Luo & Deng (2025). The 2 groups used different methods.

**Why it matters.** Two independent sources ask for the same low heat capacity of the cold melt. This is the strongest reason for the calculated melt.

![Mean and range of the energy misfit on each isotherm, for a fit without the 2 cold isotherms](../assets/validation/melt_heat_cold_isotherms.svg#only-light){ width="75%" }
![Mean and range of the energy misfit on each isotherm, for a fit without the 2 cold isotherms](../assets/validation/melt_heat_cold_isotherms_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the temperature of the isotherm in K, the y-axis the energy misfit of the first plot in meV per atom. A dot is the mean of an isotherm, its bar the range. The colour marks the 2 isotherms that the fit did not see. A pass means that the dots of these 2 lie between the dashed lines at -20 and 20: the mean is -12 at 2200 K and -3 at 3000 K. The longest bar reaches down to -46.

**Known limit.** With $4.32\,R$ per atom, from the oxide values of Stebbins et al. (1984)[^cite-stebbins1984], the means are -20.4 at 2200 K, just outside the limit, and -7.6 at 3000 K. The error of this value, 0.18, alone moves the mean at 2200 K by 21 meV per atom. De Koker & Stixrude (2009)[^cite-dekoker2009] list $4.61 \pm 0.15$ as an earlier estimate in their Table 5. With 4.61 the means are -54 and -26, and the test asserts that both fail the limit.

??? info "Test details"
    - Reference: Lange & Navrotsky (1992), Stebbins et al. (1984) and Luo & Deng (2025).
    - Tolerance: 20 meV per atom in the mean of each cold isotherm. The fit with 4.61 must miss both by more, and the fit with 4.32 must give -20.4 and -7.6 within 0.2. These fits give the heat capacity an error of 0.02 and take it at the volume of Lange (1997); at exactly 1 bar the means are lower by 0.1 to 0.3. A fit to all states must give back each constant of the code to 0.1 %.
    - Test id: `tests/test_melt_heat_real.py::test_calorimetry_predicts_the_cold_isotherms` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## Heat capacity and density at 1 bar

**Why this check exists.** At 1 bar the melt can be measured in the laboratory. A wrong mass unit, or a volume per formula unit in place of one per atom, shows here directly.

**What it tests.** The heat capacity at constant pressure $c_p$ at 1831 K must lie between 4.0 and $4.6\,R$ per atom. The density at 1773 K must differ from that of Lange (1997)[^cite-lange1997], 2582 kg m$^{-3}$, by less than 2 %.

**How we know the right answer.** Two groups measured silicate liquids of many compositions and fitted one heat capacity for each oxide. In Table 7 of Stebbins et al. (1984) SiO$_2$ has $80.0 \pm 0.9$ and MgO $99.7 \pm 7.3$ J mol$^{-1}$ K$^{-1}$, which add to $4.32 \pm 0.18\,R$ per atom for MgSiO$_3$ when the 2 errors are independent. The values of Lange & Navrotsky (1992) in their Table 4 add to 4.25. The density follows from the volume model of Lange (1997), as Table 5 of De Koker & Stixrude (2009) gives it.

**Why it matters.** The surface layer of a magma ocean is at low pressure, and its heat capacity sets how fast the surface cools.

![Heat capacity of the 2 melts at 1 bar against temperature, with 2 values from calorimetry](../assets/validation/melt_heat_capacity_1_bar.svg#only-light){ width="75%" }
![Heat capacity of the 2 melts at 1 bar against temperature, with 2 values from calorimetry](../assets/validation/melt_heat_capacity_1_bar_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the temperature in K, the y-axis $c_p$ at 1 bar in $R$ per atom. The square is the $4.32 \pm 0.18$ of Stebbins et al. (1984), the diamond the 4.25 of Lange & Navrotsky (1992). Neither depends on the temperature; the plot puts them at 1773 and 1895 K. The lines are the 2 melts. The test reads them at 1831 K: `'twostate'` has 4.17, inside 4.0 to 4.6, and `'paleos'` 6.51, which must be above 6. The plot leaves out the density: at 1773 K it is 2548 kg m$^{-3}$, 1.3 % below that of Lange (1997).

**Known limit.** The fit used $4.4 \pm 0.2$ and the density at 1 bar, so both are partly inputs. No measurement tests the rise from 4.3 to 5.6 between 2500 and 4000 K.

??? info "Test details"
    - Reference: Stebbins et al. (1984), Lange & Navrotsky (1992) and Lange (1997).
    - Tolerance: 4.0 to 4.6 $R$ per atom at 1831 K; the PALEOS melt must be above 6. Density 2 %.
    - Test ids: `tests/test_melt_heat_real.py::test_heat_capacity_at_1_bar_against_calorimetry` and `::test_density_at_1_bar` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## Entropy of melting against simulations

**Why this check exists.** The entropy of the melt in the lower mantle is an integral of its heat capacity from 1831 K at 1 bar. An error of the heat capacity adds up on this path.

**What it tests.** The entropy of melting is the entropy of the melt minus that of bridgmanite, both as Zalmoxis reads them, on `PALEOS-liquidus`. It must differ by less than $0.3\,R$ per atom from 5 values of 2 groups.

**How we know the right answer.** 3 groups simulated melt and solid:

- Stixrude & Karki (2005)[^cite-stixrude2005]: 1.45, 1.48 and 1.44 $R$ per atom at 25, 60 and 135 GPa. The paper prints a value near 1.5. The 3 values follow from its equations of state (Figs. 2 and 3) along its own melting curve, which starts at 25 GPa and 2900 K (Eq. 3).
- De Koker & Stixrude (2009): 1.63 and 1.70 at 62.5 and 137.5 GPa. The test calculates them from the melting temperatures and densities of Table 12 with the Clausius-Clapeyron relation.
- Deng et al. (2023)[^cite-deng2023]: Table I. The plot shows them, and the test sets no limit.

None of these values entered the fit.

**Why it matters.** The entropy of melting times the melting temperature is the heat that a magma ocean must lose to freeze.

![Entropy of melting of bridgmanite on the liquidus, for the 2 melts and 3 groups of simulations](../assets/validation/melt_heat_entropy_of_melting.svg#only-light){ width="75%" }
![Entropy of melting of bridgmanite on the liquidus, for the 2 melts and 3 groups of simulations](../assets/validation/melt_heat_entropy_of_melting_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the entropy of melting in $R$ per atom. The bars on the squares and diamonds are the limit. A pass means that the line of `'twostate'` crosses all 5 bars and the line of `'paleos'` none. The calculated melt lies 0.04, 0.14 and 0.26 above the squares and on the diamonds to 0.01; the PALEOS melt lies 1.0 to 1.3 above them. The circles of Deng et al. (2023) carry their own errors, filled for bridgmanite (brg) and open for post-perovskite (ppv). They stand at the melting temperatures of that study.

**Known limit.** Two limits remain:

- The values of Deng et al. (2023) are lower. At their own pressures and temperatures the calculated melt is 0.12 to $0.51\,R$ per atom above them, at the 8 of 11 points where the PALEOS solid is the phase of that study.
- The dashed line is the entropy of melting that the slope of `PALEOS-liquidus` and the densities need (Clausius-Clapeyron relation). The calculated melt is 36 % below it at 25 GPa and 8 % at 135 GPa, and the test pins both. The melt of `'paleos'` is 3 % and 52 % above it. So the calculated melt and this curve do not belong together below about 80 GPa. The [colder melting curve](mantle_melting_curve.md#slope-of-the-curve-and-heat-of-melting) fits the calculated melt within 2 % from 25 to 135 GPa.

??? info "Test details"
    - Reference: Stixrude & Karki (2005), the equations of state of Figs. 2 and 3 and Eq. 3; De Koker & Stixrude (2009), Table 12; Deng et al. (2023), Table I.
    - Tolerance: 0.3 $R$ per atom; the PALEOS melt must miss each value by more. Distance from the Clausius-Clapeyron value on `PALEOS-liquidus`: 36 % at 25 GPa and 8 % at 135 GPa, each to 2 %. Gibbs energy of the calculated melt minus that of the solid: $1.83 \pm 0.02$ MJ kg$^{-1}$ at 25 GPa, positive at 1700 GPa and negative at 1720 GPa.
    - Test id: `tests/test_melt_heat_real.py::test_entropy_of_melting_against_3_groups` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## Shocked melt

**Why this check exists.** A shock compresses and heats a sample to a state that follows from energy conservation. It tests density and energy of the melt together, up to 1254 GPa.

**What it tests.** The test calculates the melt behind a shock from the density and the energy of the sample before it. Each misfit of a density is divided by the uncertainty that the paper gives for it. For 5 states of shocked bridgmanite the rms misfit must be less than 1. For 13 states of glass, enstatite and an oxide mix at 34 to 230 GPa the rms misfit must be at most 5 % larger than that of the PALEOS melt. The temperature of the shocked glass must be nearer to the data than with the PALEOS melt.

**How we know the right answer.** The data are 5 states of Fei et al. (2021)[^cite-fei2021], and 13 states that Mosenfelder et al. (2009)[^cite-mosenfelder2009] list in Table 2 from their own and from earlier experiments. The energy behind the shock follows from the Hugoniot relation, which is energy conservation. The densities before the shock are those of Mosenfelder et al. (2009), Table 2 (for glass the mean of the 7 shots, 2.737 g cm$^{-3}$), and for bridgmanite of Fei et al. (2021), 4.103 g cm$^{-3}$. The energies come from Wolf & Bower (2018)[^cite-wolf2018], App. E, and Mosenfelder et al. (2009), Table 3. None of the shock data entered the fit.

**Why it matters.** Super-Earths have a mantle at these pressures.

![Density of shocked bridgmanite and glass and temperature of shocked glass against pressure](../assets/validation/melt_heat_shock.svg#only-light){ width="95%" }
![Density of shocked bridgmanite and glass and temperature of shocked glass against pressure](../assets/validation/melt_heat_shock_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The x-axis of each panel is the pressure in GPa. The first 2 panels show the density in g cm$^{-3}$, the last one the temperature in K. The marks are the data, with error bars on the densities; dots are bridgmanite and glass, squares are enstatite. In the first panel a pass means that the line of `'twostate'` goes through the bars: its misfit is 0.57 (1.34 with the PALEOS melt). For glass the misfit is 1.84 (2.97). The 13 states of glass, enstatite and oxide mix together have 2.92 (2.95), so they do not choose between the 2 melts.

**Known limits.** Two limits remain:

- Both melts are too light for shocked enstatite. The misfit of its 3 states is 4.97 with the calculated melt, more than the 3.33 with the PALEOS melt.
- Both melts are too cold. The 3 measured temperatures of glass lie on average 872 K above the calculated melt and 1378 K above the PALEOS melt. The test asserts that the calculated melt is more than 500 K too cold, and nearer to the data than the PALEOS melt.

??? info "Test details"
    - Reference: Fei et al. (2021); Mosenfelder et al. (2009), Tables 2 and 3.
    - Misfits that the test pins (rms): bridgmanite 0.57, glass 1.84 and enstatite 4.97; 1.34, 2.97 and 3.33 with the PALEOS melt.
    - Tolerance: bridgmanite density 1 (rms, in units of the quoted uncertainty); other densities at most 1.05 times the rms misfit of the PALEOS melt; glass temperature nearer to the data than with the PALEOS melt.
    - Test id: `tests/test_melt_heat_real.py::test_shock_states_of_the_melt` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## One free energy behind all columns

**Why this check exists.** The table has 7 columns, and the code calculates each one separately. If one is wrong, the table breaks the laws of thermodynamics, and energy appears or disappears when a cell heats or cools.

**What it tests.** The test takes the real table and checks 6 identities at each cell that has the neighbours for it, between 171536 and 182344 cells. The identities are the Maxwell relation between entropy and density, the definitions of the thermal expansivity, of $c_p$ and of the adiabatic gradient, the change of the internal energy with temperature, and the difference between the 2 heat capacities. No cell may fail. The test also asserts $c_p > c_v > 0$ and a positive expansivity in every state.

**How we know the right answer.** The identities follow from the laws of thermodynamics alone. The test takes the derivatives from the differences between neighbouring nodes of the table. The code takes them at each node, from formulas and, for the bulk modulus, from a central difference with a step of 0.01 % in volume.

**Why it matters.** SPIDER and Aragog take the temperature, the heat capacity and the adiabatic gradient from different tables and rely on their consistency.

![Largest relative residual of the 6 identities over pressure and temperature](../assets/validation/melt_heat_identities.avif#only-light){ width="80%" }
![Largest relative residual of the 6 identities over pressure and temperature](../assets/validation/melt_heat_identities_dark.avif#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the logarithm of the pressure in GPa, the y-axis the temperature in K. The colour is the logarithm of the largest residual of the 6 identities at each node, relative to the size of the terms. Dark is small, and the blank areas hold no state. The darkest colour on the map holds every residual up to $10^{-6}$, where most of the table lies: there the round-off of the table and of the differences is of the same size. The residual rises to $10^{-3}$ near 5000 K at low pressure, where the melt is close to the end of the dense liquid and its properties change fast between 2 nodes. The tolerance of a cell grows with this change, and all cells pass.

??? info "Test details"
    - Reference: the 6 identities of `zalmoxis.eos.consistency`, with central differences.
    - Tolerance: that of the module for each cell, from the size of the next term of the difference formula. A heat capacity that is wrong by $10^{-5}$ must fail at more than 30 % of the cells.
    - Test id: `tests/test_melt_heat_real.py::test_real_table_follows_one_free_energy` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`
    - Related unit tests in `tests/test_melt_overlay.py`: the derivatives of the free energy at single states, and the limits of the 2-level term for low and for high temperature.

## A second script, and the end of the melt

**Why this check exists.** A table can obey every law of thermodynamics and still hold the wrong melt, for example with one wrong constant. A second script with its own code finds this.

**What it tests.** The test compares the 7 columns with the table of a second script at 1880 states, every 97th of the table. The largest relative difference must be below $10^{-6}$. It also checks which states have no value: 54 of the 182398 states of the PALEOS table, all at 5329 K and below 0.031 GPa.

**How we know the right answer.** The second script has its own code for the same equations and finds the volume by bracketing, and Zalmoxis by Newton steps. The repository holds its output and not the script. The end of the dense melt is the lowest pressure that the free energy reaches on an isotherm; the test computes it from the pressures alone.

**Why it matters.** A state without a dense liquid must have no value. A value from a neighbour would give a planet a melt that does not exist.

![Lowest pressure of the dense melt against temperature, with the edge of the PALEOS table](../assets/validation/melt_heat_end_of_the_melt.svg#only-light){ width="75%" }
![Lowest pressure of the dense melt against temperature, with the edge of the PALEOS table](../assets/validation/melt_heat_end_of_the_melt_dark.svg#only-dark){ width="75%" }

**How to read the plot.** The x-axis is the temperature in K, the y-axis the pressure in GPa on a log scale. The line is the end of the dense melt, which starts near 5300 K: below it there is no dense liquid. At lower temperatures the melt has values down to 1 bar. The dots are the lowest pressure of the PALEOS table at each temperature. From 5400 K they lie above the line. At 5329 K the thick bar shows the 54 states without a value. The comparison with the second script has differences too small to draw.

??? info "Test details"
    - Reference: `tests/validation/data/mgsio3_melt_second_script.npz`.
    - Tolerance: relative $10^{-6}$ in all 7 columns; exact numbers of states.
    - Test id: `tests/test_melt_heat_real.py::test_table_of_the_independent_script` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## Tables for SPIDER and Aragog

**Why this check exists.** SPIDER and Aragog read the melt from tables over pressure and entropy, which Zalmoxis writes. A step that still used the PALEOS melt would mix 2 melts in one table.

**What it tests.** The test writes the tables with 160 pressures up to 1700 GPa and 80 entropies. At each valid node it takes the written temperature and looks up the entropy of the melt there. It must get the entropy of the node back within 0.01 J kg$^{-1}$ K$^{-1}$, and the written density and heat capacity within 0.01 %.

**How we know the right answer.** The way from entropy to temperature and back must end where it started.

**Why it matters.** These tables are the only melt that SPIDER and the entropy solver of Aragog see.

![Temperature of the melt over pressure and entropy, with the edge of the valid nodes](../assets/validation/melt_heat_ps_table.avif#only-light){ width="80%" }
![Temperature of the melt over pressure and entropy, with the edge of the valid nodes](../assets/validation/melt_heat_ps_table_dark.avif#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the entropy in J kg$^{-1}$ K$^{-1}$, and the colour the written temperature in K. The black or white line is the edge of the valid nodes. Outside it the table holds padded values, which the plot leaves out. The tolerance is too small to see.

??? info "Test details"
    - Reference: the inversion $s(P, T(P, s)) = s$.
    - Tolerance: 0.01 J kg$^{-1}$ K$^{-1}$ in entropy, relative $10^{-4}$ in density and heat capacity. The PALEOS melt must miss the entropies by more than 100 J kg$^{-1}$ K$^{-1}$ (median).
    - Test id: `tests/test_melt_heat_real.py::test_ps_tables_read_back` (slow tier)
    - Related test in the same file: `test_exact_liquidus_reads_back_the_melting_curve`, the melt table at the exact and at the level [form of the liquidus](../Explanations/ps_tables.md#liquidus-entropy-plateau).
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`

## The melt of the files stays as it is

**Why this check exists.** The option must change nothing until a user selects it.

**What it tests.** With the option `'paleos'` each value that Zalmoxis reads from the liquid table must equal the value in the file. With `'twostate'` the solid table must keep every value.

**How we know the right answer.** The test reads the columns of the file again without the option.

**Why it matters.** Every stored result and every reference solve of Zalmoxis uses the melt of the files.

This case has no plot, because it asks for equal numbers.

??? info "Test details"
    - Reference: the files.
    - Tolerance: none; every value must be equal bit by bit.
    - Test id: `tests/test_melt_heat_real.py::test_the_file_option_reads_the_real_files_as_they_are` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_melt_heat_real.py`
    - Related unit test: `tests/test_melt_overlay.py::test_the_file_option_changes_no_value`, for the reader of the structure solve.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-luo2025]: H. Luo, J. Deng, *[Thermophysical States of MgSiO$_3$ Liquid up to Terapascal Pressures: Implications for Magma Oceans in Super-Earths and Sub-Neptunes](https://doi.org/10.1029/2024JE008678)*, Journal of Geophysical Research: Planets, 130, e2024JE008678, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008678L/abstract).
[^cite-luo2025data]: H. Luo, J. Deng, *[Structure, thermodynamics, and viscosity of MgSiO$_3$ liquid in super-Earths and sub-Neptunes](https://doi.org/10.6084/m9.figshare.26543653.v3)* (data set), Figshare, version 3, 2025.
[^cite-lange1992]: R. A. Lange, A. Navrotsky, *[Heat capacities of Fe$_2$O$_3$-bearing silicate liquids](https://doi.org/10.1007/BF00310746)*, Contributions to Mineralogy and Petrology, 110, 311-320, 1992. [SciX](https://scixplorer.org/abs/1992CoMP..110..311L/abstract).
[^cite-dekoker2009]: N. de Koker, L. Stixrude, *[Self-consistent thermodynamic description of silicate liquids, with application to shock melting of MgO periclase and MgSiO$_3$ perovskite](https://doi.org/10.1111/j.1365-246X.2009.04142.x)*, Geophysical Journal International, 178, 162-179, 2009. [SciX](https://scixplorer.org/abs/2009GeoJI.178..162D/abstract).
[^cite-lange1997]: R. A. Lange, *[A revised model for the density and thermal expansivity of K$_2$O-Na$_2$O-CaO-MgO-Al$_2$O$_3$-SiO$_2$ liquids from 700 to 1900 K: extension to crustal magmatic temperatures](https://doi.org/10.1007/s004100050345)*, Contributions to Mineralogy and Petrology, 130, 1-11, 1997. [SciX](https://scixplorer.org/abs/1997CoMP..130....1L/abstract).
[^cite-stebbins1984]: J. F. Stebbins, I. S. E. Carmichael, L. K. Moret, *[Heat capacities and entropies of silicate liquids and glasses](https://doi.org/10.1007/BF00381840)*, Contributions to Mineralogy and Petrology, 86, 131-148, 1984. [SciX](https://scixplorer.org/abs/1984CoMP...86..131S/abstract).
[^cite-stixrude2005]: L. Stixrude, B. Karki, *[Structure and Freezing of MgSiO$_3$ Liquid in Earth's Lower Mantle](https://doi.org/10.1126/science.1116952)*, Science, 310, 297-299, 2005. [SciX](https://scixplorer.org/abs/2005Sci...310..297S/abstract).
[^cite-deng2023]: J. Deng, H. Niu, J. Hu, M. Chen, L. Stixrude, *[Melting of MgSiO$_3$ determined by machine learning potentials](https://doi.org/10.1103/PhysRevB.107.064103)*, Physical Review B, 107, 064103, 2023. [SciX](https://scixplorer.org/abs/2023PhRvB.107f4103D/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-mosenfelder2009]: J. L. Mosenfelder, P. D. Asimow, D. J. Frost, D. C. Rubie, T. J. Ahrens, *[The MgSiO$_3$ system at high pressure: Thermodynamic properties of perovskite, postperovskite, and melt from global inversion of shock and static compression data](https://doi.org/10.1029/2008JB005900)*, Journal of Geophysical Research: Solid Earth, 114, B01203, 2009. [SciX](https://scixplorer.org/abs/2009JGRB..114.1203M/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
