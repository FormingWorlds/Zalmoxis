# Equation of state

## What this page checks

An equation of state (EOS) gives the density and other properties of a material at a given pressure and temperature. This page checks 5 parts of Zalmoxis:

- **Reading PALEOS.** Does the reader return the values of the PALEOS files? Zalmoxis uses it to write the tables for Aragog and SPIDER.
- **Melting and freezing.** Do the solid and melt tables give the right values at the written solidus and liquidus, and below 300 K? Do the written solidus and the exact liquidus give the intended temperatures?
- **Core density.** Does an iron core with light elements have the right density?
- **Hydrogen in the melt.** Does H$_2$ dissolved in the molten mantle have the right volume?
- **Iron fits.** Do the `Vinet:` iron options hold the numbers of their sources, and does the measured one follow its experiment?

If a phase table is wrong at its curve, Aragog uses a wrong temperature and density in every partly molten mesh cell. If the solid table is wrong below 300 K, a cold surface has a wrong temperature. If the core density or the volume of dissolved H$_2$ is wrong, the radius and the interior profiles of the planet are wrong too.

Each case compares the code with a known right answer within a stated tolerance. It says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details". The [overview](index.md) lists every case of the Validation pages.

## PALEOS table loader

**Why this check exists.** A table reader can put a value in the wrong grid cell, drop a column or mislabel a phase. The EOS tables that Zalmoxis writes for Aragog and SPIDER then hold wrong properties without an error message.

**What it tests.** `zalmoxis.eos_export.load_paleos_all_properties` reads a PALEOS pressure-temperature table into grids over the unique $\log_{10} P$ and $\log_{10} T$ values. It is the export reader: the functions that write the EOS tables for Aragog and SPIDER call it. The structure solve has its own reader, `zalmoxis.eos.interpolation.load_paleos_unified_table`, which this case does not test. The shipped tables are the unified MgSiO$_3$ table and the solid and liquid MgSiO$_3$ sub-tables; the highres tables are larger solid and liquid sub-tables. A table is taken from `$FWL_DATA/zalmoxis_eos` or from the `data/` directory; a table that is in neither place is not tested.

The test reads the same file with `numpy.genfromtxt` and compares the 2 readings. These must be identical:

- the pressure and temperature axes;
- every grid cell of density, internal energy, entropy, $c_p$, $c_v$, thermal expansivity and $\nabla_\mathrm{ad}$, with $c_p$ and $c_v$ the heat capacities at constant pressure and volume and $\nabla_\mathrm{ad}$ the adiabatic gradient;
- every phase label.

Every grid cell that no table row fills must be NaN, with an empty phase label.

**How we know the right answer.** A second reader of the same file, `numpy.genfromtxt`, gives the reference. This is a cross-code check between 2 readers of one file.

**Why it matters.** The EOS tables that Zalmoxis writes for Aragog and SPIDER take their densities and thermal properties from these grids.

This case has no plot: it checks that 2 readers give identical arrays, an identity with nothing to draw.

??? info "Test details"
    - Reference: `numpy.genfromtxt` reading of the same table (cross-code check).
    - Tolerance: identical arrays (`assert_array_equal`), no tolerance.
    - Test id: `tests/test_eos_export_real_tables.py::test_shipped_tables_are_identical_to_the_genfromtxt_reader` (integration tier), `tests/test_eos_export_highres.py::test_highres_tables_are_identical_to_the_genfromtxt_reader` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_eos_export_real_tables.py tests/test_eos_export_highres.py`

## SPIDER phase tables at the phase-boundary curves

**Why this check exists.** The SPIDER melt and solid tables hold the temperature, density, heat capacity, thermal expansivity and adiabatic gradient of each phase at the nodes of a regular grid of pressure and specific entropy $S$. A table cell is the interval between 2 neighbouring entropy nodes of one pressure column. Each table holds PALEOS states only inside the temperature window of its phase; the other nodes are padded, that is, each missing property holds the nearest finite value of that property in the column. SPIDER and Aragog read each table at a written phase-boundary curve, at one pressure column or between 2 columns. If a cell in such a read had a padded node, the read would give a wrong temperature, with the same value at both nodes of the cell. Zalmoxis fills each table in passes: the first pass up to the phase boundary, the second pass beyond it ([phase windows](../Explanations/ps_tables.md#phase-windows-of-the-p-s-tables)). The test catches a window that ends at the melting temperatures alone (the first pass only) and a padded node in such a cell.

**What it tests.** `zalmoxis.eos_export.generate_spider_eos_tables` builds the tables from the PALEOS MgSiO$_3$ tables of Attia et al. (2026)[^cite-attia2026], with 1350 pressures and 280 entropy nodes, as PROTEUS builds them:

- to 350 GPa, as for a 1 Earth-mass planet with the mantle on the unified table (`PALEOS:MgSiO3`): the base table, the first argument, is the unified table;
- to 650 GPa, as for a 3 Earth-mass planet with the mantle on the two-phase tables (`PALEOS-2phase:MgSiO3`): the base table is the solid table.

Both builds read every property from the solid and liquid tables; the base table sets only the lowest and highest temperature of the windows, and through them the entropy axes. Each runs with a solidus of 0.8 and of 1.0 times the PALEOS liquidus. The written liquidus $S_\mathrm{liq}(P)$ is the curve that `generate_spider_phase_boundaries` writes; the test checks that the table generator uses the same curve. The written solidus $S_\mathrm{sol}(P)$ is the curve that the table generator reads back from its solid table ([next case](#solidus-read-back-from-the-solid-table-for-6-planet-masses)). At each pressure column the test interpolates the table temperature linearly in $S$ at the curve, as Aragog does, and compares it with $T_\mathrm{EOS}$, the temperature at which the PALEOS table of the phase has that entropy. The difference is $\Delta T = T_\mathrm{table} - T_\mathrm{EOS}$.

- Melt table at $S_\mathrm{liq}$: $|\Delta T|$ must be below 0.2 K, and the slope $\mathrm{d}T/\mathrm{d}S$ of the cell must agree with that of the liquid table to 2 %, for both solidus factors.
- Solid table at $S_\mathrm{sol}$, solidus factor 0.8: $|\Delta T|$ must be below twice the largest midpoint error of the valid cells among the 7 table cells nearest the curve, plus 0.5 K. The midpoint error is $\Delta T$ at the middle of a cell, the error of the table itself there.
- Solid table, solidus factor 1.0: no solid window exists; a warning must count the padded columns.
- Reads between 2 pressure columns: every node of the cells from the curve at one column to the curve at the next must be valid, in the melt table for both solidus factors and in the solid table for factor 0.8. Between columns the test checks the nodes, not the temperature, because linear interpolation in pressure adds its own error there.

For the 350 GPa table, the test finds the entropy cell that contains the written solidus in each column. It takes the temperature at each end of that cell and finds the PALEOS temperature nodes that bracket the interval at both neighbouring pressures. If the phase IDs change with temperature at either pressure, the error must meet the local midpoint bound and stay below 12.5 K. Every other column must also meet the 2.5 K limit. The PALEOS v2 phase IDs select 17 columns, of which 9 have errors above 2.5 K.

- At 9.08 GPa the interpolation uses high-pressure clinoenstatite and orthoenstatite. The error is 3.41 K.
- From 145.29 to 147.89 GPa, 8 columns above 2.5 K sample post-perovskite and bridgmanite. The largest error in this range is 4.50 K at 280 entropy levels, 4.55 K at 560 and 2.92 K at 1120: it depends on where the entropy nodes fall in the cell that holds the phase change. The pressure grid stays at 1350 columns.

The 650 GPa table must meet both the local bound and the 7.5 K limit at every column.

**How we know the right answer.** A root solve of the PALEOS entropy gives $T_\mathrm{EOS}$ directly, without the entropy grid of the table. For the liquid the root solve stays on the branch of the liquid entropy that rises to the liquidus. A change of solid phase alters the slope of temperature against entropy. Linear interpolation across the cell can then give a larger error than in a single phase.

**Why it matters.** In every partly molten mesh cell Aragog reads the solid table at $S_\mathrm{sol}$ and the melt table at $S_\mathrm{liq}$: the temperature and the density, and near the melt fractions 0 and 1 also the heat capacity and the adiabatic gradient ([Where SPIDER and Aragog read the tables](../Explanations/ps_tables.md#where-spider-and-aragog-read-the-tables)). A padded node biases these values. A fully molten mesh cell with an entropy just above $S_\mathrm{liq}$ reads the same table cell, so heat that enters it would not change its temperature.

![Temperature error of the melt table at the written liquidus, for 2 solidus factors and from the first pass only](../assets/validation/eos_export_melt_table_liquidus.svg#only-light){ width="80%" }
![Temperature error of the melt table at the written liquidus, for 2 solidus factors and from the first pass only](../assets/validation/eos_export_melt_table_liquidus_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is $\log_{10}$ of $|\Delta T|$ in K for the melt table, the largest value in each block of 90 pressure columns. Each colour is one build, to 350 GPa and to 650 GPa. Solid lines are the tables with a solidus of 0.8 times the liquidus, dashed lines with 1.0; both are asserted, and they lie on top of each other where they agree. Dotted lines (pass 1 in the legend) are the tables from the first pass only, without the windows beyond the phase boundaries, for context; at high pressure they lie on the solid lines, because there the written liquidus lies above the liquid entropy at the liquidus. Values below $10^{-4}$ K are drawn at $-4$. The grey line is the 0.2 K tolerance; a pass means the solid and dashed lines lie below it.

![Temperature error of the solid table at the written solidus, for 2 solidus factors and from the first pass only](../assets/validation/eos_export_solid_table_solidus.svg#only-light){ width="80%" }
![Temperature error of the solid table at the written solidus, for 2 solidus factors and from the first pass only](../assets/validation/eos_export_solid_table_solidus_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The axes are as in the plot above, for the solid table at $S_\mathrm{sol}$. Solid lines are the tables with a solidus of 0.8 times the liquidus, which the test asserts against the per-column bound; the bound is not drawn, because it changes from column to column. Dashed lines are the tables with a solidus equal to the liquidus, and dotted lines (pass 1) the tables from the first pass only; both are context. The solid lines peak near 146 GPa, at the bridgmanite to post-perovskite boundary.

![Melt temperature at the written liquidus minus the PALEOS liquidus](../assets/validation/eos_export_melt_table_liquidus_offset.svg#only-light){ width="80%" }
![Melt temperature at the written liquidus minus the PALEOS liquidus](../assets/validation/eos_export_melt_table_liquidus_offset_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is the melt temperature of the table at the written liquidus minus the PALEOS liquidus $T_\mathrm{liq}$, in K, at every 15th pressure column, with a solidus of 0.8 times the liquidus. Each colour is one build, to 350 GPa and to 650 GPa. The offset comes from the smoothed liquidus curve (Known limit below); it is context, not asserted.

**Known limit.** The liquidus curve is smoothed and held at its running maximum above its peak. With PALEOS v2 the offsets at a solidus factor of 0.8 range from $-23.5$ K at 3.89 GPa to 133 K in the 350 GPa table and from $-7.11$ K at 5.78 GPa to 418 K in the 650 GPa table. The test compares the tables with the phase EOS at the written curves. It does not check the written liquidus against the PALEOS liquidus.

**Known limit.** A narrow melting interval can leave the node above the written solidus hotter than the liquidus. The node then stays padded. The warning counts these columns. Each PALEOS v2 table has 1350 columns.

| Solidus factor | Padded columns to 350 GPa | Padded columns to 650 GPa |
|---|---:|---:|
| 0.8 | 0 | 0 |
| 0.9 | 0 | 0 |
| 0.95 | 0 | 0 |
| 1.0 | 1350 | 1350 |

The test requires zero such columns at 0.8 and at least 90 % at 1.0. At 1.0 the solid table does not pass the solidus temperature at any pressure, so the written solidus is the PALEOS solid entropy at that temperature, and a second warning says so. In some columns the melt temperature at the written liquidus is then at or below the solid temperature at the written solidus:

| Table top | Largest error of the solid temperature | Columns with melt at or below solid | First of them |
|---|---:|---:|---:|
| 350 GPa | 144 K | 5 | 3.632 GPa |
| 650 GPa | 206 K | 9 | 1.446 GPa |

The test checks the number and first pressure of these columns at 1.0 and requires no such warning at 0.8.

??? info "Test details"
    - Reference: the PALEOS MgSiO$_3$ liquid and solid tables, inverted by root solves (cross-code check).
    - Tolerance: melt $|\Delta T| < 0.2$ K; melt slope within 2 %. Solid (factor 0.8) $|\Delta T|$ at most twice the largest midpoint error of the valid cells among the 7 nearest, plus 0.5 K, with an additional limit of 12.5 K at the phase changes and 2.5 K elsewhere in the 350 GPa table and 7.5 K throughout the 650 GPa table. Reads between columns: every node valid, in the melt table at both factors and in the solid table at 0.8.
    - With PALEOS v2 and factor 0.8, the largest melt errors are 0.111 K and 0.157 K for the 350 GPa and 650 GPa tables, respectively. The largest solid errors are 4.50 K and 6.06 K.
    - With the first pass alone, the largest melt errors are 64.3 K and 46.2 K. The solid errors exceed the local bound in 1341 and 1335 columns. Of the 1349 intervals between columns, reads touch padded nodes in 715 (melt) and 1349 (solid) in the 350 GPa table and 489 (melt) and 1349 (solid) in the 650 GPa table.
    - Reads between columns at factor 0.8: no read uses a padded node. Every valid node of the first pass stays valid, with all 5 properties unchanged. These reads have no plot, because the test asserts a count; the lines above give the counts.
    - Test id: `tests/test_eos_export_melt_window_real.py::test_tables_at_the_written_curves_match_the_phase_eos` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_eos_export_melt_window_real.py`
    - Related unit tests in `tests/test_eos_export.py`, on synthetic tables (`test_window_starts_on_the_branch_that_reaches_the_liquidus` catches an inversion on the wrong branch of the liquid entropy): `TestMeltBelowLiquidus`, `TestSolidAboveSolidus` and `TestWrittenCurves` (a melting interval narrower than one entropy step, written curves shifted by one entropy step, curves outside the windows), and `TestWindowHelpers` (the window ends and the cell checks on hand-built inputs, with `test_check_warns_for_a_column_without_a_valid_node` for a column without a state of its phase).

### Size of the liquidus plateau

By default the written liquidus is held at its running maximum ([the plateau](../Explanations/ps_tables.md#liquidus-entropy-plateau)). The [exact liquidus](#exact-liquidus-read-back-from-the-melt-table-for-6-planet-masses) has no plateau. Its test checks 2 offsets of the default, at the top of the tables: above 100 K for 1 Earth mass and above 1000 K for 10. The numbers below were measured once, in a scan of 1 to 10 Earth-mass planets in steps of 0.25 Earth masses, with the PALEOS v2 tables, `mushy_zone_factor = 0.8`, the default `lookup_nP = 1350`, and the pressure range $P_\mathrm{max} = \min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. The peak of the smoothed liquidus moves with the table range: it lies between 97 and 224 GPa and can jump between neighbouring masses. The liquidus offsets are:

| Quantity | At 350 GPa | At the table top |
|---|---|---|
| Liquidus plateau above the smoothed curve | 25 to 40 J kg$^{-1}$ K$^{-1}$ | 39 (1 Earth mass) to 250 J kg$^{-1}$ K$^{-1}$ (10 Earth masses) |
| Temperature on the liquid table at the written liquidus, above the PALEOS liquidus | 100 to 135 K | 133 K (1 Earth mass) to 1320 K (10 Earth masses) |
| Lever-rule melt fraction of material on the PALEOS liquidus | 0.97 to 0.98 | 0.97 (1), 0.90 (5), 0.84 (10 Earth masses) |
| Written entropy of fusion above that of the PALEOS liquid and the corrected solid | 2.1 to 2.8 % | 2.7 % (1), 11 % (5), 19 % (10 Earth masses) |

Near the peak the smoothing can lower the entropy of fusion instead. The smoothing itself departs from the liquid entropy at the PALEOS liquidus by at most 59 J kg$^{-1}$ K$^{-1}$, near 2.5 GPa.

## Solidus read back from the solid table for 6 planet masses

**Why this check exists.** Aragog and SPIDER do not read the solidus as a temperature. They read an entropy curve $S_\mathrm{sol}(P)$ and take the temperature of the solid table at that entropy. If the curve and the table do not belong together, mantle rock starts to melt, or finishes to freeze, at a temperature that is not the solidus. The solid entropy drops at a phase change of the solid, for example at 12 GPa, where pyroxene changes to bridgmanite. A curve that smooths this drop, or a curve that must not fall with pressure, gives a wrong temperature there: up to 61 K with the [corrected entropy of bridgmanite](../Explanations/bridgmanite_entropy.md), and more than 100 K with the entropy of the PALEOS files, where the drop is larger.

**What it tests.** The test builds the tables and the written solidus as PROTEUS builds them, with 1350 pressures and 280 entropy nodes, for planets of 0.7, 1, 2, 3, 5 and 10 Earth masses, with both options of the bridgmanite entropy. The top pressure of the tables is 200 GPa plus 150 GPa per Earth mass. The solidus temperature $T_\mathrm{sol}$ is 0.8 times the PALEOS liquidus. The test then reads the files as Aragog and SPIDER read them, with linear interpolation, at 40000 pressures from 1 bar to the top of the tables. The temperature $T$ of the solid table at the written solidus must agree with $T_\mathrm{sol}$ within 5 K at every pressure. The written liquidus must lie above the written solidus at every pressure, in entropy and in the temperature of the tables.

**How we know the right answer.** $T_\mathrm{sol}$ is the input of the table generator, a formula in pressure. The test compares the files with this formula.

**Why it matters.** The solidus sets the temperature at which the last melt of the magma ocean freezes, and with it the time at which the mantle becomes solid. An error of the solidus at one pressure goes into every mesh cell near that pressure.

![Difference between the temperature read at the written solidus and the solidus, for 6 planet masses](../assets/validation/eos_export_solidus_masses.svg#only-light){ width="80%" }
![Difference between the temperature read at the written solidus and the solidus, for 6 planet masses](../assets/validation/eos_export_solidus_masses_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is $|T - T_\mathrm{sol}|$ in K, the largest value in each of 20 pressure intervals. Each colour is one planet mass. Solid lines are the written solidus; the test asserts that they stay below the grey line, the limit of 5 K. Dotted lines are a smooth solidus for comparison: a fit through 20 anchor points that is held at its running maximum. The PALEOS solid table converts this fit to a temperature, because the solid window of the test follows the written solidus and does not reach the fit. In tables whose window follows the fit, the largest errors are the same within 4 %. All lines use the default entropy (`debye893`).

The table gives the largest errors with the default entropy. The last column repeats the fit from 10 to 14 GPa with the entropy of the PALEOS files (`paleos`), where the drop at 12 GPa is larger.

| Planet mass \[Earth masses\] | Written solidus \[K\] | At \[GPa\] | Smooth fit, all pressures \[K\] | Smooth fit, 10 to 14 GPa \[K\] | Smooth fit, 10 to 14 GPa, `paleos` \[K\] |
|---:|---:|---:|---:|---:|---:|
| 0.7 | 1.68 | 9.20 | 107 | 13 | 236 |
| 1 | 0.68 | 9.22 | 59 | 22 | 192 |
| 2 | 0.98 | 9.19 | 181 | 56 | 197 |
| 3 | 0.65 | 2.55 | 292 | 17 | 231 |
| 5 | 0.18 | 146.1 | 364 | 15 | 222 |
| 10 | 0.68 | 145.4 | 787 | 61 | 218 |

The largest errors of the written solidus lie between 2 points of the curve, at kinks of the melting curve (2.55 GPa) and at phase changes of the solid (about 9 and 146 GPa). With the default entropy the smooth fit has its largest errors at the top of the tables, where it is held at its maximum. The 2 written curves are closest at 1 bar, with 731 J/kg/K and 366 K between them for each mass and both entropies.

**Known limits.** The temperature agrees, but the entropy step at 12 GPa is smoothed over the columns: for 5 and 10 Earth masses, with columns 0.70 and 1.26 GPa apart, the written solidus rises by 1.8 and 2.0 J/kg/K where the PALEOS entropy along the solidus falls by 9.1.

The case holds for the 1350 columns of PROTEUS and a `mushy_zone_factor` of 0.8. In a table of 100 columns to 1.7 TPa the first 2 columns lie at 1 bar and 17 GPa. The solidus between them rises above the liquidus at 1 bar, where the solid window ends, so a read there uses padded nodes of the first column. The warning names that column, and the largest error is 8 K.

??? info "Test details"
    - Reference: 0.8 times the PALEOS liquidus, the solidus that the tables are built for, from Attia et al. (2026)[^cite-attia2026].
    - Tolerance: $|T - T_\mathrm{sol}| < 5$ K at every pressure, and no read of a padded node. The curve must hold both ends of the pressure range and every column. Between 10 and 14 GPa the smooth fit must miss by more than this limit for each mass, and by more than 120 K with `paleos`; at the highest pressure of the table for 10 Earth masses it must miss by more than 500 K. This shows that the test tells the 2 curves apart.
    - Test id: `tests/test_eos_export_solidus_real.py::test_solidus_reads_back_the_melting_curve_for_six_planet_masses` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_eos_export_solidus_real.py`
    - Related unit tests in `tests/test_eos_export_solidus.py`, on synthetic tables with an entropy step: the written solidus reads back the solidus temperature and falls at the step.

## Exact liquidus read back from the melt table for 6 planet masses

**Why this check exists.** Aragog and SPIDER do not read the liquidus as a temperature. They read an entropy curve $S_\mathrm{liq}(P)$ and take the temperature of the melt table at that entropy. The default curve does not fall with pressure ([the plateau](../Explanations/ps_tables.md#liquidus-entropy-plateau)), but the entropy of the melt along the liquidus falls above about 145 GPa. Deep in a large planet this temperature is then far above the liquidus. The option `liquidus_curve='exact'` writes the falling curve. This check shows how close the exact curve comes to the liquidus.

**What it tests.** The test builds the tables as PROTEUS builds them, with 1350 pressures and 280 entropy nodes, for planets of 0.7, 1, 2, 3, 5 and 10 Earth masses. The top pressure of the tables is 200 GPa plus 150 GPa per Earth mass. The test then reads the written melt table at the written liquidus with linear interpolation, as Aragog and SPIDER do, at 40000 pressures from 1 bar to the top of the tables and at 2.55 GPa, where the slope of the liquidus formula changes. On the exact curve, the temperature $T$ must agree with the PALEOS liquidus $T_\mathrm{liq}$ within 5 K at every pressure, and no read can use a node without a melt state. For comparison, the test reads the same melt table at the flat curve. The exact liquidus must lie above the written solidus at every pressure, in entropy and in the temperature of the tables.

**How we know the right answer.** $T_\mathrm{liq}$ is the input of the table generator, a formula in pressure: Belonoshko et al. (2005)[^cite-belonoshko2005] below 2.55 GPa and the lower bound of Fei et al. (2021)[^cite-fei2021] above, as in Attia et al. (2026)[^cite-attia2026]. The test compares the tables with this formula.

**Why it matters.** The liquidus is the temperature at which the first crystals form in a cooling magma ocean. If it is too high, the deep mantle of a large planet starts to freeze too early, and the melt fraction and the heat of fusion there are wrong.

![Difference between the temperature read at the written liquidus and the liquidus, for 6 planet masses and both curves](../assets/validation/eos_export_liquidus_masses.svg#only-light){ width="80%" }
![Difference between the temperature read at the written liquidus and the liquidus, for 6 planet masses and both curves](../assets/validation/eos_export_liquidus_masses_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is $|T - T_\mathrm{liq}|$ in K, the largest value in each of 12 pressure intervals; the table below gives the pressure of the largest error. The first interval starts at 1 bar. Both scales are logarithmic. Each colour is one planet mass. Solid lines are the exact liquidus; the test asserts that they stay below the grey line, the limit of 5 K. Dotted lines are the default, flat liquidus; the test checks only their values at the highest pressure for 1 and 10 Earth masses. At high pressure they rise, because the flat curve does not fall with the entropy of the melt.

The table gives the largest error of the exact liquidus, the pressure where it occurs, and the error of the flat liquidus at the highest pressure.

| Planet mass \[Earth masses\] | Table top \[GPa\] | Largest error, exact \[K\] | At \[GPa\] | Error at the top, flat \[K\] |
|---:|---:|---:|---:|---:|
| 0.7 | 305 | 0.55 | 2.55 | 93 |
| 1 | 350 | 0.81 | 2.55 | 133 |
| 2 | 500 | 0.82 | 2.55 | 242 |
| 3 | 650 | 0.82 | 2.55 | 418 |
| 5 | 950 | 0.19 | 837 | 696 |
| 10 | 1700 | 0.59 | 0.489 | 1320 |

**Known limits.** The liquidus formula is the same in the tables and in the reference, so this case does not check the formula. The case does not run a planet: with a liquidus entropy that falls with pressure, the time steps of a coupled run can become short when the mantle starts to freeze, which the flat curve prevents.

??? info "Test details"
    - Reference: the PALEOS liquidus, the curve that the tables are built for.
    - Tolerance: $|T - T_\mathrm{liq}| < 5$ K at every pressure, and no read of a padded node. At the highest pressure the flat liquidus must miss by more than 100 K for 1 Earth mass and by more than 1000 K for 10, which shows that the test tells the 2 curves apart.
    - The generator itself stops with an error when the melt table misses the exact liquidus by more than 1 % at one of [the pressures that it checks](../Reference/api/zalmoxis.eos_export.md#how-to-write-the-phase-tables).
    - Test id: `tests/test_eos_export_solidus_real.py::test_exact_liquidus_reads_back_the_melting_curve_for_six_planet_masses` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_eos_export_solidus_real.py`
    - Related unit tests in `tests/test_eos_export_liquidus.py`, on synthetic tables with an entropy peak: the exact liquidus is the entropy of the melt at the liquidus temperature, the default writes the flat curve, the solidus is the same for both, options that the tables do not allow are refused, and a gap in the liquid entropy, a liquidus below the solidus or a column without melt stops the build.

## Solid phase table below 300 K

**Why this check exists.** Below its coldest node a pressure column of the solid table holds the temperature of this node. A mantle surface that gets there loses heat but does not cool: at 1 bar at 299 K for a table without the states below 297 K. The cold states must not change the warm part of the table.

**What it tests.** `zalmoxis.eos_export.generate_spider_eos_tables` builds the tables to 350 GPa from the PALEOS v2 tables, with 1350 pressures and `n_S = 280` entropy nodes, to which Zalmoxis adds nodes for the cold states ([solid states below 300 K](../Explanations/ps_tables.md#solid-states-below-300-k)). At every pressure column the test takes the PALEOS solid entropy at each temperature node of the PALEOS table, from the coldest node of the column to 400 K. Linear interpolation of the solid table at this entropy must return the temperature of the node. A second build reads a copy of the PALEOS solid table without the states below 297 K. Both builds must hold the same values, bit for bit, at every solid node from 300 K up, in the melt table and in the phase-boundary curves.

**How we know the right answer.** The PALEOS table gives the entropy at each temperature directly, without the entropy grid of the solid table.

**Why it matters.** Aragog and SPIDER read the temperature of a solid mantle from this table. The surface temperature sets the heat that the planet loses.

![Temperature of the solid table against entropy at 4 pressures, with and without the states below 297 K](../assets/validation/eos_export_solid_table_cold.svg#only-light){ width="80%" }
![Temperature of the solid table against entropy at 4 pressures, with and without the states below 297 K](../assets/validation/eos_export_solid_table_cold_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the specific entropy in J/kg/K, and the y-axis the temperature in K. Each colour is one pressure. Dots are PALEOS solid states, every 8th temperature node. Solid lines are the table with the states from 100 K, which the test asserts. Dashed lines are the table without the states below 297 K, for context; they end in a flat part, because the padded nodes hold one temperature. A pass means that every solid line goes through the dots of its colour; the tolerance is too small to see. The dots to the left of a solid line are colder than its coldest node, and the test does not use them.

**Known limits.**

- The entropy step of 33 J/kg/K is wide for the small cold entropies at high pressure, and the error of a cell depends on where its nodes fall. The tolerance is the largest error for any position of the nodes, calculated from the PALEOS entropies: 0.151 K below 11.8 GPa, 0.257 K from 6.6 to 7.2 GPa, where a cell spans the clinoenstatite transition, 2.15 K from 11.8 to 113 GPa and 2.96 K above.
- Over one table cell below 200 K, between 2 nodes with a PALEOS state, the heat $\int C_P\,\mathrm{d}T$ differs from $\int T\,\mathrm{d}S$ by up to 2.3 %.
- The case uses the default [entropy of bridgmanite](../Explanations/bridgmanite_entropy.md). With the entropy of the PALEOS files the cold entropies are smaller and the errors larger: 7.4 K above 113 GPa, and 11 % in the heat of a cell.
- The test reads the table at its pressure columns. PALEOS changes from pyroxene to bridgmanite at 12 GPa. A read between the columns on the 2 sides mixes the entropies of 2 minerals: at the 2 column midpoints next to the change, at 11.8 and 12.1 GPa, the temperature is wrong by up to 11 K below 300 K, and by up to 18 K from 1000 to 1500 K. At the other midpoints below 300 K the error is at most 1.6 K where both columns have a PALEOS state at this entropy. Where only one of them has it, the read mixes in a padded value and the error reaches 15 K, at 41.1 GPa.

??? info "Test details"
    - Reference: the PALEOS MgSiO$_3$ solid table, read at its own temperature nodes (cross-code check).
    - Tolerance: 0.16 K below 11.8 GPa, but 0.26 K from 6.6 to 7.2 GPa, where a cell spans the clinoenstatite transition; 2.2 K from 11.8 to 113 GPa; 3 K above. The largest errors are 0.104, 0.199, 1.556 and 2.383 K.
    - The coldest node must be below 105 K at 1 bar and below 140 K at every pressure. At every pressure it must be the first node of the entropy axis at or above the PALEOS entropy at 100 K.
    - Test id: `tests/test_eos_export_cold_solid_real.py::test_cold_nodes_return_the_solid_eos_and_keep_the_warm_table` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_eos_export_cold_solid_real.py`
    - Related unit tests on synthetic tables: `tests/test_eos_export_cold_solid.py`.

## Heat capacity of cold pyroxene

**Why this check exists.** The heat capacity of a solid falls fast below 300 K. A table without the states below 297 K keeps its value at 299 K at every lower temperature, which is 91 % above the value measured at 150 K. A cold surface then cools too slowly.

**What it tests.** The solid table of the case above at 1 bar, where MgSiO$_3$ is pyroxene. The test reads the heat capacity at constant pressure $C_P$ and the entropy at the temperatures of the measurements:

- from 150 to 300 K, $C_P$ must agree within 2 %;
- at 110 K, $C_P$ must be 5 to 8 % above the measurement;
- from 110 K up, the entropy difference to 300 K must agree within 0.5 J/mol/K.

**How we know the right answer.** Krupka et al. (1985)[^cite-krupka1985] measured $C_P$ of synthetic enstatite in an adiabatic calorimeter. Their Table 12 gives smoothed values of $C_P$ and entropy.

**Why it matters.** The heat capacity of the upper rock sets how fast a solid surface cools for a given heat loss.

![Heat capacity of the solid table at 1 bar and the calorimetry of Krupka et al. (1985)](../assets/validation/eos_export_cold_enstatite_cp.svg#only-light){ width="80%" }
![Heat capacity of the solid table at 1 bar and the calorimetry of Krupka et al. (1985)](../assets/validation/eos_export_cold_enstatite_cp_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature in K, and the y-axis the heat capacity in J/mol/K. Dots are the values of Krupka et al. (1985). The line is the solid table, from its coldest node at 101 K. A pass means that the line lies within 2 % of the dots from 150 K up. At 110 K the line lies 5 to 8 % above the dot. The plot does not show the entropy.

**Known limits.** The sample is orthoenstatite, while PALEOS holds low-pressure clinoenstatite, another crystal form, at 1 bar below 300 K. The planned tolerance on $C_P$ from 150 to 300 K was 1 %. The largest difference is 1.69 %, and the tolerance of 2 % was set after this measurement, because of the other crystal form. At 110 K the table is 6.4 % above the calorimetry. The test does not cover bridgmanite ([known limits](../Explanations/ps_tables.md#solid-states-below-300-k)).

??? info "Test details"
    - Reference: Krupka et al. (1985), Table 12 (published table), in `tests/validation/data/krupka1985_enstatite_cp.csv`.
    - Tolerance: $C_P$ 2 % from 150 to 300 K; the largest difference is 1.69 %, at 190 and 200 K. At 110 K $C_P$ is 5 to 8 % above the measurement. In the table without the states below 297 K, $C_P$ below its coldest node is 91.0 % above the value measured at 150 K, within 0.5 percentage points. Entropy 0.5 J/mol/K; the largest difference is 0.46 J/mol/K, at 150 K.
    - Test id: `tests/test_eos_export_cold_solid_real.py::test_cold_pyroxene_heat_capacity_matches_calorimetry` (slow tier)
    - Command: `pytest -o "addopts=" tests/test_eos_export_cold_solid_real.py`

## Entropy step at the clinoenstatite transition

**Why this check exists.** Each solid phase of MgSiO$_3$ has its own entropy reference in PALEOS. A wrong reference gives a wrong entropy step between 2 phases, and a rock parcel that crosses the transition then changes its temperature by a wrong amount.

**What it tests.** The PALEOS v2 solid table, as `zalmoxis.eos_export.load_paleos_all_properties` reads it. At each of its 151 temperature nodes from 100 to 1000 K the test takes the entropy on both sides of the transition from low- to high-pressure clinoenstatite, near 6.7 GPa. A line through 2 nodes on each side extends the entropy to the boundary. The entropy must rise by more than 0 and less than 5 J/kg/K, and this step must agree with the Clausius-Clapeyron equation within 2.5 J/kg/K.

**How we know the right answer.** The Clausius-Clapeyron equation gives the entropy step $\Delta S = \Delta V\,\mathrm{d}P/\mathrm{d}T$, with $\Delta V$ the step of the specific volume and $\mathrm{d}P/\mathrm{d}T$ the slope of the boundary. Sokolova et al. (2022)[^cite-sokolova2022] give a slope of $-0.0004$ GPa/K and a triple point at 1100 K and 6.5 GPa. The volumes come from the PALEOS table. Together they give a step of 3.2 to 3.3 J/kg/K.

**Why it matters.** The step enters every adiabat that crosses the transition in the upper mantle of a solid planet.

![Entropy step at the clinoenstatite transition against temperature for PALEOS v1 and v2](../assets/validation/eos_export_clinoenstatite_step.svg#only-light){ width="80%" }
![Entropy step at the clinoenstatite transition against temperature for PALEOS v1 and v2](../assets/validation/eos_export_clinoenstatite_step_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature in K, and the y-axis the entropy step in J/kg/K on a log scale. The solid line is PALEOS v2, which the test asserts. The dashed line is the Clausius-Clapeyron step. The grey line is the limit of 5 J/kg/K. The dotted line is PALEOS v1, for context; its steps of 46 to 47 J/kg/K lie above the limit. A pass means that the solid line lies below the grey line and within 2.5 J/kg/K of the dashed line.

**Known limits.** The entropy of every phase tends to a constant as the temperature falls, so the PALEOS step shrinks towards 100 K. The boundary keeps a constant slope there, so the Clausius-Clapeyron step does not shrink. The 2 steps differ most, by 2.4 J/kg/K, at 100 K.

An adiabat that is already at 100 K cannot cool to keep its entropy across the step. From 100 K at 6.82 GPa, `compute_entropy_adiabat` stays at 100 K up to 7 GPa, where the entropy is up to 0.77 % higher than at the start, and gives a warning.

??? info "Test details"
    - Reference: Clausius-Clapeyron equation (analytical) on the boundary of Sokolova et al. (2022), p. 8.
    - Tolerance: step above 0 and below 5 J/kg/K, and within 2.5 J/kg/K of the Clausius-Clapeyron step. The steps of PALEOS v2 are 0.84 to 3.97 J/kg/K.
    - PALEOS v1 ([Zenodo 19680050](https://doi.org/10.5281/zenodo.19680050)) steps: `tests/validation/data/clinoenstatite_step_v1.csv`.
    - Test id: `tests/test_eos_export_cold_solid_real.py::test_clinoenstatite_step_follows_clausius_clapeyron` (slow tier)
    - Adiabat from 100 K: `tests/test_eos_export_cold_solid_real.py::test_a_cold_adiabat_crosses_the_clinoenstatite_transition_at_the_table_start` (slow tier); the largest entropy difference is pinned to 0.77 %, within 0.01 percentage points.
    - Command: `pytest -o "addopts=" tests/test_eos_export_cold_solid_real.py`

## Liquid iron and iron-water members of Luo et al. (2024)

**Why this check exists.** The density of liquid iron comes from a root solve of an equation with many fit constants. A wrong constant or a root solve that stops early gives a wrong core density without an error message.

**What it tests.** `zalmoxis.eos.core_alloy.luo_density` solves Methods Eq. 14 of Luo et al. (2024)[^cite-luo2024] for the cell volume of liquid Fe (64 Fe) and of Fe with water (64 Fe + 8 H$_2$O). The 2 materials are the members of the fit. The test uses 15 pressures from 50 to 1300 GPa at 8000, 11000 and 14000 K, the fit range. It solves the same equation by bisection, with the constants typed again from the paper. Both members must agree with the bisection. At 8000 K, Fe with water must be less dense than liquid Fe at every pressure, and liquid Fe at 14000 K less dense than at 8000 K. Liquid Fe at 136 GPa and 8000 K must lie between 10.3 and 10.5 g/cm$^3$. A second test checks that both members have zero pressure at their reference volume and temperature.

**How we know the right answer.** Eq. 14 of Luo et al. (2024), solved by bisection, gives the reference; this checks the root solve and the transcription of the constants. `test_luo_dry_member_equals_paleos_liquid_iron` compares the dry member with the PALEOS liquid iron table, an independent implementation. They agree to 4e-6 at the liquid points of 60 to 1300 GPa and 8000 to 14000 K.

**Why it matters.** The light-element core takes the excess volume of its water carrier from the difference of these 2 members (`carrier_excess_volume`).

![Density of liquid Fe and Fe with water from Luo et al. (2024) Eq. 14](../assets/validation/core_alloy_luo2024_members.svg#only-light){ width="80%" }
![Density of liquid Fe and Fe with water from Luo et al. (2024) Eq. 14](../assets/validation/core_alloy_luo2024_members_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa on a log scale, and the y-axis the density in g/cm$^3$. The legend gives one colour for liquid Fe and one for Fe with water. The solid, dashed and dotted lines are 8000, 11000 and 14000 K. Each line is the asserted code density. The bisection agrees to a relative 1e-6, too small to see, so it is not drawn. A pass means that Fe with water lies below liquid Fe at 8000 K, and liquid Fe at 14000 K below liquid Fe at 8000 K.

**Known limit.** The wet member has no external anchor here: the bisection uses the same equation and constants.

??? info "Test details"
    - Reference: Luo et al. (2024), Methods Eq. 14 (analytical).
    - Tolerance: relative 1e-6.
    - Test id: `tests/test_core_alloy.py::TestLuoMembers::test_eq14_density_matches_an_independent_bisection` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_alloy.py -k eq14`

## Light-element core on the PALEOS iron table

**Why this check exists.** A core with light elements must be lighter than pure iron, and with no light element it must be pure iron. A wrong mixing rule, or a difference between the 2 code branches, gives a wrong core density without an error message.

**What it tests.** The [light-element core](../Explanations/mixing.md#light-element-core) in `calculate_mixed_density` and its batch twin, on the PALEOS iron table at 8000 K. The test uses 12 pressures from 140 to 360 GPa. It takes a core with no light element, and cores with 0.5 and 1 wt% H as the Fe-H-O carrier (`CoreAlloy:H-Luo`), with the O of the water carrier (7.94 times the H). With every fraction 0, the core density must be the PALEOS iron density, bit for bit. With H and the carrier O, the density must be the harmonic mean of iron and the carrier density $1/\Delta v_c$, with $\Delta v_c$ the excess volume of the carrier per unit mass. A mass-weighted mean must lie more than 1 % away. The scalar branch, which the structure equations use, and the batch branch, which updates the nodes, must agree at every node.

**How we know the right answer.** The limits of the volume-additive mixing rule: no light element gives pure iron, and added volumes give the harmonic mean of the densities.

**Why it matters.** The structure solve uses this density for a core with light elements, and the core density sets the radius of the planet.

![Core density on the PALEOS iron table with 0, 0.5 and 1 wt% H as the carrier](../assets/validation/core_alloy_paleos_iron_limits.svg#only-light){ width="80%" }
![Core density on the PALEOS iron table with 0, 0.5 and 1 wt% H as the carrier](../assets/validation/core_alloy_paleos_iron_limits_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, and the y-axis the core density in g/cm$^3$ at 8000 K. The solid line is pure PALEOS iron, and the dashed and dotted lines are 0.5 and 1 wt% H as the carrier (`CoreAlloy:H-Luo`) with its O. Each line is the asserted code density. The harmonic mean agrees to a relative 1e-12, too small to see, so it is not drawn. A pass means that each line meets its asserted limit; more H then gives a lower density at every pressure.

**Known limit.** The test takes the carrier density from the code's own `carrier_excess_volume`, so it checks the mixing rule, not the carrier volume. The only physical anchor is `tests/test_core_alloy_solve.py`: a 1 $M_\oplus$ planet with 1 wt% H as the carrier keeps its core between 0.83 and 0.90 of the iron density.

??? info "Test details"
    - Reference: the volume-additive limits of the mixing rule (analytical).
    - Tolerance: identical arrays for no light element; relative 1e-12 for the harmonic mean; relative 1e-9 between the scalar and batch branches.
    - Test id: `tests/test_core_alloy.py::TestPaleosCore::test_core_mixture_limits_on_paleos_iron` (unit tier; it needs the PALEOS iron table under `data/` and skips without it)
    - Command: `pytest -o "addopts=" tests/test_core_alloy.py -k limits`

## Light-element cores against the outer core of Hirose et al. (2021)

**Why this check exists.** The light elements set how much less dense than iron the core of a planet is, and with it the core radius. A wrong $\beta$ gives a core that is too light or too heavy for its composition, and no error message.

**What it tests.** The linear law of the [light-element core](../Explanations/mixing.md#light-element-core). This is a calibration check: $\beta$ is set to $7/w_\mathrm{mid}$, so the test shows that the code holds the stated calibration, not that the calibration is right. For each of S, Si, O and H (`CoreAlloy:H`), the core at the midpoint of its range must be 7 % less dense than its iron base, to $10^{-12}$ percentage points, on any iron density and on the PALEOS iron table at the core-mantle boundary (136 GPa, 4137 K) and the inner-core boundary (330 GPa, 5400 K) of the estimate of Hirose et al. (2021); the cores at the ends of the range must be 6 to 8 % less dense. The $\beta$ values of Li et al. (2019)[^cite-li2019] must miss the band for S, O and H. The test also pins the deficit of the Luo H law (`CoreAlloy:H-Luo`) for 0.96 and 0.99 wt% H with no O, to $10^{-3}$ percentage points (regression values, which depend on the version of the PALEOS table), on the PALEOS table and on the Luo liquid iron at 8000 K, and asserts that each is above 8 %.

**How we know the right answer.** Hirose et al. (2021)[^cite-hirose2021], p. 3: an outer core with only S, Si, O or H fits the seismic outer core with 13.3-14.4 wt% S, 9.3-9.8 wt% Si, 8.4-8.9 wt% O or 0.96-0.99 wt% H, and is 6 to 8 % less dense than pure liquid iron.

**Why it matters.** The structure solve takes the core density from this law, so the core radius of a planet with light elements follows it.

![Density deficit of the single-element outer cores of Hirose et al. 2021 against the PALEOS iron table](../assets/validation/core_alloy_hirose2021_deficit.svg#only-light){ width="80%" }
![Density deficit of the single-element outer cores of Hirose et al. 2021 against the PALEOS iron table](../assets/validation/core_alloy_hirose2021_deficit_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each column is one light element; the y-axis is the density deficit against the PALEOS iron table in percent. Each vertical segment runs from the deficit at the low end of the range of Hirose et al. (2021) to that at the high end; for these 4 the deficit is the same at both boundaries, since the linear law does not depend on pressure and temperature. Filled round markers are the calibrated $\beta$ (the column `H` is the default `CoreAlloy:H` law), open markers the $\beta$ of Li et al. (2019). The grey band is the 6 to 8 % of Hirose et al. (2021). The last 2 columns, `H-Luo CMB` and `H-Luo ICB`, are their own series with square markers: the Luo H law (`CoreAlloy:H-Luo`) of Luo et al. (2024) at the core-mantle and inner-core boundaries, on the PALEOS table, which is solid at those temperatures. A pass means that every filled S, Si, O and H segment lies inside the band, with 7 % at its midpoint.

**Known limits.**

- On a solid PALEOS base the calibrated core is less than 7 % below liquid iron. The PALEOS iron table is solid at both states (the test asserts the phase), and there the calibrated core is 4.9 % (136 GPa) and 5.8 % (330 GPa) less dense than the liquid iron of Luo et al. (2024, Eq. 14), extrapolated below its 8000 K fit range, as the solid base is 2.3 and 1.2 % denser (the test pins these ratios); at 600 to 1000 GPa and 8000 K, where the table is also solid, it is 4.6 to 5.6 % less dense. A two-layer core reads its outer core from the liquid side instead ([next case](#light-element-outer-cores-on-the-liquid-iron-side)).
- The 2 sources of the H laws disagree on the pressure dependence. Hirose et al. (2021) give a density deficit of the outer core that is uniform with depth, over 136 to 330 GPa; the Luo H law falls over the same range from 13.2 to 11.0 % for 0.975 wt% H (on the Luo liquid iron at 8000 K), and to 6.6 % at 1300 GPa. The default H law follows Hirose et al. (2021), and its constant $\beta$ above 330 GPa is an extrapolation.
- The core takes the solid or liquid phase of pure Fe from the PALEOS table, so it changes phase at the melting curve of pure Fe (between 4220 and 4230 K at 136 GPa, and between 6280 and 6290 K at 330 GPa), not at the alloy liquidus. A core above its alloy liquidus but below the melting temperature of pure Fe is computed on the solid branch. A two-layer core takes its phase from the inner-core boundary instead ([two-layer core](../Explanations/mixing.md#two-layer-core)).
- C and N are not calibrated against the outer core. The Luo H law (`CoreAlloy:H-Luo`) gives 11 to 15 % for the H core of Hirose et al. (2021), above their range.

??? info "Test details"
    - Reference: Hirose et al. (2021), p. 3.
    - Tolerance: $10^{-12}$ percentage points at the midpoints; 6 to 8 % at the ends; $10^{-3}$ percentage points for the Luo H law.
    - Test id: `tests/test_core_alloy.py::TestHiroseCalibration`, its plot from `tests/test_core_alloy.py::TestHiroseCalibration::test_each_single_element_outer_core_is_7_percent_lighter_than_iron` (unit tier; the tests on the PALEOS iron table need it under `data/` and skip without it; `::test_the_calibration_gives_7_percent_on_any_iron_base` needs no table)
    - Command: `pytest -o "addopts=" tests/test_core_alloy.py -k Hirose`

## Light-element outer cores on the liquid iron side

**Why this check exists.** A two-layer core reads its outer core from the liquid side table of PALEOS iron (`PALEOS-API-2phase:iron-liquid`). A wrong side table, a wrong read of it or a wrong light-element law on it gives a wrong outer-core density, and no error message.

**What it tests.** The test takes the 2 states of the case above: the core-mantle boundary (136 GPa, 4137 K) and the inner-core boundary (330 GPa, 5400 K) of Hirose et al. (2021)[^cite-hirose2021]. At each state it makes the liquid side table on the 4 by 4 nodes of the default side grid around the state and reads it through the `PALEOS-API-2phase:iron-liquid` entry. The table density must equal the PALEOS liquid of Luo et al. (2024)[^cite-luo2024] at the state, within the bilinear interpolation bound of its nodes. Each single-element outer core at the midpoint of its range must be 7 % less dense than the liquid side, to $10^{-12}$ percentage points, and the cores at the ends of the range 6 to 8 %. On the solid base `PALEOS:iron` the deficit of the midpoint cores against the PALEOS liquid is pinned.

**How we know the right answer.** This is a consistency check, not an independent validation. $\beta$ is set to $7/w_\mathrm{mid}$ ([light-element core](../Explanations/mixing.md#light-element-core)), so 7 % holds on any iron base by construction. The case shows that the liquid side table is the PALEOS liquid and that the light-element law acts on it. The bound of the bilinear interpolation in $\log_{10} P$ and $\log_{10} T$ is $(\max|\Delta^2_P \rho| + \max|\Delta^2_T \rho|)/8$, from the second differences of the node densities, plus $10^{-4}$ kg/m$^3$ for the 9 digits of the table.

| State | Liquid side table | PALEOS liquid | Difference | Bound |
| --- | --- | --- | --- | --- |
| 136 GPa, 4137 K | 11058.173 kg/m$^3$ | 11058.187 kg/m$^3$ | $-0.014$ kg/m$^3$ | 0.050 kg/m$^3$ |
| 330 GPa, 5400 K | 13300.153 kg/m$^3$ | 13300.134 kg/m$^3$ | $+0.019$ kg/m$^3$ | 0.058 kg/m$^3$ |

| Midpoint cores | 136 GPa | 330 GPa |
| --- | --- | --- |
| On the liquid side, below the liquid side | 7 % | 7 % |
| On the solid base, below the PALEOS liquid | 4.890 % | 5.845 % |

**Why it matters.** In a two-layer core the outer core is liquid. On the solid base the outer cores of Hirose et al. (2021)[^cite-hirose2021] would be 4.9 to 5.8 % less dense than liquid iron, not 6 to 8 %, so the outer core would be too dense and the core radius too small.

![Density deficit of the single-element outer cores of Hirose et al. 2021 on the liquid iron side and on the solid PALEOS base](../assets/validation/core_two_phase_hirose_liquid_side.svg#only-light){ width="80%" }
![Density deficit of the single-element outer cores of Hirose et al. 2021 on the liquid iron side and on the solid PALEOS base](../assets/validation/core_two_phase_hirose_liquid_side_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis gives the light element at the core-mantle boundary (CMB, left) and at the inner-core boundary (ICB, right). The y-axis is the density deficit against liquid iron in percent. Each solid segment runs from the low to the high end of the range of Hirose et al. (2021)[^cite-hirose2021] on the liquid side. Each dashed segment is the same range on the solid base, against the PALEOS liquid. The grey band is the 6 to 8 % of Hirose et al. (2021)[^cite-hirose2021]. A pass means that every solid segment lies inside the band, with 7 % at its midpoint.

**Known limit.** Both states lie below the PALEOS melting curve of pure iron (case above), so the liquid side there is the metastable extension of the PALEOS liquid. The test makes the table on 16 nodes around each state, not on the full default grid; the nodes are those of the default grid, so the values are those of the cached table of the same PALEOS version.

??? info "Test details"
    - Reference: Hirose et al. (2021)[^cite-hirose2021], p. 3, and the PALEOS liquid of Luo et al. (2024)[^cite-luo2024] (consistency check).
    - Tolerance: the bilinear bound plus $10^{-4}$ kg/m$^3$, below $10^{-5}$ of the density; $10^{-12}$ percentage points at the midpoints; 6 to 8 % at the ends; $10^{-3}$ percentage points for the pinned solid-base deficits.
    - Test id: `tests/test_core_alloy.py::TestHiroseCalibration::test_the_outer_cores_on_the_liquid_iron_side` (unit tier; needs PALEOS and the PALEOS iron table under `data/`, skips without them)
    - Command: `pytest -o "addopts=" tests/test_core_alloy.py -k liquid_iron_side`; the plot: `pytest -o "addopts=" tests/test_core_alloy.py -k liquid_iron_side --validation-plots`

## Volume of H2 dissolved in silicate melt

**Why this check exists.** A little H$_2$ takes much volume: 1 % of the mass takes 16 % of the volume of a melt at 5 GPa and 4000 K. A wrong volume of H$_2$ therefore gives a wrong mantle density and a wrong planet radius.

**What it tests.** The density that the solver gives MgSiO$_3$ melt with [dissolved H$_2$](../Explanations/mixing.md#hydrogen-dissolved-in-the-mantle), `calculate_mixed_density` with a `VolatileProfile`, on the PALEOS melt table and the H table of Chabrier et al. (2019)[^cite-chabrier2019]. The test takes 11 states from 1.79 to 10.42 GPa, 3000 to 6000 K and 1.2 to 16.7 wt% H$_2$. At each state it computes the volume per mole of H$_2$: the volume of the mixture minus the volume that its MgSiO$_3$ has without H$_2$. This volume must be 1.0 to 1.4 times the simulated one. Pure melt must have its simulated volume within the published error, 1.7 %.

Two other rules must fail:

- H$_2$ at the density of the melt gives less than 0.2 times the simulated volume at every state.
- The mixing rule of Rogers et al. (2025)[^cite-rogers2025], Eq. 12, gives 1.5 to 2.1 times the simulated volume at the 8 states above 2 GPa with more than 5 wt% H$_2$. It takes the harmonic mean of the molar volumes of H$_2$ and melt, weighted with mole fractions, at the densities of Young et al. (2025)[^cite-young2025]: 0.09 g/cm$^3$ for H$_2$ and 2.5 g/cm$^3$ for the melt. The test compresses this mixture as the melt. At the other 3 states it gives 0.8 to 1.3 times.

**How we know the right answer.** Gilmore & Stixrude (2026)[^cite-gilmore2026] simulated melts of MgSiO$_3$ and H$_2$ atom by atom from quantum mechanics (density functional theory) and give the volume of each simulated cell. The volume of H$_2$ in the simulation is the volume of the cell minus that of its MgSiO$_3$ from the PALEOS table.

**Why it matters.** The structure solve uses this density in every mantle shell with dissolved H$_2$. The ratio shows by how much the added volume is too large.

![Volume of H2 in MgSiO3 melt from Zalmoxis and from 2 other rules against the simulated volume](../assets/validation/dissolved_h2_volume.svg#only-light){ width="80%" }
![Volume of H2 in MgSiO3 melt from Zalmoxis and from 2 other rules against the simulated volume](../assets/validation/dissolved_h2_volume_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the simulated volume of H$_2$ and the y-axis the volume from each rule, both in cm$^3$ per mole of H$_2$. Small volumes belong to high pressures. The solid line is a perfect match and the dashed line is 1.4 times the simulated volume. A pass means that every circle (Zalmoxis) lies between these 2 lines. The circles lie at 1.13 to 1.37. The upward triangles are the rule of Rogers et al.: at the 8 states named above they lie above the dashed line. The downward triangles give H$_2$ the density of the melt and lie far below the solid line.

The dotted line is 10.6 cm$^3$/mol, the volume in basalt melt that Hirschmann et al. (2012)[^cite-hirschmann2012], Fig. 4, derive from their measured solubility of H$_2$ at 0.7 to 3 GPa, for 1673 K. It is outside the temperatures of the test and is not tested.

**Known limits.**

- The volume of Zalmoxis is too large at every state, by 13 to 37 %. [Hydrogen dissolved in the mantle](../Explanations/mixing.md#hydrogen-dissolved-in-the-mantle) gives the effect on the radius.
- No simulated volume exists above 10.4 GPa.
- The paper has 2 more states with 1 phase, at 1.48 GPa and 6000 K and at 1.41 GPa and 8000 K. They lie above the highest temperature of the PALEOS melt table (5934 K at 1.41 GPa), so the test leaves them out. Four states with 2 phases have no single melt volume.

??? info "Test details"
    - Reference: Gilmore & Stixrude (2026)[^cite-gilmore2026], Extended Data Tables 1 and 2, from the [Zenodo record](https://doi.org/10.5281/zenodo.17716049); stored in `tests/validation/data/gilmore_stixrude2026_volumes.csv`.
    - Tolerance: 1.0 to 1.4 times the simulated volume of H$_2$; pure melt to its published error, 1.7 %.
    - Test id: `tests/test_dissolved_h2_volume.py::test_h2_volume_in_melt_against_simulated_volumes` (smoke tier; needs the PALEOS melt table and the H table under `data/`, skips without them)
    - Command: `pytest -o "addopts=" tests/test_dissolved_h2_volume.py`; the plot: `pytest -o "addopts=" tests/test_dissolved_h2_volume.py --validation-plots`

## Iron fits against the measured isentrope

**Why this check exists.** A `Vinet:` iron option is 3 numbers from a paper. A wrong number gives a wrong core density at every pressure, and a wrong planet radius, without an error message.

**What it tests.** Each option solves the [Vinet equation](../Explanations/eos_physics.md#vinet-fits-to-compression-experiments) for the density $\rho$ at a pressure $P$, from the density $\rho_0$, the bulk modulus $K_0$ and its pressure derivative $K_0'$, all at zero pressure. `Vinet:iron_smith2018` must pass through the isentrope of iron that Smith et al. (2018)[^cite-smith2018] measured from 58 to 1374 GPa. An isentrope is the path of a material that is compressed without heat exchange. The test divides the result by the constant multiplier 0.875, which stands for a hot core with light elements and is not part of the experiment. 3 more tests cover all 4 iron options. The first compares the parameters with the numbers printed in their sources. The second calculates the pressure of each printed fit at 12, 16 and 20 g/cm$^3$, gives this pressure to the code, and checks that the code returns the same density times the multiplier. The third takes 200 pressures from 58 to 1400 GPa and checks that the density is a finite number and rises from each pressure to the next. It also divides the density by the multiplier, puts the result into the printed fit, and checks that this gives the pressure back.

**How we know the right answer.** The 24 points come from the curve in Fig. 2 of Smith et al. (2018). 2 independent reads of the figure agree within 1.8 GPa at each point. The other 3 options come from Table 1 of Boujibar et al. (2020)[^cite-boujibar2020] and from the published script of White & Li (2025)[^cite-white2025].

**Why it matters.** The core density sets the radius and the central pressure of a planet with a `Vinet:` core.

![Pressure against density of the 4 Vinet iron options and the isentrope of Smith et al. (2018)](../assets/validation/iron_vinet_isentrope.svg#only-light){ width="80%" }
![Pressure against density of the 4 Vinet iron options and the isentrope of Smith et al. (2018)](../assets/validation/iron_vinet_isentrope_dark.svg#only-dark){ width="80%" }

**How to read the plot.** All densities are without the multiplier. On the left, the circles are the measured points with their 1$\sigma$ density error, and each line is one option. On the right, each line is the difference of an option from the data in density. The shaded band is the 1$\sigma$ error of the data. The 2 thin lines are the limit of the test, $\pm 0.5$%. A pass means that `iron_smith2018` stays between them. The other 3 options are context: each is more than 2% off at the last point.

**Known limit: small and large planets.** The data cover 58 GPa to 1.4 TPa. Outside this range the fit is an extrapolation that no test compares with a measurement. With a core of 32.5% of the mass and a `Vinet:MgSiO3` mantle, the centre reaches 1.4 TPa at about 4 $M_\oplus$, 1.8 TPa at 5 $M_\oplus$ and 3.8 TPa at 10 $M_\oplus$.

**Known limit: heat in the data.** The data say nothing about the multiplier, and a small part of the heat is counted twice. Iron that is compressed without heat exchange warms up. Wicks et al. (2018)[^cite-wicks2018] (p. 3) quote a calculation for 1300 GPa: the isentrope is 650 K warmer than the 300 K isotherm and less than 0.5% less dense. The multiplier already holds 4% for heat. This makes the radius of a 1 $M_\oplus$ planet at most 3 km too large.

??? info "Test details"
    - Reference: Smith et al. (2018), Fig. 2 (published figure) and p. 453 (Vinet parameters); Boujibar et al. (2020), Table 1; White & Li (2025), script `dif_constR.m`. Data in `tests/validation/data/smith2018_iron_isentrope.csv`.
    - Tolerance: 0.5% in density at each of the 24 points; relative 1e-8 in density (3 densities) and in pressure (200 pressures) against the printed fits.
    - Test id: `tests/test_eos_vinet.py::TestIronEntriesFollowTheirSources::test_smith_entry_follows_the_measured_isentrope`, `::test_density_returns_the_printed_curve`, `::test_density_is_finite_and_rises_over_the_data_range` and `::test_entry_holds_the_printed_numbers` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_eos_vinet.py -k TestIronEntries`; the plot: `pytest -o "addopts=" tests/test_eos_vinet.py -k isentrope --validation-plots`

## Related tests

The other tests in `tests/test_core_alloy.py` pin the linear law at 1 wt% against the $\beta$ values of the [mixing page](../Explanations/mixing.md#light-element-core), the effective $\beta_\mathrm{H}$ of the Fe-H-O carrier, its continuity where the O rest changes sign and across the faces of the Luo fit box, and the composition and density bounds, the warning where S, O and C together need more Fe than the core holds in the units of the alloy liquidus (Fe$_3$S, FeO, Fe$_3$C, Fe$_7$C$_3$), and, on the PALEOS iron table, that the density falls with H for Si-bearing cores down to the linear-factor bound, up to 16000 K at every pressure and up to 59000 K above 20 GPa, and that without the bound it can rise. `tests/test_core_alloy_solve.py` (integration tier) solves a 1 $M_\oplus$ planet with 1 wt% H as the carrier (`CoreAlloy:H-Luo`) in the core, whose first trials sample the outer core below the Luo fit range; it converges, passes the accepted-structure checks and keeps the core 10 to 17 % lighter than iron at every core node. The same planet with 1 wt% of the default `CoreAlloy:H` has a core of $1 - 0.07/0.975$ of the iron density at every core node, which the Luo law misses by up to 8.2 %.

[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-hirose2021]: K. Hirose, B. Wood, L. Vočadlo, *[Light elements in the Earth's core](https://doi.org/10.1038/s43017-021-00203-6)*, Nature Reviews Earth & Environment, 2, 645-658, 2021. [SciX](https://scixplorer.org/abs/2021NRvEE...2..645H/abstract).
[^cite-luo2024]: H. Luo, C. Dorn, J. Deng, *[The interior as the dominant water reservoir in super-Earths and sub-Neptunes](https://doi.org/10.1038/s41550-024-02347-z)*, Nature Astronomy, 8, 1399-1407, 2024. [SciX](https://scixplorer.org/abs/2024NatAs...8.1399L/abstract).
[^cite-li2019]: J. Li, B. Chen, M. Mookherjee, G. Morard, *[Carbon versus Other Light Elements in Earth's Core](https://doi.org/10.1017/9781108677950.003)*, in Deep Carbon: Past to Present, eds. B. N. Orcutt, I. Daniel, R. Dasgupta, Cambridge University Press, 40-65, 2019.
[^cite-krupka1985]: K. M. Krupka, R. A. Robie, B. S. Hemingway, D. M. Kerrick, J. Ito, *Low-temperature heat capacities and derived thermodynamic properties of anthophyllite, diopside, enstatite, bronzite, and wollastonite*, American Mineralogist, 70, 249-260, 1985.
[^cite-sokolova2022]: T. S. Sokolova, P. I. Dorogokupets, A. I. Filippova, *[Equations of state of clino- and orthoenstatite and phase relations in the MgSiO$_3$ system at pressures up to 12 GPa and high temperatures](https://doi.org/10.1007/s00269-022-01212-7)*, Physics and Chemistry of Minerals, 49, 37, 2022.
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-chabrier2019]: G. Chabrier, S. Mazevet, F. Soubiran, *[A new equation of state for dense hydrogen-helium mixtures](https://doi.org/10.3847/1538-4357/aaf99f)*, The Astrophysical Journal, 872, 51, 2019. [SciX](https://scixplorer.org/abs/2019ApJ...872...51C/abstract).
[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026. [SciX](https://scixplorer.org/abs/2026Natur.650...60G/abstract).
[^cite-rogers2025]: J. G. Rogers, E. D. Young, H. E. Schlichting, *[Redefining interiors and envelopes: hydrogen-silicate miscibility and its consequences for the structure and evolution of sub-Neptunes](https://doi.org/10.1093/mnras/staf1940)*, Monthly Notices of the Royal Astronomical Society, 544, 3496-3511, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.544.3496R/abstract).
[^cite-young2025]: E. D. Young, A. Werlen, S. P. Marcum, L. Stixrude, C. P. Dullemond, *[Differentiation, the exception, not the rule: evidence for full miscibility in sub-Neptune interiors](https://doi.org/10.3847/PSJ/ae1012)*, The Planetary Science Journal, 6, 251, 2025. [SciX](https://scixplorer.org/abs/2025PSJ.....6..251Y/abstract).
[^cite-hirschmann2012]: M. M. Hirschmann, A. C. Withers, P. Ardia, N. T. Foley, *[Solubility of molecular hydrogen in silicate melts and consequences for volatile evolution of terrestrial planets](https://doi.org/10.1016/j.epsl.2012.06.031)*, Earth and Planetary Science Letters, 345-348, 38-48, 2012. [SciX](https://scixplorer.org/abs/2012E%26PSL.345...38H/abstract).
[^cite-boujibar2020]: A. Boujibar, P. Driscoll, Y. Fei, *[Super-Earth internal structures and initial thermal states](https://doi.org/10.1029/2019JE006124)*, Journal of Geophysical Research: Planets, 125, e2019JE006124, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506124B/abstract).
[^cite-smith2018]: R. F. Smith, D. E. Fratanduono, D. G. Braun, T. S. Duffy, J. K. Wicks, P. M. Celliers, S. J. Ali, A. Fernandez-Pañella, R. G. Kraus, D. C. Swift, G. W. Collins, J. H. Eggert, *[Equation of state of iron under core conditions of large rocky exoplanets](https://doi.org/10.1038/s41550-018-0437-9)*, Nature Astronomy, 2, 452-458, 2018. [SciX](https://scixplorer.org/abs/2018NatAs...2..452S/abstract).
[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-wicks2018]: J. K. Wicks, R. F. Smith, D. E. Fratanduono, F. Coppari, R. G. Kraus, M. G. Newman, J. R. Rygg, J. H. Eggert, T. S. Duffy, *[Crystal structure and equation of state of Fe-Si alloys at super-Earth core conditions](https://doi.org/10.1126/sciadv.aao5864)*, Science Advances, 4, eaao5864, 2018. [SciX](https://scixplorer.org/abs/2018SciA....4.5864W/abstract).
