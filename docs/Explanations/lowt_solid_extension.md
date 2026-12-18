# Low-temperature solid extension

How does Zalmoxis extend the PALEOS solid table below 300 K, and how accurate is the extended table?

The solid P-S tables that Zalmoxis generates start at 300 K, although the PALEOS v2.0.0 MgSiO$_3$ solid table starts at 100 K. A cold surface or a cold planet needs solid states below that. Zalmoxis can merge a table of the PALEOS phase potentials, evaluated down to about 50 K, under the PALEOS table. This page explains the merge, the limits of the extension, and the accuracy of the solid table that Aragog reads there. PROTEUS does not give SPIDER the extended table: it accepts `interior_struct.zalmoxis.lowt_extension = true` only with `interior_energetics.module = "aragog"` and `interior_struct.module = "zalmoxis"` or `"dummy"`. The windows of the solid and melt tables are in [Phase tables for SPIDER and Aragog](ps_tables.md).

## How the extension is merged

When a PROTEUS config sets `interior_struct.zalmoxis.lowt_extension = true`, `load_paleos_with_lowt_extension` merges the extension table under the PALEOS solid table. `tools/converters/paleos_lowt_extension.py` writes the extension from the PALEOS MgSiO$_3$ phase potentials, on the PALEOS log-T grid down to about 50 K, on the rows below 12 GPa. The merge follows 3 rules:

- On each row, an extension entry is used only below the lowest PALEOS temperature.
- At that seam, all 7 properties must agree with PALEOS to $10^{-6}$ relative.
- The entries used must be complete and finite.

The solid entropy axis gains nodes of the same step below its lowest node. It stops at the lowest node that is not below the lowest entropy that a pressure column of the output grid can invert on the merged table. Every node that PALEOS inverts keeps its value; the extension fills only the nodes that PALEOS leaves empty.

## The clinoenstatite boundary inside the extension

Near 6.9 GPa a row crosses the boundary between low- and high-pressure clinoenstatite inside the extension. At that boundary PALEOS is inconsistent: its high-pressure clinoenstatite entropy holds a constant of 43.7 J kg$^{-1}$ K$^{-1}$ at 0 K, so the entropy step across the boundary (43 to 47 J kg$^{-1}$ K$^{-1}$ between 60 and 1000 K) is 13 to 14 times what the Clausius-Clapeyron relation gives for the slope of the boundary, and the extension continues this step below 300 K. PALEOS sets the entropy zero of each phase separately, not by the third law: at 2 K the entropy is 0.59 J kg$^{-1}$ K$^{-1}$ for low-pressure clinoenstatite, 0.03 for orthoenstatite, 43.72 for high-pressure clinoenstatite (a constant of 4.389 J mol$^{-1}$ K$^{-1}$), 0 for bridgmanite and $-6.96$ for post-perovskite. The extension keeps these zeros, since PALEOS has priority. On the high-pressure clinoenstatite rows (7.0 to 11.84 GPa) the constant puts an entropy node at a lower temperature than a third-law zero would: $S = 106.1$ J kg$^{-1}$ K$^{-1}$ lies at 91 to 93 K instead of 109 to 113 K, and $S = 186.2$ J kg$^{-1}$ K$^{-1}$ at 124 to 127 K instead of 140 to 144 K; on the low-pressure clinoenstatite rows the shift is about 0.2 %. No extension row reaches the post-perovskite field.

## Writing the extension file

The standard data set does not hold the extension file. Write it with `python tools/converters/paleos_lowt_extension.py --paleos-src <PALEOS checkout> --table <PALEOS solid table> --out <folder of the solid table>/paleos_mgsio3_tables_pt_proteus_solid_lowT.dat` from a clean PALEOS checkout whose solid table matches the shipped one. A `--table` under a registry file name that is not the pinned release is fetched again when it sits in its version folder under `FWL_DATA`; otherwise the tool stops before it imports PALEOS. The tool refuses a missing `--table`, an `--out` that is a folder or the `--table` file, a Zalmoxis package other than `src/zalmoxis` of the converter's checkout (install that checkout editable or set `PYTHONPATH` to its `src`), and, unless `--allow-unverified-paleos` is set (the header then records the state), a checkout with uncommitted or untracked files or a commit given with `--paleos-commit`. It writes a temporary file of its own next to the file `--out` names (a link at `--out` is followed and kept), checks the merge on it and only then moves it onto that file, so a failed run keeps an earlier file; the new file gets the mode a new file gets under the umask, not the mode or owner of an earlier one. The header names the PALEOS commit, sha256 of the table data, of `paleos/mgsio3_eos.py` and of the converter, the numpy, scipy, sympy and Python versions, the Zalmoxis commit of the converter and the version of the Zalmoxis package that checks the merge. A point where PALEOS does not converge or gives a non-finite property is left out, and the header and the output give each such point; the merge accepts a point left out at the lowest node of a row, where the row then starts one node higher, and refuses one inside a row, so the tool then stops with an error that names the left-out points and writes no file. PROTEUS reads the file next to the solid table and stops the table build when it is missing.

## Table minimum and the Aragog entropy floor

Aragog reads one table minimum $S_{\min}$ for all pressures, the lowest solid entropy node. For 280 entropy nodes and 1350 pressures up to 350 GPa (1 Earth mass) the extension lowers it from 106.1 to 26.0 J kg$^{-1}$ K$^{-1}$; the coldest inverted node is then at 67 K. Aragog has an entropy floor: with `energy.eos_floor_margin` $m > 0$ in the Aragog config, a solver call ends when the top node or the smallest mesh-cell entropy reaches $S_{\min} + m$. The default is $m = 0$, the floor off; PROTEUS has no key for it, so PROTEUS runs have the floor off. A floor with $m = 100$ J kg$^{-1}$ K$^{-1}$, the margin of the floor tests in the Aragog repository (`tests/test_eos_floor.py` there), lies near 112 K at 1 bar.

## Accuracy of the lowest entropy interval

Between the two lowest entropy nodes $S_0$ and $S_1$, a lookup that is linear in $S$ reads a temperature that deviates from a direct inversion of the merged table. The table below gives, per planet mass, the largest deviation $|T_\mathrm{line}/T_\mathrm{direct} - 1|$ over the interval on the pressure columns where both nodes are inverted, with $T_\mathrm{line}$ linear in $S$ between the direct temperatures of the two nodes. The deviation depends on the mass, because:

- the entropy nodes follow the pressure range of the grid;
- the extension adds a node below the lowest node of the table only where a whole node step fits;
- the columns that invert both nodes differ.

Two terms name the rows of the table:

- **Crossing row**: a PALEOS row whose phase changes between the two nodes. The extension row at 6.918 GPa is one: it crosses from low- to high-pressure clinoenstatite.
- **Band**: the columns between the PALEOS rows next to a crossing row. They interpolate with that row, so the table gives the band columns apart, and the deviation on the crossing row itself.

The column at the top pressure of a grid that sets $S_0$ at the 300 K edge of the table is not measured, since the direct inversion there starts just above $S_0$.

{!assets/lowt_extension_accuracy.txt!}

## Making the accuracy table

`python -m tools.validation.lowt_extension_accuracy --out docs/assets/lowt_extension_accuracy.txt`, run from the Zalmoxis root (the `--out` path is relative to it), writes the table to that file and prints it; it reads the PALEOS tables under `data/EOS_PALEOS_MgSiO3` and `data/EOS_PALEOS_MgSiO3_unified` and the extension `paleos_mgsio3_tables_pt_proteus_solid_lowT.dat` next to the solid table, or the file given with `--ext`. It builds the default PROTEUS grid (1350 pressures up to $\min(10\ \mathrm{TPa}, (150\,M/M_\oplus + 200)\ \mathrm{GPa})$, 280 entropy nodes, solidus at 0.8 of the PALEOS liquidus).

## Rows above the extension

On the rows above the last extension row (11.84 GPa), the table still starts at 300 K. There a floor with $m = 100$ J kg$^{-1}$ K$^{-1}$ holds mesh cells only above its level. A mesh cell between the floor and the 300 K entropy of its row reads the value of the lowest inverted node of its column, at 300 to 374 K for these tables.

## Conductive gradient in the lowest entropy interval

Aragog's conductive gradient is $(T/c_P)\,\partial S/\partial r$. For 1 Earth mass it differs from the slope of the table's own $T(S)$ as follows:

- **Lowest interval** (26.0 to 106.1 J kg$^{-1}$ K$^{-1}$, 67 to 104 K at 1 bar), on the columns where both nodes are inverted (up to 6.75 GPa): by $-16$ and $+40$ % at the two nodes, with a change of sign inside the interval. The table $T(S)$ has one slope over the interval, while $T/c_P$ falls by a factor of 1.7 across it at 1 bar.
- **Next interval:** by $-3.4$ to $+5.4$ % at the nodes on these columns, and by $-8$ to $+13$ % on the columns from 7.0 to 11.7 GPa and at 350 GPa, where that interval is the lowest inverted one.
- **Columns where the lowest node is padded** (above 6.75 GPa): $T$ is flat in the lowest interval while $T/c_P$ is not zero, so there Aragog's conductive gradient does not follow the table.

The deviations in the accuracy table hold for $T$, not for this gradient. Without a floor, as in a PROTEUS run, mesh cells can reach the lowest interval.

## Heat capacity below 300 K

Below 300 K the extension uses the two-mode Einstein heat capacity of the PALEOS clinoenstatite potentials of Sokolova et al. (2022)[^cite-sokolova2022]. A Debye model with the parameters of Stixrude & Lithgow-Bertelloni (2022)[^cite-stixrude2022] agrees with it in $S(300\,\mathrm{K}) - S(T)$ within 9.5 % up to 5 GPa and 11 % at 10 GPa, and in density within 0.46 %, but its heat capacity is 30 to 52 % lower at and below 100 K; an entropy floor with a margin of 100 J kg$^{-1}$ K$^{-1}$ lies at the upper edge of that temperature range.

[^cite-sokolova2022]: T. S. Sokolova, P. I. Dorogokupets, A. I. Filippova, *[Equations of state of clino- and orthoenstatite and phase relations in the MgSiO$_3$ system at pressures up to 12 GPa and high temperatures](https://doi.org/10.1007/s00269-022-01212-7)*, Physics and Chemistry of Minerals, 49, 37, 2022. [SciX](https://scixplorer.org/abs/2022PCM....49...37S/abstract).
[^cite-stixrude2022]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermal expansivity, heat capacity and bulk modulus of the mantle](https://doi.org/10.1093/gji/ggab394)*, Geophysical Journal International, 228, 1119-1149, 2022. [SciX](https://scixplorer.org/abs/2022GeoJI.228.1119S/abstract).
