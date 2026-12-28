# EOS export (Zalmoxis to SPIDER / Aragog)

Zalmoxis converts the PALEOS pressure-temperature (P-T) tables to pressure-entropy (P-S) tables for SPIDER and Aragog, and to rectangular P-T grids for Aragog. The P-S tables give density, temperature, heat capacity, thermal expansion and adiabatic gradient. Solid and melt go to separate files, so that SPIDER mixes 2 pure phases in the mushy zone. The module also gives the surface entropy at which SPIDER's interior solve starts. [Phase tables for SPIDER and Aragog](../../Explanations/ps_tables.md) explains the method.

## How to write the phase tables

Use the same `output_dir`, `P_range`, `n_P` and `liquidus_curve` in both calls. Set `n_P`, because the defaults differ.

1. Call `generate_spider_phase_boundaries`. It writes the liquidus and a first solidus from the PALEOS entropy at the 2 melting curves. When fewer than 2 pressures have both entropies, the flat form writes no curve and removes both curve files of an earlier build.
2. Call `generate_spider_eos_tables`. With the two-phase tables it replaces the file `solidus_P-S.dat` of the first call with the solidus that it reads back from its own solid temperature table ([the written solidus](../../Explanations/ps_tables.md#the-written-solidus)). It also writes `liquidus_P-S.dat` again, with the liquidus that its melt table is built for. When it finds no entropy range for a phase, the flat form returns an empty dictionary.

`liquidus_curve` is `'flat'` (the default) or `'exact'` ([liquidus entropy plateau](../../Explanations/ps_tables.md#liquidus-entropy-plateau)). With `'exact'` both functions need the two-phase tables, and a `ValueError` stops them before they write or remove a file in these cases:

- at one of the `n_P` pressures, the entropy at a melting curve is missing, or the liquid entropy is not above the solid entropy. Each function also checks the solidus that it writes;
- a column of the melt table has no melt state, or a phase has no entropy range (second function only);
- the melt table, read at the written liquidus with linear interpolation, misses the liquidus temperature by more than 1 % (second function only). The check takes the pressures of the columns and of the curve in one rising list, and the pressure halfway between each 2 neighbours.

When the second function stops, the 2 curves of the first call stay in the folder.

The validity masks `valid_mask_solid.dat` and `valid_mask_melt.dat` ([padded nodes](../../Explanations/ps_tables.md#padded-nodes-and-validity-masks)) are plain-text 0/1 grids for `np.loadtxt`, with one row per entropy node and one column per pressure node.

## Pressures of the written solidus

With the two-phase tables the written solidus has a point at each pressure column. It also has up to `n_P` points spaced evenly in $\log P$, because the solidus temperature is steep at low pressure, where the columns are far apart. The 2 ends of the pressure range are not repeated, and a point closer to a column than $10^{-6}$ of the pressure range divided by `n_P` is left out.

`generate_spider_eos_tables` returns these pressures and entropies as `P_solidus_Pa` and `S_solidus`. `S_curve['solid']` holds the curve at the columns only.

## Check of the cells at the written curves

After the inversion, `_check_curve_cells` checks every table cell that a read at a written curve uses, at one column or between 2 columns. Each curve entropy is read in the cell whose lower node is the last node at or below it; off the axis or on its top node, in the end cell, as Aragog reads it. A node of these cells that is not valid stops the build with a `ValueError`, with 3 exceptions:

- A node beyond the window end of its phase stays padded; one warning counts the columns whose node at the window end is padded, and a NaN window end has no node beyond it.
- The outer node of the cells (the lowest in the solid table, the highest in the melt table) must be valid only when the column holds a state at it or farther out.
- A column without any state of its phase (no inverted temperature) is padded from another column; one warning counts such columns.

A column where the solidus is not finite has no melt window, so the check stops the build there when the column holds melt states. [Build the SPIDER P-S tables](../../Tutorials/spider_tables.md) reads these cells on the real tables.

## Rectangular pressure grid

The resolution settings are in [P-S table generation](../../How-to/proteus_coupling.md#p-s-table-generation-for-spider-and-aragog). SPIDER's bundled tables have pressures that differ slightly from one entropy slice to the next (about $10^{-8}$ relative). The PROTEUS helper `_rectangularize_spider_ps_file` (in `proteus/interior_energetics/wrapper.py`) moves them onto one rectangular grid, because Aragog's loader uses `np.unique(P_all)` and scipy's `RegularGridInterpolator` rejects the tables without this step.

## Aragog P-T tables

Aragog also reads tables on a grid of pressure and temperature (P-T tables). `generate_aragog_pt_tables_2phase` in `zalmoxis.eos_export` writes them from the PALEOS solid and liquid tables; PROTEUS calls it in `proteus/interior_energetics/aragog.py` and stops with an error when one of the 2 files is missing. The output goes to `<outdir>/data/aragog_pt/` as `{density,heat_capacity,thermal_exp,entropy}_{melt,solid}.dat`, with $200 \times 200$ nodes as PROTEUS calls it (the function default is $1000 \times 1000$), from $10^5$ Pa to $\min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. `generate_aragog_pt_tables` writes the same files from one PALEOS table for both phases. Both functions write 1e-15 for each value that is missing or not positive, and no mask file marks it.

!!! warning "Aragog tables must be strictly rectangular"
    Aragog's loader builds a `RegularGridInterpolator` over the (P, T) grid. Phase-filtering the input PALEOS table (for example, masking out points inside the mushy zone before writing) breaks the rectangularity assumption: scipy then silently falls back to unstructured (linear-ND) interpolation, which is roughly two orders of magnitude slower per call. The table generators in `zalmoxis.eos_export` write the full rectangle for both solid and melt files; do not inject a phase mask between them and disk.

## Adiabats with the states below 300 K

The PALEOS states below 300 K do not change an adiabat of `compute_entropy_adiabat` by a single bit as long as its temperature stays at or above 375 K, because the search at each pressure starts at 0.8 times the last temperature. Below 375 K this start is colder than 300 K, and the temperatures change by about $10^{-8}$ K, within the relative tolerance of the search ($10^{-10}$).

## Functions

::: zalmoxis.eos_export
    options:
      inherited_members: false
      show_source: true
      members:
        - load_paleos_all_properties
        - clear_table_cache
        - generate_spider_phase_boundaries
        - generate_spider_eos_tables
        - generate_aragog_pt_tables
        - generate_aragog_pt_tables_2phase
        - compute_surface_entropy
        - compute_entropy_adiabat
