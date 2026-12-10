# Phase tables for SPIDER and Aragog

How does Zalmoxis turn the PALEOS tables into the tables of pressure and entropy that SPIDER and Aragog read, and what do these tables hold at the solidus and the liquidus?

Zalmoxis inverts the PALEOS tables of Attia et al. (2026)[^cite-attia2026] from temperature to specific entropy $S$, on a regular grid of pressure $P$ and $S$, one table per phase. In every partly molten mesh cell, SPIDER and Aragog read the solid table at the written solidus and the melt table at the written liquidus. The melt table also holds liquid states below the liquidus, and the solid table solid states above the solidus; without them a read at the written liquidus can hit a node that holds no liquid state, off by up to 54 K ([validation](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves)). This page explains which states fill each table, how the tables mark the rest, and how the written curves are made.

Four terms are used throughout. A node is one grid point $(P, S)$ of a table. A table cell is the interval between 2 neighbouring entropy nodes of one pressure column. A mesh cell is a cell of the radial mesh of SPIDER or Aragog. The written solidus and liquidus are the entropy curves $S_\mathrm{sol}(P)$ and $S_\mathrm{liq}(P)$ that Zalmoxis writes next to the tables; they are smoothed and held at their running maximum ([the plateau](#liquidus-entropy-plateau)).

## The SPIDER P-S tables

Zalmoxis writes the EOS tables for both energetics modules as part of the structure solve. PROTEUS calls `generate_spider_tables(config, outdir)` in its file `src/proteus/interior_struct/zalmoxis.py`, which calls `zalmoxis.eos_export.generate_spider_eos_tables`. The tables give density, temperature, heat capacity, thermal expansivity and the adiabatic gradient on a P-S grid, and the solidus and liquidus as entropy curves $S(P)$. Two PALEOS layouts are supported:

1. `paleos_unified` (for example `PALEOS:MgSiO3`): one P-T table that covers both phases and the mushy zone. The solidus is `mushy_zone_factor * liquidus`.
2. `PALEOS-2phase:<solid>` (for example `PALEOS-2phase:MgSiO3`): separate solid and liquid tables. The liquidus is the PALEOS liquidus and the solidus is `mushy_zone_factor * liquidus`, the same curve pair that the structure solve receives for the two-phase density and the mushy-zone adiabatic gradient.

The entropy gap $S_\mathrm{liq} - S_\mathrm{sol}$ between the written curves sets the latent heat; above the peaks of the curves ([the plateau](#liquidus-entropy-plateau)) the held values set it.

## Phase windows of the P-S tables

Which temperatures fill each phase table? Each table is filled by inversion of a PALEOS table from temperature to entropy, inside the temperature window of its phase:

- **Solid window.** From the lowest table temperature up to the solidus. With the two-phase tables it reaches up to the entropy node above the highest of these entropies, and never past the liquidus ([solid window](#the-solid-window-above-the-solidus)):
    - the solid entropy at the solidus temperature;
    - the written solidus at the column;
    - the written solidus at the 2 neighbouring columns.
- **Melt window.** From the liquidus up to the highest table temperature. With the two-phase tables it reaches down to the entropy node below the lowest of these entropies:
    - the liquid entropy at the liquidus temperature;
    - the written liquidus at the column;
    - the written liquidus at the 2 neighbouring columns.

    Where the solidus is colder than that node, the window reaches down to the solidus. At low pressure it starts higher ([next section](#the-melt-window-at-low-pressure)).

Each table is filled in 2 passes:

1. The first pass inverts the solid table up to the solidus, and the liquid table from the liquidus upward.
2. The second pass, only with the two-phase tables, inverts each table across its phase boundary to the end of the window. It fills only the nodes that the first pass leaves empty, so every node of the first pass keeps its value.

A table has one regular entropy axis for all pressures. A written curve therefore falls inside a table cell of each pressure column, and a read between 2 columns uses the cells of both columns from the curve at one column to the curve at the other. After the second pass all these nodes hold states of the phase, except nodes that the window cannot reach (Known limit of the [solid window](#the-solid-window-above-the-solidus)).

## Where SPIDER and Aragog read the tables

What do SPIDER and Aragog read at the phase boundaries? Zalmoxis stores the written curves in the files `solidus_P-S.dat` and `liquidus_P-S.dat`. Aragog interpolates them linearly in pressure, and the tables bilinearly in pressure and entropy. In every partly molten mesh cell it reads:

- the temperature and the density of the solid table at $S_\mathrm{sol}$ and of the melt table at $S_\mathrm{liq}$, which it mixes by the melt fraction. With its option `cp_blend = 'linear'` it also reads the heat capacity and the adiabatic gradient there;
- the temperature, density, heat capacity and adiabatic gradient of one table at its curve: the melt table where the melt fraction is above 0.5, the solid table elsewhere. This value enters with a weight that is close to 0 inside the mush and reaches 0.5 at the melt fractions 0 and 1, within the width `matprop_smooth_width` (0.01 by default in PROTEUS).

SPIDER reads the curves and the tables in the same way: the temperature and the density of each table at its curve. It derives the heat capacity, the thermal expansivity and the adiabatic gradient of the mush from these values and the 2 curve entropies.

The written curves are not the entropies of the phase tables at the melting temperatures: the smoothing and the plateau move them by up to 403 J kg$^{-1}$ K$^{-1}$, 7 entropy steps, on the grid to 650 GPa with a solidus of 0.8 times the liquidus. For this reason each window ends at the node beyond the farthest of these entropies, at the column and at its 2 neighbours, and not at the melting temperature alone.

**Where this is checked.** [SPIDER phase tables at the phase-boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves).

## The melt window at low pressure

Below about 5.7 GPa the PALEOS liquid entropy is not monotonic in temperature below the liquidus. At 1 bar it falls from 3552 to 1847 J kg$^{-1}$ K$^{-1}$ between 1595 and 1620 K, and rises again to 3201 J kg$^{-1}$ K$^{-1}$ at the table node at 1831 K, next to the liquidus. One entropy then belongs to 2 temperatures. The melt window therefore starts at the lowest temperature above which the liquid entropy rises without a drop up to the liquidus (`_rising_branch_start`). With a solidus of 0.8 times the liquidus, this start lies above the solidus up to about 2.7 GPa.

**Known limit.** An entropy that falls with temperature at constant pressure means a negative heat capacity, so the drop is not physical. [PALEOS issue 7](https://github.com/maraattia/PALEOS/issues/7) reads it as a switch of the current liquid table between 2 volume roots; the window start is a guard for this table. On the branch that the window keeps, the liquid at the liquidus is denser than the solid at the same temperature up to about 7 GPa (3616 against 2956 kg m$^{-3}$ at 1 bar), while the liquidus temperature rises with pressure. By the Clausius-Clapeyron relation, a liquidus that rises with pressure needs a liquid that is less dense than the solid.

## The solid window above the solidus

Why does the solid table hold states above the solidus? Aragog reads the solid table at the written solidus. Where that curve lies above the last solid node below the solidus, the upper node of its table cell would otherwise be padded with the values of the node below. The second solid pass therefore inverts the PALEOS solid table from the solidus up to the entropy node above the highest of $S_\mathrm{sol}$ at the column and its 2 neighbours and the solid entropy at the solidus temperature, and at most up to the liquidus.

**Known limit.** A narrow melting interval gives a short solid window. Where the node above the written solidus is hotter than the liquidus, that node stays padded, and a warning gives the number of such pressure columns. The same warning appears where the solid entropy drops above the solidus. A solidus equal to the liquidus (`mushy_zone_factor = 1.0`) leaves no solid window. The [validation case](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves) gives the number of warned columns for `mushy_zone_factor` from 0.8 to 1.0, and the temperature error at 1.0.

## Phase of the solid states above the solidus

The added solid nodes lie below the PALEOS melting curve, the liquidus that Zalmoxis uses: Belonoshko et al. (2005)[^cite-belonoshko2005] below about 2.55 GPa and the lower bound of Fei et al. (2021)[^cite-fei2021] above, as Attia et al. (2026) Sect. 3.2 state. There the solid is the stable phase of pure MgSiO$_3$ in PALEOS, which has one melting curve: every row of the PALEOS unified table between 0.8 times the liquidus and the liquidus, up to 3.5 TPa, has a solid phase label. In the PALEOS phase diagram the added nodes are stable solid states, not superheated ones; in the model they are the solid end member of the mush.

From 12 GPa to about 145 GPa the PALEOS tables label the solid at 0.8 times the liquidus as bridgmanite, at 2534 to 4840 K; up to about 154 GPa bridgmanite remains in the upper part of the solid window. As Attia et al. (2026) Sect. 3.2 state, the PALEOS bridgmanite EOS is fitted to data up to 2500 K, so the solid table there is an extrapolation in temperature, also at the solidus.

## Tables without the liquid sub-table

With the unified table alone, the melt window starts at the liquidus and the solid window ends at the solidus, because that table holds one stable phase at each temperature. A warning says that the melt table is padded below the liquidus and the solid table above the solidus. PROTEUS takes this path only when it cannot provide both files of the two-phase pair.

## Padded nodes and validity masks

Nodes outside the window of their phase, and nodes where PALEOS gives a value that is not finite for any other property, are padded, because SPIDER cannot read NaN: each missing property takes the nearest finite value of that property in the same pressure column, or in another column when the column has none. Examples are melt nodes below the melt window, and solid nodes above the solid window (the solid entropy axis extends up to the melt range). `valid_mask_solid.dat` and `valid_mask_melt.dat` mark each node 1 where it lies inside the window and PALEOS gives a finite value for all 5 properties, and 0 where the node is padded. A node whose temperature inverts but whose adiabatic gradient is not finite keeps its other values, has the adiabatic gradient written as 0, and is 0 in the mask. Each mask is a plain-text grid of 0 and 1 for `np.loadtxt`, one row per entropy node and one column per pressure node.

## Check of the cells at the written curves

After the inversion, `_check_curve_cells` checks every table cell that a read at a written curve uses, at one pressure column or between 2 columns. A node of these cells that is not valid stops the build with a `ValueError`, with 3 exceptions:

- A node beyond the end of the window of its phase stays padded (for example a melt node where the liquid entropy drops or is not finite), and one warning counts such columns.
- The outer node of the cells (the lowest in the solid table, the highest in the melt table) must be valid only when the column holds a state farther out.
- A column without any state of its phase (no inverted temperature) is padded from another column; one warning counts such columns.

A column where the solidus is not finite has no melt window, so the check stops the build there when the column holds melt states. [Build the SPIDER P-S tables](../Tutorials/spider_tables.md) reads these cells on the real tables.

## Liquidus entropy plateau

The written solidus and liquidus entropies come from a PCHIP fit through 20 anchors spread over the pressure range of the table, and each curve is then held at its running maximum in pressure, so it is non-decreasing and flat above its highest value. For MgSiO3 the liquid-table entropy along the liquidus peaks near 164 GPa and then falls while the liquidus temperature keeps rising, since $\mathrm{d}S_\mathrm{liq}/\mathrm{d}P = -\alpha/\rho + (c_p/T)\,\mathrm{d}T_\mathrm{liq}/\mathrm{d}P$. With the falling curve, the first solid in a cooling molten mantle forms in a thin layer at the peak above still molten material, and the time step of coupled SPIDER and Aragog runs of 3 and 5 Earth-mass planets collapses at that onset. The plateau is therefore a solver-stability choice, not a property of the tables: the whole range from the peak pressure to the core-mantle boundary reaches the liquidus together.

## Size of the plateau offsets

The numbers below hold for the tables of 1 to 10 Earth-mass planets, sampled in steps of 0.25 Earth masses, with `mushy_zone_factor = 0.8`, the default `lookup_nP = 1350`, and the pressure range $P_\mathrm{max} = \min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. The peak of the smoothed liquidus moves with the table range: it lies between about 110 and 255 GPa and can jump between neighbouring masses. The smoothed solidus can peak lower, between about 78 and 175 GPa, so its plateau can start at a much lower pressure than that of the liquidus. The solidus offset reaches 13 to 104 J kg$^{-1}$ K$^{-1}$. The liquidus offsets are:

| Quantity | At 350 GPa | At the table top |
|---|---|---|
| Liquidus plateau above the smoothed curve | 64 to 152 J kg$^{-1}$ K$^{-1}$ | 145 to 991 J kg$^{-1}$ K$^{-1}$ |
| Temperature on the liquid table at the written liquidus, above the smoothed curve | 62 to 149 K (88 to 144 K above the PALEOS liquidus) | 142 K (1 Earth mass) to 1645 K (10 Earth masses); here the smoothed curve meets the PALEOS liquidus |
| Lever-rule melt fraction of material on the liquidus | not measured | 0.98 (1), 0.91 (5), 0.85 (10 Earth masses) |

With both boundaries raised, the lever-rule melt fraction is never higher than the smoothed curves give. Above both peaks the entropy of fusion is $S_\mathrm{liq,peak} - S_\mathrm{sol,peak}$, larger than the smoothed gap by up to 2 % (1 Earth mass) and 15 % (10 Earth masses) at the table top; where the running maximum raises the solidus more than the liquidus, the gap is smaller than the smoothed gap by at most 0.3 %. The smoothing itself departs from the table entropy by up to about 240 J kg$^{-1}$ K$^{-1}$ on the liquidus and 190 J kg$^{-1}$ K$^{-1}$ on the solidus, so against the table the melt fraction can be higher or lower.

## Rectangular pressure grid

The resolution settings are in [P-S table generation](../How-to/proteus_coupling.md#p-s-table-generation-for-spider-and-aragog). SPIDER's bundled tables have pressures that differ slightly from one entropy slice to the next (about $10^{-8}$ relative). The PROTEUS helper `_rectangularize_spider_ps_file` (in `proteus/interior_energetics/wrapper.py`) moves them onto one rectangular grid, because Aragog's loader uses `np.unique(P_all)` and scipy's `RegularGridInterpolator` rejects the tables without this step.

## Aragog P-T tables

Aragog also reads tables on a grid of pressure and temperature (P-T tables). `generate_aragog_pt_tables_2phase` in `zalmoxis.eos_export` writes them from the PALEOS solid and liquid tables; PROTEUS calls it in `proteus/interior_energetics/aragog.py` and stops with an error when one of the 2 files is missing. The output goes to `<outdir>/data/aragog_pt/` as `{density,temperature,heat_capacity,adiabat_temp_grad,thermal_exp}_{melt,solid}.dat`, with $200 \times 200$ nodes as PROTEUS calls it (the function default is $1000 \times 1000$), from $10^5$ Pa to $\min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. `generate_aragog_pt_tables` writes the same files from one PALEOS table for both phases.

!!! warning "Aragog tables must be strictly rectangular"
    Aragog's loader builds a `RegularGridInterpolator` over the (P, T) grid. Phase-filtering the input PALEOS table (for example, masking out points inside the mushy zone before writing) breaks the rectangularity assumption: scipy then silently falls back to unstructured (linear-ND) interpolation, which is roughly two orders of magnitude slower per call. The table generators in `zalmoxis.eos_export` write the full rectangle for both solid and melt files; do not inject a phase mask between them and disk.

## See also

- [Low-temperature solid extension](lowt_solid_extension.md): the solid table below 300 K.
- [Coupling to PROTEUS](proteus_coupling.md): where these tables enter the PROTEUS run.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
