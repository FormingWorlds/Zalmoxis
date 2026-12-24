# Phase tables for SPIDER and Aragog

Why do SPIDER and Aragog need separate tables for solid and molten rock?

In partly molten rock both programs need the properties of each phase. They read the solid table at the solidus, where melting starts, and the melt table at the liquidus, where it ends. A melt table without the liquid states next to the liquidus gives a temperature that is wrong by tens of kelvin ([validation](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves)).

Zalmoxis inverts the PALEOS tables of Attia et al. (2026)[^cite-attia2026] from temperature to specific entropy. Each phase gets one table on a regular grid of pressure $P$ [Pa] and specific entropy $S$ [J/kg/K].

- A **node** is one grid point $(P, S)$ of a table.
- A **table cell** is the interval between 2 neighbouring entropy nodes of one pressure column.
- A **mesh cell** is a cell of the radial mesh of SPIDER or Aragog.
- The **written solidus** and **written liquidus** are the entropy curves $S_\mathrm{sol}(P)$ and $S_\mathrm{liq}(P)$ that Zalmoxis writes next to the tables. The solidus is read back from the solid temperature table ([the written solidus](#the-written-solidus)). The liquidus is smoothed and held at its running maximum ([the plateau](#liquidus-entropy-plateau)).

## The SPIDER P-S tables

Zalmoxis writes the EOS tables for both energetics modules as part of the structure solve. PROTEUS calls `generate_spider_tables(config, outdir)` in its file `src/proteus/interior_struct/zalmoxis.py`, which calls `zalmoxis.eos_export.generate_spider_eos_tables`. The tables give density, temperature, heat capacity, thermal expansivity and the adiabatic gradient on a P-S grid, and the solidus and liquidus as entropy curves $S(P)$. Two PALEOS layouts are supported:

1. `paleos_unified` (for example `PALEOS:MgSiO3`): one P-T table that covers both phases and the mushy zone. The solidus is `mushy_zone_factor * liquidus`.
2. `PALEOS-2phase:<solid>` (for example `PALEOS-2phase:MgSiO3`): separate solid and liquid tables. The liquidus is the PALEOS liquidus and the solidus is `mushy_zone_factor * liquidus`, the same curve pair that the structure solve receives for the two-phase density and the mushy-zone adiabatic gradient.

The entropy gap $S_\mathrm{liq} - S_\mathrm{sol}$ between the written curves sets the latent heat; above the peak of the liquidus the held value of $S_\mathrm{liq}$ enters it ([the plateau](#liquidus-entropy-plateau)).

## Phase windows of the P-S tables

Which temperatures must each phase table cover? SPIDER and Aragog read a table at a written curve, also between 2 pressure columns, and such a read uses the nodes of both columns. The nodes on both sides of the curve must therefore hold states of the phase. This sets the temperature window of each table:

- **Solid window.** From the lowest table temperature ([below 300 K](#solid-states-below-300-k)) up to the solidus. With the two-phase tables it reaches up to the entropy node above the highest solid entropy at the solidus temperature, at the column and at its 2 neighbours, and never past the liquidus ([solid window](#the-solid-window-above-the-solidus)).
- **Melt window.** From the liquidus up to the highest table temperature. With the two-phase tables it reaches down to the entropy node below the lowest of these entropies:
    - the liquid entropy at the liquidus temperature;
    - the written liquidus at the column and at its 2 neighbours.

    Where the solidus is colder than that node, the window reaches down to the solidus. A drop in entropy can raise it ([melt window](#the-melt-window-for-a-non-monotonic-entropy-curve)).

Zalmoxis fills the tables in passes. A later pass fills only empty nodes, so every node of the first pass keeps its value:

1. solid states from 300 K up to the solidus, and liquid states from the liquidus up;
2. only with the two-phase tables, the states across the phase boundary, to the end of each window;
3. solid states below 300 K.

The nodes next to a written curve then hold states of the phase, except nodes that the window cannot reach (Known limit of the [solid window](#the-solid-window-above-the-solidus)).

## Where SPIDER and Aragog read the tables

What do SPIDER and Aragog read at the phase boundaries? Zalmoxis stores the written curves in the files `solidus_P-S.dat` and `liquidus_P-S.dat`. Aragog interpolates them linearly in pressure, and the tables bilinearly in pressure and entropy. In every partly molten mesh cell it reads:

- the temperature and the density of the solid table at $S_\mathrm{sol}$ and of the melt table at $S_\mathrm{liq}$, which it mixes by the melt fraction. With its option `cp_blend = 'linear'` it also reads the heat capacity and the adiabatic gradient there;
- the temperature, density, heat capacity and adiabatic gradient of one table at its curve: the melt table where the melt fraction is above 0.5, the solid table elsewhere. This value enters with a weight that is close to 0 inside the mush and reaches 0.5 at the melt fractions 0 and 1, within the width `matprop_smooth_width` (0.01 by default in PROTEUS).

SPIDER reads the curves and the tables in the same way: the temperature and the density of each table at its curve. It derives the heat capacity, the thermal expansivity and the adiabatic gradient of the mush from these values and the 2 curve entropies.

The written liquidus is not the liquid entropy at the liquidus temperature: smoothing and the plateau can shift it by several entropy steps. A read between 2 columns also uses the nodes of the neighbouring column. For these reasons each window ends at a node beyond the curve, at the column and at its 2 neighbours, and not at the melting temperature.

**Where this is checked.** [SPIDER phase tables at the phase-boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves).

## The written solidus

At which entropy does the solid start to melt? SPIDER and Aragog take the melt fraction of a mesh cell from its entropy between $S_\mathrm{sol}$ and $S_\mathrm{liq}$, and the solid temperature from the solid table at $S_\mathrm{sol}$. That temperature must be the solidus temperature $T_\mathrm{sol}$.

`generate_spider_eos_tables` therefore reads the solidus back from its own solid temperature table. At each pressure $P$ of the curve:

1. It mixes the 2 table columns around $P$ with the weights of a linear read in pressure.
2. It finds the table cell in which this temperature rises, with entropy, from at or below $T_\mathrm{sol}(P)$ to above it; if there are several, the one nearest to the PALEOS solid entropy at $T_\mathrm{sol}$.
3. It interpolates linearly in the cell, which gives $S_\mathrm{sol}(P)$.

A read at the written solidus then returns $T_\mathrm{sol}$ to rounding at each point of the curve, except at the pressures of the first limit below. The curve has a point at each pressure column. It also has up to `n_P` points spaced evenly in $\log P$, less the 2 ends and any closer to a column than $10^{-6}$ of the pressure range divided by `n_P`, because $T_\mathrm{sol}$ is steep at low pressure, where the columns are far apart.

**The curve can fall with pressure.** It has no fit and no running maximum. At 12 GPa high-pressure clinoenstatite changes to bridgmanite, and the solid entropy drops. Between the PALEOS pressure nodes on the 2 sides, 11.84 and 12.02 GPa, and at 2534 K, 0.8 times the PALEOS liquidus at 12 GPa, it drops by 14 J kg$^{-1}$ K$^{-1}$ with the [corrected entropy of bridgmanite](bridgmanite_entropy.md) and by 154 with the entropy of the PALEOS files. The written solidus follows this drop within 2 pressure columns, 0.5 GPa in the table of a 1 Earth-mass planet.

**Limits.**

- With `mushy_zone_factor` near 1 the table does not rise above $T_\mathrm{sol}$. The curve then keeps the PALEOS solid entropy at $T_\mathrm{sol}$, and a warning gives the number of these pressures.
- The solid window of a column ends at its liquidus. On a coarse pressure grid the solidus between 2 columns can lie above the liquidus of the first one. A read there uses padded nodes, and a warning names the column. The check below gives an example and shows that the default grid of PROTEUS has no such read.
- A pressure where PALEOS gives no solid entropy at $T_\mathrm{sol}$ is left out. If none is left, the function warns, writes no `solidus_P-S.dat` and removes one from an earlier build.

**Where this is checked.** [Solidus read back from the solid table for 6 planet masses](../Validation/equation_of_state.md#solidus-read-back-from-the-solid-table-for-6-planet-masses).

## Solid states below 300 K

How cold can the solid table become? The PALEOS v2 solid table holds states down to 100 K. All pressure columns of the solid table share one entropy axis. Its `lookup_nS` nodes start at the lowest solid entropy at 300 K, which occurs at high pressure.

- At low pressure the entropy below 300 K is still on this axis: the cold states fill empty nodes.
- At high pressure some cold states have a lower entropy. Zalmoxis then adds nodes of the same step at the lower end of the axis, for all columns.

The nodes and the cells of the tables from 300 K up do not change. An adiabat of `compute_entropy_adiabat` keeps every bit as long as its temperature stays at or above 375 K, because the search at each pressure starts at 0.8 times the last temperature. Below 375 K this start is colder than 300 K, and the temperatures change by about $10^{-8}$ K, within the relative tolerance of the search ($10^{-10}$).

For example, a table to 350 GPa with 280 nodes gets 3 more nodes. Its coldest node lies at 104 K at 1 bar. At other pressures it lies between 103 and 162 K, both near 114 GPa, where post-perovskite forms. Below its coldest node a column is [padded](#padded-nodes-and-validity-masks) and holds this temperature, so this table gives no surface colder than 104 K.

**Known limits.** The tables that Attia et al. (2026) describe start at 300 K; the states from 100 to 300 K come with release v2 of the tables. The header of the unified table states that the bridgmanite heat capacity is 7 % below the calorimetry of Akaogi et al. (2008)[^cite-akaogi2008] at 298 K and 46 % below it at 100 K.

**Where this is checked.** [Solid phase table below 300 K](../Validation/equation_of_state.md#solid-phase-table-below-300-k).

## The melt window for a non-monotonic entropy curve

The melt table assigns one temperature to each entropy at a given pressure. If the liquid entropy falls and then rises with temperature, two temperatures can give the same entropy. The function `_rising_branch_start` restricts the melt window to the interval where entropy rises up to the liquidus.

**Where this is checked.** [SPIDER phase tables at the phase boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves) and `test_window_starts_on_the_branch_that_reaches_the_liquidus`.

## The solid window above the solidus

Why does the solid table hold states above the solidus? Aragog reads the solid table at the written solidus, which lies between the last solid node below the solidus and the node above it. The node above would otherwise be padded with the values of the node below. The second solid pass therefore inverts the PALEOS solid table from the solidus up to the entropy node above the highest solid entropy at $T_\mathrm{sol}$, at the column and its 2 neighbours, and at most up to the liquidus.

The written solidus is read back from this table, and between 2 columns it can lie above the solid entropy at $T_\mathrm{sol}$, because the entropy also changes with pressure. If it then falls in a cell with a padded node, the export fills that column up to its liquidus and reads the solidus again. With the PALEOS tables at the PROTEUS resolution no column needs this step.

**Known limit.** A narrow melting interval gives a short solid window. Where the node above the written solidus is hotter than the liquidus, that node stays padded, and a warning gives the number of such pressure columns. The same warning appears where the solid entropy drops above the solidus. A solidus equal to the liquidus (`mushy_zone_factor = 1.0`) leaves no solid window. The [validation case](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves) gives the number of warned columns for `mushy_zone_factor` from 0.8 to 1.0, and the temperature error at 1.0.

## Phase of the solid states above the solidus

The added solid nodes lie below the PALEOS melting curve, the liquidus that Zalmoxis uses: Belonoshko et al. (2005)[^cite-belonoshko2005] below about 2.55 GPa and the lower bound of Fei et al. (2021)[^cite-fei2021] above, as Attia et al. (2026) Sect. 3.2 state. There the solid is the stable phase of pure MgSiO$_3$ in PALEOS, which has one melting curve: every row of the PALEOS unified table between 0.8 times the liquidus and the liquidus, up to 3.5 TPa, has a solid phase label. In the PALEOS phase diagram the added nodes are stable solid states, not superheated ones; in the model they are the solid end member of the mush.

From 12 GPa to about 145 GPa the PALEOS tables label the solid at 0.8 times the liquidus as bridgmanite, at 2534 to 4840 K; up to about 154 GPa bridgmanite remains in the upper part of the solid window. As Attia et al. (2026) Sect. 3.2 state, the PALEOS bridgmanite EOS is fitted to data up to 2500 K, so the solid table there is an extrapolation in temperature, also at the solidus.

## Tables without the liquid sub-table

With the unified table alone, the melt window starts at the liquidus and the solid window ends at the solidus, because that table holds one stable phase at each temperature. A warning says that the melt table is padded below the liquidus and the solid table above the solidus. Both written curves are then smoothed and held at their running maximum. PROTEUS takes this path only when it cannot provide both files of the two-phase pair.

## Padded nodes and validity masks

Nodes outside the window of their phase (the solid entropy axis extends up to the melt range), and nodes where PALEOS gives a value that is not finite for any other property, are padded, because SPIDER cannot read NaN: each missing property takes the nearest finite value of that property in the same pressure column, or in another column when the column has none. `valid_mask_solid.dat` and `valid_mask_melt.dat` mark each node 1 where it lies inside the window and PALEOS gives a finite value for all 5 properties, and 0 where the node is padded. A node whose temperature inverts but whose adiabatic gradient is not finite keeps its other values, has the adiabatic gradient written as 0, and is 0 in the mask. Each mask is a plain-text 0/1 grid for `np.loadtxt`, one row per entropy node and one column per pressure node.

## Check of the cells at the written curves

After the inversion, `_check_curve_cells` checks every table cell that a read at a written curve uses, at one column or between 2 columns. Each curve entropy is read in the cell whose lower node is the last node at or below it; off the axis or on its top node, in the end cell, as Aragog reads it. A node of these cells that is not valid stops the build with a `ValueError`, with 3 exceptions:

- A node beyond the window end of its phase stays padded; one warning counts the columns whose node at the window end is padded, and a NaN window end has no node beyond it.
- The outer node of the cells (the lowest in the solid table, the highest in the melt table) must be valid only when the column holds a state at it or farther out.
- A column without any state of its phase (no inverted temperature) is padded from another column; one warning counts such columns.

A column where the solidus is not finite has no melt window, so the check stops the build there when the column holds melt states. [Build the SPIDER P-S tables](../Tutorials/spider_tables.md) reads these cells on the real tables.

## Liquidus entropy plateau

The written liquidus entropy comes from a PCHIP fit through 20 anchors spread over the pressure range of the table. The curve is then held at its running maximum in pressure, so it does not decrease and is flat above its highest value. Before smoothing, the entropy of liquid MgSiO3 along the liquidus peaks near 145 GPa in PALEOS v2 (Zenodo 25242964) and between 163 and 164 GPa in v1 (Zenodo 19680050). Beyond the peak the entropy falls while the liquidus temperature keeps rising, since $\mathrm{d}S_\mathrm{liq}/\mathrm{d}P = -\alpha/\rho + (c_p/T)\,\mathrm{d}T_\mathrm{liq}/\mathrm{d}P$. On a cooling isentrope the first solid can then form in a thin layer above molten material. To avoid short time steps as this layer forms, the code starts the plateau at the maximum of the smoothed curve. The pressure of that maximum depends on the anchor points.

## Size of the plateau offsets

The numbers below come from a scan of 1 to 10 Earth-mass planets in steps of 0.25 Earth masses, with the PALEOS v2 tables, `mushy_zone_factor = 0.8`, the default `lookup_nP = 1350`, and the pressure range $P_\mathrm{max} = \min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. The peak of the smoothed liquidus moves with the table range: it lies between 97 and 224 GPa and can jump between neighbouring masses. The liquidus offsets are:

| Quantity | At 350 GPa | At the table top |
|---|---|---|
| Liquidus plateau above the smoothed curve | 25 to 40 J kg$^{-1}$ K$^{-1}$ | 39 (1 Earth mass) to 250 J kg$^{-1}$ K$^{-1}$ (10 Earth masses) |
| Temperature on the liquid table at the written liquidus, above the PALEOS liquidus | 100 to 135 K | 133 K (1 Earth mass) to 1319 K (10 Earth masses) |
| Lever-rule melt fraction of material on the PALEOS liquidus | 0.97 to 0.98 | 0.97 (1), 0.90 (5), 0.84 (10 Earth masses) |
| Written entropy of fusion above that of the PALEOS liquid and the corrected solid | 2.1 to 2.8 % | 2.7 % (1), 11 % (5), 19 % (10 Earth masses) |

Far above its peak the plateau raises $S_\mathrm{liq}$ and leaves $S_\mathrm{sol}$ as it is. The lever-rule melt fraction there is lower than the entropies on the 2 melting curves give, and the entropy of fusion is larger. Near the peak the smoothing can have the opposite effect. The smoothing itself departs from the liquid entropy at the PALEOS liquidus by at most 59 J kg$^{-1}$ K$^{-1}$, near 2.5 GPa.

## Rectangular pressure grid

The resolution settings are in [P-S table generation](../How-to/proteus_coupling.md#p-s-table-generation-for-spider-and-aragog). SPIDER's bundled tables have pressures that differ slightly from one entropy slice to the next (about $10^{-8}$ relative). The PROTEUS helper `_rectangularize_spider_ps_file` (in `proteus/interior_energetics/wrapper.py`) moves them onto one rectangular grid, because Aragog's loader uses `np.unique(P_all)` and scipy's `RegularGridInterpolator` rejects the tables without this step.

## Aragog P-T tables

Aragog also reads tables on a grid of pressure and temperature (P-T tables). `generate_aragog_pt_tables_2phase` in `zalmoxis.eos_export` writes them from the PALEOS solid and liquid tables; PROTEUS calls it in `proteus/interior_energetics/aragog.py` and stops with an error when one of the 2 files is missing. The output goes to `<outdir>/data/aragog_pt/` as `{density,temperature,heat_capacity,adiabat_temp_grad,thermal_exp}_{melt,solid}.dat`, with $200 \times 200$ nodes as PROTEUS calls it (the function default is $1000 \times 1000$), from $10^5$ Pa to $\min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. `generate_aragog_pt_tables` writes the same files from one PALEOS table for both phases.

!!! warning "Aragog tables must be strictly rectangular"
    Aragog's loader builds a `RegularGridInterpolator` over the (P, T) grid. Phase-filtering the input PALEOS table (for example, masking out points inside the mushy zone before writing) breaks the rectangularity assumption: scipy then silently falls back to unstructured (linear-ND) interpolation, which is roughly two orders of magnitude slower per call. The table generators in `zalmoxis.eos_export` write the full rectangle for both solid and melt files; do not inject a phase mask between them and disk.

## See also

- [Entropy of bridgmanite](bridgmanite_entropy.md): the correction of the solid entropy above 12 GPa.
- [Coupling to PROTEUS](proteus_coupling.md): where these tables enter the PROTEUS run.

[^cite-akaogi2008]: M. Akaogi, H. Kojitani, T. Morita, H. Kawaji, T. Atake, *[Low-temperature heat capacities, entropies and high-pressure phase relations of MgSiO$_3$ ilmenite and perovskite](https://doi.org/10.1007/s00269-008-0222-x)*, Physics and Chemistry of Minerals, 35, 287-297, 2008. [SciX](https://scixplorer.org/abs/2008PCM....35..287A/abstract).
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
