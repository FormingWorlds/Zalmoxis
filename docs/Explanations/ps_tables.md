# Phase tables for SPIDER and Aragog

Why do SPIDER and Aragog need separate tables for solid and molten rock?

In partly molten rock both programs need the properties of each phase. They read the solid table at the solidus, where melting starts, and the melt table at the liquidus, where it ends. A melt table without the liquid states next to the liquidus gives a temperature that is wrong by tens of kelvin ([validation](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves)).

Zalmoxis inverts the PALEOS tables of Attia et al. (2026)[^cite-attia2026] from temperature to specific entropy. Each phase gets one table on a regular grid of pressure $P$ [Pa] and specific entropy $S$ [J/kg/K].

- A **node** is one grid point $(P, S)$ of a table.
- A **table cell** is the interval between 2 neighbouring entropy nodes of one pressure column.
- A **mesh cell** is a cell of the radial mesh of SPIDER or Aragog.
- The **written solidus** and **written liquidus** are the entropy curves $S_\mathrm{sol}(P)$ and $S_\mathrm{liq}(P)$ that Zalmoxis writes next to the tables. The solidus is read back from the solid temperature table ([the written solidus](#the-written-solidus)). By default the liquidus is smoothed and held at its running maximum ([the plateau](#liquidus-entropy-plateau)).

## The SPIDER P-S tables

Zalmoxis writes the EOS tables for both energetics modules as part of the structure solve. PROTEUS calls `generate_spider_tables(config, outdir)` in its file `src/proteus/interior_struct/zalmoxis.py`, which calls `zalmoxis.eos_export.generate_spider_eos_tables`. The tables give density, temperature, heat capacity, thermal expansivity and the adiabatic gradient on a P-S grid, and the solidus and liquidus as entropy curves $S(P)$. Two PALEOS layouts are supported:

1. `paleos_unified` (for example `PALEOS:MgSiO3`): one P-T table that covers both phases and the mushy zone. The solidus is `mushy_zone_factor * liquidus`.
2. `PALEOS-2phase:<solid>` (for example `PALEOS-2phase:MgSiO3`): separate solid and liquid tables. The liquidus is the PALEOS liquidus and the solidus is `mushy_zone_factor * liquidus`, the same curve pair that the structure solve receives for the two-phase density and the mushy-zone adiabatic gradient.

The entropy gap $S_\mathrm{liq} - S_\mathrm{sol}$ between the written curves sets the latent heat; with the default liquidus, above the peak of the liquidus the held value of $S_\mathrm{liq}$ enters it ([the plateau](#liquidus-entropy-plateau)).

## Phase windows of the P-S tables

Which temperatures must each phase table cover? SPIDER and Aragog read a table at a written curve, also between 2 pressure columns, and such a read uses the nodes of both columns. The nodes on both sides of the curve must therefore hold states of the phase. This sets the temperature window of each table:

- **Solid window.** From the lowest table temperature ([below 300 K](#solid-states-below-300-k)) up to the solidus. With the two-phase tables it reaches further, up to the nodes that a read at the solidus needs, and never past the liquidus ([solid window](#the-solid-window-above-the-solidus)).
- **Melt window.** From the liquidus up to the highest table temperature. With the two-phase tables it reaches down to the entropy node below the lowest of these entropies:
    - the liquid entropy at the liquidus temperature;
    - the written liquidus from the column on its left to the column on its right.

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

The written liquidus is not the liquid entropy at the liquidus temperature: smoothing and the plateau can shift it by several entropy steps. A read between 2 columns also uses the nodes of the neighbouring column. For these reasons each window ends at a node beyond the curve, over the interval from one neighbouring column to the other, and not at the melting temperature.

**Where this is checked.** [SPIDER phase tables at the phase-boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves).

## The written solidus

At which entropy does the solid start to melt? SPIDER and Aragog take the melt fraction of a mesh cell from its entropy between $S_\mathrm{sol}$ and $S_\mathrm{liq}$, and the solid temperature from the solid table at $S_\mathrm{sol}$. That temperature must be the solidus temperature $T_\mathrm{sol}$.

`generate_spider_eos_tables` therefore reads the solidus back from its own solid temperature table. At each pressure $P$ of the curve:

1. It mixes the 2 table columns around $P$ with the weights of a linear read in pressure.
2. It finds the table cell in which this temperature rises, with entropy, from at or below $T_\mathrm{sol}(P)$ to above it; if there are several, the one nearest to the PALEOS solid entropy at $T_\mathrm{sol}$.
3. It interpolates linearly in the cell, which gives $S_\mathrm{sol}(P)$.

A read at the written solidus then returns $T_\mathrm{sol}$ to rounding at each point of the curve, except where `mushy_zone_factor` is near 1 ([limits](#limits-of-the-written-solidus)). The curve has a point at each pressure column and more points between them ([the pressures of the curve](../Reference/api/zalmoxis.eos_export.md#pressures-of-the-written-solidus)).

### How the solidus can fall with pressure

The curve has no fit and no running maximum. At 12 GPa high-pressure clinoenstatite changes to bridgmanite, and the solid entropy drops. Between the PALEOS pressure nodes on the 2 sides, 11.84 and 12.02 GPa, and at 2534 K, 0.8 times the PALEOS liquidus at 12 GPa, it drops by 14 J kg$^{-1}$ K$^{-1}$ with the [corrected entropy of bridgmanite](bridgmanite_entropy.md) and by 154 with the entropy of the PALEOS files. The written solidus follows this drop within 2 pressure columns, 0.5 GPa in the table of a 1 Earth-mass planet.

### Limits of the written solidus

- The spacing of the columns smooths the drop. Along the solidus the corrected entropy falls by 9.1 J kg$^{-1}$ K$^{-1}$ between the 2 PALEOS nodes. The written solidus falls there by 0.7 to 3.2 for 0.7 to 3 Earth masses, and rises by 1.8 to 2.0 for 5 and 10 Earth masses.
- `compute_surface_entropy` and `compute_entropy_adiabat` take the entropy of a start from the PALEOS tables and not from the written curves. A start exactly on the solidus can therefore read up to 1.2 % melt (0.7 Earth masses, at 9.12 GPa).
- With `mushy_zone_factor` near 1 the table does not rise above $T_\mathrm{sol}$. The curve then keeps the PALEOS solid entropy at $T_\mathrm{sol}$, and a warning gives the number of these pressures.
- The solid window of a column ends at its liquidus. On a coarse pressure grid the solidus between 2 columns can lie above the liquidus of the first one. A read there uses padded nodes, and a warning names the column. The check below gives an example. The tested tables of PROTEUS, for 0.7 to 10 Earth masses, have no such read.
- A pressure where PALEOS gives no solid entropy at $T_\mathrm{sol}$ is left out. If none is left, the function warns, writes no `solidus_P-S.dat` and removes one from an earlier build.

**Where this is checked.** [Solidus read back from the solid table for 6 planet masses](../Validation/equation_of_state.md#solidus-read-back-from-the-solid-table-for-6-planet-masses).

## Solid states below 300 K

How cold can the solid table become? The PALEOS v2 solid table holds states down to 100 K. All pressure columns of the solid table share one entropy axis. Its `lookup_nS` nodes start at the lowest solid entropy at 300 K, which occurs at high pressure.

- At low pressure the entropy below 300 K is still on this axis: the cold states fill empty nodes.
- At high pressure some cold states have a lower entropy. Zalmoxis then adds nodes of the same step at the lower end of the axis, for all columns.

The nodes and the cells of the tables from 300 K up do not change.

For example, a table to 350 GPa with 280 nodes gets 5 more nodes. Its coldest node lies at 101 K at 1 bar, and between 100 and 134 K at other pressures, coldest at 41 GPa and warmest at 350 GPa. Below its coldest node a column is [padded](#padded-nodes-and-validity-masks) and holds this temperature, so this table gives no surface colder than 101 K.

**Known limits.** The tables that Attia et al. (2026) describe start at 300 K; the states from 100 to 300 K come with release v2 of the tables. At 1 bar the heat capacity of the corrected bridgmanite, a Debye solid with 893 K, agrees with the calorimetry of Akaogi et al. (2008)[^cite-akaogi2008] within 2 % from 200 to 298 K. It is 9 % too low at 150 K and 25 % at 100 K. With the PALEOS value of 1000 K it is 8 % too low at 298 K and 45 % at 100 K.

**Where this is checked.** [Solid phase table below 300 K](../Validation/equation_of_state.md#solid-phase-table-below-300-k).

## The melt window for a non-monotonic entropy curve

The melt table assigns one temperature to each entropy at a given pressure. If the liquid entropy falls and then rises with temperature, two temperatures can give the same entropy. The function `_rising_branch_start` restricts the melt window to the interval where entropy rises up to the liquidus.

**Where this is checked.** [SPIDER phase tables at the phase boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves) and `test_window_starts_on_the_branch_that_reaches_the_liquidus`.

## The solid window above the solidus

Why does the solid table hold states above the solidus? Aragog reads the solid table at the written solidus, which lies between the last solid node below the solidus and the node above it. If the node above were padded with the values of the node below, both would give the same temperature.

For each column the second pass therefore takes the highest PALEOS solid entropy at $T_\mathrm{sol}$ from one neighbouring column to the other, with samples between the columns. It fills solid states from the solidus up to the entropy node above this maximum, and at most up to the liquidus.

The written solidus is read back from this table, and between 2 columns it can need a higher entropy, because the entropy also changes with pressure. If the read then uses a padded node, the export fills that column up to its liquidus and reads the solidus again. No column of the tested PROTEUS tables, for 0.7 to 10 Earth masses, needs this step.

**Known limit.** A narrow melting interval gives a short solid window. Where the node above the written solidus is hotter than the liquidus, that node stays padded, and a warning gives the number of such pressure columns. The same warning appears where the solid entropy drops above the solidus. A solidus equal to the liquidus (`mushy_zone_factor = 1.0`) leaves no solid window. The [validation case](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves) gives the number of warned columns for `mushy_zone_factor` from 0.8 to 1.0, and the temperature error at 1.0.

## Phase of the solid states above the solidus

The added solid nodes lie below the PALEOS melting curve, the liquidus that Zalmoxis uses: Belonoshko et al. (2005)[^cite-belonoshko2005] below about 2.55 GPa and the lower bound of Fei et al. (2021)[^cite-fei2021] above, as Attia et al. (2026) Sect. 3.2 state. There the solid is the stable phase of pure MgSiO$_3$ in PALEOS, which has one melting curve: every row of the PALEOS unified table between 0.8 times the liquidus and the liquidus, up to 3.5 TPa, has a solid phase label. In the PALEOS phase diagram the added nodes are stable solid states, not superheated ones; in the model they are the solid end member of the mush.

From 12 GPa to about 145 GPa the PALEOS tables label the solid at 0.8 times the liquidus as bridgmanite, at 2534 to 4840 K; up to about 154 GPa bridgmanite remains in the upper part of the solid window. As Attia et al. (2026) Sect. 3.2 state, the PALEOS bridgmanite EOS is fitted to data up to 2500 K, so the solid table there is an extrapolation in temperature, also at the solidus.

## Tables without the liquid sub-table

With the unified table alone, the melt window starts at the liquidus and the solid window ends at the solidus, because that table holds one stable phase at each temperature. A warning says so. Both written curves are then smoothed and held at their running maximum. PROTEUS takes this path only when it cannot provide both files of the two-phase pair.

## Padded nodes and validity masks

Nodes outside the window of their phase (the solid entropy axis extends up to the melt range), and nodes where PALEOS gives a value that is not finite for any other property, are padded, because SPIDER cannot read NaN: each missing property takes the nearest finite value of that property in the same pressure column, or in another column when the column has none. `valid_mask_solid.dat` and `valid_mask_melt.dat` mark each node 1 where it lies inside the window and PALEOS gives a finite value for all 5 properties, and 0 where the node is padded. A node whose temperature inverts but whose adiabatic gradient is not finite keeps its other values, has the adiabatic gradient written as 0, and is 0 in the mask.

A padded node in a read at a written curve stops the build, with 3 exceptions ([check of the cells](../Reference/api/zalmoxis.eos_export.md#check-of-the-cells-at-the-written-curves)).

## Liquidus entropy plateau

By default the written liquidus entropy comes from a PCHIP fit through 20 anchors spread over the pressure range of the table. The curve is then held at its running maximum in pressure, so it does not decrease and is flat above its highest value. Before smoothing, the entropy of liquid MgSiO3 along the liquidus peaks near 145 GPa in PALEOS v2 ([Zenodo 25242964](https://doi.org/10.5281/zenodo.25242964)) and between 163 and 164 GPa in v1 ([Zenodo 19680050](https://doi.org/10.5281/zenodo.19680050)). Beyond the peak the entropy falls while the liquidus temperature keeps rising, since $\mathrm{d}S_\mathrm{liq}/\mathrm{d}P = -\alpha/\rho + (c_p/T)\,\mathrm{d}T_\mathrm{liq}/\mathrm{d}P$. On a cooling isentrope the first solid can then form in a thin layer above molten material. To avoid short time steps as this layer forms, the code starts the plateau at the maximum of the smoothed curve. The pressure of that maximum depends on the anchor points.

Far above its peak the plateau raises $S_\mathrm{liq}$ and leaves $S_\mathrm{sol}$ as it is. The melt fraction there is lower than the entropies on the 2 melting curves give, and the entropy of fusion is larger. At the top of the table the plateau lies 39 J kg$^{-1}$ K$^{-1}$ above the smoothed curve for 1 Earth mass and 250 for 10. [Size of the plateau offsets](../Validation/equation_of_state.md#size-of-the-liquidus-plateau) gives the offsets for 1 to 10 Earth masses.

With `liquidus_curve='exact'` Zalmoxis writes no fit and no plateau: at each of its pressures the liquidus is the entropy of the liquid table at the liquidus temperature. The curve then falls with pressure above its peak, so the short time steps that the plateau prevents can occur. For the 6 planet masses of the test, from 0.7 to 10 Earth masses at the resolution of PROTEUS, the melt table gives the PALEOS liquidus within 5 K ([validation](../Validation/equation_of_state.md#exact-liquidus-read-back-from-the-melt-table-for-6-planet-masses)). The build stops when the melt table misses the liquidus by more than 1 % at one of [the pressures that it checks](../Reference/api/zalmoxis.eos_export.md#how-to-write-the-phase-tables), as can happen with few pressures. The option needs the solid and the liquid table, because the unified table jumps from the solid to the liquid entropy at the liquidus. In PROTEUS the setting is `interior_struct.zalmoxis.liquidus_curve`.

## See also

- [Entropy of bridgmanite](bridgmanite_entropy.md): the solid entropy above 12 GPa.
- [Heat of the MgSiO$_3$ melt](melt_heat.md).
- [Melting curve of a MgSiO$_3$ mantle](mantle_melting_curve.md): the liquidus and the solidus of the tables.
- [Water in the melt of the mantle](mantle_melt_water.md): a lower liquidus and solidus, and the entropy of dilution in the melt.
- [Coupling to PROTEUS](proteus_coupling.md): where these tables enter the PROTEUS run.
- [EOS export](../Reference/api/zalmoxis.eos_export.md): the pressure grid, the pressure-temperature tables of Aragog and the functions.

[^cite-akaogi2008]: M. Akaogi, H. Kojitani, T. Morita, H. Kawaji, T. Atake, *[Low-temperature heat capacities, entropies and high-pressure phase relations of MgSiO$_3$ ilmenite and perovskite](https://doi.org/10.1007/s00269-008-0222-x)*, Physics and Chemistry of Minerals, 35, 287-297, 2008. [SciX](https://scixplorer.org/abs/2008PCM....35..287A/abstract).
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
