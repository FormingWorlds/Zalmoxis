# Build the SPIDER P-S tables and read them at the phase boundaries

This tutorial builds the pressure-entropy (P-S) tables that Zalmoxis writes for SPIDER and Aragog, and reads the melt table at the liquidus and the solid table at the solidus.
Aragog reads these 2 places in every partly molten mesh cell, so they set the phase-boundary temperatures that it uses.
A node is one grid point $(P, S)$ of a table; a table cell is the interval between 2 neighbouring entropy nodes of one pressure column.
You will see that the table cell at each written phase-boundary curve has 2 nodes of its phase, and that at low pressure the melt table also holds liquid nodes between the solidus and the liquidus.
[Phase tables for SPIDER and Aragog](../Explanations/ps_tables.md#phase-windows-of-the-p-s-tables) explains the method.

You need a working installation with the PALEOS tables under `data/` (see [First run](firstrun.md), Step 1).
Run every block from the repository root, in one Python session, in the order of the steps; all 4 steps together take about 15 seconds.

## Step 1: build the tables

The block builds the tables of a 1 Earth-mass planet as PROTEUS does: 1350 pressures up to 350 GPa, 280 entropy nodes, the PALEOS MgSiO$_3$ solid and liquid tables, and a solidus at 0.8 times the PALEOS liquidus.
The unified table is the first argument; with both sub-tables given, every property comes from the solid and liquid tables, and the first argument sets only the lowest and highest temperature of the windows.
With `output_dir=None` the function returns the tables and writes no file.
`tables['S_curve']` holds the written liquidus $S_\mathrm{liq}(P)$ and solidus $S_\mathrm{sol}(P)$ at each pressure, the curves that SPIDER and Aragog read.

```python
import numpy as np

from zalmoxis.eos_export import generate_spider_eos_tables
from zalmoxis.melting_curves import derive_solidus_from_liquidus, paleos_liquidus

d = 'data/EOS_PALEOS_MgSiO3'
unified = 'data/EOS_PALEOS_MgSiO3_unified/paleos_mgsio3_eos_table_pt.dat'
solid = f'{d}/paleos_mgsio3_tables_pt_proteus_solid.dat'
liquid = f'{d}/paleos_mgsio3_tables_pt_proteus_liquid.dat'
solidus = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
kw = dict(P_range=(1e5, 3.5e11), n_P=1350, solid_eos_file=solid, liquid_eos_file=liquid)

tables = generate_spider_eos_tables(unified, solidus, paleos_liquidus, n_S=280, **kw)
P = tables['P_Pa']
S_liq, S_sol = tables['S_curve']['melt'], tables['S_curve']['solid']
for phase in ('melt', 'solid'):
    S = tables[f'S_{phase}']
    valid = tables['valid'][phase].mean()
    print(f'{phase}: {S.size} entropy nodes, step {S[1] - S[0]:.2f} J/(kg K), valid {valid:.3f}')
```

```text
melt: 280 entropy nodes, step 69.03 J/(kg K), valid 0.596
solid: 280 entropy nodes, step 80.12 J/(kg K), valid 0.135
```

A valid node holds a PALEOS state of the phase; the other nodes are padded: each missing property holds the nearest finite value of that property in their pressure column, because SPIDER cannot read NaN.
The solid entropy axis extends up to the melt range, so most of its nodes are padded.

## Step 2: read the melt table at the liquidus

The block takes the pressure column nearest to 100 GPa, finds the table cell that holds $S_\mathrm{liq}$ and prints its nodes and the next ones.
It then interpolates the temperature linearly in $S$ at $S_\mathrm{liq}$, as Aragog does.

```python
ip = np.argmin(np.abs(P - 100e9))
S, T = tables['S_melt'], tables['melt']['temperature'][:, ip]
valid = tables['valid']['melt'][:, ip]
k = np.searchsorted(S, S_liq[ip]) - 1
print(f'P = {P[ip] / 1e9:.2f} GPa, liquidus entropy {S_liq[ip]:.1f} J/(kg K)')
for j in range(k - 1, k + 3):
    print(f'  node {j}: S = {S[j]:.1f}, T = {T[j]:.1f} K, valid = {valid[j]}')
print(f'T at the liquidus entropy: {np.interp(S_liq[ip], S, T):.1f} K')
print(f'PALEOS liquidus:            {paleos_liquidus(P[ip]):.1f} K')
```

```text
P = 99.89 GPa, liquidus entropy 9856.1 J/(kg K)
  node 95: S = 9759.6, T = 5422.8 K, valid = True
  node 96: S = 9828.7, T = 5468.7 K, valid = True
  node 97: S = 9897.7, T = 5515.0 K, valid = True
  node 98: S = 9966.7, T = 5561.9 K, valid = True
T at the liquidus entropy: 5487.1 K
PALEOS liquidus:            5495.8 K
```

Nodes 96 and 97 hold $S_\mathrm{liq}$ between them, and both are liquid states: the temperature rises by about 46 K per node through the cell.
The temperature at $S_\mathrm{liq}$ is 8.7 K below the PALEOS liquidus because the liquidus curve is smoothed; the table itself matches the liquid EOS at the curve within the 0.2 K tolerance of [SPIDER phase tables at the phase-boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves).

## Step 3: read the solid table at the solidus

The block reads the solid table in the same column at $S_\mathrm{sol}$.

```python
S, T = tables['S_solid'], tables['solid']['temperature'][:, ip]
valid = tables['valid']['solid'][:, ip]
k = np.searchsorted(S, S_sol[ip]) - 1
print(f'P = {P[ip] / 1e9:.2f} GPa, solidus entropy {S_sol[ip]:.1f} J/(kg K)')
for j in range(k - 1, k + 3):
    print(f'  node {j}: S = {S[j]:.1f}, T = {T[j]:.1f} K, valid = {valid[j]}')
print(f'T at the solidus entropy: {np.interp(S_sol[ip], S, T):.1f} K')
print(f'solidus:                  {solidus(P[ip]):.1f} K')
```

```text
P = 99.89 GPa, solidus entropy 3152.3 J/(kg K)
  node 37: S = 3070.7, T = 4106.2 K, valid = True
  node 38: S = 3150.8, T = 4358.5 K, valid = True
  node 39: S = 3230.9, T = 4624.3 K, valid = True
  node 40: S = 3311.1, T = 4624.3 K, valid = False
T at the solidus entropy: 4363.6 K
solidus:                  4396.7 K
```

Nodes 38 and 39 hold $S_\mathrm{sol}$ between them, and both are solid states.
Node 39, at 4624.3 K, lies above the solidus and below the liquidus: the solid window above the solidus fills it from the PALEOS solid table.
Node 40 lies above that window. It is padded with the values of node 39.
The temperature at $S_\mathrm{sol}$ is 33.1 K below the solidus, because the written solidus is smoothed too.

## Step 4: a column at low pressure

Below about 5.7 GPa the liquid entropy of the PALEOS table falls and then rises again as the temperature rises towards the liquidus, so one entropy can belong to 2 temperatures.
The melt window, the temperature range in which the melt table is filled from the liquid table, then starts where the entropy rises without a drop up to the liquidus.
The block counts the valid melt nodes below $S_\mathrm{liq}$ in the column nearest to 1 GPa.

```python
ip = np.argmin(np.abs(P - 1e9))
S, T = tables['S_melt'], tables['melt']['temperature'][:, ip]
valid = tables['valid']['melt'][:, ip]
below = valid & (S < S_liq[ip])
print(f'P = {P[ip] / 1e9:.2f} GPa, solidus {solidus(P[ip]):.1f} K, liquidus {paleos_liquidus(P[ip]):.1f} K')
print(f'{below.sum()} valid nodes below the liquidus entropy, T from {T[below].min():.1f} to {T[below].max():.1f} K')
print(f'lowest melt entropy node: {S[0]:.1f} J/(kg K)')
```

```text
P = 1.04 GPa, solidus 1566.5 K, liquidus 1958.2 K
10 valid nodes below the liquidus entropy, T from 1846.3 to 1954.2 K
lowest melt entropy node: 3202.1 J/(kg K)
```

In this column all 10 nodes lie between the solidus and the liquidus.
The melt entropy axis starts at 3202.1 J/(kg K), the liquidus entropy of the 1 bar column, so this column has no node further below.
