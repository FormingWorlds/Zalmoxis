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
melt: 280 entropy nodes, step 22.24 J/(kg K), valid 0.695
solid: 283 entropy nodes, step 33.34 J/(kg K), valid 0.335
```

A valid node holds a PALEOS state of the phase; the other nodes are padded: each missing property holds the nearest finite value of that property in their pressure column, because SPIDER cannot read NaN.
The solid entropy axis extends up to the melt range, so most of its nodes are padded.
It has 3 nodes more than `n_S`. Most solid states below 300 K fit on the axis of 280 nodes; at high pressure some have less entropy than its first node, and Zalmoxis adds nodes of the same step for them ([solid states below 300 K](../Explanations/ps_tables.md#solid-states-below-300-k)).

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
P = 99.89 GPa, liquidus entropy 4749.0 J/(kg K)
  node 68: S = 4714.3, T = 5403.4 K, valid = True
  node 69: S = 4736.5, T = 5455.7 K, valid = True
  node 70: S = 4758.8, T = 5508.6 K, valid = True
  node 71: S = 4781.0, T = 5562.2 K, valid = True
T at the liquidus entropy: 5485.5 K
PALEOS liquidus:            5495.8 K
```

Nodes 69 and 70 hold $S_\mathrm{liq}$ between them, and both are liquid states: the temperature rises by about 53 K per node through the cell.
The temperature at $S_\mathrm{liq}$ is 10.3 K below the PALEOS liquidus because the liquidus curve is smoothed; the table itself matches the liquid EOS at the curve within the 0.2 K tolerance of [SPIDER phase tables at the phase-boundary curves](../Validation/equation_of_state.md#spider-phase-tables-at-the-phase-boundary-curves).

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
  node 93: S = 3106.4, T = 4217.0 K, valid = True
  node 94: S = 3139.7, T = 4322.8 K, valid = True
  node 95: S = 3173.1, T = 4430.9 K, valid = True
  node 96: S = 3206.4, T = 4430.9 K, valid = False
T at the solidus entropy: 4363.7 K
solidus:                  4396.7 K
```

Nodes 94 and 95 hold $S_\mathrm{sol}$ between them, and both are solid states.
Node 95, at 4430.9 K, lies above the solidus and below the liquidus: the solid window above the solidus fills it from the PALEOS solid table.
Node 96 lies above that window. It is padded with the values of node 95.
The temperature at $S_\mathrm{sol}$ is 32.9 K below the solidus (4396.655 K minus 4363.735 K before rounding), because the written solidus is smoothed too.

## Step 4: a column at low pressure

At low pressure the PALEOS v2 melt table contains liquid states below the liquidus. See [how the melt window starts](../Explanations/ps_tables.md#the-melt-window-for-a-non-monotonic-entropy-curve).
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
7 valid nodes below the liquidus entropy, T from 1863.4 to 1957.3 K
lowest melt entropy node: 3202.0 J/(kg K)
```

In this column all 7 nodes lie between the solidus and the liquidus.
The melt entropy axis starts at 3202.0 J/(kg K), the liquidus entropy of the 1 bar column, so this column has no node further below.
