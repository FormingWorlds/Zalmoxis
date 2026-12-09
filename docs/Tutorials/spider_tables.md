# Build the SPIDER P-S tables and read the melt table at the liquidus

This tutorial builds the pressure-entropy (P-S) tables that Zalmoxis writes for SPIDER and Aragog, and reads the melt table at the liquidus.
Aragog reads the melt table at the liquidus entropy in every partly molten cell, so this cell sets the liquidus temperature that it uses.
A node is one entropy value of the table; a cell is the interval between 2 neighbouring nodes.
You will see that the melt cell that holds the liquidus entropy has 2 liquid nodes, and that at low pressure the melt table also holds liquid nodes between the solidus and the liquidus.
[Phase windows of the P-S tables](../Explanations/proteus_coupling.md#phase-windows-of-the-p-s-tables) explains the method.

You need a working installation with the PALEOS tables under `data/` (see [First run](firstrun.md), Step 1).
Run every block from the repository root, in one Python session, in the order of the steps; all 3 steps together take about 12 seconds.

## Step 1: build the tables

The block builds the tables of a 1 Earth-mass planet as PROTEUS does: 1350 pressures up to 350 GPa, 280 entropy nodes, the PALEOS MgSiO$_3$ solid and liquid tables, and a solidus at 0.8 times the PALEOS liquidus.
The unified table is the first argument; with both sub-tables given, every property comes from the solid and liquid tables.
`generate_spider_phase_boundaries` gives the liquidus curve $S_\mathrm{liq}(P)$, the liquid entropy at the liquidus; with `output_dir=None` both functions return their results and write no file.

```python
import numpy as np

from zalmoxis.eos_export import generate_spider_eos_tables, generate_spider_phase_boundaries
from zalmoxis.melting_curves import derive_solidus_from_liquidus, paleos_liquidus

d = 'data/EOS_PALEOS_MgSiO3'
unified = 'data/EOS_PALEOS_MgSiO3_unified/paleos_mgsio3_eos_table_pt.dat'
solid = f'{d}/paleos_mgsio3_tables_pt_proteus_solid.dat'
liquid = f'{d}/paleos_mgsio3_tables_pt_proteus_liquid.dat'
solidus = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
kw = dict(P_range=(1e5, 3.5e11), n_P=1350, solid_eos_file=solid, liquid_eos_file=liquid)

curve = generate_spider_phase_boundaries(solidus, paleos_liquidus, unified, **kw)
tables = generate_spider_eos_tables(unified, solidus, paleos_liquidus, n_S=280, **kw)
P, S = tables['P_Pa'], tables['S_melt']
print(f'{P.size} pressures, {S.size} melt entropy nodes, step {S[1] - S[0]:.2f} J/(kg K)')
print(f"valid melt cells: {tables['valid']['melt'].mean():.3f}")
```

```text
1350 pressures, 280 melt entropy nodes, step 69.03 J/(kg K)
valid melt cells: 0.596
```

A valid cell holds a PALEOS state of the phase; the other cells are filled from the nearest valid cell of their pressure column, because SPIDER cannot read NaN.

## Step 2: read the melt table at the liquidus

The block takes the pressure column nearest to 100 GPa, finds the cell that holds $S_\mathrm{liq}$ and prints its nodes and the next ones.
It then interpolates the temperature linearly in $S$ at $S_\mathrm{liq}$, as Aragog does.

```python
ip = np.argmin(np.abs(P - 100e9))
S_liq = np.interp(P[ip], curve['P_Pa'], curve['S_liquidus'])
k = np.searchsorted(S, S_liq) - 1
T = tables['melt']['temperature'][:, ip]
valid = tables['valid']['melt'][:, ip]
print(f'P = {P[ip] / 1e9:.2f} GPa, liquidus entropy {S_liq:.1f} J/(kg K)')
for j in range(k - 1, k + 3):
    print(f'  node {j}: S = {S[j]:.1f}, T = {T[j]:.1f} K, valid = {valid[j]}')
print(f'T at the liquidus entropy: {np.interp(S_liq, S, T):.1f} K')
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
The temperature at $S_\mathrm{liq}$ is 8.7 K below the PALEOS liquidus because the liquidus curve is smoothed; the table itself matches the liquid EOS at the curve within the 0.2 K tolerance of [SPIDER melt table at the liquidus](../Validation/equation_of_state.md#spider-melt-table-at-the-liquidus).

## Step 3: a column at low pressure

Below about 2.7 GPa the liquid entropy of the PALEOS table falls and then rises again as the temperature rises towards the liquidus, so one entropy can belong to 2 temperatures.
The melt window, the temperature range in which the melt table is filled from the liquid table, then starts where the entropy rises without a drop up to the liquidus.
The block counts the valid melt nodes below $S_\mathrm{liq}$ in the column nearest to 1 GPa.

```python
ip = np.argmin(np.abs(P - 1e9))
S_liq = np.interp(P[ip], curve['P_Pa'], curve['S_liquidus'])
T = tables['melt']['temperature'][:, ip]
valid = tables['valid']['melt'][:, ip]
below = valid & (S < S_liq)
print(f'P = {P[ip] / 1e9:.2f} GPa, solidus {solidus(P[ip]):.1f} K, liquidus {paleos_liquidus(P[ip]):.1f} K')
print(f'{below.sum()} valid nodes below the liquidus entropy, T from {T[below].min():.1f} to {T[below].max():.1f} K')
```

```text
P = 1.04 GPa, solidus 1566.5 K, liquidus 1958.2 K
10 valid nodes below the liquidus entropy, T from 1846.3 to 1954.2 K
```

All 10 nodes lie between the solidus and the liquidus.
The lowest node of the melt entropy axis is the liquidus entropy at 1 bar, so no node in this column lies further below.
