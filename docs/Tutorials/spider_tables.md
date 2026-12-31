# Build the SPIDER P-S tables and read them at the phase boundaries

This tutorial builds the pressure-entropy (P-S) tables that Zalmoxis writes for SPIDER and Aragog, and reads the melt table at the liquidus and the solid table at the solidus.
Aragog reads these 2 places in every partly molten mesh cell, so they set the phase-boundary temperatures that it uses.
A node is one grid point $(P, S)$ of a table; a table cell is the interval between 2 neighbouring entropy nodes of one pressure column.
You will see:

- that the table cell at each written phase-boundary curve has 2 nodes of its phase;
- that at low pressure the melt table also holds liquid nodes between the solidus and the liquidus;
- how the entropy of bridgmanite sets the solidus;
- how hot the default liquidus is at high pressure;
- how the calculated melt moves the liquidus;
- how a colder melting curve moves both boundaries;
- how water in the melt lowers both boundaries further.

[Phase tables for SPIDER and Aragog](../Explanations/ps_tables.md#phase-windows-of-the-p-s-tables) explains the method.

You need a working installation with the PALEOS tables under `data/` (see [First run](firstrun.md), Step 1).
Run every block from the repository root, in one Python session, in the order of the steps; all 9 steps together take about 2 minutes.

## Step 1: build the tables

The block builds the tables of a 1 Earth-mass planet as PROTEUS does: 1350 pressures up to 350 GPa, 280 entropy nodes, the PALEOS MgSiO$_3$ solid and liquid tables, and a solidus at 0.8 times the PALEOS liquidus.
The unified table is the first argument; with both sub-tables given, every property comes from the solid and liquid tables, and the first argument sets only the lowest and highest temperature of the windows.
With `output_dir=None` the function returns the tables and writes no file.
`tables['S_curve']` holds the written liquidus $S_\mathrm{liq}(P)$ and solidus $S_\mathrm{sol}(P)$ at the table columns, where this tutorial reads them.
The full solidus that SPIDER and Aragog read has more pressures between the columns: `tables['P_solidus_Pa']` and `tables['S_solidus']`. Take these 2 arrays when you read the solidus between columns: the values at the columns alone miss the solidus temperature there by up to 13.8 K (5 Earth masses), more than the 5 K limit of the [validation](../Validation/equation_of_state.md#solidus-read-back-from-the-solid-table-for-6-planet-masses).

```python
import numpy as np

from zalmoxis.eos.paleos_overlay import set_brg_entropy
from zalmoxis.eos_export import generate_spider_eos_tables
from zalmoxis.melting_curves import derive_solidus_from_liquidus, paleos_liquidus

d = 'data/EOS_PALEOS_MgSiO3'
unified = 'data/EOS_PALEOS_MgSiO3_unified/paleos_mgsio3_eos_table_pt.dat'
solid = f'{d}/paleos_mgsio3_tables_pt_proteus_solid.dat'
liquid = f'{d}/paleos_mgsio3_tables_pt_proteus_liquid.dat'
solidus = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
kw = dict(P_range=(1e5, 3.5e11), n_P=1350, solid_eos_file=solid, liquid_eos_file=liquid)

set_brg_entropy('debye893')  # the default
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
solid: 285 entropy nodes, step 33.01 J/(kg K), valid 0.348
```

A valid node holds a PALEOS state of the phase; the other nodes are padded: each missing property holds the nearest finite value of that property in their pressure column, because SPIDER cannot read NaN.
The solid entropy axis extends up to the melt range, so most of its nodes are padded.
It has 5 nodes more than `n_S`. Most solid states below 300 K fit on the axis of 280 nodes; at high pressure some have less entropy than its first node, and Zalmoxis adds nodes of the same step for them ([solid states below 300 K](../Explanations/ps_tables.md#solid-states-below-300-k)).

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
P = 99.89 GPa, solidus entropy 3302.8 J/(kg K)
  node 98: S = 3266.2, T = 4278.6 K, valid = True
  node 99: S = 3299.2, T = 4384.7 K, valid = True
  node 100: S = 3332.2, T = 4493.0 K, valid = True
  node 101: S = 3365.2, T = 4493.0 K, valid = False
T at the solidus entropy: 4396.7 K
solidus:                  4396.7 K
```

Nodes 99 and 100 hold $S_\mathrm{sol}$ between them, and both are solid states.
Node 100, at 4493.0 K, lies above the solidus and below the liquidus: the solid window above the solidus fills it from the PALEOS solid table.
Node 101 lies above that window. It is padded with the values of node 100.
The temperature at $S_\mathrm{sol}$ is the solidus: Zalmoxis takes the written solidus from this table, as the entropy at which the table gives the solidus temperature ([the written solidus](../Explanations/ps_tables.md#the-written-solidus)).
The printed nodes are rounded; the block computes with the full values.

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

## Step 5: the entropy of bridgmanite

Zalmoxis raises the entropy of bridgmanite and post-perovskite when it reads the PALEOS tables ([why](../Explanations/bridgmanite_entropy.md)).
The block builds the tables again with the entropy of the PALEOS files and compares the 2 written solidus curves, in J/(kg K).
`set_brg_entropy` holds for the whole Python process, so the block sets the default again at its end, also when the build stops with an error.

```python
set_brg_entropy('paleos')
try:
    as_in_file = generate_spider_eos_tables(unified, solidus, paleos_liquidus, n_S=280, **kw)
finally:
    set_brg_entropy('debye893')

print('P [GPa]   S_sol, corrected   S_sol, PALEOS file')
for target in (11.5, 12.5, 25.0, 100.0):
    ip = np.argmin(np.abs(P - target * 1e9))
    print(f'{P[ip] / 1e9:7.2f}   {S_sol[ip]:16.1f}   {as_in_file["S_curve"]["solid"][ip]:18.1f}')
```

```text
P [GPa]   S_sol, corrected   S_sol, PALEOS file
  11.42             3009.7               3009.8
  12.45             3018.7               2879.1
  24.91             3171.6               3031.7
  99.89             3302.8               3162.5
```

At 11.42 GPa the solid is pyroxene, and both curves agree to 0.1 J/(kg K); the difference comes from the 2 entropy axes.
In the other 3 rows the solid is bridgmanite, and the corrected curve lies 140 J/(kg K) higher.
With the entropy of the files, the solidus drops by 131 J/(kg K) between the first 2 rows; with the correction it rises.
These 2 rows do not resolve the drop at 12 GPa itself, which the correction makes smaller but does not remove ([the written solidus](../Explanations/ps_tables.md#the-written-solidus)).

## Step 6: the exact liquidus

By default the written liquidus does not fall with pressure ([the plateau](../Explanations/ps_tables.md#liquidus-entropy-plateau)).
The block builds the tables with the option `liquidus_curve='exact'`.
For both curves it then prints the temperature of the melt table at the written liquidus minus the PALEOS liquidus, in K; a positive number means too hot.

```python
exact = generate_spider_eos_tables(
    unified, solidus, paleos_liquidus, n_S=280, liquidus_curve='exact', **kw
)


def offset(tables, ip):
    """Melt temperature at the written liquidus minus the PALEOS liquidus [K], column ``ip``."""
    T = tables['melt']['temperature'][:, ip]
    return np.interp(tables['S_curve']['melt'][ip], tables['S_melt'], T) - paleos_liquidus(P[ip])


print('P [GPa]   flat   exact')
for target in (100.0, 145.0, 250.0, 350.0):
    ip = np.argmin(np.abs(P - target * 1e9))
    print(f'{P[ip] / 1e9:7.2f}  {offset(tables, ip):5.1f}  {offset(exact, ip):6.2f}')
```

```text
P [GPa]   flat   exact
  99.89  -10.3    0.07
 145.03   -2.5    0.04
 250.11   47.7    0.08
 350.00  132.8    0.09
```

The exact liquidus gives the melting curve within 0.1 K at these 4 pressures.
The fit of the flat curve gives a temperature that is 10 K too low near 100 GPa.
The entropy of the melt falls above about 145 GPa and the flat curve does not, so at 350 GPa the temperature at the flat curve is 133 K too high.
The error grows with the pressure range, so it matters most for planets above 1 Earth mass ([validation](../Validation/equation_of_state.md#exact-liquidus-read-back-from-the-melt-table-for-6-planet-masses)).
When you write files, give the same `liquidus_curve` to `generate_spider_phase_boundaries` and `generate_spider_eos_tables` ([the calling order](../Reference/api/zalmoxis.eos_export.md#how-to-write-the-phase-tables)).

## Step 7: a melt with less heat

Zalmoxis can replace the melt of the PALEOS files by one that it calculates from a free energy ([why](../Explanations/melt_heat.md)).
The block builds the tables with this melt and compares the written liquidus and its distance to the solidus, in J/(kg K).
`set_melt_heat` holds for the whole Python process as well, so the block sets the default again at its end.

```python
from zalmoxis.eos.melt_overlay import set_melt_heat

set_melt_heat('twostate')
try:
    calculated = generate_spider_eos_tables(unified, solidus, paleos_liquidus, n_S=280, **kw)
finally:
    set_melt_heat('paleos')  # the default

print('             S_liq                S_liq - S_sol')
print('P [GPa]   paleos   twostate      paleos   twostate')
new_liq, new_sol = calculated['S_curve']['melt'], calculated['S_curve']['solid']
for target in (1.0, 25.0, 135.0):
    i = np.argmin(np.abs(P - target * 1e9))
    old, new = S_liq[i] - S_sol[i], new_liq[i] - new_sol[i]
    print(f'{P[i] / 1e9:7.1f}   {S_liq[i]:6.0f}   {new_liq[i]:8.0f}      {old:6.0f}   {new:8.0f}')
```

```text
             S_liq                S_liq - S_sol
P [GPa]   paleos   twostate      paleos   twostate
    1.0     3335       3288         793        746
   24.9     4534       4122        1362        951
  134.9     4760       4309        1452       1001
```

At 24.9 and 134.9 GPa the liquidus of the calculated melt lies 412 and 451 J/(kg K) lower, and the distance to the solidus is 30 and 31 % smaller.
A mantle that cools from the liquidus to the solidus therefore loses less heat.
At low pressure the 2 melts are close, because both have the same entropy on the liquidus at 1 bar.
The distance between the 2 written curves is not the entropy of melting: the solidus lies at a lower temperature than the liquidus.

## Step 8: a colder melting curve

The option `'equilibrium'` replaces the liquidus below 150 GPa by a colder one, which fits the heat of melting of the calculated melt from 25 GPa on ([why](../Explanations/mantle_melting_curve.md)).
It needs the calculated melt of step 7 and the exact liquidus of step 6; with other options the build stops with a `ValueError`.
The block builds the tables with both curves, each with the calculated melt and the exact liquidus, so that only the curve differs.
`mantle_liquidus()` returns the curve that the process has selected, and the block builds the solidus from it.
In the printed table `paleos` names the published melting curve, not the melt of the files.

```python
from zalmoxis.eos.mantle_melting_curve import set_mantle_melting_curve
from zalmoxis.melting_curves import mantle_liquidus

built = {}
set_melt_heat('twostate')
try:
    for name in ('paleos', 'equilibrium'):
        set_mantle_melting_curve(name)
        liquidus = mantle_liquidus()
        curves = derive_solidus_from_liquidus(liquidus, 0.8), liquidus
        both = generate_spider_eos_tables(unified, *curves, n_S=280, liquidus_curve='exact', **kw)
        built[name] = liquidus(P), both['S_curve']['melt'], both['S_curve']['solid']
finally:
    set_mantle_melting_curve('paleos')  # the default
    set_melt_heat('paleos')

print('            T_liq [K]                S_liq             S_liq - S_sol')
print('P [GPa]   paleos   equilibrium   paleos   equil.    paleos   equil.')
for target in (1.0, 25.0, 60.0, 135.0):
    i = np.argmin(np.abs(P - target * 1e9))
    (T1, liq1, sol1), (T2, liq2, sol2) = ([x[i] for x in built[name]] for name in built)
    print(f'{P[i] / 1e9:7.1f}   {T1:6.0f}   {T2:11.0f}   {liq1:6.0f}   {liq2:6.0f}', end='')
    print(f'    {liq1 - sol1:6.0f}   {liq2 - sol2:6.0f}')
```

```text
            T_liq [K]                S_liq             S_liq - S_sol
P [GPa]   paleos   equilibrium   paleos   equil.    paleos   equil.
    1.0     1958          1946     3289     3279       747      744
   24.9     3830          2994     4121     3643       950      817
   59.9     4812          4547     4266     4148       987      947
  134.9     5943          5931     4312     4307      1003     1001
```

At 24.9 GPa the liquidus is 836 K colder and its entropy 478 J/(kg K) lower.
The distance to the solidus is 14 % smaller there, and almost equal at 134.9 GPa.
A melt that starts on the published liquidus must therefore lose more heat before it starts to crystallise on the colder curve.

## Step 9: water in the melt

Water that dissolves in the melt lowers the melting curve ([why](../Explanations/mantle_melt_water.md)).
`set_mantle_melt_water` takes the water content of the melt in wt% and needs the melt and the curve of step 8.
The block builds the tables without water and with 4 wt%.

```python
from zalmoxis.eos.mantle_melt_water import set_mantle_melt_water

wet = {}
set_melt_heat('twostate')
set_mantle_melting_curve('equilibrium')
try:
    for water in (0.0, 4.0):
        set_mantle_melt_water(water)
        liquidus = mantle_liquidus()  # read it after the choice of the water content
        curves = derive_solidus_from_liquidus(liquidus, 0.8), liquidus
        both = generate_spider_eos_tables(unified, *curves, n_S=280, liquidus_curve='exact', **kw)
        wet[water] = liquidus(P), both['S_curve']['melt'], both['S_curve']['solid']
finally:
    set_mantle_melt_water(0.0)  # the default
    set_mantle_melting_curve('paleos')
    set_melt_heat('paleos')

print('            T_liq [K]        S_liq         S_liq - S_sol')
print('P [GPa]    dry   4 wt%    dry   4 wt%      dry   4 wt%')
for target in (1.0, 25.0, 60.0, 135.0):
    i = np.argmin(np.abs(P - target * 1e9))
    (T1, liq1, sol1), (T2, liq2, sol2) = ([x[i] for x in wet[water]] for water in wet)
    print(f'{P[i] / 1e9:7.1f}  {T1:5.0f}   {T2:5.0f}  {liq1:5.0f}   {liq2:5.0f}', end='')
    print(f'    {liq1 - sol1:5.0f}   {liq2 - sol2:5.0f}')
```

```text
            T_liq [K]        S_liq         S_liq - S_sol
P [GPa]    dry   4 wt%    dry   4 wt%      dry   4 wt%
    1.0   1946    1804   3279    3179      744     747
   24.9   2994    2804   3643    3553      817     816
   59.9   4547    4317   4148    4075      947     945
  134.9   5931    5660   4307    4239     1001     995
```

The liquidus falls by 142 K at 1 GPa and by 271 K at 134.9 GPa.
The entropy at the liquidus falls by 68 to 100 J/(kg K): the melt at the colder liquidus has less entropy, and the dilution with OH gives 34 J/(kg K) of it back.
The difference `S_liq - S_sol` changes by at most 6 J/(kg K). The step between the 2 colder curves is smaller, and the 34 J/(kg K), which only the melt gets, make up for it.
