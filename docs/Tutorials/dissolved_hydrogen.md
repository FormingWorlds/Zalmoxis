# A planet with hydrogen dissolved in its mantle

This tutorial shows how much larger a planet becomes when its magma ocean holds H$_2$. You solve a molten planet of 1 $M_\oplus$ twice, without H$_2$ and with 1 wt% H$_2$ in the mantle, and compare the radius and the mantle density. [Hydrogen dissolved in the mantle](../Explanations/mixing.md#hydrogen-dissolved-in-the-mantle) explains the density rule.

You need a working Zalmoxis environment with the PALEOS and Chabrier tables ([First run](firstrun.md), Step 1). The script takes about 5 minutes, and the config file of Step 4 about 4 minutes.

## Step 1: write the script

Make a folder `scripts/` in the repository root and save this script as `scripts/dissolved_h2.py`.

```python
# scripts/dissolved_h2.py
"""Solve a molten 1 M_E planet without H2 and with 1 wt% H2 dissolved in its mantle."""
import os

import numpy as np

from zalmoxis import get_zalmoxis_root
from zalmoxis.config import (
    load_material_dictionaries,
    load_solidus_liquidus_functions,
    load_zalmoxis_config,
    validate_config,
)
from zalmoxis.solver import main, solve_strong_partition

ROOT = get_zalmoxis_root()


def solve(h2):
    """The default 1 M_E planet, 3500 K at the surface, with the H2 mass fraction ``h2``."""
    cfg = load_zalmoxis_config(os.path.join(ROOT, 'input', 'default.toml'))
    melt = 'PALEOS-2phase:MgSiO3'
    cfg['layer_eos_config']['mantle'] = f'{melt}:{1 - h2}+Chabrier:H:{h2}' if h2 else melt
    cfg.update(
        surface_temperature=3500,
        rock_solidus='Stixrude14-solidus',
        rock_liquidus='Stixrude14-liquidus',
    )
    validate_config(cfg)
    curves = load_solidus_liquidus_functions(
        cfg['layer_eos_config'], cfg['rock_solidus'], cfg['rock_liquidus']
    )
    solver = solve_strong_partition if h2 else main
    return solver(cfg, load_material_dictionaries(), curves, os.path.join(ROOT, 'input'))


def mantle_density(result, pressure):
    """Density [kg/m^3] of the mantle at ``pressure`` [Pa]."""
    mantle = result['mass_enclosed'] > result['cmb_mass']
    return np.interp(pressure, result['pressure'][mantle][::-1], result['density'][mantle][::-1])


if __name__ == '__main__':
    dry, wet = solve(0.0), solve(0.01)
    for name, result in (('no H2', dry), ('1 wt% H2', wet)):
        print(f"{name}: converged {result['converged']}, radius {result['radii'][-1] / 1e3:.1f} km")
    for p in (5e9, 30e9, 100e9):
        a, b = mantle_density(dry, p), mantle_density(wet, p)
        print(f'{p / 1e9:.0f} GPa: {a:.0f} -> {b:.0f} kg/m^3 ({100 * (b / a - 1):.1f} %)')
```

The script changes 3 things in `input/default.toml`:

- **Mantle.** `PALEOS-2phase:MgSiO3:0.99+Chabrier:H:0.01` is a mantle of 99 % MgSiO$_3$ and 1 % H$_2$ by mass. The `2phase` tables hold the melt and the solid separately, so the solver knows which part of the mantle is molten.
- **Melting curves.** The Stixrude (2014)[^cite-stixrude2014] curves set the melt fraction of each shell.
- **Surface temperature.** At 3500 K the whole mantle is molten.

`solve_strong_partition` puts all H$_2$ into the melt and none into the solid. It solves the structure, computes the melt fraction of the mantle, and repeats the solve until the melt fraction stays the same. H$_2$ that is placed in the melt in this way counts in full in the density.

## Step 2: run it

From the repository root:

```console
python scripts/dissolved_h2.py
```

On an Apple M1 Ultra, next to other jobs, it took 5 min 18 s and printed:

```console
no H2: converged True, radius 6771.1 km
1 wt% H2: converged True, radius 7020.6 km
5 GPa: 2689 -> 2283 kg/m^3 (-15.1 %)
30 GPa: 3522 -> 3248 kg/m^3 (-7.8 %)
100 GPa: 4569 -> 4309 kg/m^3 (-5.7 %)
```

The run also logs that the profile ends in a padded surface stop ([check the surface pressure](../How-to/usage.md#check-the-surface-pressure-of-a-result)).

## Step 3: read the result

1. The planet grows by 250 km, 3.7 %, from 1 wt% H$_2$ in the mantle. The total mass is the same.
2. At 5 GPa the density of the mantle falls by 15 %. One percent of the mass takes much volume, because free H$_2$ is 19 times lighter than the melt there.
3. At 100 GPa the density falls by 6 %. H$_2$ is easier to compress than rock, so its effect is largest in the outer mantle.

The volume of H$_2$ in this rule is an upper estimate. [Volume of H2 dissolved in silicate melt](../Validation/equation_of_state.md#volume-of-h2-dissolved-in-silicate-melt) compares it with simulated melts; they end at 10.4 GPa, so the rule is not tested in the deeper mantle.

## Step 4: do the same with a config file

The command line runs the same solve. Copy `input/default.toml` to `scripts/dissolved_h2.toml` and change these lines:

```toml
surface_temperature        = 3500
mantle                     = "PALEOS-2phase:MgSiO3:0.99+Chabrier:H:0.01"
partition_rule             = "strong"
rock_solidus               = "Stixrude14-solidus"
rock_liquidus              = "Stixrude14-liquidus"
```

`partition_rule` is a key of the `[EOS]` section, next to `mantle`. Then run:

```console
python -m zalmoxis -c scripts/dissolved_h2.toml
```

The profile goes to `output/planet_profile.txt` and the radius to `output/calculated_planet_mass_radius.txt`.

!!! note "The default partition rule treats this H2 as free gas"
    With `partition_rule = "uniform"`, the default, the H$_2$ of the mantle string is not a dissolved volatile. Near the surface it then expands like free gas, and the [suppression weights](../Explanations/mixing.md#binodal-miscibility-suppression-for-sub-neptune-interiors) remove it where its density is below about 30 kg/m$^3$ or where it does not mix with the silicate. For the planet of this tutorial the 2 rules agree at 5 GPa and deeper, and differ at lower pressures: the radius is 7033.7 km instead of 7020.6 km. Use `"strong"` for H$_2$ that is dissolved in a magma ocean.

## What to try next

- Change the H$_2$ fraction, for example `solve(0.005)`. Above 17 wt% H$_2$ the solve warns, because no simulated volume tests the rule there.
- Add water: the mantle `PALEOS-2phase:MgSiO3:0.98+Chabrier:H:0.01+PALEOS:H2O:0.01` holds both volatiles.
- Lower the surface temperature until a part of the mantle is solid. The rule `strong` then moves the same H$_2$ into less melt.

[^cite-stixrude2014]: L. Stixrude, *[Melting in super-earths](https://doi.org/10.1098/rsta.2013.0076)*, Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 372, 20130076, 2014. [SciX](https://scixplorer.org/abs/2014RSPTA.37230076S/abstract).
