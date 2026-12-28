# How much hydrogen stays in a magma ocean?

A sub-Neptune holds a few per cent of hydrogen by mass.
This tutorial calculates how much of it dissolves in the molten mantle and how much stays in the gas above.
[Hydrogen shared between melt and gas](../Explanations/hydrogen_saturation.md) explains the model.

You need a [Zalmoxis environment](firstrun.md) with the PALEOS and Chabrier tables.
The scripts of steps 1 to 4 take less than a minute, and step 5 about 2 minutes.

## Step 1: melt and fluid at one pressure

Take 1 kg of molten MgSiO$_3$ and hydrogen in contact, at a pressure and a temperature that you choose.
Save this script as `hydrogen_saturation.py` and run `python hydrogen_saturation.py`.

```python
from zalmoxis.hydrogen_saturation import saturate_melt

for pressure, temperature in ((0.5e9, 3000.0), (2.0e9, 3000.0), (2.5e9, 3600.0)):
    # 0.97 kg of melt and 0.03 kg of H2, pressure in Pa and temperature in K
    split = saturate_melt(pressure, temperature, 0.97, 0.03)
    line = f'{pressure / 1e9:.1f} GPa, {temperature:.0f} K: {split.status}'
    if split.status == 'saturated':
        line += f', {1000 * split.dissolved:.2f} g of H2 in the melt'
        line += f', fluid with {100 * split.fluids.w_fluid:.1f} % H2'
    print(line)
```

```text
0.5 GPa, 3000 K: saturated, 3.39 g of H2 in the melt, fluid with 79.8 % H2
2.0 GPa, 3000 K: saturated, 11.57 g of H2 in the melt, fluid with 79.8 % H2
2.5 GPa, 3600 K: one_fluid
```

The first 2 lines describe melt below a hydrogen-rich fluid.
The fluid holds evaporated silicate, so its H$_2$ content stays below 100 % even though we started with pure hydrogen.
At 2.5 GPa the critical temperature is 3436 K.
The last line is hotter, so melt and hydrogen mix in every proportion, and no dissolved amount exists.
The code also logs a warning that names this state.

## Step 2: a closed planet

A planet sets its own pressure at the base of the gas.
More dissolved hydrogen means less gas and a lower pressure, which again lets less hydrogen dissolve.
`solve_closed_planet` finds the state in which both agree with the mass of hydrogen that you give.

```python
from zalmoxis.constants import earth_mass
from zalmoxis.hydrogen_planet import solve_closed_planet

core = 0.325  # iron, part of the planet mass
for mass in (1, 5, 10):
    planet = mass * earth_mass
    hydrogen = 0.03 * (1 - core) * planet  # 3 % of everything outside the core
    for temperature in (3000.0, 3400.0):
        result = solve_closed_planet(planet, core * planet, hydrogen, temperature)
        print(
            f'Mass {mass}, {temperature:.0f} K: {result.status}, '
            f'{100 * result.share:.0f} % of the H2 dissolved, '
            f'base at {result.pressure / 1e9:.2f} GPa, '
            f'{100 * result.melt_fraction:.0f} % of the mantle molten'
        )
```

```text
Mass 1, 3000 K: saturated, 8 % of the H2 dissolved, base at 0.48 GPa, 72 % of the mantle molten
Mass 1, 3400 K: saturated, 14 % of the H2 dissolved, base at 0.39 GPa, 100 % of the mantle molten
Mass 5, 3000 K: saturated, 36 % of the H2 dissolved, base at 3.82 GPa, 63 % of the mantle molten
Mass 5, 3400 K: saturated, 74 % of the H2 dissolved, base at 1.69 GPa, 100 % of the mantle molten
Mass 10, 3000 K: saturated, 65 % of the H2 dissolved, base at 5.01 GPa, 79 % of the mantle molten
Mass 10, 3400 K: saturated, 88 % of the H2 dissolved, base at 1.83 GPa, 100 % of the mantle molten
```

`Mass` is in Earth masses.
These shares are central values.
The simulations behind the law leave a wide range, for example 20 to 82 % for 5 Earth masses at 3000 K.
Always quote the range: the [table of the explanation](../Explanations/hydrogen_saturation.md#how-large-is-the-dissolved-share) has it for each of the 6 planets.

## Step 3: read the status first

Only the statuses `saturated` and `undersaturated` come with a dissolved share.
A hot planet with much hydrogen has no surface between melt and gas.

```python
from zalmoxis.constants import earth_mass
from zalmoxis.hydrogen_planet import solve_closed_planet

planet = 5 * earth_mass
result = solve_closed_planet(planet, 0.325 * planet, 0.30 * 0.675 * planet, 3300.0)
print(result.status, result.share, f'{result.pressure / 1e9:.2f} GPa, {result.temperature:.0f} K')
```

```text
one_fluid None 3.79 GPa, 3300 K
```

The pressure is the limit that the base reaches as the gas gets heavier.
Below it, this planet has a melt and a gas but holds too little hydrogen.

The other statuses are `no_hydrogen`, `solid_interface`, `second_interface` and `unbound_gas`.
The [API page](../Reference/api/zalmoxis.hydrogen_planet.md) defines each of them.

## Step 4: another law

The Gibbs energy is an argument, so you can test how much a parameter matters.
CALLIOPE uses $A=86.42$ kJ/mol, a fit to measurements in basalt, in place of 75 kJ/mol.

```python
from zalmoxis.constants import earth_mass
from zalmoxis.hydrogen_planet import solve_closed_planet
from zalmoxis.hydrogen_saturation import GILMORE2026

basalt = GILMORE2026._replace(a=86420.0)  # J/mol
planet = 5 * earth_mass
masses = (planet, 0.325 * planet, 0.03 * 0.675 * planet)
for law in (GILMORE2026, basalt):
    result = solve_closed_planet(*masses, 3000.0, law=law)
    print(f'A = {law.a / 1000:.2f} kJ/mol: {100 * result.share:.1f} % dissolved')
```

```text
A = 75.00 kJ/mol: 36.1 % dissolved
A = 86.42 kJ/mol: 35.7 % dissolved
```

To add a law from a paper, write its parameters as a `SilicateLaw`: $A$ and $B$ in J/mol, $\tau$ in K, the number of silicate units per MgSiO$_3$ and $p_0$ in GPa.
The code accepts only laws with $4B>5A$.
Compare both fluids with the lower convex hull of its Gibbs energy before you use it, as in the [first validation case](../Validation/hydrogen_saturation.md#both-fluids-from-the-gibbs-energy).

## Step 5: use the result in a structure solve

`result.volatile_profile()` gives the H$_2$ content of the melt as a prescribed inventory.
The structure solver of Zalmoxis takes it as `volatile_profile`, as in [Hydrogen in the mantle](dissolved_hydrogen.md).
The gas lies outside that planet, so its surface is the base of the gas.

```python
import os

import numpy as np

from zalmoxis import get_zalmoxis_root
from zalmoxis.config import load_material_dictionaries, load_zalmoxis_config
from zalmoxis.constants import earth_mass
from zalmoxis.hydrogen_planet import solve_closed_planet
from zalmoxis.hydrogen_saturation import liquidus_factor
from zalmoxis.melting_curves import paleos_liquidus
from zalmoxis.mixing import compute_melt_fraction
from zalmoxis.solver import main

core = 0.325 * earth_mass
hydrogen = 0.03 * (earth_mass - core)
result = solve_closed_planet(earth_mass, core, hydrogen, 3400.0)

inputs = os.path.join(get_zalmoxis_root(), 'input')
cfg = load_zalmoxis_config(os.path.join(inputs, 'default.toml'))
w = result.w_melt
cfg['layer_eos_config']['mantle'] = f'PALEOS:MgSiO3:{1 - w}+Chabrier:H:{w}'
cfg.update(
    planet_mass=result.interface_mass,
    core_mass_fraction=core / result.interface_mass,
    surface_temperature=result.temperature,
    target_surface_pressure=result.pressure,
)
inside = result.interior  # from the centre outward
P, T = inside['pressure'][::-1], inside['temperature'][::-1]
lowered = paleos_liquidus(P) * liquidus_factor(w, P, T)
curves = (lambda p: 0.8 * np.interp(p, P, lowered), lambda p: np.interp(p, P, lowered))
profile = result.volatile_profile()
full = main(cfg, load_material_dictionaries(), curves, inputs, volatile_profile=profile)
mantle = full['mass_enclosed'] > full['cmb_mass']
states = zip(full['pressure'][mantle], full['temperature'][mantle])
melt = np.array([compute_melt_fraction(p, t, *curves) for p, t in states])
held = np.trapezoid(melt * w, full['mass_enclosed'][mantle])  # kg
print(f"structure solver: converged {full['converged']}, base at {full['radii'][-1] / 1e3:.0f} km")
print(f'closed planet: base at {result.interface_radius / 1e3:.0f} km')
print(f'dissolved H2: {held:.2e} kg and {result.share * hydrogen:.2e} kg')
```

```text
structure solver: converged True, base at 6783 km
closed planet: base at 6778 km
dissolved H2: 1.72e+22 kg and 1.73e+22 kg
```

The two solvers place the base within about 5 km of each other.
The same script for 5 Earth masses at 3000 K, where 63 % of the mantle is molten, gives 2 km and the same hydrogen to 0.5 %.

The profile fixes the hydrogen content of the melt, and the melting curves decide how much melt there is.
Give the curves yourself, as the script does: the liquidus is the one that dissolved hydrogen lowers.
With the dry liquidus the planet of 5 Earth masses would keep only half of its dissolved hydrogen.
The table `PALEOS:MgSiO3` holds solid and melt, so `load_solidus_liquidus_functions` returns no curves for it.
The structure solver then takes half of the mantle as molten and counts only half of the dissolved hydrogen, which puts the base about 50 km too deep.
