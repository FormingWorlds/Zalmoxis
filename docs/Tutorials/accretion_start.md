# The start temperature of an accreted planet

This tutorial computes how hot a planet of 1 Earth mass is after it has grown and formed its core. You solve the structure once, compute the 2 heats of the growth and read the start temperature. Then you count the heat of melting too, as PROTEUS does. [The temperature of a planet after accretion](../Explanations/accretion_start.md) explains the method.

You need a working Zalmoxis environment ([First run](firstrun.md), Step 1). The analytic equation of state of steps 1 to 4 reads no table. Step 5 reads the PALEOS tables of Attia et al. (2026)[^cite-attia2026] of iron, solid rock and molten rock.

## Step 1: write the script

Save this script as `accretion_start.py`:

```python
import math
from pathlib import Path

from zalmoxis import get_zalmoxis_root
from zalmoxis.config import load_zalmoxis_config
from zalmoxis.constants import earth_mass
from zalmoxis.energetics import incompressible_binding_energies, initial_thermal_state
from zalmoxis.solver import main

config = load_zalmoxis_config(str(Path(get_zalmoxis_root()) / 'input' / 'default.toml'))
config.update(
    planet_mass=earth_mass,
    core_mass_fraction=0.32,
    mantle_mass_fraction=0,
    temperature_mode='isothermal',
    surface_temperature=300.0,
    layer_eos_config={'core': 'Analytic:iron', 'mantle': 'Analytic:MgSiO3'},
    wall_timeout=math.inf,
)
planet = main(config, {}, None, '.')
state = initial_thermal_state(planet, core_mass_fraction=0.32, T_radiative_eq=278.0)

mixed, layered = incompressible_binding_energies(earth_mass, 0.32)
print(f'mixed planet          {mixed / earth_mass / 1e6:6.2f} MJ/kg')
print(f'layered planet        {layered / earth_mass / 1e6:6.2f} MJ/kg')
print(f'heat of accretion     {0.04 * mixed / earth_mass / 1e6:6.2f} MJ/kg')
print(f'heat of the core      {0.50 * (layered - mixed) / earth_mass / 1e6:6.2f} MJ/kg')
print(f"mean heat capacity    {state['C_avg']:6.0f} J/kg/K")
print(f"warming, accretion    {state['Delta_T_accretion']:6.0f} K")
print(f"warming, core         {state['Delta_T_differentiation']:6.0f} K")
print(f"surface               {state['T_surf_accr']:6.0f} K")
print(f"core-mantle boundary  {state['T_cmb']:6.0f} K")
```

## Step 2: run it

```console
python accretion_start.py
```

The solve takes less than 1 minute. The script prints:

```text
mixed planet           36.06 MJ/kg
layered planet         38.12 MJ/kg
heat of accretion       1.44 MJ/kg
heat of the core        1.03 MJ/kg
mean heat capacity       994 J/kg/K
warming, accretion      1451 K
warming, core           1033 K
surface                 2762 K
core-mantle boundary    4127 K
```

A warning says that no `nabla_ad_func` was given. The adiabat then uses a constant Grüneisen parameter, a number that ties the temperature of a compressed solid to its density.

## Step 3: read the result

- The planet keeps 4 % of the energy of accretion and 50 % of the energy of core formation. These 2 shares are the arguments `f_accretion` and `f_differentiation`.
- The surface temperature is the 278 K from star light plus the 2 warmings.
- The core-mantle boundary is hotter than the surface, because the temperature follows an adiabat inward.

## Step 4: change the planet

- Set `planet_mass=2 * earth_mass`. The energy per kilogram grows as the mass to the power 2/3, so both warmings grow by a factor of 1.59.
- Pass `f_accretion=0.08` to `initial_thermal_state`. The warming of accretion doubles and that of the core stays.
- Pass `cp_iron_func` and `cp_silicate_func`, 2 functions of the pressure (Pa) and the temperature (K) that return a heat capacity (J/kg/K). The state then takes the heat capacity at its final temperature.

## Step 5: count the heat of melting

A constant heat capacity leaves out the heat that melts the rock and the iron. The rock starts to melt at the solidus and is fully molten at the liquidus. This script sets the solidus to 0.8 of the liquidus. Save this script as `accretion_melting.py`:

```python
import numpy as np
from zalmoxis.config import load_material_dictionaries
from zalmoxis.constants import earth_mass
from zalmoxis.energetics import isobaric_heat_curve, retained_heat, warmed_temperature
from zalmoxis.melting_curves import paleos_liquidus

tables = load_material_dictionaries()
rock = tables['PALEOS-2phase:MgSiO3']


def solidus(pressure):
    return 0.8 * float(paleos_liquidus(pressure))


curve = isobaric_heat_curve(
    tables['PALEOS:iron']['eos_file'],
    rock['solid_mantle']['eos_file'],
    rock['melted_mantle']['eos_file'],
    solidus,
    paleos_liquidus,
    core_mass_fraction=0.32,
)
for mass in (0.5, 1.0, 3.0):
    heat = sum(retained_heat(mass * earth_mass, 0.32))
    surface = warmed_temperature(278.0, heat, curve)
    melt = np.interp(surface, [solidus(1e5), paleos_liquidus(1e5)], [0, 1])
    print(f'{mass:.1f} Earth masses {heat / 1e6:5.2f} MJ/kg {surface:5.0f} K, melt {melt:.2f}')
```

Run it with `python accretion_melting.py`. It reads the 3 tables and prints within 1 minute:

```text
0.5 Earth masses  1.56 MJ/kg  1623 K, melt 0.43
1.0 Earth masses  2.47 MJ/kg  1897 K, melt 1.00
3.0 Earth masses  5.14 MJ/kg  3337 K, melt 1.00
```

The melt fraction is that of the rock at the surface pressure of 1 bar. Deeper rock melts at a higher temperature, so at depth only part of the rock is molten. PROTEUS finds 19 % of the mantle molten for the planet of 1 Earth mass. The surface of this planet is 865 K colder than in step 2. The heat of melting is one reason. The other is that the heat capacity in the tables grows with temperature.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
