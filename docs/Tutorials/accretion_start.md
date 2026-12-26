# The start temperature of an accreted planet

This tutorial computes how hot a planet of 1 Earth mass is after it has grown and formed its core. You solve the structure once, compute the 2 heats of the growth and read the start temperature. [The temperature of a planet after accretion](../Explanations/accretion_start.md) explains the method.

You need a working Zalmoxis environment ([First run](firstrun.md), Step 1). The analytic equation of state of this example reads no table.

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
- Pass `cp_iron_func` and `cp_silicate_func`, 2 functions of the pressure (Pa) and the temperature (K) that return a heat capacity (J/kg/K). The state then takes the heat capacity at its final temperature. PROTEUS passes functions that read the PALEOS tables.
