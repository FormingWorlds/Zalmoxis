# At which depth does hydrogen leave the melt?

Follow a parcel of silicate melt upwards and find where a single fluid first separates into two.
Use 3% molecular hydrogen by mass and a prescribed temperature and pressure profile.
To locate the crossing without a hydrostatic solve, prescribe both quantities as functions of depth.

## Calculate the boundary along the profile

Use the [Zalmoxis environment](firstrun.md).
Save the following script as `hydrogen_boundary.py` and run `python hydrogen_boundary.py`.
It needs no equation of state tables.

At the surface, the pressure is 1 GPa and the temperature is 3000 K.
Each kilometre down adds 0.04 GPa and 2 K.
The boundary function takes pressure in GPa, while the density weight takes Pa.

```python
from scipy.optimize import brentq
from zalmoxis.binodal import (
    gupta2025_boundary_temperature,
    h2_silicate_binodal_temperature,
    h2_silicate_weight,
)


def difference(depth):
    """Return local temperature minus boundary temperature in K at depth in km."""
    pressure = 1 + 0.04 * depth
    temperature = 3000 + 2 * depth
    return temperature - h2_silicate_binodal_temperature(0.03, pressure)


for depth in (0, 100, 200):
    pressure = 1 + 0.04 * depth
    temperature = 3000 + 2 * depth
    weight = h2_silicate_weight(pressure * 1e9, temperature, 0.03, 0.97)
    print(f'{depth} km, {difference(depth):+.1f} K, weight {weight:.4f}')

print(f'Boundary at {brentq(difference, 0, 200):.1f} km')
print(f'Water mixture at 10 GPa, {gupta2025_boundary_temperature(0.6, 10):.1f} K')
print(f'Rogers at 1 GPa, {h2_silicate_binodal_temperature(0.03, 1, "rogers2025"):.1f} K')
```

The calculation gives the following values.

```text
0 km, -457.6 K, weight 0.0001
100 km, +149.2 K, weight 0.9518
200 km, +756.0 K, weight 1.0000
Boundary at 75.4 km
Water mixture at 10 GPa, 2003.5 K
Rogers at 1 GPa, 4081.7 K
```

## Interpret the change in sign

At 200 km depth, the temperature exceeds the boundary and the hydrogen weight is close to one.
As the parcel rises, the temperature falls and the separation temperature rises.
At the crossing, 75.4 km below the surface, the weight is one half.
At the surface, the temperature lies below the boundary.

The weight only controls the contribution to density.
Use the [dissolved hydrogen tutorial](dissolved_hydrogen.md) for a mantle with a prescribed dissolved mass, and the [magma ocean tutorial](hydrogen_saturation.md) to calculate that mass.

## Compare compositions and laws

The water example takes a mole fraction, unlike the silicate example.
For silicate, compare the last line with the surface value from the loop.
At the same pressure and mass fraction, the two fits give different temperatures.
In the comparison law, each silicate formula unit counts once.
The default counts its two oxides separately.
See [how the phase boundaries work](../Explanations/binodal.md) and [the comparison with simulations](../Validation/miscibility.md).

To examine another fit with the same Gibbs energy, add its energy parameters in J/mol, temperature scale in K and silicate unit count to `_SILICATE` in `binodal.py`.
Specify its pressure range and behaviour beyond that range in `h2_silicate_binodal_temperature`.
Check its composition scale and compare both coexisting fluids with a separate convex hull calculation.
The current solver assumes a single critical maximum at a hydrogen mole fraction above one half and a pressure scale of 35 GPa.
