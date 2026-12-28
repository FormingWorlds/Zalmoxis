# Choose an iron fit for the core

This tutorial solves a planet of 1 Earth mass ($M_\oplus$) 4 times, each time with another `Vinet:` iron option in the core. You see how much the choice changes the radius, and you learn which option follows the experiments. [Vinet fits to compression experiments](../Explanations/eos_physics.md#vinet-fits-to-compression-experiments) explains the options.

You need a working Zalmoxis installation ([First run](firstrun.md), Step 1). The fits need no data tables.

## Step 1: write the script

Make a folder `scripts/` in the repository root and save this script as `scripts/iron_core.py`. It starts from `input/default.toml`, puts one of the 4 iron fits in the core and `Vinet:MgSiO3` in the mantle, and keeps the temperature constant, because these fits do not use it. `wall_timeout=float('inf')` removes the time limit of a solve.

```python
# scripts/iron_core.py
"""Solve a 1 M_E planet with each Vinet iron entry in the core."""
import os

from zalmoxis import get_zalmoxis_root
from zalmoxis.config import load_material_dictionaries, load_zalmoxis_config
from zalmoxis.eos_vinet import VINET_MATERIALS
from zalmoxis.solver import main

root = get_zalmoxis_root()
materials = load_material_dictionaries()

for key in ('iron_smith2018', 'iron', 'iron_whiteli', 'iron_liquid'):
    cfg = load_zalmoxis_config(os.path.join(root, 'input', 'default.toml'))
    cfg['layer_eos_config'].update(core=f'Vinet:{key}', mantle='Vinet:MgSiO3')
    cfg.update(temperature_mode='isothermal', surface_temperature=300)
    cfg.update(data_output_enabled=False, plotting_enabled=False, wall_timeout=float('inf'))
    res = main(cfg, materials, None, os.path.join(root, 'input'))
    print(VINET_MATERIALS[key]['description'])
    print(
        f"  Vinet:{key}: converged {res['converged']} ({res['accepted_on']}), "
        f"radius {res['radii'][-1] / 1e3:.0f} km, centre {max(res['pressure']) / 1e9:.0f} GPa "
        f"and {max(res['density']):.0f} kg/m^3"
    )
```

## Step 2: run it

From the repository root:

```console
python scripts/iron_core.py
```

The 4 solves take a few minutes. The script prints:

```text
hcp Fe isentrope (Smith+2018 Vinet fit), 12.5% density reduction (White+Li 2025)
  Vinet:iron_smith2018: converged True (strict), radius 6234 km, centre 364 GPa and 12411 kg/m^3
solid Fe (Boujibar+2020 Table 1), 12.5% density reduction (White+Li 2025)
  Vinet:iron: converged True (strict), radius 6227 km, centre 375 GPa and 12907 kg/m^3
Fe (White+Li 2025 script, dif_constR.m), 12.5% density reduction
  Vinet:iron_whiteli: converged True (strict), radius 6256 km, centre 343 GPa and 11770 kg/m^3
liquid Fe (Boujibar+2020 Table 1, after Fe-7Si of Wicks+2018)
  Vinet:iron_liquid: converged True (strict), radius 6170 km, centre 437 GPa and 14902 kg/m^3
```

**If a solve stops at its time limit.** Without the `wall_timeout` setting, a solve stops after 300 s and a second try after 600 s. A slow or busy computer can reach these limits. A warning that starts with `Wall-clock timeout` then appears. `converged` can still be `True`, because such a result can be accepted with a mass error of up to 7%. The word in brackets is then `timeout`, and the radius can be wrong: a mass error of 0.7% makes this planet about 15 km too large. Remove the limit and solve again.

A surface-stop warning can appear for a solve; [Check that a structure meets its surface pressure](surface_pressure.md) explains it. For `Vinet:iron_smith2018`, an independent integration gives the same radius within 3 km.

## Step 3: read the result

1. The 3 options with the density multiplier 0.875 give radii within 29 km of each other.
2. `Vinet:iron_liquid` gives the smallest planet. It has no multiplier, so here the "liquid" core is denser than the "solid" ones: at 365 GPa it is 11% denser than `Vinet:iron`, but 3% less dense than the same solid without the multiplier.
3. The centre at 364 GPa lies inside the range that Smith et al. (2018)[^cite-smith2018] measured, 58 GPa to 1.4 TPa. `Vinet:iron_smith2018` is therefore an interpolation of measured iron here, apart from the multiplier.

## Step 4: try a larger planet

Add `planet_mass=5 * 5.972e24` (in kg) to the first `cfg.update` call. Above 2 $M_\oplus$ also set `outer_solver='newton'`, `relative_tolerance=1e-9` and `absolute_tolerance=1e-10`, which the code recommends there. With `Vinet:iron_smith2018` the radius is 9844 km and the central pressure 1752 GPa. This is above the 1.4 TPa of the experiment, so the core density near the centre is an extrapolation.

[^cite-smith2018]: R. F. Smith, D. E. Fratanduono, D. G. Braun, T. S. Duffy, J. K. Wicks, P. M. Celliers, S. J. Ali, A. Fernandez-Pañella, R. G. Kraus, D. C. Swift, G. W. Collins, J. H. Eggert, *[Equation of state of iron under core conditions of large rocky exoplanets](https://doi.org/10.1038/s41550-018-0437-9)*, Nature Astronomy, 2, 452-458, 2018. [SciX](https://scixplorer.org/abs/2018NatAs...2..452S/abstract).
