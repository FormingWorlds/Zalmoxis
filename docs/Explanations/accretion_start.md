# The temperature of a planet after accretion

How hot is a rocky planet at the end of its growth? The falling material turns gravitational energy into heat, and a second part of the heat comes from the iron that sinks to form the core. The planet keeps a share of both, as in White & Li (2025)[^cite-white2025]. This heat first warms the rock and the iron and then melts them.

For a planet of 1 Earth mass with an Earth-like core and the default shares, the heat raises the surface from 278 K, the temperature from star light, to 1897 K. A PROTEUS run with `planet.temperature_mode = "accretion"` starts from this temperature. `zalmoxis.energetics` computes it in 3 steps:

1. `retained_heat` gives the heat that the planet keeps.
2. `isobaric_heat_curve` gives the heat that rock and iron need to reach each temperature.
3. `warmed_temperature` reads the temperature at which the 2 heats are equal.

## The 2 energies

The binding energy $U$ is the energy that a planet releases when it forms from material that starts far apart. For an enclosed mass $m$ at radius $r$, with the gravitational constant $G$, it is

$$U = \int \frac{G m}{r}\, \mathrm{d}m .$$

`incompressible_binding_energies` evaluates it for 2 planets of the same total mass $M$ and the same mass fraction of iron:

- **The mixed planet.** Iron and silicate are mixed everywhere. The planet is a uniform sphere, so $U_u = 3 G M^2 / (5 R_u)$ with its radius $R_u$.
- **The layered planet.** The iron is in the centre and the silicate around it. Its energy $U_d$ is larger, because the denser iron lies deeper.

The heat of accretion is a share of $U_u$. The heat of core formation is a share of the difference $U_d - U_u$.

**Both planets are incompressible**, as in White & Li (2025). Iron has 7758.75 kg/m$^3$ and MgSiO$_3$ 4164.59 kg/m$^3$ at every depth. These 2 densities are fitted to the energies that the paper published with its Fig. 1; its main text does not give them. A real planet is compressed, and its compression also releases energy. That energy is not heat of core formation: a planet without iron has none, however strongly it is compressed.

## From heat to temperature

The planet starts at $T_\mathrm{eq}$, the temperature that star light alone would give it. The retained heat raises its enthalpy, the heat content at constant pressure. With the retained shares $f_a$ (default 0.04) and $f_d$ (default 0.50), the surface temperature $T_\mathrm{surf}$ follows from

$$H(T_\mathrm{surf}) - H(T_\mathrm{eq}) = \frac{f_a\, U_u + f_d\, (U_d - U_u)}{M} , \qquad H(T) = x\, h_\mathrm{Fe}(T) + (1 - x)\, h_\mathrm{rock}(T) .$$

Here $x$ is the core mass fraction, and $h$ the enthalpy of each material in J/kg. The pressure is 1 bar. This is a choice: the material takes up the heat near the surface, and the compression at depth follows at constant entropy.

**The rock.** The PALEOS tables of Attia et al. (2026)[^cite-attia2026] give the enthalpy. Below the solidus it is that of the solid table, above the liquidus that of the liquid table. Between them it is the mixture of both, with a melt fraction that rises linearly with temperature. So the heat of melting, 0.77 MJ/kg at the liquidus of 1831 K, is part of the balance.

**The iron.** The enthalpy is the integral of $T\,\mathrm{d}s$, with the entropy $s$ of the PALEOS table. At constant pressure this equals the change of the enthalpy. The enthalpy column of the iron table does not keep this rule at the melting point: it rises by 1.45 MJ/kg there, and the integral by 0.50 MJ/kg.

**Worked example.** A planet of 1 Earth mass with $x$ = 0.32 and $T_\mathrm{eq}$ = 278 K keeps 1.44 MJ/kg of accretion and 1.03 MJ/kg of core formation. From 278 K to 1897 K the rock takes up 2.88 MJ/kg and the iron 1.60 MJ/kg. Their mean by mass is 2.47 MJ/kg. The surface is 66 K above the liquidus.

## With a constant heat capacity

`initial_thermal_state` follows the shorter method of White & Li (2025). PROTEUS does not use it. It divides the heat by a mean heat capacity $C$ and does not count the heat of melting:

$$T_\mathrm{surf} = T_\mathrm{eq} + \frac{f_a\, U_u + f_d\, (U_d - U_u)}{M\, C} , \qquad C = x\, C_\mathrm{Fe} + (1 - x)\, C_\mathrm{sil} .$$

It needs no table: with 450 and 1250 J kg$^{-1}$ K$^{-1}$ for iron and silicate, $C$ is 994 J kg$^{-1}$ K$^{-1}$, and the planet of the example starts at 2762 K. The function then follows an adiabat, the profile at constant entropy, down to the core-mantle boundary (CMB). The [tutorial](../Tutorials/accretion_start.md) computes both start temperatures.

A heat capacity can also come from tables, as a function of pressure and temperature. The code then solves for the temperature and the heat capacity together, so that $C$ times the warming is the retained heat.

## How this compares with White & Li (2025)

The energies equal those of Fig. 1 of White & Li (2025). The CMB temperatures do not equal those of their Fig. 2. Compare planets of the same mass, because the energy depends on the mass. A hot planet has a larger radius than a cold one of the same mass. So planets of the same radius can differ in mass and in energy.

2 choices move the temperatures:

- **The heat of melting.** The paper uses constant heat capacities, and its main text does not name the heat of melting. With this heat the start is colder. [The PROTEUS page on this start](https://proteus-framework.org/PROTEUS/Explanations/accretion_start.html) compares its starts with the paper.
- **The heat capacity.** The code with constant values gives one result with 994 J kg$^{-1}$ K$^{-1}$ and another with 706 J kg$^{-1}$ K$^{-1}$. The second is the mean that follows when the values of iron and silicate are exchanged. At 1 and 1.25 Earth radii the paper lies between the 2 results, and at 1.5 Earth radii and above it lies below both.

The main text of the paper does not give the numbers behind its adiabat of the mantle, so the rest of the difference is not explained.

## Limits

**What makes the temperature uncertain:**

- **The heat of the melts.** The PALEOS tables give molten rock and iron more heat than the [NIST-JANAF tables](https://janaf.nist.gov) of Chase (1998)[^cite-chase1998], for example 9 % more for rock and 16 % more for iron at 1900 K. With the JANAF heats, the planet of the example would start at 2082 K, 185 K hotter.
- **The pressure of the heating.** The balance takes 1 bar. Rock that takes up its heat at depth would start colder.
- **Not included:** the energy of compression, radioactive heat during growth, and heat lost between impacts. $f_a$ and $f_d$ stand for these losses.

**Inputs that the functions refuse:**

- **A start temperature $T_\mathrm{eq}$ out of range:** `ValueError` when it is not finite, not above 0 K, or above the end of the tables. `warmed_temperature` counts a value below 100 K, the start of the tables, as 100 K.
- **Shares and core mass fraction outside 0 to 1:** `ValueError`.
- **A mass that is not finite and positive:** `ValueError`.
- **A heat beyond the tables:** `warmed_temperature` raises `ValueError`. The liquid rock table ends at 5248 K at 1 bar.
- **A melting curve outside the tables:** `isobaric_heat_curve` raises `ValueError`.
- **`initial_thermal_state`, no balance:** `RuntimeError` when the heat capacity jumps at the balance, or falls too fast with temperature. With tables, the entropy of its profile falls where it crosses the melting curve, because the heat of melting is left out.

**Where this is checked.** [Binding energies of White and Li (2025)](../Validation/thermal_state.md#binding-energies-of-white-and-li-2025), [Heat of rock and iron at 1 bar](../Validation/thermal_state.md#heat-of-rock-and-iron-at-1-bar) and [Start temperature against planet mass](../Validation/thermal_state.md#start-temperature-against-planet-mass).

[^cite-chase1998]: M. W. Chase, *NIST-JANAF Thermochemical Tables, 4th edition*, Journal of Physical and Chemical Reference Data, Monograph 9, 1998.
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
