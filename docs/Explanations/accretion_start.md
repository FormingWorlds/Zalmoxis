# The temperature of a planet after accretion

How hot is a rocky planet at the end of its growth? The falling material turns gravitational energy into heat, and a second part of the heat comes from the iron that sinks to form the core. The planet keeps a share of both. Zalmoxis computes the start temperature from these 2 heats with `zalmoxis.energetics.initial_thermal_state`, after White & Li (2025)[^cite-white2025].

For a planet of 1 Earth mass with an Earth-like core, constant heat capacities and the default shares, the heat warms the planet by about 2500 K above the temperature from star light. PROTEUS uses this state with `planet.temperature_mode = "accretion"`.

## The 2 energies

The binding energy $U$ is the energy that a planet releases when it forms from material that starts far apart. For an enclosed mass $m$ at radius $r$, with the gravitational constant $G$, it is

$$U = \int \frac{G m}{r}\, \mathrm{d}m .$$

`incompressible_binding_energies` evaluates it for 2 planets of the same total mass $M$ and the same mass fraction of iron:

- **The mixed planet.** Iron and silicate are mixed everywhere. The planet is a uniform sphere, so $U_u = 3 G M^2 / (5 R_u)$ with its radius $R_u$.
- **The layered planet.** The iron is in the centre and the silicate around it. Its energy $U_d$ is larger, because the denser iron lies deeper.

The heat of accretion is a share of $U_u$. The heat of core formation is a share of the difference $U_d - U_u$.

**Both planets are incompressible**, as in White & Li (2025). Iron has 7758.75 kg/m$^3$ and MgSiO$_3$ 4164.59 kg/m$^3$ at every depth. These 2 densities are fitted to the energies that the paper published with its Fig. 1; its main text does not give them. A real planet is compressed, and its compression also releases energy. That energy is not heat of core formation: a planet without iron has none, however strongly it is compressed.

## From energy to temperature

The planet starts at $T_\mathrm{eq}$, the temperature that star light alone would give it. The retained heat warms it to the surface temperature

$$T_\mathrm{surf} = T_\mathrm{eq} + \frac{f_a\, U_u + f_d\, (U_d - U_u)}{M\, C} ,$$

with the retained shares $f_a$ (default 0.04) and $f_d$ (default 0.50) and the mean heat capacity $C$ in J kg$^{-1}$ K$^{-1}$. $C$ is the mean of the heat capacities of iron and of silicate, weighted by mass:

$$C = x\, C_\mathrm{Fe} + (1 - x)\, C_\mathrm{sil} ,$$

with $x$ the core mass fraction. An adiabat, the temperature profile at constant entropy, then leads from the surface down to the core-mantle boundary (CMB).

**The heat capacity belongs to the final temperature.** With tables, $C$ depends on the temperature that it helps to set. The code solves both together, so that $C$ times the warming is the retained heat. A heat capacity from a first guess of the temperature changed the CMB temperature by up to 32 % on 3 test planets of 1 to 1.5 Earth radii.

**Worked example.** The [tutorial](../Tutorials/accretion_start.md) solves 1 Earth mass with $x$ = 0.32 and $T_\mathrm{eq}$ = 278 K. Accretion gives 1.44 MJ/kg and core formation 1.03 MJ/kg. With 994 J kg$^{-1}$ K$^{-1}$ these are 1451 K and 1033 K, so the surface starts at 2762 K.

## How this compares with the paper

The energies equal those of Fig. 1 of White & Li (2025). The CMB temperatures do not equal those of their Fig. 2:

- **Compare planets of the same mass.** The energy depends on the mass. A hot planet has a larger radius than a cold one of the same mass, so planets of the same radius can differ in mass and in energy.
- **The heat capacity explains the gap only at 1 and 1.25 Earth radii.** There the paper lies between the code with 994 J kg$^{-1}$ K$^{-1}$ and the code with 706 J kg$^{-1}$ K$^{-1}$, the mean that follows when the values of iron and silicate are exchanged. At 1.5 Earth radii and above, the paper lies below both. The main text of the paper does not give the numbers behind the adiabat of the mantle, so the rest of the gap is not explained.

## Limits

- **$T_\mathrm{eq}$ not finite or not above 0 K:** `ValueError`.
- **Core mass fraction outside 0 to 1:** `ValueError`.
- **Negative or not finite retained heat:** `ValueError`.
- **No temperature balances the heat:** `RuntimeError`. This happens when the heat capacity jumps at the balance, or falls too fast with temperature.
- **Not included:** the energy of compression, radioactive heat during growth, and heat lost between impacts. $f_a$ and $f_d$ stand for these losses.
- **The heat of melting is not counted.** The heat capacity of a table leaves out the jump at the melting curve, and so does the slope of the adiabat. For a mantle that is partly molten, as at 1 Earth mass with the PALEOS tables, the entropy therefore falls along the profile where it crosses the melting curve.

**Where this is checked.** [Binding energies of White and Li (2025)](../Validation/thermal_state.md#binding-energies-of-white-and-li-2025) and [Start temperature against planet mass](../Validation/thermal_state.md#start-temperature-against-planet-mass).

[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
