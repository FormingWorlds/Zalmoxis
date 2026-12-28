# Hydrogen shared between melt and gas

How much of its hydrogen can a planet hide in its magma ocean?

Molten silicate dissolves hydrogen, and more of it at higher pressure and temperature.
On a planet of 1 Earth mass with 3% hydrogen outside the core, about a tenth dissolves.
On a planet of 10 Earth masses most of it does.
The simulations behind these numbers leave a wide range, which the [table below](#how-large-is-the-dissolved-share) states.

Zalmoxis has 2 Python modules for this question.
[`hydrogen_saturation`](../Reference/api/zalmoxis.hydrogen_saturation.md) describes melt and fluid at one pressure and temperature.
[`hydrogen_planet`](../Reference/api/zalmoxis.hydrogen_planet.md) applies it to a planet with a fixed mass of hydrogen.
No configuration key selects them, and the [solver loop](process_flow.md) does not call them.

## What does saturated melt contain?

Melt is saturated when it touches a fluid rich in hydrogen and neither of them changes.
Both substances then have the same chemical potential in melt and fluid.
A straight line that touches the Gibbs energy at 2 compositions gives this state.
[When hydrogen mixes with silicate or water](binodal.md#how-does-the-code-find-the-silicate-boundary) shows the energy and its parameters, from Gilmore & Stixrude (2026)[^cite-gilmore2026].

The hydrogen-poor contact point is the melt, and the hydrogen-rich one is the fluid.
At 3000 K and 2 GPa the melt holds 1.2% H$_2$ by mass and the fluid 79.8%.
The rest of the fluid is evaporated silicate, so the gas above a magma ocean is not pure hydrogen.

**Where this is checked.** [Both fluids from the Gibbs energy](../Validation/hydrogen_saturation.md#both-fluids-from-the-gibbs-energy) and [compositions in simulations](../Validation/hydrogen_saturation.md#compositions-in-the-simulations).

## Why does pressure count differently below 2 GPa?

The simulations start near 1.4 GPa, but the gas of a small planet has a lower pressure at its base.
Below 2 GPa the code therefore starts from the melt at 2 GPa and lets the gas carry the pressure.

Let $P$ be the pressure, $P_0=2$ GPa, $T$ the temperature and $R$ the gas constant.
The fugacity $f$ is the pressure that an ideal gas needs for the same chemical potential as the real gas.
The molar volume of dissolved H$_2$, $V=1.06\times10^{-5}$ m$^3$/mol, comes from Hirschmann et al. (2012)[^cite-hirschmann2012].
The activity of the gas relative to 2 GPa is

$$
r=\frac{f(P,T)}{f(P_0,T)}\,\exp\!\left[\frac{V(P_0-P)}{RT}\right].
$$

The fugacity is a fit to the equation of state of Chabrier & Debras (2021)[^cite-chabrier2021] from 1400 to 5000 K and from 0.005 to 3.2 GPa.
The code also uses it at lower temperatures and pressures, and `coexisting_fluids` accepts temperatures above 5000 K.
The melt gets the hydrogen activity

$$
a=\frac{r}{1+r\,(1/a_\mathrm{max}-1)},
$$

where $a_\mathrm{max}$ is the activity in the melt at 2 GPa.
Little hydrogen then dissolves in proportion to $r$, and at 2 GPa the content joins the value of the simulations.
The module `h2_melt` of [CALLIOPE](https://github.com/FormingWorlds/CALLIOPE) uses the same rule.

**Where this is checked.** [The same melt in CALLIOPE](../Validation/hydrogen_saturation.md#the-same-melt-in-calliope).

## What happens at 3489 K?

This is the critical temperature at 2 GPa.
Below it, a melt and a fluid rich in hydrogen can exist side by side at this pressure.
Both are present if the hydrogen content of the whole lies between the contents of the two.
At and above 3489 K melt and hydrogen mix in every proportion, so there is no surface between a mantle and a gas.
The critical temperature falls with pressure: it is 3172 K at 5 GPa and 2643 K at 10 GPa.

| Base of the gas | Below the critical temperature | At or above the critical temperature |
|---|---|---|
| 2 GPa or more | melt and fluid, from the simulations | one fluid: status `one_fluid`, no dissolved share |
| below 2 GPa | melt and fluid, from the rule above | melt and fluid by an extension, with a warning |

The number 3489 K is a property of the law and not a measurement.
The paper gives 3500 K, and its simulations give the curve to about 5%.

The extension below 2 GPa keeps the rule and takes $a_\mathrm{max}$ at the mole fraction where the logarithm of the activity rises most slowly.
This choice makes the content continuous at 3489 K.
One simulation with two fluids lies in this range, at 1.65 GPa and 3500 K, and it disagrees: melt and fluid hold 3.3% and 5.2% H$_2$ there, and the code gives 2.7% and 9.4%.
Four hotter simulations at 1.41 to 1.89 GPa show one fluid, as the code does.
Below 1.4 GPa no simulation tests the extension.
The code marks such a result with `extended = True` and logs a warning.
It takes the critical composition, 9.4% H$_2$ by mass, for the fluid, which is an assumption.
Melt that would hold more than this also counts as one fluid.

**Where this is checked.** [The share through the critical temperature](../Validation/hydrogen_saturation.md#the-share-through-the-critical-temperature).

## How does a planet find its balance?

The masses of the planet, of its iron core and of all its hydrogen are given.
The unknown is the mass of the gas.

For each trial mass, the code searches the pressure $P_\mathrm{b}$ at the base that carries this gas.
The pressure sets how much hydrogen dissolves in the melt.
The code adds gas until the hydrogen of melt and gas together equals the given mass.

A trial consists of 2 hydrostatic structures that meet at the base:

- **The interior.** Iron and MgSiO$_3$ follow their adiabats down from the temperature of the base, with the density of the [PALEOS tables](eos_physics.md). Dissolved H$_2$ adds its [volume](mixing.md#hydrogen-dissolved-in-the-mantle).
- **The gas.** It follows the adiabat of H$_2$ down to a lowest temperature, 1000 K by default, and ends at 10 bar. At each level it holds as much silicate as the law allows.

The melt is well mixed: it has the H$_2$ content of the base at every depth.
Crystals hold none.
Deeper melt could dissolve more than this, so no hydrogen leaves the melt below the surface.
If a temperature profile breaks this condition, the result has the status `second_interface`.
If the mantle is solid at the base of the gas, no melt touches the gas, and the status is `solid_interface`.

**Where this is checked.** [A second integration of 6 planets](../Validation/hydrogen_saturation.md#a-second-integration-of-6-planets) and [the gas mass of 2 published planets](../Validation/hydrogen_saturation.md#the-gas-mass-of-2-published-planets).

## Why does the code search by the mass of the gas?

The pressure at the base would be a poor unknown, because 2 planets with different gas can share it.
It first rises with the mass of the gas.
A heavy, hot gas is wide, however, and its outer part feels less gravity.
From some mass on, more gas means less pressure at the base.
At 1 Earth mass and 3400 K this happens where hydrogen makes up 19% of the mass outside the core.

The search starts with a thin gas and adds mass.
It ends at the first planet that holds the given hydrogen, or at the first gas mass where melt and gas become one fluid.
Beyond this limit a still heavier gas can press less on its base, and a planet with a surface can exist again.
The code does not look for it, since such a planet cannot grow from a thin gas without passing the limit.
The mass of the gas grows in steps of at most 5% of the planet.
A small planet can hold a largest mass of hydrogen between 2 of these steps, and very close to this mass the code can report `unbound_gas` although a planet exists.
With a temperature that changes with pressure, one fluid can also exist in a layer only.
The search then starts at 0.1% of the planet mass, so that the base meets the layer on its way down, but it can miss a thin one.

**Where this is checked.** The tests `test_heavy_gas_beyond_the_highest_base_pressure`, `test_first_planet_that_fits_is_found` and `test_hot_layer_with_one_fluid_ends_the_search` in `tests/test_hydrogen_planet.py`.

## How does hydrogen change melting?

Dissolved hydrogen dilutes the silicate and lowers the temperature at which it freezes.
More of the mantle then stays molten and can hold more hydrogen.

Let $a_\mathrm{s}$ be the activity of MgSiO$_3$ in the melt and $T_0$ the liquidus without hydrogen.
Marcum et al. (2026)[^cite-marcum2026], Eqs. 17 and 18, give the liquidus

$$
T_\mathrm{liq}=\frac{T_0}{1-\ln a_\mathrm{s}/7.5}.
$$

The number 7.5 is the melting entropy per formula unit, divided by $R$.
MgSiO$_3$ counts as MgO and SiO$_2$, so its activity is the square of that of one unit.
At 3000 K and 2 GPa, 1.2% H$_2$ lowers the liquidus by 8%.
The solidus is 0.8 times the liquidus by default, and the melt fraction rises linearly between them.

At 5 Earth masses and 3000 K, 63% of the mantle is molten and 36% of the hydrogen dissolves.
Without the lower liquidus only 20% would dissolve.

**Where this is checked.** [The liquidus with hydrogen](../Validation/hydrogen_saturation.md#the-liquidus-with-hydrogen).

## How large is the dissolved share?

The table gives the dissolved part of all H$_2$ for an iron core of 32.5% and 3% H$_2$ in the rest.

| Temperature of the base (K) | Mass (Earth masses) | Base (GPa) | Molten mantle (%) | Dissolved share (%) | Range of the share (%) |
|---:|---:|---:|---:|---:|---:|
| 3000 | 1 | 0.48 | 72 | 8 | 4 to 47 |
| 3000 | 5 | 3.82 | 63 | 36 | 20 to 82 |
| 3000 | 10 | 5.01 | 79 | 65 | 55 to 91 |
| 3400 | 1 | 0.39 | 100 | 14 | 10 to 65 |
| 3400 | 5 | 1.69 | 100 | 74 | 66 to 94 |
| 3400 | 10 | 1.83 | 100 | 88 | 81 to 97 |

The range is a test of sensitivity and no error bar, so the true value can lie outside it.
It is the smallest and largest result of 41 calculations: the published law and 40 changes of it.
The file [`hydrogen_share_ranges.csv`](https://github.com/FormingWorlds/Zalmoxis/blob/main/tests/validation/data/hydrogen_share_ranges.csv) lists the change and the 6 shares of each:

- The stated errors of the simulations: 5% in the temperature of the curve and 0.05 in the mole fraction of melt or fluid.
- The misfit between the law and the 4 simulated pairs of melt and fluid, each at its own pressure: 0.118 in the mole fraction of the melt (root mean square) and 0.133 in that of the fluid (mean, the law gives more). These values hold for the law alone, without the extension below 2 GPa. More hydrogen in the melt and less in the fluid, both together, give the upper end.
- 30 other sets of the 4 parameters that fit the simulated compositions no worse than the published set.
- The liquidus without hydrogen, or lowered as drawn by Marcum et al. (2026), Fig. 7.

**Where this is checked.** The central values have a [second integration](../Validation/hydrogen_saturation.md#a-second-integration-of-6-planets). The simulated compositions behind the range are [here](../Validation/hydrogen_saturation.md#compositions-in-the-simulations).

## Where does the model stop?

- **Pressure.** The simulations span 1.4 to 10.4 GPa. Above 10 GPa the code holds the law at its value at 10 GPa.
- **Temperature.** The base must have 100 to 5000 K, from the lower end of the law to the end of the fit of the fugacity. Another value stops the calculation with a `ValueError`.
- **Temperature as a function.** A function of pressure must be smooth on the scale of a cell. With a steep one, several planets can fit the same masses, and the result is one of them.
- **Composition.** The law describes H$_2$ and MgSiO$_3$. Iron, water and other gases are absent.
- **Density of the melt.** The table `PALEOS:MgSiO3` gives the density of the solid wherever dry silicate is solid, also where dissolved hydrogen keeps the mantle molten. With the density and the adiabat of the melt table in its place, the dissolved share of the 6 planets falls by 0.2 to 2.2 points and the radius of the base grows by 20 to 150 km.
- **Unbound gas.** A small, hot planet can lose its hold on the gas. If the gas reaches 20 times the radius of the base above 10 bar, the status is `unbound_gas` and no share is given. The same status marks a planet that would need more than 90% of the mass outside its core as gas.
- **One inventory.** The result places all hydrogen of the planet. A [volatile profile](mixing.md) that already holds volatiles, or that uses `global_miscibility`, stops the calculation with a `ValueError`, so that no hydrogen counts twice.

Read the status of a result first.
Only `saturated` and `undersaturated` come with a dissolved share.
The [tutorial](../Tutorials/hydrogen_saturation.md) shows how to use them.

[^cite-chabrier2021]: G. Chabrier, F. Debras, *[A new equation of state for dense hydrogen-helium mixtures. II. Taking into account hydrogen-helium interactions](https://doi.org/10.3847/1538-4357/abfc48)*, The Astrophysical Journal, 917, 4, 2021. [SciX](https://scixplorer.org/abs/2021ApJ...917....4C/abstract).
[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026. [SciX](https://scixplorer.org/abs/2026Natur.650...60G/abstract).
[^cite-hirschmann2012]: M. M. Hirschmann, A. C. Withers, P. Ardia, N. T. Foley, *[Solubility of molecular hydrogen in silicate melts and consequences for volatile evolution of terrestrial planets](https://doi.org/10.1016/j.epsl.2012.06.031)*, Earth and Planetary Science Letters, 345-348, 38-48, 2012. [SciX](https://scixplorer.org/abs/2012E%26PSL.345...38H/abstract).
[^cite-marcum2026]: S. P. Marcum, L. Stixrude, E. D. Young, *[An equation of state for supercritical silicate-hydrogen mixtures at sub-Neptune interior conditions](https://doi.org/10.48550/arXiv.2608.27401)*, arXiv:2608.27401, 2026.
