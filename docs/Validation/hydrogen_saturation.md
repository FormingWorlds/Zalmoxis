# Hydrogen shared between melt and gas

## What this page checks

Zalmoxis can calculate how much hydrogen dissolves in the molten mantle of a planet and how much stays in the gas above.
The page [Hydrogen shared between melt and gas](../Explanations/hydrogen_saturation.md) explains the model.
Here we run the code on cases with a known answer from another source: a construction of the same law, published simulations, a second code or a second integration.
A fault in this part gives a wrong radius for a planet with a magma ocean, and a wrong mass of gas that can escape from it.
Each case states the test, the source of the right answer and how to read its plot.
Several cases also run a wrong law, which must miss the limit.

## Both fluids from the Gibbs energy

**Why this check exists.** A solver can stop at the point where the energy curve bends, and not where the 2 fluids are in equilibrium.
The melt would then hold too much hydrogen.

**What it tests.** We calculate the H$_2$ mole fraction in the melt and in the fluid at 6 pressures and temperatures.
Both must agree with a separate construction to $2\times10^{-5}$.
The critical temperature at 2 GPa must be the published 3500 K to 50 K.

**How we know the right answer.** The lower convex hull of the energy curve is the lowest energy that a mixture can reach.
Its straight part ends at the 2 fluids.
We build it from 100,001 samples of Eq. 8 of Gilmore & Stixrude (2026)[^cite-gilmore2026].
This case tests the equation alone, also at 1.65 GPa.
For a planet, the code replaces it below 2 GPa by [another rule](../Explanations/hydrogen_saturation.md#why-does-pressure-count-differently-below-2-gpa).

**Why it matters.** The dissolved mass of every planet on this page follows from the composition of the melt.

![Hydrogen mole fraction in melt and fluid against temperature at three pressures](../assets/validation/hydrogen_saturation_fluids.svg#only-light){ width="90%" }
![Hydrogen mole fraction in melt and fluid against temperature at three pressures](../assets/validation/hydrogen_saturation_fluids_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The horizontal axis gives the H$_2$ mole fraction and the vertical axis the temperature.
Each line is one pressure: its left side is the melt and its right side the fluid.
They meet at the critical temperature.
The circles are the ends of the hull at 6 states: one at 5 GPa, one at 1.65 GPa and 4 at pressures between the lines.
A circle at 2.05 GPa therefore lies on the line for 2 GPa, and one at 3 GPa lies below it.
The tolerance is far smaller than the symbols.

??? info "Test details"
    - Reference: Gilmore & Stixrude (2026), Eq. 8, and the critical temperature on p. 61.
    - Tolerance: $2\times10^{-5}$ in mole fraction, 50 K. The point of zero curvature misses the melt by more than 0.05, and a pressure term of the other sign gives 3912 K.
    - Test id: `tests/test_hydrogen_saturation.py::test_both_fluids_lie_on_the_lower_hull`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_saturation.py::test_both_fluids_lie_on_the_lower_hull`

## Compositions in the simulations

**Why this check exists.** A law can fit the temperature of the boundary and still give wrong compositions.

**What it tests.** We compare the H$_2$ content of melt and fluid in 4 simulations.
Zalmoxis uses the full model here, with its rule below 2 GPa and its extension above 3489 K for the state at 1.65 GPa and 3500 K.
Each content should lie within the stated error of 0.05 in mole fraction.
We also check 2 simulations of Young et al. (2025)[^cite-young2025] with 4.3% H$_2$: one fluid at 4000 K and 3.5 GPa, and melt with fluid at 3000 K and 2.5 GPa.

**How we know the right answer.** Extended Data Table 1 of Gilmore & Stixrude (2026) lists both fluids.
The simulations follow the motion of the atoms and need no Gibbs energy.

**Why it matters.** The misfit of the law sets the [range of the dissolved share](../Explanations/hydrogen_saturation.md#how-large-is-the-dissolved-share).

![Hydrogen content of melt and fluid in four simulations and in Zalmoxis](../assets/validation/hydrogen_saturation_simulations.svg#only-light){ width="90%" }
![Hydrogen content of melt and fluid in four simulations and in Zalmoxis](../assets/validation/hydrogen_saturation_simulations_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Each position is one simulation, with its pressure above its temperature.
The points with bars are the simulated contents with their error.
The crosses are Zalmoxis.
A cross at the height of a bar passes.

**Known limit.** The law agrees with 3 of the 8 compositions.
The other 5 are listed as expected failures, and a second test holds our values so that the misfit cannot grow unseen.

| Pressure (GPa) | Temperature (K) | Phase | Simulation, H$_2$ (mass %) | Range of the simulation | Zalmoxis | Agrees |
|---:|---:|---|---:|---:|---:|---|
| 1.65 | 3500 | melt | 3.28 | 2.69 to 3.98 | 2.67 | no |
| 1.65 | 3500 | fluid | 5.17 | 4.27 to 6.30 | 9.36 | no |
| 2.05 | 3000 | melt | 1.05 | 0.75 to 1.38 | 1.19 | yes |
| 2.05 | 3000 | fluid | 35.15 | 22.92 to 67.47 | 79.41 | no |
| 5.14 | 3000 | melt | 5.40 | 4.45 to 6.58 | 2.59 | no |
| 5.14 | 3000 | fluid | 8.80 | 7.11 to 11.07 | 39.12 | no |
| 9.58 | 2500 | melt | 1.82 | 1.43 to 2.27 | 2.08 | yes |
| 9.58 | 2500 | fluid | 62.02 | 33.45 to 100.00 | 49.62 | yes |

Young et al. (2025) find at most 1% H$_2$ in the melt at 3000 K and 2.5 GPa, while Zalmoxis gives 1.30%.
This is also an expected failure.

??? info "Test details"
    - Reference: Gilmore & Stixrude (2026), Extended Data Table 1, in `tests/validation/data/gilmore2026_phase.csv`; Young et al. (2025).
    - Tolerance: 0.05 in mole fraction. Our values at the 5 misses hold to 0.01 mass per cent, and 1.30% to 0.02. One silicate unit per MgSiO$_3$ loses both melts that agree.
    - Test id: `tests/test_hydrogen_saturation.py::test_composition_of_the_simulations`
    - Test id: `tests/test_hydrogen_saturation.py::test_signed_errors_against_the_simulations`
    - Test id: `tests/test_hydrogen_saturation.py::test_phases_of_young2025`
    - Test id: `tests/test_hydrogen_saturation.py::test_melt_of_young2025_holds_at_most_one_per_cent`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_saturation.py -k "test_composition_of_the_simulations or test_signed_errors_against_the_simulations or test_phases_of_young2025 or test_melt_of_young2025_holds_at_most_one_per_cent"`

## The same melt in CALLIOPE

**Why this check exists.** PROTEUS can take its gas from CALLIOPE and its structure from Zalmoxis.
If their melts differed, hydrogen would appear or vanish between the 2 codes.

**What it tests.** We compare 200 states from 0.05 to 9 GPa and 1800 to 5000 K, each with 2 values of the parameter $A$.
Both codes must find the same number of fluids and the same mole fraction to $10^{-9}$.
The mass of H$_2$ per mass of dry melt must agree to $10^{-4}$.

**How we know the right answer.** The module `h2_melt` of CALLIOPE 26.12.28 solves the same equations with other code.
Its values are stored in this repository.
A fault in an equation that both codes share stays unseen.

**Why it matters.** Below 2 GPa this rule sets the hydrogen content of every small planet.

![Hydrogen content of the melt against pressure at five temperatures in Zalmoxis and CALLIOPE](../assets/validation/hydrogen_saturation_calliope.svg#only-light){ width="90%" }
![Hydrogen content of the melt against pressure at five temperatures in Zalmoxis and CALLIOPE](../assets/validation/hydrogen_saturation_calliope_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Both axes are logarithmic: pressure in GPa, and H$_2$ in the melt in per cent by mass.
Each line is Zalmoxis at one temperature, and the circles are CALLIOPE.
The circles must lie on the lines.
A line ends where melt and hydrogen become one fluid.
The slope changes at 2 GPa, where the rule changes.

??? info "Test details"
    - Reference: CALLIOPE 26.12.28, `calliope.h2_melt`, in `tests/validation/data/calliope_h2_melt.csv`.
    - Tolerance: $10^{-9}$ in mole fraction and $10^{-4}$ in mass; the molar masses of the codes differ by $3\times10^{-5}$. Another $A$ on one side gives -6.5% at 3000 K and 0.5 GPa.
    - Test id: `tests/test_hydrogen_saturation.py::test_melt_equals_calliope`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_saturation.py::test_melt_equals_calliope`

## The liquidus with hydrogen

**Why this check exists.** MgSiO$_3$ counts as 2 units in the law, but melts as one formula unit.
A code that counts one unit only halves the effect of hydrogen on melting.

**What it tests.** We compare the ratio of the liquidus with hydrogen to the dry one at 1.52 and 3.44% H$_2$.
At 3.44% the ratio must agree to 0.02.

**How we know the right answer.** Marcum et al. (2026)[^cite-marcum2026] draw the 3 curves in Fig. 7.
We read them from the pixels in 2 separate ways, which agree within their errors.

**Why it matters.** At 5 Earth masses and 3000 K the lower liquidus raises the dissolved share from 20 to 36%.

![Ratio of the liquidus with hydrogen to the dry liquidus against pressure](../assets/validation/hydrogen_saturation_liquidus.svg#only-light){ width="90%" }
![Ratio of the liquidus with hydrogen to the dry liquidus against pressure](../assets/validation/hydrogen_saturation_liquidus_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The horizontal axis gives pressure and the vertical axis the ratio of the 2 temperatures.
Circles are the published curves with the limit of 0.02 as a bar.
Crosses on a line are Zalmoxis.
For 3.44% H$_2$ the crosses lie inside the bars.

**Known limit.** At 1.52% H$_2$ our ratio is 0.94 and the published one 0.87.
The paper uses a separate fit near this curve and does not print its numbers, so we could not find the cause.
The case is an expected failure, and a second test holds the difference at 0.07.

??? info "Test details"
    - Reference: Marcum et al. (2026), Eqs. 17 and 18 and Fig. 7. Both reads are in `tests/validation/data/marcum2026_fig7.csv`.
    - Tolerance: 0.02 in the ratio; the difference at 1.52% is 0.07 to 0.01. The activity of one unit alone misses the ratio at 3.44% by more than 0.06.
    - Test id: `tests/test_hydrogen_saturation.py::test_liquidus_with_3_44_per_cent_hydrogen`
    - Test id: `tests/test_hydrogen_saturation.py::test_signed_error_of_the_liquidus_with_1_52_per_cent_hydrogen`
    - Test id: `tests/test_hydrogen_saturation.py::test_liquidus_with_1_52_per_cent_hydrogen`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_saturation.py -k "test_liquidus_with_3_44_per_cent_hydrogen or test_signed_error_of_the_liquidus_with_1_52_per_cent_hydrogen or test_liquidus_with_1_52_per_cent_hydrogen"`

## A second integration of 6 planets

**Why this check exists.** The hydrogen of melt and gas must add up to the given mass while both change with the pressure at the base of the gas.
A wrong mass balance still gives a smooth, plausible planet.

**What it tests.** We solve planets of 1, 5 and 10 Earth masses with a base at 3000 or 3400 K.
The radius of the base must agree to 1 km and the dissolved share to 0.002.
A second test compares the interior alone with an integration that uses no code of Zalmoxis, also to 1 km.

**How we know the right answer.** The second integration has its own mesh and its own search for the base pressure.
We refined its steps and extrapolated to an infinite number.
It reads the same tables, so a fault in a table stays unseen.

**Why it matters.** The dissolved share decides how much hydrogen can escape and how large the planet looks.

![Dissolved share of hydrogen against planet mass at two temperatures](../assets/validation/hydrogen_planet_share.svg#only-light){ width="90%" }
![Dissolved share of hydrogen against planet mass at two temperatures](../assets/validation/hydrogen_planet_share_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The horizontal axis gives the planet mass and the vertical axis the dissolved part of all H$_2$.
The lines are Zalmoxis and the circles the second integration.
Black is a base at 3000 K in the light view, and red one at 3400 K.
The circles must lie on the lines, and the limit is smaller than the symbols.
The lines use a mesh of 64 cells, and the test 256.

??? info "Test details"
    - Reference: `tests/validation/data/hydrogen_planets.csv`, and `own_planet` in `tests/_dissolved_planet.py` for the interior.
    - Tolerance: 1 km, 0.002 in the share, 0.2% in the base pressure; 0.1% in the central pressure of the interior. At 5 Earth masses and 3000 K the wrong laws change the share by -0.130 (one silicate unit per MgSiO$_3$), +0.117 (all silicate molten), -0.164 (dry liquidus) and +0.006 (H$_2$ per mass of dry melt).
    - Test id: `tests/test_hydrogen_planet.py::test_planets_meet_the_second_integration`
    - Test id: `tests/test_hydrogen_planet.py::test_interior_meets_an_integration_without_zalmoxis`
    - Test id: `tests/test_hydrogen_planet.py::test_faults_that_the_second_integration_sees`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_planet.py -k "test_planets_meet_the_second_integration or test_interior_meets_an_integration_without_zalmoxis or test_faults_that_the_second_integration_sees"`

## The gas mass of 2 published planets

**Why this check exists.** The gas of a sub-Neptune is thick, and its gravity falls with height.
A formula for a thin layer gives too little gas.

**What it tests.** We put a gas of pure H$_2$ on 2 planets of 6 Earth masses with a published pressure, temperature and radius at its base.
The gas mass must agree with the paper to 15%.

**How we know the right answer.** Marcum et al. (2026), Section 4.3, give 0.60 and 2.50% of the planet mass.
Their gas holds some silicate near its base, while ours is pure H$_2$, which is one reason for the wide limit.

**Why it matters.** The pressure at the base, and with it the dissolved hydrogen, follows from the weight of the gas.

![Mass of the gas below each radius for two planets, with the published totals](../assets/validation/hydrogen_planet_gas_mass.svg#only-light){ width="90%" }
![Mass of the gas below each radius for two planets, with the published totals](../assets/validation/hydrogen_planet_gas_mass_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The lines show the gas mass between the base and each radius.
They end at the level of 10 bar.
The points at the right are the published masses, with 15% as a bar.
The line of the same colour must end within the bar.
The crosses show the thin layer, which must miss.

??? info "Test details"
    - Reference: Marcum et al. (2026), Section 4.3: bases at 1 GPa and 3746 K, and at 5 GPa and 3204 K.
    - Tolerance: 15%. Zalmoxis gives 0.66 and 2.79%, the thin layer 0.44 and 1.61%.
    - Test id: `tests/test_hydrogen_planet.py::test_gas_mass_of_marcum2026`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_planet.py::test_gas_mass_of_marcum2026`

## The share through the critical temperature

**Why this check exists.** At 3489 K the law changes from 2 fluids to one at 2 GPa.
A code that dissolved all hydrogen above this temperature would make the share jump.

**What it tests.** We solve planets of 1, 5 and 10 Earth masses at 3488 K, at the critical temperature and at 3490 K, with the liquidus of dry silicate.
The dissolved shares must differ by less than 0.005.
Only the 2 hotter planets may carry the mark for an extension of the model.

**How we know the right answer.** A real mixture has no jump here, since the base of these planets lies below 2 GPa.
The temperature itself must be the published 3500 K to 50 K.
The shares check continuity only: any smooth rule would pass. The simulation at 1.65 GPa and 3500 K [disagrees with ours](#compositions-in-the-simulations).

**Why it matters.** A cooling planet passes this temperature, and a jump would release or absorb gas at once.

![Dissolved share of hydrogen against the temperature of the base for three planet masses](../assets/validation/hydrogen_planet_critical.svg#only-light){ width="90%" }
![Dissolved share of hydrogen against the temperature of the base for three planet masses](../assets/validation/hydrogen_planet_critical_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The horizontal axis gives the temperature of the base and the vertical axis the dissolved part of all H$_2$.
The dotted line marks 3489 K.
Each line must cross it without a step.
To the right of it the values are an extension.
The lines use a mesh of 64 cells and the dry liquidus: at 5 Earth masses and 3300 K they give 0.68, and the default model gives 0.70.

??? info "Test details"
    - Reference: Gilmore & Stixrude (2026) for the critical temperature, 3500 K at 2 GPa. The rest is continuity (self-consistency).
    - Tolerance: 50 K in the critical temperature and 0.005 in the share. Full mixing would raise it by at least 0.09.
    - Test id: `tests/test_hydrogen_planet.py::test_share_is_continuous_at_the_critical_temperature`
    - Test id: `tests/test_hydrogen_saturation.py::test_two_fluids_become_one_at_the_critical_temperature`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_planet.py tests/test_hydrogen_saturation.py -k "test_share_is_continuous_at_the_critical_temperature or test_two_fluids_become_one_at_the_critical_temperature"`

## Cases without a plot

These cases compare numbers far below the width of a line, or a refusal of the code, so a plot would show nothing.

| Case | Right answer | Limit | Test |
|---|---|---|---|
| 0.03 kg H$_2$ and 0.97 kg melt at 3000 K, 2 and 0.5 GPa | mass balance of the 2 fluids | $10^{-8}$ kg | `test_hydrogen_saturation.py::test_masses_of_three_per_cent_hydrogen` |
| Planet of 3 uniform layers, 1, 5 and 10 Earth masses | closed-form solution | 0.1 km, $10^{-3}$ in the base pressure, $10^{-6}$ in the share | `test_hydrogen_planet.py::test_uniform_layers_meet_the_closed_form` |
| 1 Earth mass at 3400 K with H$_2$ as 20% of the mass outside the core, where more gas means less pressure at the base | joint solution of both mass balances | $10^{-6}$ in pressure and share | `test_hydrogen_planet.py::test_heavy_gas_beyond_the_highest_base_pressure` |
| Density of melt with H$_2$ | the mixing rule of the structure solver | $10^{-6}$ | `test_hydrogen_planet.py::test_dissolved_hydrogen_has_the_density_of_the_structure_solver` |
| Melt below the base | it can hold more H$_2$ than it has | every molten cell | `test_hydrogen_planet.py::test_deeper_melt_could_hold_more_hydrogen` |
| Base in the one-fluid region | status `one_fluid`, no share | exact | `test_hydrogen_planet.py::test_planet_without_two_fluids_gets_no_share` |
| A second inventory of hydrogen | `ValueError` before the solve | exact | `test_hydrogen_planet.py::test_global_miscibility_may_not_place_the_same_hydrogen` |

[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026. [SciX](https://scixplorer.org/abs/2026Natur.650...60G/abstract).
[^cite-marcum2026]: S. P. Marcum, L. Stixrude, E. D. Young, *[An equation of state for supercritical silicate-hydrogen mixtures at sub-Neptune interior conditions](https://doi.org/10.48550/arXiv.2608.27401)*, arXiv:2608.27401, 2026.
[^cite-young2025]: E. D. Young, A. Werlen, S. P. Marcum, L. Stixrude, C. P. Dullemond, *[Differentiation, the exception not the rule: evidence for full miscibility in sub-Neptune interiors](https://doi.org/10.48550/arXiv.2507.00947)*, arXiv:2507.00947, 2025.
