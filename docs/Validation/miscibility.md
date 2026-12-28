# Hydrogen miscibility

## What this page checks

The [phase boundaries](../Explanations/binodal.md) determine how strongly hydrogen contributes to the density of each layer.
A wrong boundary can change the radius that Zalmoxis supplies to PROTEUS.
We compare the code with published curves, a separate calculation of equilibrium and simulations of individual fluid mixtures.
Each case explains the test and its plot, with the numerical limits and command under **Test details**.

## The shape of the silicate boundary

**Why this check exists.** A curve can have the right maximum and still give a wrong temperature away from the maximum.

**What it tests.** We evaluate the comparison law at 1, 5 and 10 GPa.
The hydrogen mole fraction counts one unit per MgSiO$_3$ formula unit.
The temperatures must agree with the published curves to 15 K.

**How we know the right answer.** Rogers et al. (2025)[^cite-rogers2025] give numerical solutions as black curves in Fig. A1.
We read the paths in the figure and the positions of the lines in a raster image separately.

**Why it matters.** A temperature error near either end changes which layers retain a hydrogen contribution even when the peak agrees.

![Hydrogen and silicate separation temperature at three pressures](../assets/validation/hydrogen_silicate_figure.svg#only-light){ width="90%" }
![Hydrogen and silicate separation temperature at three pressures](../assets/validation/hydrogen_silicate_figure_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The horizontal axis gives hydrogen mole fraction and the vertical axis gives temperature in K.
Each line is a calculation at the pressure in the legend.
The circles mark the published numerical curve.
The test requires agreement to 15 K, less than the symbol size over most of the plot.

??? info "Test details"
    - Reference: Rogers et al. (2025), Eq. 7 and Fig. A1. The two reads are in `tests/validation/data/rogers2025_fig_a1.csv`.
    - Tolerance: 15 K at 132 points. The two reads differ by about 10.7 K.
    - Test id: `tests/test_hydrogen_silicate.py::test_hydrogen_silicate_figure`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_silicate.py::test_hydrogen_silicate_figure`

## Two ways to find the coexisting fluids

**Why this check exists.** A root solver can return the same composition twice because each fluid then has the same chemical potentials as itself.

**What it tests.** The code finds a hydrogen-poor and a hydrogen-rich composition for each of 6 pressure and temperature pairs per law.
We compare both compositions with a separate construction, which must give the same mole fractions to 0.002.
For the comparison law we also compare the curve with the fit in the appendix of Rogers et al. (2025), with a tolerance of 30 K.

**How we know the right answer.** The lowest attainable Gibbs energy at a fixed overall composition is the lower convex hull of the energy curve.
A straight segment between two points on this hull represents a mixture of those fluids.
We construct the hull from 20,001 samples using Eq. 8 of Gilmore & Stixrude (2026)[^cite-gilmore2026] and Eq. 7 of Rogers et al. (2025).
The appendix fit of Rogers et al. (2025), Eqs. A1 to A11, describes their own numerical solution.

**Why it matters.** This comparison tests the solution of each equation.
Both calculations share the same interaction parameters, so agreement alone cannot establish that the parameters describe a real melt.

![Differences between the calculated hydrogen mole fractions and the lower convex hull](../assets/validation/hydrogen_silicate_hull.svg#only-light){ width="90%" }
![Differences between the calculated hydrogen mole fractions and the lower convex hull](../assets/validation/hydrogen_silicate_hull_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The horizontal axis gives the mole fraction from the hull on each paper's composition scale.
The vertical axis gives the difference in thousandths of mole fraction.
Circles and crosses denote the two laws.
Both sets must lie between the dotted lines.

??? info "Test details"
    - Reference: Gilmore & Stixrude (2026), Eq. 8. Rogers et al. (2025), Eq. 7 and Eqs. A1 to A11.
    - Tolerance: 0.002 in mole fraction for each endpoint. A second assertion of 1e-4 holds the solver to the spacing of the hull samples. The separate comparison with the appendix fit allows 30 K between mole fractions 0.03 and 0.99.
    - Test id: `tests/test_hydrogen_silicate.py::test_hydrogen_silicate_hull`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_silicate.py::test_hydrogen_silicate_hull`

## One fluid or two in the simulations

**Why this check exists.** Counting MgSiO$_3$ as one unit in the default law shifts the apparent hydrogen abundance.
The test also checks the temperature at the hydrogen-poor endpoint of each two-fluid simulation.

**What it tests.** At the reported pressure we compare the boundary temperature with the simulation temperature.
The default law predicts two fluids if the boundary lies above the simulation temperature.

**How we know the right answer.** Extended Data Table 1 of Gilmore & Stixrude (2026) lists 14 simulation boxes.
Four contain two fluids.
For each box, we divide the hydrogen atom count by two and count MgO and SiO$_2$ separately.
The simulations also constrain the critical temperature near 2 and 10 GPa.

**Why it matters.** The boundary decides which layers of a mantle lose their hydrogen contribution.
A wrong count of the silicate units would move it by hundreds of kelvin and change the density of these layers.

![Temperature differences for the bulk compositions and the four hydrogen-poor fluids](../assets/validation/hydrogen_silicate_simulations.svg#only-light){ width="90%" }
![Temperature differences for the bulk compositions and the four hydrogen-poor fluids](../assets/validation/hydrogen_silicate_simulations_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Both panels show boundary temperature minus simulation temperature in K against pressure in GPa.
In (a), circles represent one fluid and triangles two fluids.
Only the triangle at 1.65 GPa lies on the wrong side of zero.
The scale is linear near zero and logarithmic beyond 100 K in either direction.
In (b), crosses mark the hydrogen-poor fluid and must lie between the dotted limits.

**Known limit.** The default law gives the observed number of fluids in 13 of 14 boxes.
At 1.65 GPa it gives a boundary of 3465 K, below the simulation at 3500 K.
The simulation has two fluids, while the law gives one.
The compositions of the two fluids agree less well than the temperatures, as the next section shows.

??? info "Test details"
    - Reference: Gilmore & Stixrude (2026), p. 61 and Extended Data Table 1. The [source workbook](https://doi.org/10.5281/zenodo.17716049) supplies `tests/validation/data/gilmore2026_phase.csv`.
    - Tolerance: 150 K for the hydrogen-poor fluid and 50 K for the critical temperatures of 3500 K at 2 GPa and 2600 K at 10 GPa. The sole mismatch in fluid count must occur at 1.65 GPa.
    - Test id: `tests/test_hydrogen_silicate.py::test_hydrogen_silicate_simulations`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_silicate.py::test_hydrogen_silicate_simulations`

### Hydrogen content of the melt

Agreement in temperature need not give agreement in composition.
Where the curve is almost flat, a small temperature difference corresponds to a large difference in hydrogen abundance.
The table gives the H$_2$ mole fraction in both fluids at each central pressure and simulation temperature.
The hydrogen-poor fluid is the melt.
All columns count MgO and SiO$_2$ separately.
For the comparison law we convert its mole fraction $x$ to $x/(2-x)$ on this scale.

| Pressure (GPa) | Temperature (K) | Fluid | Simulation | Gilmore & Stixrude | Rogers et al. |
|---:|---:|---|---:|---:|---:|
| 2.05 | 3000 | H$_2$-poor | 0.209 | 0.231 | 0.077 |
| 1.65 | 3500 | H$_2$-poor | 0.458 | 0.595 | 0.128 |
| 5.14 | 3000 | H$_2$-poor | 0.587 | 0.398 | 0.107 |
| 9.58 | 2500 | H$_2$-poor | 0.316 | 0.346 | 0.098 |
| 2.05 | 3000 | H$_2$-rich | 0.931 | 0.990 | 1.000 |
| 1.65 | 3500 | H$_2$-rich | 0.576 | 0.828 | 0.994 |
| 5.14 | 3000 | H$_2$-rich | 0.706 | 0.941 | 0.998 |
| 9.58 | 2500 | H$_2$-rich | 0.976 | 0.961 | 0.999 |

The reported uncertainty is 0.05 in mole fraction.
For the melt the default law agrees in 2 of 4 cases and the comparison law in none.
For the hydrogen-rich fluid each law agrees in 1 of 4 cases.
There the default law gives up to 0.25 more hydrogen than the simulations, and its boundary at the simulated composition is up to 337 K too hot.
The test above asserts these counts.
These values describe equilibrium endpoints.
The density weight does not set the hydrogen inventory of the melt.
[Hydrogen shared between melt and gas](hydrogen_saturation.md) checks the calculation that does.

## Hydrogen and water at fixed composition

**Why this check exists.** Using the critical pressure for every composition predicts separation too early as pressure rises.

**What it tests.** We compare the critical curve and the boundary at a hydrogen mole fraction of 0.6.
At 2000 K they give 7.74 and 9.95 GPa, respectively.

**How we know the right answer.** Gupta et al. (2025)[^cite-gupta2025] plot both curves in Fig. 3.
We compare with the paths and a separate raster read of the figure.
The fixed-composition points agree with Eq. A7 near 10 GPa at 2000 K, despite the value of 15 GPa in the text on p. 3.

**Why it matters.** A layer between the two curves can remain mixed even though another composition separates at the same pressure and temperature.

![Critical pressure and pressure at a hydrogen mole fraction of 0.6 in water](../assets/validation/hydrogen_water_figure.svg#only-light){ width="90%" }
![Critical pressure and pressure at a hydrogen mole fraction of 0.6 in water](../assets/validation/hydrogen_water_figure_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Temperature in K increases to the right.
The vertical scale shows pressure in GPa on a logarithmic axis.
The circles show values from the figure and the lines show the model.
Each pressure must agree to within 4%.

??? info "Test details"
    - Reference: Gupta et al. (2025), Table 1, Fig. 3 and Eqs. A7 and A8. Both reads are in `tests/validation/data/gupta2025_fig3.csv`.
    - Tolerance: 4% in pressure at 9 critical points and 42 points at fixed composition, for both reads.
    - Test id: `tests/test_hydrogen_water.py::test_hydrogen_water_figure`
    - Command: `python -m pytest -o addopts= tests/test_hydrogen_water.py::test_hydrogen_water_figure`

[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026. [SciX](https://scixplorer.org/abs/2026Natur.650...60G/abstract).
[^cite-gupta2025]: A. Gupta, L. Stixrude, H. E. Schlichting, *[The miscibility of hydrogen and water in planetary atmospheres and interiors](https://doi.org/10.3847/2041-8213/adb631)*, The Astrophysical Journal Letters, 982, L35, 2025. [SciX](https://scixplorer.org/abs/2025ApJ...982L..35G/abstract).
[^cite-rogers2025]: J. G. Rogers, E. D. Young, H. E. Schlichting, *[Redefining interiors and envelopes: hydrogen-silicate miscibility and its consequences for the structure and evolution of sub-Neptunes](https://doi.org/10.1093/mnras/staf1940)*, Monthly Notices of the Royal Astronomical Society, 544, 3496-3511, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.544.3496R/abstract).
