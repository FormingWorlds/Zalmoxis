# Mass-radius relation

## What this page checks

This page checks the full structure solver of Zalmoxis: the radius, the central pressure and the gravity of a planet of given mass and core mass fraction (CMF, the mass fraction of the iron core). Most cases run the full solver with the analytic equation of state (EOS) of Seager et al. (2007)[^cite-seager2007]; the PREM case and the 2 cases with dissolved H$_2$ use the PALEOS tables. The cases compare the planet with the Earth, with reference values set in the tests, with physical trends and with an independent integration of the structure equations. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If the solver is wrong, every planet radius and interior profile of Zalmoxis is wrong. Each case below says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details". The [overview](index.md) lists every case of the tab.

## Earth benchmark

**Why this check exists.** The solver has 3 nested loops: the mass-radius convergence, the Picard iteration of the density and the Brent root search of the central pressure. A gross error in any loop can still give a converged but wrong planet, without an error message; the case catches it only when it takes the radius, the surface gravity or the central pressure outside its wide tolerance (5, 10 and 15 %).

**What it tests.** The complete solver chain against the best-known planet in the solar system. Setup: planet mass $M_p = 1\, M_\oplus$, core mass fraction $f_c = 0.325$, Seager et al. (2007) analytic EOS (iron core, MgSiO$_3$ mantle). No tabulated data files needed. The analytic EOS uses the modified polytrope $\rho(P) = \rho_0 + c P^n$ with published coefficients.

The results:

| Quantity | Zalmoxis | Earth | Deviation |
|----------|----------|-------|-----------|
| Radius | 6114.5 km | 6371 km | 4% below |
| Central pressure | 391 GPa | 365 GPa | 7% above |
| Surface gravity | 10.67 m/s$^2$ | 9.81 m/s$^2$ | 9% above |

The test compares the radius with the Earth radius of `zalmoxis.constants`, 6335.4 km: 6114.5 km is 0.965 of that value.

![Enclosed mass of the 1 Earth-mass solve against radius, with the planet radius and its tolerance](../assets/validation/zalmoxis_earth_benchmark.svg#only-light){ width="80%" }
![Enclosed mass of the 1 Earth-mass solve against radius, with the planet radius and its tolerance](../assets/validation/zalmoxis_earth_benchmark_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The line is the enclosed mass of the 1 Earth-mass solve against radius and gives context. The radius test asserts the planet radius (circle) against $1\,R_\oplus$ (square, with the horizontal error bar 0.05). A pass means that the circle lies inside the error bar.

![Gravity of the 1 Earth-mass solve against radius, with the surface gravity and its tolerance](../assets/validation/zalmoxis_earth_gravity.svg#only-light){ width="80%" }
![Gravity of the 1 Earth-mass solve against radius, with the surface gravity and its tolerance](../assets/validation/zalmoxis_earth_gravity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The line is the gravity of the same solve. The gravity test asserts the surface gravity (circle) against 9.8 m/s$^2$ (square, with its error bar of 10 %). The circle, 10.67 m/s$^2$, lies close to the upper end of the bar, 10.78 m/s$^2$. A pass means that the circle lies inside the error bar.

![Pressure of the 1 Earth-mass solve against radius, with the central pressure and its tolerance](../assets/validation/zalmoxis_earth_central_pressure.svg#only-light){ width="80%" }
![Pressure of the 1 Earth-mass solve against radius, with the central pressure and its tolerance](../assets/validation/zalmoxis_earth_central_pressure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The line is the pressure of the same solve. The pressure test asserts the central pressure (circle) against 360 GPa (square, with its error bar of 15 %). A pass means that the circle lies inside the error bar.

**How we know the right answer.** The radius and surface gravity of the Earth, and its central pressure from models (360 GPa in the test; `zalmoxis.constants` sets `earth_center_pressure` to 365 GPa). The 4-9% deviations are expected and physically understood. The Seager modified polytrope is a temperature-independent, zero-Kelvin EOS fit to the merged Vinet/Birch-Murnaghan (low pressure) and Thomas-Fermi-Dirac (high pressure) equations of state. It does not account for thermal expansion, which makes real Earth's mantle less dense (and therefore larger) than the zero-temperature prediction. In this solve the density jumps at the core-mantle boundary at about 3380 km radius, with iron densities of 11,100-12,900 kg/m$^3$ in the core and silicate densities of 4,100-5,900 kg/m$^3$ in the mantle. The gravity peaks at the CMB, at about 11.2 m/s$^2$, falls to about 10.4 m/s$^2$ near 4700 km and rises again to 10.67 m/s$^2$ at the surface. No assert checks these profile values; only the surface gravity is asserted.

**Why it matters.** This case checks all 3 loops of the solver at once.

**Known limit.** The tolerances are wide (radius 5 %, gravity 10 %, central pressure 15 %), because the zero-temperature EOS is 4-9 % from the Earth. A loop error that moves the radius by about 1 % passes this case.

??? info "Test details"
    - Reference: Earth values as the test pins them: radius $1\,R_\oplus$, surface gravity 9.8 m/s$^2$, central pressure 360 GPa (the test names no source; the table above compares with 6371 km, 9.81 m/s$^2$ and 365 GPa)
    - Tolerance: radius to `abs=0.05` of $1\,R_\oplus$, surface gravity to `rel=0.10` of 9.8 m/s$^2$, central pressure to `rel=0.15` of 360 GPa
    - Test id: `tests/test_first_principles.py::TestEarthBenchmark`
    - Command: `pytest -o "addopts=" tests/test_first_principles.py::TestEarthBenchmark`

## Mass-radius scaling and CMF sensitivity

**Why this check exists.** A solver can match one planet and still give wrong trends with mass or composition. Gross errors in a trend fail these checks; the exponent test accepts 0.23 to 0.31, so a small slope error passes.

**What it tests.** Whether the solver gives physically correct trends across parameter space, not just a single point: the mass-radius relation, the radius against the CMF, and conservation checks.

### Mass-radius relation

For rocky planets with Earth-like composition, the mass-radius relation is close to a power law $R \propto M^\alpha$ with $\alpha$ below $1/3$ over a limited mass range. Seager et al. (2007)[^cite-seager2007] find that the slope changes with mass, so the relation is not a simple power law; they fit it with their Eq. 23. The exponent is less than $1/3$ (the value for an incompressible sphere of constant density) because larger planets have higher internal pressures that compress the material, partially offsetting the volume increase from added mass.

Running Zalmoxis from 0.3 to 10 $M_\oplus$ with $f_c = 0.325$ and fitting $\log R$ vs $\log M$ gives $\alpha = 0.293$ (the test fits 0.5 to 10 $M_\oplus$ and gets 0.289). The plot shows the solves of the test.

![Radius against mass of 5 solves on log axes, with the fitted slope and the slopes 0.23 and 0.31](../assets/validation/zalmoxis_mass_radius_scaling.svg#only-light){ width="80%" }
![Radius against mass of 5 solves on log axes, with the fitted slope and the slopes 0.23 and 0.31](../assets/validation/zalmoxis_mass_radius_scaling_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Both axes are logarithmic. The circles are the code radii of the 5 solves at 0.5, 1, 2, 5 and 10 Earth masses. The solid line is their least-squares fit, with exponent $\alpha$ = 0.289. The dotted lines have the exponents 0.23 and 0.31, the edges of the asserted range $0.27 \pm 0.04$, drawn through the centre of the fit. A pass means that the exponent of the solid line lies between those of the dotted lines.

Over 1 to 10 $M_\oplus$ the fit gives 0.284. The exponent grows as the mass range reaches lower masses, because low-mass planets are less compressed and the $R(M)$ curve is slightly steeper at the low-mass end.

### CMF monotonicity

At fixed mass ($1\, M_\oplus$), increasing the core mass fraction (replacing less dense silicate with denser iron) must monotonically decrease the radius. This is a basic physical constraint: iron ($\rho_0 = 8300$ kg/m$^3$) is roughly twice as dense as MgSiO$_3$ ($\rho_0 = 4100$ kg/m$^3$), so more iron means a more compact planet.

Zalmoxis produces a strictly decreasing curve from $R \approx 1.02\, R_\oplus$ at $f_c = 0.05$ (nearly pure silicate) to $R \approx 0.81\, R_\oplus$ at $f_c = 0.95$ (nearly pure iron), in units of the 6335.4 km Earth radius of `zalmoxis.constants`. The plot shows the solves of the test.

![Radius of a 1 Earth-mass planet against core mass fraction](../assets/validation/zalmoxis_cmf_sweep.svg#only-light){ width="80%" }
![Radius of a 1 Earth-mass planet against core mass fraction](../assets/validation/zalmoxis_cmf_sweep_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The circles joined by the line are the code radii of 1 Earth-mass planets at the core mass fractions 0.1, 0.2, 0.3, 0.5 and 0.7. The test asserts that each radius is smaller than the one before. A pass means that the line falls at every step.

![Radius of a 1 Earth-mass pure iron planet with the reference value of the test](../assets/validation/zalmoxis_pure_iron.svg#only-light){ width="80%" }
![Radius of a 1 Earth-mass pure iron planet with the reference value of the test](../assets/validation/zalmoxis_pure_iron_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The pure-iron test asserts the code radius of a pure iron planet (circle) against $0.77\,R_\oplus$ (square, with its error bar of 0.05; the test sets this reference value and labels it "Seager et al. (2007)" in the plot). A pass means that the circle lies inside the error bar; it lies at $0.80\,R_\oplus$.

A pure iron planet ($f_c = 1$) has $0.80\, R_\oplus$, against the reference value of the test, $0.77\, R_\oplus$, for a 1 $M_\oplus$ iron planet; the test accepts `abs=0.05`. The radius falls faster with CMF at high CMF: by 0.043 $R_\oplus$ from $f_c = 0.3$ to 0.5 and by 0.047 $R_\oplus$ from 0.5 to 0.7.

### Conservation checks on full solver output

The smoke tests of `TestConservationLaws` also verify three conservation properties of the full solver output:

- **Mass conservation:** $M(R_\mathrm{surface}) = M_p$ to 1 %, and to 2 % by trapezoidal integration of $4\pi r^2 \rho(r)$ over the solver's own density and radii.
- **Surface pressure:** $P(R_\mathrm{surface}) = P_\mathrm{target}$ (101,325 Pa) to 2 GPa, twice the default surface-pressure tolerance of the solver (1 GPa).
- **Gauss's law:** the integrated $g$ equals $GM/r^2$ to $< 10^{-3}$ relative error at every radius except the first 6 grid points and the points with $P \leq 0$.

![Enclosed mass of the 1 Earth-mass solve over the input mass against radius](../assets/validation/zalmoxis_conservation_mass.svg#only-light){ width="80%" }
![Enclosed mass of the 1 Earth-mass solve over the input mass against radius](../assets/validation/zalmoxis_conservation_mass_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The line is the enclosed mass of the solve over the input mass, to 4 decimals, against radius. The mass test asserts the outermost mass (circle) against the input mass (square, with its error bar of 1 %). A pass means that the circle lies inside the error bar.

![Mass from the trapezoidal integral of the density over the input mass](../assets/validation/zalmoxis_conservation_trapezoid.svg#only-light){ width="80%" }
![Mass from the trapezoidal integral of the density over the input mass](../assets/validation/zalmoxis_conservation_trapezoid_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The trapezoid test integrates $4\pi r^2 \rho$ over the radius with the trapezoidal rule. It asserts the result (circle, to 4 decimals) against the input mass (square, with its error bar of 2 %). A pass means that the circle lies inside the error bar.

![Pressure of the 1 Earth-mass solve against radius, with the surface value and the 2 GPa bound](../assets/validation/zalmoxis_surface_pressure.svg#only-light){ width="80%" }
![Pressure of the 1 Earth-mass solve against radius, with the surface value and the 2 GPa bound](../assets/validation/zalmoxis_surface_pressure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The line is the pressure of the solve on a log axis. Pressures below 1 GPa are drawn at 1 GPa, so that the plot is the same on every platform. The surface value itself is about $10^5$ Pa. The surface-pressure test asserts that it differs from 101325 Pa by less than 2 GPa (dotted line). A pass means that the surface circle lies below the dotted line.

**Known limit.** The surface-pressure check allows 2 GPa against a target of 101,325 Pa, so it cannot tell a correct surface pressure from one 10000 times too large. The solver treats a residual below 1 GPa as pressure-converged, but it can also accept a solution on mass convergence alone, so this 2 GPa check is then the only guard. The mass checks allow 1 % and 2 %.

**How we know the right answer.** The exponent 0.27 and the pure-iron radius $0.77\,R_\oplus$ are reference values set in the test, which gives Seager et al. (2007) as their source; the test does not compute their Eq. 23. The other checks use physical constraints (monotonicity, mass, surface pressure, Gauss's law) with no published reference.

**Why it matters.** These trends are what a grid of Zalmoxis planets depends on.

??? info "Test details"
    - Reference: `TestMassRadiusScaling` compares $\alpha$ for masses 0.5, 1, 2, 5 and 10 $M_\oplus$ with 0.27, and `TestPureIronPlanet` compares the radius for CMF = 1.0 with $0.77\,R_\oplus$; both values are settings of the test in `tests/test_first_principles.py`, which names Seager et al. (2007)[^cite-seager2007] as their source; `TestCMFMonotonicity` (CMF 0.1 to 0.7) and `TestConservationLaws` check physical constraints with no published reference
    - Tolerance: exponent to `abs=0.04` of 0.27; strictly decreasing radius with CMF; pure-iron radius to `abs=0.05` of $0.77\,R_\oplus$; mass within 1% (2% by trapezoidal integration); surface pressure at most 2e9 Pa from the target; Gauss's law `rtol=1e-3`
    - Test id: `tests/test_first_principles.py::TestMassRadiusScaling`, `tests/test_first_principles.py::TestCMFMonotonicity`, `tests/test_first_principles.py::TestPureIronPlanet`, `tests/test_first_principles.py::TestConservationLaws`
    - Command: `pytest -o "addopts=" tests/test_first_principles.py::TestMassRadiusScaling tests/test_first_principles.py::TestCMFMonotonicity tests/test_first_principles.py::TestPureIronPlanet tests/test_first_principles.py::TestConservationLaws`

## A two-layer Earth core against PREM

**Why this check exists.** A core model can meet its own consistency checks and still give a core much denser than the core of the Earth. This case shows how far the core of a 1 $M_\oplus$ planet lies from the seismic Earth model PREM, with and without a two-layer core and light elements.

**What it tests.** The test solves the default 1 $M_\oplus$ planet (core mass fraction 0.325, `PALEOS:MgSiO3` mantle, adiabatic profile from 3000 K at the surface) with 3 cores:

1. `PALEOS:iron`, a one-layer iron core.
2. A two-layer iron core: a solid inner core on `PALEOS-API-2phase:iron-solid` and a liquid outer core on `PALEOS-API-2phase:iron-liquid`.
3. The same two-layer core with the 13.85 wt% S outer core of Hirose et al. (2021)[^cite-hirose2021].

The two-layer cores take the inner-core mass fraction of PREM, 0.0508. At each core node the test compares the density with the PREM density at the same pressure in the same region, inner or outer core. It pins the median and the largest relative difference per region. It also checks the PREM reference against Table II of the paper. The test uses PALEOS v2 and iron side tables of 40 points per decade over $10^9$ to $3 \times 10^{12}$ Pa and $10^3$ to $2 \times 10^4$ K, made in a scratch folder, not on the default grid of 150 points per decade.

**How we know the right answer.** The PREM of Dziewonski & Anderson (1981)[^cite-dziewonski1981]: the core density polynomials of Table I. The pressure comes from a hydrostatic integral of that density inward from the CMB pressure of Table II, 135.751 GPa. It meets the centre and ICB pressures of Table II to $4.1 \times 10^{-4}$ and $3.9 \times 10^{-4}$ and the gravity at the CMB to $6.5 \times 10^{-4}$. The comparison is at equal pressure, since the radii of the planet and of its CMB differ from those of the Earth. There is no tolerance against PREM: the test pins the differences of the code as regression values. For comparison, Attia et al. (2026)[^cite-attia2026] find the iron core of their PALEOS Earth denser than PREM by a median of 10.6 % and at most 12.1 %, compared by radius (their Fig. 4, with 10 km around each CMB left out).

The test groups nodes by phase for a two-layer core and by pressure relative to the PREM inner-core boundary for a one-layer core. In 5 PALEOS v2 runs on macOS with the target mass multiplied by $1 + k \times 10^{-12}$ ($k$ = 0 to 4), the test compared 13 or 14 inner nodes for the one-layer core and 24 or 25 for the Fe-S core. For each region it records the median of $\rho/\rho_{\rm PREM} - 1$ and the signed value with the largest magnitude. The largest range over the 5 starts was 0.000393. The largest absolute difference from a pinned value was 0.000324, within the tolerance of 0.001.

| Core | Inner core: median | Inner core: largest | Outer core: median | Outer core: largest |
| --- | --- | --- | --- | --- |
| Fe, 1 layer | $+1.77$ % | $+1.87$ % | $+7.76$ % | $+9.50$ % |
| Fe, 2 layers | $+2.72$ % | $+2.84$ % | $+7.76$ % | $+9.50$ % |
| Fe-S, 2 layers | $+2.88$ % | $+3.17$ % | $+0.19$ % | $+1.87$ % |

| Core | Radius | CMB radius | CMB pressure | Centre pressure | By radius: median, largest |
| --- | --- | --- | --- | --- | --- |
| PREM | 6371 km | 3480 km | 135.75 GPa | 363.85 GPa | |
| Fe, 1 layer | 6544 km | 3385 km | 134.7 GPa | 384.1 GPa | $+8.14$ %, $+8.26$ % |
| Fe, 2 layers | 6543 km | 3385 km | 134.7 GPa | 385.1 GPa | $+8.14$ %, $+8.27$ % |
| Fe-S, 2 layers | 6579 km | 3482 km | 127.5 GPa | 356.6 GPa | $+0.06$ %, $+2.65$ % |

The second table comes from the same 3 solves, on the side tables of 40 points per decade of the test. By radius, each core node is compared with PREM at its radius, as Attia et al. (2026)[^cite-attia2026] do; nodes within 10 km of either CMB are left out. The iron cores reach 384.1 GPa (one layer) and 385.1 GPa (two layers) at the centre, above the 364 GPa of PREM, so only their nodes up to 364 GPa enter the inner-core numbers. The outer cores of the 2 iron cores are the same: on this adiabat the outer core lies above the melting curve of iron, where `PALEOS:iron` is the PALEOS liquid. The S, Si, O and H midpoint cores of Hirose et al. (2021)[^cite-hirose2021] have the same density by the calibration of the linear law ([case](equation_of_state.md#light-element-outer-cores-on-the-liquid-iron-side)), so the S core stands for all 4.

**Why it matters.** The core density sets the core radius and the gravity of the planet. An iron outer core is 8 % denser than the core of the Earth, and its light elements close most of that gap.

![Core density against pressure for PREM and the 3 cores of the default 1 Earth-mass planet](../assets/validation/core_two_phase_prem_pressure.svg#only-light){ width="80%" }
![Core density against pressure for PREM and the 3 cores of the default 1 Earth-mass planet](../assets/validation/core_two_phase_prem_pressure_dark.svg#only-dark){ width="80%" }

![Core density against radius for PREM and the 3 cores of the default 1 Earth-mass planet](../assets/validation/core_two_phase_prem_radius.svg#only-light){ width="80%" }
![Core density against radius for PREM and the 3 cores of the default 1 Earth-mass planet](../assets/validation/core_two_phase_prem_radius_dark.svg#only-dark){ width="80%" }

**How to read the plots.** The first plot gives the core density against pressure, with the centre on the left; the test numbers come from it. The second plot gives the same densities against radius. The dashed line is PREM, with its density step at the ICB. The 2 iron cores are the same in the outer core: the wide line of the one-layer core shows under the line of the two-layer core there, and the Fe-S line lies close to PREM there. The two-layer cores step down at their ICB, from the solid to the liquid side.

**Known limit.** The two-layer cores take the inner-core mass of PREM, not their own ICB. On this adiabat the centres of the 2 two-layer cores are at 7967 K and 356.6 GPa (Fe-S) and at 8240 K and 385.1 GPa (pure iron), above the iron melting curve of Anzellini et al. (2013)[^cite-anzellini2013] at those pressures (6471 and 6724 K), so the liquidus rule would give no inner core, and the solid inner core lies above the melting curve of iron.

??? info "Test details"
    - Reference: the PREM of Dziewonski & Anderson (1981)[^cite-dziewonski1981], Table I (density) and Table II (pressure and gravity checks), `tests/validation/data/prem_core_polynomials.csv` and `prem_core_table2.csv`.
    - Tolerance: PREM against Table II, $10^{-3}$ in pressure and gravity and $10^{-5}$ in density; the medians and largest differences pinned to $10^{-3}$; at least 5 compared nodes per region.
    - Test id: `tests/test_core_two_phase_solve.py::test_an_earth_core_against_prem` (integration tier, nightly job `core_two_phase`; needs PALEOS and the PALEOS tables under `data/`)
    - Command: `pytest -o "addopts=" tests/test_core_two_phase_solve.py -k prem`; the plots: `pytest -o "addopts=" tests/test_core_two_phase_solve.py -k prem --validation-plots`

## Radius of a planet with dissolved H2

**Why this check exists.** Dissolved H$_2$ must enter every step of the structure solve: the density of each shell, the mass and the pressure. If one step loses the H$_2$ or its volume, the solve still converges, but to a radius that is too small.

**What it tests.** The full solver on a planet of $1\, M_\oplus$ with an iron core (32.5 % of the mass) and a molten MgSiO$_3$ mantle, 4000 K at a surface pressure of 1 GPa. The melt holds 0, 1 or 4 wt% H$_2$. The radius must agree with an independent integration of the same planet to 0.1 %, and the central pressure to 1 %. The radius must rise with H$_2$ and the central pressure must fall.

**How we know the right answer.** The independent integration is in the test and uses no code of Zalmoxis. It reads the density from the table files, adds the [volume of H$_2$](../Explanations/mixing.md#hydrogen-dissolved-in-the-mantle), and integrates the radius and the pressure over the enclosed mass, from the centre to the surface, with `scipy`. It repeats this for other central pressures until the surface pressure is right. Both planets have the same temperature at the same pressure, an adiabat of pure melt. The comparison does not test the density rule itself, which [Volume of H2 dissolved in silicate melt](equation_of_state.md#volume-of-h2-dissolved-in-silicate-melt) does.

**Why it matters.** The radius sets the surface gravity and the density that an observer measures. Here 1 wt% H$_2$ in the mantle adds 242 km to the radius, 3.5 %.

![Radius of a 1 Earth-mass planet against the H2 in its molten mantle](../assets/validation/dissolved_h2_radius.svg#only-light){ width="80%" }
![Radius of a 1 Earth-mass planet against the H2 in its molten mantle](../assets/validation/dissolved_h2_radius_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the H$_2$ in the melt in wt% and the y-axis the radius of the planet in 1000 km. The circles are the Zalmoxis solves and the solid line is the independent integration. A pass means that the circles lie on the line; the tolerance of 0.1 % is smaller than a circle. The dotted line is the radius with a wrong rule, H$_2$ with mass but no volume. The planet then shrinks with H$_2$. The dotted line must lie more than 2 % below the circles at 1 and 4 wt%.

??? info "Test details"
    - Reference: `own_planet` in `tests/_dissolved_planet.py` (cross-code check on the same tables).
    - Tolerance: 0.1 % in the radius, 1 % in the central pressure.
    - Test id: `tests/test_dissolved_h2_planet.py::test_radius_and_central_pressure_with_dissolved_h2` (integration tier; needs the PALEOS tables and the H table under `data/`, skips without them)
    - Command: `pytest -o "addopts=" tests/test_dissolved_h2_planet.py -k central_pressure`; the plot: the same command with `--validation-plots`

## Interior of a sub-Neptune beside published radii

**Why this check exists.** A sub-Neptune is heavier than the planet above, so its interior is hotter and at higher pressure. There the volume of dissolved H$_2$ is least known. This case repeats a published planet, and shows how far the radius of Zalmoxis lies from it, and why.

**What it tests.** The interior of the planet of Rogers et al. (2025)[^cite-rogers2025], Fig. 5: 6 $M_\oplus$, 3 wt% H$_2$ in total and no iron core. In one published run H$_2$ dissolves in the magma ocean; in the other all H$_2$ stays in the envelope. Their figure gives, for 3 ages, the temperature, pressure and radius at the top of the interior and the share of the H$_2$ in it. The test solves both interiors with Zalmoxis from these values, without the envelope, and takes the ratio of the 2 radii, with and without dissolved H$_2$. Zalmoxis needs a core, so the inner 1 % of the mass is MgSiO$_3$ without H$_2$; the rest holds all the H$_2$ of the interior.

The test makes 3 comparisons:

- The independent integration of the case above, with the mixing rule of Rogers et al., must give the published ratio to 3 %. This tests how the test applies their rule, not Zalmoxis.
- The 2 radii of Zalmoxis must agree with the independent integration with free H$_2$ to 0.1 %.
- The ratios of Zalmoxis must be those of the table below to 0.1 %, all smaller than the published ones.

**How we know the right answer.** From the published figure for the first comparison, and from the independent integration for the second. The 2 models use different volumes of H$_2$, so Zalmoxis does not give the published ratio, and the test does not ask for it.

- **The published rule.** Rogers et al. (2025)[^cite-rogers2025], Eq. 12, calculate the density of the uncompressed mixture: the harmonic mean of the molar volumes of H$_2$ and rock, weighted with mole fractions, at the densities of Young et al. (2025)[^cite-young2025], 0.09 and 2.5 g/cm$^3$. The test then compresses this mixture as the PALEOS melt. The H$_2$ adds 16 to 22 times the volume of the same mass of rock at the H$_2$ contents of the 3 ages. This ratio does not change with depth.
- **Zalmoxis.** It takes the volume of free H$_2$. The same ratio falls from 19 at 5 GPa and 4000 K to 7 at 100 GPa and 6000 K.

| Age | Rogers et al. (2025) | Independent integration, their rule | Zalmoxis |
| --- | --- | --- | --- |
| 5 Myr | 1.188 | 1.173 (1.3 % smaller) | 1.033 (13.0 % smaller) |
| 100 Myr | 1.116 | 1.115 (0.04 % smaller) | 1.032 (7.5 % smaller) |
| 9 Gyr | 1.041 | 1.043 (0.1 % larger) | 1.018 (2.3 % smaller) |

Each ratio holds 2 effects, because the 2 planets have different surface points in the figure. The H$_2$ in the melt makes the interior larger, but the interior with H$_2$ also has a cooler surface at a lower pressure. At 5 and 100 Myr this change of the surface alone makes an interior without H$_2$ smaller by 4.1 and 1.4 %; at 9 Gyr it changes the radius by less than 0.1 %. With both planets at the surface point of the one with H$_2$, the dissolved H$_2$ alone makes the radius larger by 7.7, 4.6 and 1.7 % with free H$_2$, and by 22.3, 13.1 and 4.2 % with the rule of Rogers et al.

**Why it matters.** The table shows what the choice of the H$_2$ volume does to the radius of an interior: the published ratio is up to 15 % above that of Zalmoxis. The 2 rules differ most in deep layers, where the free H$_2$ of Zalmoxis is compressed. The [simulated volumes](equation_of_state.md#volume-of-h2-dissolved-in-silicate-melt) test both rules up to 10.4 GPa. The rule of Rogers et al. gives 0.8 to 2.1 times the simulated volume there, and Zalmoxis 1.13 to 1.37 times.

![Interior radius with dissolved H2 over radius without, at 3 ages of a 6 Earth-mass planet](../assets/validation/dissolved_h2_published_radii.svg#only-light){ width="80%" }
![Interior radius with dissolved H2 over radius without, at 3 ages of a 6 Earth-mass planet](../assets/validation/dissolved_h2_published_radii_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the age of the planet and the y-axis the radius with dissolved H$_2$ divided by the radius without. The interior loses H$_2$ with age, so each curve falls. The circles are the ratios read from the figure of Rogers et al. They must lie within 3 % of the dashed line, the independent integration with their rule. The diamonds (Zalmoxis) must lie on the solid line, the independent integration with free H$_2$, and below the circles. For the solid line, the test compares each radius, not only the ratio.

**Known limit.** The ratio of Zalmoxis is 2 to 13 % below the published one. With their rule on the PALEOS melt the ratio is within 1.3 % of it, so for this planet the difference comes from the volume of H$_2$ and not from the melt density. The radii themselves differ too: without H$_2$, the PALEOS interior is 3 to 6 % larger than the published one.

??? info "Test details"
    - Reference: Rogers et al. (2025)[^cite-rogers2025], Fig. 5, read from the vector paths of the figure and a second time from its pixels, in `tests/validation/data/rogers2025_fig5.csv`; their mixing rule from Eq. 12, which is Eq. 14 of Young et al. (2025)[^cite-young2025]; `own_planet` and `published_mixture` in `tests/_dissolved_planet.py`.
    - Tolerance: 3 % between the published ratio and the integration with the published rule; 0.1 % between Zalmoxis and the integration with free H$_2$; the 2 reads of the figure within the read error. H$_2$ without volume must miss the published ratio by more than 3 % at every age. The ratios of Zalmoxis, and those of the integration with free H$_2$ at one surface point, are pinned to 0.1 %.
    - Test id: `tests/test_dissolved_h2_planet.py::test_sub_neptune_interior_beside_published_radii` (integration tier; needs the PALEOS tables and the H table under `data/`, skips without them)
    - Command: `pytest -o "addopts=" tests/test_dissolved_h2_planet.py -k sub_neptune`; the plot: the same command with `--validation-plots`

## Reproducing the results

The tests draw the plots of these cases. This command writes them again to `docs/assets/validation/`:

```console
pytest -o "addopts=" tests/test_first_principles.py tests/test_polytrope_verification.py --validation-plots
```

Without `--validation-plots` the tests write nothing: each compares the data of its plot with the committed pair, and a missing or stale file fails the test.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy and Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-dziewonski1981]: A. M. Dziewonski, D. L. Anderson, *[Preliminary reference Earth model](https://doi.org/10.1016/0031-9201(81)90046-7)*, Physics of the Earth and Planetary Interiors, 25, 297-356, 1981. [SciX](https://scixplorer.org/abs/1981PEPI...25..297D/abstract).
[^cite-hirose2021]: K. Hirose, B. Wood, L. Vočadlo, *[Light elements in the Earth's core](https://doi.org/10.1038/s43017-021-00203-6)*, Nature Reviews Earth & Environment, 2, 645-658, 2021. [SciX](https://scixplorer.org/abs/2021NRvEE...2..645H/abstract).
[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
[^cite-anzellini2013]: S. Anzellini, A. Dewaele, M. Mezouar, P. Loubeyre, G. Morard, *[Melting of iron at Earth's inner core boundary based on fast X-ray diffraction](https://doi.org/10.1126/science.1233514)*, Science, 340, 464-466, 2013. [SciX](https://scixplorer.org/abs/2013Sci...340..464A/abstract).
[^cite-rogers2025]: J. G. Rogers, E. D. Young, H. E. Schlichting, *[Redefining interiors and envelopes: hydrogen-silicate miscibility and its consequences for the structure and evolution of sub-Neptunes](https://doi.org/10.1093/mnras/staf1940)*, Monthly Notices of the Royal Astronomical Society, 544, 3496-3511, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.544.3496R/abstract).
[^cite-young2025]: E. D. Young, A. Werlen, S. P. Marcum, L. Stixrude, C. P. Dullemond, *[Differentiation, the exception, not the rule: evidence for full miscibility in sub-Neptune interiors](https://doi.org/10.3847/PSJ/ae1012)*, The Planetary Science Journal, 6, 251, 2025. [SciX](https://scixplorer.org/abs/2025PSJ.....6..251Y/abstract).
