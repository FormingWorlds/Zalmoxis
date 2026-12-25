# Validation

## What this page checks

This page lists the validation cases of Zalmoxis by process (hydrostatic structure, mass-radius relation, equation of state, entropy of bridgmanite, heat of the MgSiO$_3$ melt, thermal state), with the test id, the reference and the tier of each, and summarises the first-principles cases.

Each page states the tests with their limits, and values that were measured once. The measured values of solves with a PALEOS mantle on the pages Hydrostatic structure, Mass-radius relation and Thermal state hold the bridgmanite entropy of the PALEOS files. At 1 Earth mass the default entropy changes such a solve by less than repeated solves of one planet differ ([What changes in the structure](../Explanations/bridgmanite_entropy.md#what-changes-in-the-structure)); every test runs with the default entropy unless its page names another one. The comparison of the PALEOS table loader with a second reader uses the entropy of the files.

Numerical codes for planetary interior structure involve several layers of approximation: the ODE integrator introduces truncation errors, the iterative density-pressure coupling (Picard iteration) may not fully converge, the Brent root-finder for the central pressure operates within a finite tolerance, and the equation of state tables introduce interpolation error. When these components are assembled into a coupled solver, it becomes difficult to attribute any discrepancy to a specific source. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance.

First-principles verification addresses this by testing each component against problems with known analytical solutions. If the code reproduces an exact result to the expected numerical precision, that component passes the check. If it does not, the test isolates where the error is introduced.

The verification has 3 steps, each in one pytest tier:

1. **Integrator alone (unit tier):** Test the ODE integrator in isolation by patching the density function to return a constant. No EOS data files, no Picard iteration, no Brent solver. Pure mathematics.
2. **Full solver with the analytic EOS (smoke tier):** Test the full solver chain (ODE + Picard + Brent + mass-radius loop) using the Seager et al. (2007)[^cite-seager2007] analytic EOS, which is a closed-form formula requiring no tabulated data. Compare against known physical benchmarks (Earth's radius, gravity, central pressure) and scaling laws.
3. **Grids and tolerances (slow tier):** Check the error over several grids and solver tolerances, and the full-solver radius on 3 grids.

The first-principles cases of these 3 steps are in [`tests/test_first_principles.py`](https://github.com/FormingWorlds/Zalmoxis/blob/main/tests/test_first_principles.py); the table below names the test of every case on the tab. The tests of these cases draw their own plot pairs.

## Cases by process

| Process | Case | Test id | Reference | Status |
|---|---|---|---|---|
| [Hydrostatic structure](hydrostatic_structure.md) | Uniform-density sphere | `tests/test_first_principles.py::TestUniformDensitySphere` | closed-form solution | unit tier; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | Two-layer sphere | `tests/test_first_principles.py::TestTwoLayerSphere` | piecewise closed-form solution | unit tier; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | Conservation diagnostics | `tests/test_first_principles.py::TestGaussLaw`, `::TestHydrostaticBalance` | Gauss's law, hydrostatic balance | unit tier; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | Gravitational binding energy | `tests/test_first_principles.py::TestGravitationalBindingEnergy` | $-\frac{3}{5} G M_p^2 / R$ | unit tier; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | n = 1 polytrope | `tests/test_polytrope_verification.py` | analytic Lane-Emden solution | smoke tier; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | Grid and tolerance checks | `tests/test_first_principles.py::TestGridConvergence`, `::TestToleranceConvergence` | closed-form solution of the uniform sphere | slow tier; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | JAX and numpy right-hand sides | `tests/test_jax_unified_mantle_parity.py::test_unified_mantle_dry_parity` and 5 more | numpy `coupled_odes` (cross-code check) | unit and integration tiers; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | Surface boundary condition of the pressure solve | `tests/test_pressure_root.py::test_the_refined_root_meets_the_surface_boundary_condition`, `tests/test_pressure_root_solves.py::test_the_accepted_root_meets_the_surface_boundary_condition` | boundary condition $P(R) = P_t$ | unit and smoke tiers; plot pair |
| [Hydrostatic structure](hydrostatic_structure.md) | Surface boundary condition in every Newton setup | `tests/test_pressure_root_solves.py::test_every_newton_setup_meets_the_surface_boundary_condition` | boundary condition $P(R) = P_t$ | nightly jobs `accept_solves_newton_setups_*`; script figure |
| [Hydrostatic structure](hydrostatic_structure.md) | Newton and Picard on the PROTEUS initial structure | `tests/test_accepted_on.py::test_newton_gives_the_mantle_adiabat_of_picard_on_the_proteus_initial_structure`, `::test_the_returned_mantle_temperature_is_the_adiabat_of_the_returned_pressure` | Newton against Picard (cross-solver check); adiabat recomputed on the returned pressure | nightly jobs `accept_solves_long` and `accept_solves_accepted_on`; script figure |
| [Hydrostatic structure](hydrostatic_structure.md) | Secant tail and seeded re-solve on the PROTEUS grid start-up | `tests/test_accepted_on.py::test_the_secant_tail_and_the_seed_keep_the_converged_adiabat_of_the_grid_start_up` | the same solves at a mass tolerance of $10^{-6}$, stored in `tests/data/grid_start_up_reference.json` (convergence check) | nightly job `accept_solves_long`, the stored solves again in `accept_solves_reference`; plot written with `--validation-plots` only |
| [Hydrostatic structure](hydrostatic_structure.md) | Inner-core boundary of a two-layer core | `tests/test_core_two_phase_solve.py::test_a_pure_iron_core_has_its_icb_where_its_liquid_adiabat_meets_iron_melting` and 36 more in `tests/test_core_two_phase_solve.py`, `tests/test_core_two_phase.py` and `tests/test_adiabat_real_profiles.py` | zero superheat at the ICB against an independent integration of the liquid branch; closed-form root of 2 power laws; root of $T - T_\mathrm{liq}$ on a given profile (self-consistency); uniform sphere; regression pins | unit tier, smoke tier (nightly job `main`) and nightly jobs `core_two_phase` and `core_two_phase_icb_cross`; 2 plot pairs |
| [Hydrostatic structure](hydrostatic_structure.md) | Core temperature from a table given by the caller | `tests/test_core_two_phase_solve.py::test_a_two_layer_core_takes_its_icb_from_the_core_temperature_table` and every test of `tests/test_core_temperature_arrays.py` and `tests/test_core_temperature_arrays_solve.py` | the table itself (node rule); the numpy path (cross-code); the run's own core table (self-consistency); closed-form root of table($P$) = $T_\mathrm{liq}(P)$ | unit tier, nightly jobs `main` and `core_two_phase`; plot pair |
| [Mass-radius relation](mass_radius.md) | Earth benchmark | `tests/test_first_principles.py::TestEarthBenchmark` | Earth radius, surface gravity, central pressure | smoke tier; plot pair |
| [Mass-radius relation](mass_radius.md) | Mass-radius scaling and CMF sensitivity | `tests/test_first_principles.py::TestMassRadiusScaling`, `::TestCMFMonotonicity`, `::TestPureIronPlanet`, `::TestConservationLaws` | Seager et al. (2007)[^cite-seager2007] | smoke tier; plot pair |
| [Mass-radius relation](mass_radius.md) | A two-layer Earth core against PREM | `tests/test_core_two_phase_solve.py::test_an_earth_core_against_prem` | PREM of Dziewonski & Anderson (1981)[^cite-dziewonski1981] (seismic model; regression pins) | nightly job `core_two_phase`; 2 plot pairs |
| [Equation of state](equation_of_state.md) | PALEOS table loader | `tests/test_eos_export_real_tables.py`, `tests/test_eos_export_highres.py` | `numpy.genfromtxt` reading of the same tables (cross-code check) | integration and slow tiers; no plot (identity of 2 readers) |
| [Equation of state](equation_of_state.md) | SPIDER phase tables at the phase-boundary curves | `tests/test_eos_export_melt_window_real.py::test_tables_at_the_written_curves_match_the_phase_eos` | PALEOS MgSiO$_3$ liquid and solid tables, inverted by root solves (cross-code check) | slow tier; 3 plot pairs |
| [Equation of state](equation_of_state.md) | Solidus read back from the solid table for 6 planet masses | `tests/test_eos_export_solidus_real.py::test_solidus_reads_back_the_melting_curve_for_six_planet_masses` | 0.8 times the PALEOS liquidus, the input solidus | slow tier; plot pair |
| [Equation of state](equation_of_state.md) | [Solid phase table below 300 K](equation_of_state.md#solid-phase-table-below-300-k) | `tests/test_eos_export_cold_solid_real.py::test_cold_nodes_return_the_solid_eos_and_keep_the_warm_table` | PALEOS MgSiO$_3$ solid table at its own nodes (cross-code check) | slow tier; plot pair |
| [Equation of state](equation_of_state.md) | [Heat capacity of cold pyroxene](equation_of_state.md#heat-capacity-of-cold-pyroxene) | `tests/test_eos_export_cold_solid_real.py::test_cold_pyroxene_heat_capacity_matches_calorimetry` | Krupka et al. (1985)[^cite-krupka1985], Table 12 (published table) | slow tier; plot pair |
| [Equation of state](equation_of_state.md) | [Entropy step at the clinoenstatite transition](equation_of_state.md#entropy-step-at-the-clinoenstatite-transition) | `tests/test_eos_export_cold_solid_real.py::test_clinoenstatite_step_follows_clausius_clapeyron` | Clausius-Clapeyron on the boundary of Sokolova et al. (2022)[^cite-sokolova2022] (analytical) | slow tier; plot pair |
| [Equation of state](equation_of_state.md) | Liquid Fe and Fe-water members | `tests/test_core_alloy.py::TestLuoMembers::test_eq14_density_matches_an_independent_bisection` | Luo et al. (2024)[^cite-luo2024] Eq. 14 (analytical) | unit tier; plot pair |
| [Equation of state](equation_of_state.md) | Light-element core on PALEOS iron | `tests/test_core_alloy.py::TestPaleosCore::test_core_mixture_limits_on_paleos_iron` | volume-additive limits (analytical) | unit tier; plot pair |
| [Equation of state](equation_of_state.md) | Light-element cores against the outer core | `tests/test_core_alloy.py::TestHiroseCalibration` | Hirose et al. (2021)[^cite-hirose2021], p. 3 (published estimate) | unit tier; plot pair |
| [Equation of state](equation_of_state.md) | Light-element outer cores on the liquid iron side | `tests/test_core_alloy.py::TestHiroseCalibration::test_the_outer_cores_on_the_liquid_iron_side` | PALEOS liquid of Luo et al. (2024)[^cite-luo2024] and Hirose et al. (2021)[^cite-hirose2021], p. 3 (consistency check) | unit tier; plot pair |
| [Entropy of bridgmanite](bridgmanite_entropy.md) | Entropy against a mineral data set | `tests/test_brg_entropy_real.py::test_bridgmanite_and_post_perovskite_entropy_match_the_2024_mineral_data` | Stixrude & Lithgow-Bertelloni (2024)[^cite-stixrude2024] | slow tier; plot pair |
| [Entropy of bridgmanite](bridgmanite_entropy.md) | Entropy at 1 bar against calorimetry | `tests/test_brg_entropy_real.py::test_bridgmanite_entropy_at_1_bar_matches_the_calorimetry` | Akaogi et al. (2008)[^cite-akaogi2008], Table 3 | slow tier; plot pair |
| [Entropy of bridgmanite](bridgmanite_entropy.md) | Entropy step at 12 GPa | `tests/test_brg_entropy_real.py::test_boundary_slope_at_12_gpa_lies_in_the_range_of_3_mineral_data_sets` | Stixrude & Lithgow-Bertelloni (2011)[^cite-stixrude2011], Stixrude & Lithgow-Bertelloni (2022)[^cite-stixrude2022] and Stixrude & Lithgow-Bertelloni (2024) | slow tier; plot pair |
| [Entropy of bridgmanite](bridgmanite_entropy.md) | Heat of melting at 25 GPa | `tests/test_brg_entropy_real.py::test_heat_of_melting_at_25_gpa_follows_clausius_clapeyron` | Clausius-Clapeyron relation (analytical) | slow tier; plot pair |
| [Entropy of bridgmanite](bridgmanite_entropy.md) | One free energy behind all changed properties | `tests/test_brg_entropy_real.py::test_entropy_heat_capacity_and_energy_shift_follow_one_free_energy` | Debye free energy, differentiated numerically (analytical) | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | Energy and pressure of 60 simulated states | `tests/test_melt_heat_real.py::test_energy_and_pressure_of_the_60_simulated_states` | Luo & Deng (2025)[^cite-luo2025] (the data of the fit) | slow tier, needs the network; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | Cold states predicted from calorimetry | `tests/test_melt_heat_real.py::test_calorimetry_predicts_the_cold_isotherms` | Lange & Navrotsky (1992)[^cite-lange1992], Luo & Deng (2025) | slow tier, needs the network; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | Heat capacity and density at 1 bar | `tests/test_melt_heat_real.py::test_heat_capacity_at_1_bar_against_calorimetry`, `::test_density_at_1_bar` | Stebbins et al. (1984)[^cite-stebbins1984], Lange & Navrotsky (1992), Lange (1997)[^cite-lange1997] (measurements, partly inputs of the fit) | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | Entropy of melting against simulations | `tests/test_melt_heat_real.py::test_entropy_of_melting_against_3_groups` | Stixrude & Karki (2005)[^cite-stixrude2005], De Koker & Stixrude (2009)[^cite-dekoker2009] | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | Shocked melt | `tests/test_melt_heat_real.py::test_shock_states_of_the_melt` | Fei et al. (2021)[^cite-fei2021], Mosenfelder et al. (2009)[^cite-mosenfelder2009] | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | One free energy behind all columns | `tests/test_melt_heat_real.py::test_real_table_follows_one_free_energy` | 6 thermodynamic identities (analytical) | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | A second script, and the end of the melt | `tests/test_melt_heat_real.py::test_table_of_the_independent_script` | a second script (cross-code check) | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | Tables for SPIDER and Aragog | `tests/test_melt_heat_real.py::test_ps_tables_read_back` | inversion of the entropy (self-consistency) | slow tier; plot pair |
| [Heat of the MgSiO$_3$ melt](melt_heat.md) | The melt of the files stays as it is | `tests/test_melt_heat_real.py::test_the_file_option_reads_the_real_files_as_they_are` | the files | slow tier; no plot (equal numbers) |
| [Thermal state](thermal_state.md) | Adiabat integration on smooth gradients | `tests/test_adiabatic.py::TestMidpointAdiabat::test_midpoint_is_second_order`, `::test_constant_nabla_is_exact` | closed-form adiabats (analytical) | unit tier; plot pair |
| [Thermal state](thermal_state.md) | Adiabat integration on real profiles | `tests/test_adiabat_real_profiles.py::test_midpoint_adiabat_meets_the_reference_on_real_profiles` | `scipy.integrate.solve_ivp` DOP853 on the same nodes (cross-code check) | smoke tier; plot pair |
| [Thermal state](thermal_state.md) | Temperature across 1 bar | `tests/test_adiabat_real_profiles.py::test_temperature_is_continuous_across_one_bar` | continuity in the top pressure; constant-gradient adiabat with the 1 bar floor (analytical) | smoke and unit tiers; plot pair |
| [Thermal state](thermal_state.md) | Temperature lookup over the top cell | `tests/test_adiabat_real_profiles.py::test_the_lookup_follows_the_adiabat_over_an_unpadded_top_cell` and 2 more, plus `tests/test_adiabatic.py::TestAdiabatTable` and `tests/test_accepted_on.py::test_the_solve_gives_the_table_the_masses_and_the_direction_of_its_adiabat` | `scipy.integrate.solve_ivp` (DOP853) of the top layer; the padded table | smoke and unit tiers; plot pair, made only with `--validation-plots` |
| [Thermal state](thermal_state.md) | The adiabat across the mantle and ice boundary | `tests/test_ice_boundary_cut.py`, `tests/test_adiabat_real_profiles.py::test_the_adiabat_meets_the_reference_across_an_ice_boundary` and 3 more, `tests/test_ice_layer_solves.py` | piecewise power law (analytical); `scipy.integrate.solve_ivp` DOP853 with the code's and with the hydrostatic boundary pressure (cross-code check); an isothermal `Seager2007:H2O` layer, and the DOP853 reference on 2 solved planets (`Seager2007:H2O`, `PALEOS:H2O`) | unit tier; smoke tier (nightly job `main`); nightly job `paleos_adiabat` for the solved planets; 2 plot pairs, made only with `--validation-plots` |
| [Thermal state](thermal_state.md) | Temperature at the CMB and the centre | `tests/test_adiabat_centre.py::test_the_adiabat_meets_independent_integrations_at_the_cmb_and_the_centre` | `scipy.integrate.solve_ivp` DOP853 on the returned structure (cross-code check) | nightly job `main`; plot pair |
| [Thermal state](thermal_state.md) | Centre temperature over round-off starts | `tests/test_adiabat_start_spread.py::test_round_off_starts_keep_the_centre_temperature_within_17_k` | the 4 starts against each other (reproducibility) | nightly job `paleos_adiabat`; plot pair, made only with `--validation-plots` |
| [Thermal state](thermal_state.md) | Initial thermal state | none | named in the script docstrings | script figure, no test, not run in CI |

## Summary of the first-principles cases

| Case | Target | Key metric | Result |
|------|--------|------------|--------|
| Uniform-density sphere | ODE integration | $\|M_\mathrm{num} - M_\mathrm{exact}\|/M_\mathrm{exact}$ | $2 \times 10^{-15}$ (test: $< 10^{-6}$) |
| Two-layer sphere | Layer transitions | $\|M_\mathrm{num} - M_\mathrm{exact}\|/M_\mathrm{exact}$ | $3 \times 10^{-9}$ (test: $< 10^{-5}$) |
| Conservation diagnostics | Gauss + hydrostatic | Pointwise residuals | $\le 1.45 \times 10^{-13}$ (test: $< 10^{-5}$, $< 10^{-4}$) |
| Binding energy | Energy integral | $\|E_\mathrm{num} - E_\mathrm{exact}\|/\|E_\mathrm{exact}\|$ | $7 \times 10^{-6}$ (test: $< 1\%$) |
| Earth benchmark | Full solver | $R_p$, $P_c$, $g_\mathrm{surf}$ against 6371 km, 365 GPa, 9.81 m/s$^2$ | 4%, 7%, 9% |
| Mass-radius scaling | Physics | $\alpha$ in $R \propto M^\alpha$, fit from 0.5 to 10 $M_\oplus$ | 0.289 (test: $0.27 \pm 0.04$) |
| Grid and tolerance checks | Numerics | Mass error at $N = 50$ to 400 | $2$ to $3 \times 10^{-15}$ (round-off) |

Together, these 7 cases establish that:

- The ODE integrator reproduces the exact uniform-sphere solution to round-off and the two-layer solution to $3 \times 10^{-9}$
- Conservation laws (Gauss's law, hydrostatic equilibrium) hold pointwise to round-off for the uniform sphere
- The binding energy agrees with the analytic value to $7 \times 10^{-6}$
- The full solver chain (Picard + Brent + mass-radius) reproduces Earth to 4-9% with a simplified EOS
- Physical scaling laws and monotonicity constraints are respected
- The uniform-sphere error stays at round-off level over every grid and tolerance tested

These tests are independent of any tabulated EOS data, melting curves, or coupled atmosphere models. They verify the numerical machinery of Zalmoxis from first principles.

## Plots written by the tests

A case with a plot pair shows the tested values against their reference in a light and a dark version. The test writes the pair with the same numbers it asserts, or with a second solve of the same case where the note says so, through the `validation_plot` fixture of proteus-mpl. This command writes all pairs to `docs/assets/validation/`:

```console
pytest -o "addopts=" -m reference_pinned tests --validation-plots
```

The first-principles cases and the scan of the ICB case are not `reference_pinned`; this command writes their pairs:

```console
pytest -o "addopts=" tests/test_first_principles.py tests/test_polytrope_verification.py tests/test_core_two_phase.py --validation-plots
```

Without `--validation-plots` the tests write nothing: each compares the data of its plot with the committed pair, and a missing or stale file fails the test. 7 tests are the exceptions and make their plots only with the option:

- the grid start-up test, the round-off start test and the top-cell lookup test, whose numbers of passes, centre temperatures and lookups can change with round-off between platforms;
- `tests/test_adiabat_centre.py::test_the_adiabat_meets_independent_integrations_at_the_cmb_and_the_centre` (plot `adiabat_cmb_centre`);
- `tests/test_adiabat_real_profiles.py::test_the_adiabat_meets_the_reference_across_an_ice_boundary` (plot `adiabat_ice_boundary`);
- the 2 solved ice planets of `tests/test_ice_layer_solves.py`, `test_a_solved_ice_planet_is_isothermal_in_the_ice_and_meets_the_cut_reference` (plot `adiabat_ice_planet`) and `test_a_solved_tdep_ice_planet_meets_the_cut_reference` (plot `adiabat_ice_planet_tdep`).

The 3 plotted solves of `tests/test_core_two_phase_solve.py` (`test_an_earth_core_against_prem`, `test_a_two_layer_core_takes_its_icb_from_the_core_temperature_table` and `test_the_inner_core_of_a_pure_iron_core_grows_as_the_surface_cools`) compare the data of their plots with the committed pair only on macOS arm64 (`PLOT_CPU`); on another CPU they make their plots only with the option.

Script figures appear too. The sweep over 26 setups and the Newton and Picard comparison on the PROTEUS initial structure are SVG pairs in `docs/assets/validation/` (`pressure_root_sweep*.svg`, `proteus_ic_solvers*.svg`), which `tools/validation/pressure_root_sweep.py` and `tools/validation/proteus_ic_solvers.py` write through `proteus_mpl.validation.save` with its 60 kB cap; their tool tests check the plotting code on stand-in records, not the committed pairs. The 4 thermal-state figures are PNG files in `docs/img/validation/`, made by scripts under `tools/validation/`; no test writes or checks them, and they are not limited to 60 kB.

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
[^cite-luo2024]: H. Luo, C. Dorn, J. Deng, *[The interior as the dominant water reservoir in super-Earths and sub-Neptunes](https://doi.org/10.1038/s41550-024-02347-z)*, Nature Astronomy, 8, 1399-1407, 2024. [SciX](https://scixplorer.org/abs/2024NatAs...8.1399L/abstract).
[^cite-hirose2021]: K. Hirose, B. Wood, L. Vočadlo, *[Light elements in the Earth's core](https://doi.org/10.1038/s43017-021-00203-6)*, Nature Reviews Earth & Environment, 2, 645-658, 2021. [SciX](https://scixplorer.org/abs/2021NRvEE...2..645H/abstract).
[^cite-krupka1985]: K. M. Krupka, R. A. Robie, B. S. Hemingway, D. M. Kerrick, J. Ito, *Low-temperature heat capacities and derived thermodynamic properties of anthophyllite, diopside, enstatite, bronzite, and wollastonite*, American Mineralogist, 70, 249-260, 1985.
[^cite-sokolova2022]: T. S. Sokolova, P. I. Dorogokupets, A. I. Filippova, *[Equations of state of clino- and orthoenstatite and phase relations in the MgSiO$_3$ system at pressures up to 12 GPa and high temperatures](https://doi.org/10.1007/s00269-022-01212-7)*, Physics and Chemistry of Minerals, 49, 37, 2022.
[^cite-dziewonski1981]: A. M. Dziewonski, D. L. Anderson, *[Preliminary reference Earth model](https://doi.org/10.1016/0031-9201(81)90046-7)*, Physics of the Earth and Planetary Interiors, 25, 297-356, 1981. [SciX](https://scixplorer.org/abs/1981PEPI...25..297D/abstract).
[^cite-stixrude2011]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - II. Phase equilibria](https://doi.org/10.1111/j.1365-246X.2010.04890.x)*, Geophysical Journal International, 184, 1180-1213, 2011. [SciX](https://scixplorer.org/abs/2011GeoJI.184.1180S/abstract).
[^cite-stixrude2022]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermal expansivity, heat capacity and bulk modulus of the mantle](https://doi.org/10.1093/gji/ggab394)*, Geophysical Journal International, 228, 1119-1149, 2022. [SciX](https://scixplorer.org/abs/2022GeoJI.228.1119S/abstract).
[^cite-stixrude2024]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - III: the role of iron](https://doi.org/10.1093/gji/ggae126)*, Geophysical Journal International, 237, 1699-1733, 2024. [SciX](https://scixplorer.org/abs/2024GeoJI.237.1699S/abstract).
[^cite-akaogi2008]: M. Akaogi, H. Kojitani, T. Morita, H. Kawaji, T. Atake, *[Low-temperature heat capacities, entropies and high-pressure phase relations of MgSiO$_3$ ilmenite and perovskite](https://doi.org/10.1007/s00269-008-0222-x)*, Physics and Chemistry of Minerals, 35, 287-297, 2008. [SciX](https://scixplorer.org/abs/2008PCM....35..287A/abstract).
[^cite-luo2025]: H. Luo, J. Deng, *[Thermophysical States of MgSiO$_3$ Liquid up to Terapascal Pressures: Implications for Magma Oceans in Super-Earths and Sub-Neptunes](https://doi.org/10.1029/2024JE008678)*, Journal of Geophysical Research: Planets, 130, e2024JE008678, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008678L/abstract).
[^cite-lange1992]: R. A. Lange, A. Navrotsky, *[Heat capacities of Fe$_2$O$_3$-bearing silicate liquids](https://doi.org/10.1007/BF00310746)*, Contributions to Mineralogy and Petrology, 110, 311-320, 1992. [SciX](https://scixplorer.org/abs/1992CoMP..110..311L/abstract).
[^cite-stebbins1984]: J. F. Stebbins, I. S. E. Carmichael, L. K. Moret, *[Heat capacities and entropies of silicate liquids and glasses](https://doi.org/10.1007/BF00381840)*, Contributions to Mineralogy and Petrology, 86, 131-148, 1984. [SciX](https://scixplorer.org/abs/1984CoMP...86..131S/abstract).
[^cite-lange1997]: R. A. Lange, *[A revised model for the density and thermal expansivity of K$_2$O-Na$_2$O-CaO-MgO-Al$_2$O$_3$-SiO$_2$ liquids from 700 to 1900 K: extension to crustal magmatic temperatures](https://doi.org/10.1007/s004100050345)*, Contributions to Mineralogy and Petrology, 130, 1-11, 1997. [SciX](https://scixplorer.org/abs/1997CoMP..130....1L/abstract).
[^cite-stixrude2005]: L. Stixrude, B. Karki, *[Structure and Freezing of MgSiO$_3$ Liquid in Earth's Lower Mantle](https://doi.org/10.1126/science.1116952)*, Science, 310, 297-299, 2005. [SciX](https://scixplorer.org/abs/2005Sci...310..297S/abstract).
[^cite-dekoker2009]: N. de Koker, L. Stixrude, *[Self-consistent thermodynamic description of silicate liquids, with application to shock melting of MgO periclase and MgSiO$_3$ perovskite](https://doi.org/10.1111/j.1365-246X.2009.04142.x)*, Geophysical Journal International, 178, 162-179, 2009. [SciX](https://scixplorer.org/abs/2009GeoJI.178..162D/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-mosenfelder2009]: J. L. Mosenfelder, P. D. Asimow, D. J. Frost, D. C. Rubie, T. J. Ahrens, *[The MgSiO$_3$ system at high pressure: Thermodynamic properties of perovskite, postperovskite, and melt from global inversion of shock and static compression data](https://doi.org/10.1029/2008JB005900)*, Journal of Geophysical Research: Solid Earth, 114, B01203, 2009. [SciX](https://scixplorer.org/abs/2009JGRB..114.1203M/abstract).
