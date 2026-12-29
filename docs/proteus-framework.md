---
title: Zalmoxis in the PROTEUS framework
---

<h1 align="center">
    <a href="https://proteus-framework.org">
    <div>
        <img class="logo-light" src="https://cdn.jsdelivr.net/gh/FormingWorlds/PROTEUS@main/docs/assets/proteus-lockup-light-transparent.png" style="vertical-align: middle;" width="60%" alt="PROTEUS"/>
        <img class="logo-dark" src="https://cdn.jsdelivr.net/gh/FormingWorlds/PROTEUS@main/docs/assets/proteus-lockup-dark-transparent.png" style="vertical-align: middle;" width="60%" alt="PROTEUS"/>
    </div>
    </a>
</h1>


Zalmoxis is the **interior structure module** of [PROTEUS](https://proteus-framework.org/PROTEUS) (/ˈproʊtiəs/, PROH-tee-əs), a modular Python framework for the coupled evolution of the atmospheres and interiors of rocky planets and exoplanets. A schematic of PROTEUS components and corresponding modules can be found below. Click any module in the diagram to open its documentation, or navigate to it from the sidebar.
<br>

<object type="image/svg+xml" data="https://cdn.jsdelivr.net/gh/FormingWorlds/PROTEUS@main/docs/assets/proteus_modules_schematic.svg" class="mod-diagram mod-diagram--light" aria-label="PROTEUS module schematic (light mode)">PROTEUS module schematic (light mode)</object>
<object type="image/svg+xml" data="https://cdn.jsdelivr.net/gh/FormingWorlds/PROTEUS@main/docs/assets/proteus_modules_schematic_darkmode.svg" class="mod-diagram mod-diagram--dark" aria-label="PROTEUS module schematic (dark mode)">PROTEUS module schematic (dark mode)</object>

<p style="text-align: center;"><strong>Schematic of PROTEUS components and corresponding modules.</strong></p>

## Where Zalmoxis sits in a coupled run

In a PROTEUS coupled run, three submodules deliver mantle physics in a fixed per-iteration order:

| Submodule | Role | State variable |
|---|---|---|
| **Outgassing** (CALLIOPE / atmodeller) | Volatile partitioning between magma ocean and atmosphere | $X_i^\mathrm{melt}$, $X_i^\mathrm{atm}$ |
| **Zalmoxis** | Static structure: hydrostatic equilibrium, mass-radius, density, gravity, $R_\mathrm{cmb}$, $P_\mathrm{cmb}$ | $\rho(r)$, $g(r)$, $P(r)$ |
| **Aragog** or **SPIDER** | Thermal evolution: entropy ODE, $T(r)$ trajectory, surface heat flux | $S(r)$, $T(r)$ |

Zalmoxis is the slowest of the three, so in the main loop PROTEUS re-solves it when a trigger fires (a change $\Delta \phi$ in the global melt fraction, a change $\Delta T_\mathrm{magma}$ in the magma temperature, a change in the dissolved H$_2$ or H$_2$O, the time since a failed solve, or the time since the last call), rather than at every iteration.

The atmosphere is closed by AGNI, JANUS, or a dummy radiative-balance module, depending on the configuration; the surface temperature couples back into the entropy ODE.

---

## Quick links into the coupling docs

The two pages dedicated to PROTEUS coupling are:

<div class="grid cards" markdown>

-   :material-rocket-launch: **How to couple Zalmoxis to PROTEUS**

    Practical TOML recipe: minimal `[interior_struct]` block, IC modes (including the new `liquidus_super` anchor), Newton outer solver, equilibration, update triggers, mesh smoothing, JAX path, the `--deterministic` flag, common pitfalls.

    [Go to the how-to](How-to/proteus_coupling.md)

-   :material-book-open-variant: **Theory of the coupling**

    Per-iteration control flow with diagram, the dict the wrapper passes to `zalmoxis.solver.main()`, the `liquidus_super` IC anchored on the liquidus of the mantle EOS (Fei et al. (2021)[^cite-fei2021] for PALEOS at depth) and the Noack & Lasbleis (2020)[^cite-noack2020] mass-aware super-Earth fallback, the `zalmoxis_output.dat` schema contract, volatile-profile $\phi(r)$ blending, the Newton outer-solver default, the JAX path subtleties.

    [Go to the explainer](Explanations/proteus_coupling.md)

</div>

For the PROTEUS-side documentation (config schema, orchestrator behavior, atmosphere modules, etc.), see [proteus-framework.org/PROTEUS](https://proteus-framework.org/PROTEUS).

---

## Standalone vs PROTEUS-coupled

Zalmoxis is also a fully self-contained tool for one-off mass-radius modelling and parameter sweeps. The two modes are configured independently:

| Mode | Entry point | Configuration |
|---|---|---|
| **Standalone** | `python -m zalmoxis -c input/<cfg>.toml` | TOML sections `[InputParameter]`, `[AssumptionsAndInitialGuesses]`, `[EOS]`, `[Calculations]`, `[IterativeProcess]`, `[PressureAdjustment]`, `[Output]`. Documented under [Configuration](How-to/configuration.md). |
| **PROTEUS-coupled** | `proteus start -c <run>.toml` | PROTEUS-side TOML sections `[planet]`, `[interior_struct]`, `[interior_struct.zalmoxis]`, plus the relevant `[interior_energetics]`, `[outgas]`, `[atmos]` blocks. The Zalmoxis-side sections above are not read. Documented in [Coupling to PROTEUS](How-to/proteus_coupling.md). |

The EOS identifier strings (`PALEOS:iron`, `Seager2007:MgSiO3`, `Chabrier:H`, `Analytic:graphite`, etc.) are common to both modes; only the TOML scaffolding around them differs.

---

## Where the wrapper code lives

Zalmoxis is invoked from PROTEUS via:

- `proteus/interior_struct/zalmoxis.py`: the wrapper that builds the call-time dict, calls `zalmoxis.solver.main()`, writes the Aragog mesh file, and validates the schema contract on `zalmoxis_output.dat`.
- `proteus/config/_struct.py`: the attrs-based schema for `[interior_struct.zalmoxis]`. All options documented in the how-to map back to fields here.
- `proteus/interior_energetics/wrapper.py`: hosts `equilibrate_initial_state()`, the pre-main-loop CALLIOPE + Zalmoxis convergence loop.

These files live in the [PROTEUS repository](https://github.com/FormingWorlds/PROTEUS), not in Zalmoxis. Their per-symbol API documentation is rendered in the PROTEUS docs; this site documents the Zalmoxis side of the contract.

[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy and Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
