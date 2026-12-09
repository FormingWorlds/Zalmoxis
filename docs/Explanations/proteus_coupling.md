# Coupling to PROTEUS

This page is the **theory** of how Zalmoxis plugs into a PROTEUS coupled run: where the structure solver sits in the per-iteration sequence, what the wrapper does on init and on every dynamic update, which `hf_row` keys it consumes and produces, and which known coupling problems a user can meet. For the practical TOML recipe, see the [PROTEUS coupling how-to](../How-to/proteus_coupling.md).

When Zalmoxis runs inside PROTEUS, the coupling is at the **function-call level**, not at the file level. PROTEUS does not write a Zalmoxis TOML, does not invoke `python -m zalmoxis`, and does not read `output/planet_profile.txt`. The wrapper in `proteus/interior_struct/zalmoxis.py` builds a Python dict from the PROTEUS configuration and calls `zalmoxis.solver.main()` (or `solve_miscible_interior()` when the global-miscibility path is active). State exchange happens through the shared `hf_row` dictionary, plus one file (`zalmoxis_output.dat`) that Aragog reads back as its mantle mesh.

## Where Zalmoxis sits in the iteration

PROTEUS's main loop in `src/proteus/proteus.py` (the `start()` method, lines ~540 onwards) walks each module in a fixed order. Zalmoxis is invoked twice per loop family: once on init (via `solve_structure` and the equilibration loop), and during the main loop as an optional structure refresh **after the interior thermal solve and after `Time` has been advanced**. The relevant slice is:

```python
# Per main-loop iteration (init_stage = False, post-equilibration)

# 1. Interior thermal evolution: SPIDER or Aragog or dummy
run_interior(self.directories, self.config, self.hf_all,
             self.hf_row, self.interior_o, write_data=is_snapshot)

# 2. Advance simulation time using the interior step
self.hf_row['Time']     += self.interior_o.dt
self.hf_row['age_star'] += self.interior_o.dt

# 3. Optional structure refresh (Zalmoxis, when a trigger fires)
if (not self.init_stage
    and self.config.interior_struct.module == 'zalmoxis'
    and self.config.interior_struct.zalmoxis.update_interval > 0):
    update_structure_from_interior(self.directories, self.config,
                                   self.hf_row, self.interior_o, ...)

# 4. Orbit and tides
run_orbit(self.hf_row, self.config, self.directories, self.interior_o)

# 5. Stellar flux (instellation, spectrum)
update_stellar_quantities(...)
get_new_spectrum(...)

# 6. Atmospheric escape (ZEPHYRUS), only after init_loops + 2 iters
run_escape(...)

# 7. Outgassing: CALLIOPE / atmodeller / crystallized / desiccated branch
run_outgassing(self.directories, self.config, self.hf_row)

# 8. Atmosphere radiative transfer (AGNI / JANUS)
run_atmosphere(...)
```

Two ordering details matter for how the wrapper reads `hf_row`. First, the interior thermal solver updates `T_magma`, `Phi_global`, `T_surf`, `T_core`, and `F_int` **before** the Zalmoxis trigger fires, so the structure update sees the most recent thermal state. Second, `Time` is advanced **before** the trigger, so any "elapsed since last update" comparison inside `update_structure_from_interior` is referenced against the new time. The `interior_o.last_successful_struct_time` clock is the partner anchor and is only advanced when a Zalmoxis re-solve actually converges.

Zalmoxis is the most expensive of the per-iteration submodules (5 to 60 s depending on mass and EOS; CALLIOPE is tens of milliseconds, AGNI seconds-to-minutes), so the wrapper re-solves it on physical-state-change triggers rather than at every iteration. See [dynamic update triggers](#dynamic-update-triggers) below.

## What the PROTEUS wrapper does

The wrapper is split between two files. `src/proteus/interior_struct/zalmoxis.py` builds the Zalmoxis input dict, resolves the EOS material dictionary, drives the structure solve (either `solve_miscible_interior` or the standard solver path), and writes the Aragog mesh file `zalmoxis_output.dat`. `src/proteus/interior_energetics/wrapper.py` contains the orchestration: `equilibrate_initial_state` (init-time CALLIOPE+Zalmoxis loop), `solve_structure` (initial structure solve dispatcher), and `update_structure_from_interior` (main-loop trigger evaluation, fall-back logic, mass-anchor check, mesh blending). The split is functional, not modular: the interior-struct file is the lower-level Zalmoxis adapter, and the interior-energetics wrapper is the orchestration glue that ties Zalmoxis to whichever energetics module is active. SPIDER and Aragog both call into the same `update_structure_from_interior`.

The wrapper builds the Zalmoxis input dict fresh on every call from `config` and `hf_row`. PROTEUS does not mutate the shared `Config` object at runtime (the one documented exception is `config.orbit.module = 'dummy'` during the initial structure solve, restored in a `finally`). Where a temporary override is needed (for instance, SPIDER coupling forcing `adiabatic` mode for a T-dependent mantle EOS), the wrapper accepts a `temperature_mode_override` kwarg that takes effect for that single call only.

### 1. Initial structure solve

`solve_structure(dirs, config, hf_all, hf_row, outdir)` dispatches on `config.interior_struct.module`. For `zalmoxis`, it calls `determine_interior_radius_with_zalmoxis`, which temporarily sets `config.orbit.module = 'dummy'` for the duration of the structure solve so orbital-feedback hooks do not fire on a planet whose radius has not yet converged. (This single mutation of the shared `Config` object is a known pattern documented in the project rules; the wrapper restores `config.orbit.module` in a `finally` block.) The result is a `hf_row` populated with `R_int`, `R_core`, `M_int`, `M_core`, `gravity`, `P_center`, `P_cmb`, `core_density`, `core_heatcap`, and the EOS-consistent T(r) anchors.

### 2. Init equilibration loop

`equilibrate_initial_state(dirs, config, hf_row, outdir)` iterates CALLIOPE outgassing and Zalmoxis structure until the interior radius and surface pressure are mutually consistent. Each iteration calls `calc_target_elemental_inventories`, then `run_outgassing`, then `zalmoxis_solver`, and checks $|\Delta R / R| < $ tolerance and $|\Delta P / P| <$ tolerance (`equilibrate_tol`, default $0.01$). After convergence (or `equilibrate_max_iter` exhaustion, default 15), `generate_spider_tables()` regenerates the SPIDER P-S lookup tables against the final composition. See [the dedicated section](#initial-condition-equilibration-loop).

### 3. Per-iteration update

`update_structure_from_interior(dirs, config, hf_row, interior_o, last_struct_time, last_Tmagma, last_Phi)` is the function called from the main loop. It evaluates the trigger conditions (see [Dynamic update triggers](#dynamic-update-triggers)). When fired, it does the following in order.

1. Build an interpolating `temperature_function(r, P)` from `interior_o.radius` and `interior_o.temp` (staggered-node T from the energetics solver), holding T constant at `T_cmb` for $r \le R_\mathrm{cmb}$ to cover the core region.
2. Build a sorted r-indexed `temperature_arrays = (r_arr, T_arr)` tuple by reversing `interior_o.radius` to ascending order and applying an explicit `argsort` so `jnp.interp` sees a strictly increasing $r$.
3. Atomically snapshot `zalmoxis_output.dat` to `.prev`, snapshot `dirs['spider_mesh']` to `.prev`, and snapshot the current `hf_row` structure scalars (`R_int`, `M_int`, `M_core`, `M_core_solve`, `core_density`, `M_mantle`, `P_surf`, `R_core`, `P_center`, `P_cmb`, `gravity`, `rho_avg`) into a local `_saved_structure` dict.
4. Call `zalmoxis_solver(config, outdir, hf_row, num_spider_nodes=..., temperature_function=temperature_function, temperature_arrays=(r_arr, T_arr))`. `zalmoxis_solver` forwards the callable to Zalmoxis, or `None` in its place on JAX-viable EOS and volatile layouts with `use_jax = true`. With `use_jax = true`, Zalmoxis takes T from the arrays and ignores `temperature_function`; with `use_jax = false`, it ignores the arrays and uses `temperature_function` (see [Outer solver and JAX path](#outer-solver-and-jax-path)).
5. On success, run the mass-anchor check `|M_int / M_int_target - 1| < 3e-3` (`_ZALMOXIS_MASS_ANCHOR_TOL`). The limit equals the default of `solver_tol_outer` ($3 \times 10^{-3}$), the mass tolerance of the outer solve, and it also holds when `solver_tol_outer` is set looser. On a violation the wrapper raises `RuntimeError` and routes through the same fall-back path as a non-converged solve, so a too-loose-converged result never reaches the next iteration.
6. Clear `hf_row['_structure_stale']` and update `interior_o.last_successful_struct_time` (the anchor for `update_stale_ceiling`).

On any `RuntimeError` (Zalmoxis non-convergence, schema violation, mass-anchor violation), the wrapper restores the saved structure scalars, restores `zalmoxis_output.dat` and the SPIDER mesh from their `.prev` files, sets `hf_row['_structure_stale'] = True`, and increments a module-level `_zalmoxis_fail_count`. After 8 consecutive failures (`_ZALMOXIS_MAX_CONSECUTIVE_FAILS`) the run aborts. On the first success, the streak resets to 0 and is logged for post-hoc analysis.

### 4. Mesh blending

After a successful re-solve with SPIDER, `blend_mesh_files` (in `interior_energetics/spider.py`) caps the per-update fractional radius shift of the SPIDER mesh file at `mesh_max_shift` (default 0.05 = 5%). When the requested shift exceeds the cap, the file is post-modified in place to a partial blend, and `dirs['mesh_shift_active']` is set to `True` so the [mesh-convergence trigger](#dynamic-update-triggers) refires on the next iteration with the floor bypassed. With Aragog the solve writes no SPIDER mesh file, so no mesh is blended. See [Mesh handover and blending](#mesh-handover-and-blending).

## State exchange (`hf_row` reads and writes)

Zalmoxis reads the current planet state from `hf_row`, runs its structure solve, and writes back the converged structure quantities. Two separate kwarg surfaces feed Zalmoxis: the dict built by `load_zalmoxis_configuration` (TOML-derived inputs) and the runtime-derived T(r) profile. The runtime-derived T(r) is supplied by the main-loop path only.

### Reads from `hf_row`

| Key | Meaning | Used for |
|---|---|---|
| `T_magma` | Current magma-ocean T [K] | Trigger decision (`update_dtmagma_frac`); not passed to Zalmoxis directly. |
| `Phi_global` | Global melt fraction [0, 1] | Trigger decision (`update_dphi_abs`). |
| `M_int` | Interior mass [kg] | Used in fall-back accounting and mass-anchor check. |
| `M_core` | Core mass [kg] | Same. |
| `R_int` | Interior radius [m] | Equilibration convergence, scalar override for atmosphere BC. |
| `P_cmb` | CMB pressure [Pa] | Resolves $T_\mathrm{cmb}$ in `liquidus_super` mode (Fei et al. (2021)[^cite-fei2021] liquidus at $P_\mathrm{cmb}$). On the very first call uses a Noack & Lasbleis (2020)[^cite-noack2020] mass-aware fallback. |
| `P_surf` | Surface pressure [bar in `hf_row`, scaled to Pa internally] | Atmospheric BC for the structure solve, when finite and positive. |
| `H2O_kg_total`, `CO2_kg_total`, ... | Volatile inventory [kg] | Subtracted from `mass_tot * M_earth` to give the dry interior `planet_mass` passed to Zalmoxis. |
| `H2O_kg_liquid`, `H2_kg_liquid` | Dissolved volatile masses [kg] | Build the `VolatileProfile` when `dry_mantle = false`. |
| `T_eqm`, `f_accretion`, `f_differentiation` | Accretion-mode IC inputs | Drive the initial thermal state of White & Li (2025)[^cite-white2025] when `temperature_mode = "accretion"`. |

### Writes to `hf_row`

| Key | Meaning |
|---|---|
| `R_int` | Top-of-mantle (interior surface) radius [m] |
| `R_core` | CMB radius [m] |
| `M_int` | Total interior mass [kg], reported by Zalmoxis |
| `M_core` | Mass inside `R_core`, the first grid node at or above the core mass of the solve [kg] |
| `M_core_solve` | Core mass of the solve (`cmb_mass`) [kg] |
| `M_int_target` | The dry mass Zalmoxis was instructed to converge toward (= `mass_tot * M_earth - M_volatiles`) |
| `gravity` | Surface gravity [m s$^{-2}$] |
| `P_surf` | Atmospheric pressure at the structure-side top-of-mantle [bar] |
| `P_center` | Center pressure [Pa] |
| `P_cmb` | Core-mantle boundary pressure [Pa] |
| `core_density` | `M_core` divided by the volume inside `R_core` [kg m$^{-3}$], the self-consistent core density |
| `core_heatcap` | Either 450 J kg$^{-1}$ K$^{-1}$ (Dulong-Petit iron, when `core_heatcap = "self"`) or the configured numeric value |
| `rho_avg` | Volume-averaged interior density [kg m$^{-3}$] |
| `_structure_stale` | Flag consumed by `Aragog.setup_or_update_solver` to detect fall-back state |
| `T_cmb_initial`, `T_surf_accr`, `T_surface_initial` | Accretion-mode thermal-state outputs (only when `temperature_mode = "accretion"`) |
| `_initial_T_profile`, `_initial_T_radii`, `_initial_T_pressure` | Adiabatic T(r) profile arrays for the energetics solver IC |
| `R_solvus`, `T_solvus`, `P_solvus`, `X_H2_int` | Global-miscibility binodal outputs (only when `global_miscibility = true`) |

**Padded profiles in a coupled run.** A structure whose integration stops at $P = 0$ before the outer radius is padded: the nodes past the stop hold $P = 0$, and the result has `padded = True` ([Padded accepts](process_flow.md#padded-accepts)).
PROTEUS does not read `padded`.
It reads the profiles and the convergence flags.
On the JAX path with Aragog temperature arrays, `zalmoxis_solver` in `src/proteus/interior_struct/zalmoxis.py` rebuilds the density and temperature columns and evaluates a node with $P = 0$ at the target surface pressure; on the other paths a padded node keeps $P = 0$.
Zalmoxis logs a warning when it returns a converged padded profile.

The full set of TOML-derived inputs the wrapper translates is in `load_zalmoxis_configuration` (see `interior_struct/zalmoxis.py` lines ~420-564). Every TOML key from `[interior_struct]` and `[interior_struct.zalmoxis]` lands either in the Zalmoxis dict, in a derived helper (`mushy_zone_factors`, `_resolve_zalmoxis_temperature_mode`, `_resolve_zalmoxis_cmb_temperature`), or in a runtime check (the JAX-disable path on init / equilibration calls depends on whether the caller supplied `temperature_arrays`).

## Initial-condition anchors

A coupled run's first iteration is the hardest. The structure solve and the energetics initial entropy must agree on $T(r)$, $P(r)$, $R_\mathrm{cmb}$, and $M_\mathrm{core}$ before SPIDER or Aragog takes its first time step. PROTEUS supports several IC (initial condition) modes. The default is `liquidus_super`, the most physically grounded option for hot magma-ocean ICs; the `dummy` input and the grid test setup of PROTEUS use `adiabatic_from_cmb`.

`liquidus_super` mode anchors the CMB temperature to the MgSiO$_3$ liquidus at the converged $P_\mathrm{cmb}$, plus a configurable excess representing super-liquidus thermal state:

$$
T_\mathrm{cmb} = T_\mathrm{liq}^\mathrm{Fei2021}(P_\mathrm{cmb}) + \Delta T_\mathrm{super}
$$

where $T_\mathrm{liq}^\mathrm{Fei2021}$ is the Belonoshko et al. (2005)[^cite-belonoshko2005] / Fei et al. (2021) piecewise Simon-Glatzel liquidus exposed via `zalmoxis.melting_curves.paleos_liquidus`, and `delta_T_super` defaults to 500 K (set to 0 to anchor the IC adiabat exactly at the liquidus).
Zalmoxis then integrates the adiabat *upward* from $(R_\mathrm{cmb}, T_\mathrm{cmb})$ rather than downward from a surface anchor.
Only the mantle follows this adiabat: the core nodes carry the surface temperature $T_\mathrm{surf}$, because the energetics solver computes the core temperature itself.

Why this matters: a surface-anchored adiabat gets the deep-mantle $T$ wrong by hundreds of K when the surface $T$ is uncertain (atmospheres at 2000 to 3500 K), but the deep-mantle $T_\mathrm{cmb}$ is well-constrained by the liquidus plus a physical excess.
Anchoring upward fixes the well-known quantity and lets the surface $T$ float to whatever the radiative balance demands.

On the very first call, before Zalmoxis has populated `hf_row['P_cmb']`, the wrapper estimates $P_\mathrm{cmb}$ from the Noack & Lasbleis (2020) mass-aware scaling.
An Earth-only fixed $P_\mathrm{cmb}$ would bias the iter-0 $T_\mathrm{cmb}$ at 5 $M_\oplus$ by hundreds of K; the mass-aware fallback keeps super-Earth ICs anchored at the right deep-mantle temperature.
After one round-trip through Zalmoxis the converged $P_\mathrm{cmb}$ replaces the fallback estimate.

The other modes (`adiabatic`, `adiabatic_from_cmb`, `accretion`, `isentropic`) follow analogous strategies.
`adiabatic` is surface-anchored from `tsurf_init`.
`accretion` solves the structure adiabatically and then overlays White & Li (2025)[^cite-white2025] accretion thermal state with `f_accretion`, `f_differentiation` partitioning, populating `T_cmb_initial`, `T_surf_accr`, `DeltaT_accretion`, `DeltaT_differentiation`, `DeltaT_adiabat`, and the `_initial_T_profile` array consumed by Aragog's `_set_entropy_ic`.
`isentropic` (CHILI protocol) means the energetics solver consumes `ini_entropy` directly, decoupling the structure-solve T(r) from the entropy IC.

## Initial-condition equilibration loop

The volatile partitioning must also agree with the structure-derived $M_\mathrm{mantle}$. PROTEUS runs a CALLIOPE + Zalmoxis loop in `proteus.interior_energetics.wrapper.equilibrate_initial_state()`:

```python
for i in range(equilibrate_max_iter):
    R_old, P_old = hf_row['R_int'], hf_row['P_surf']

    # 1. Volatile partitioning: recompute elemental targets and
    #    run CALLIOPE to get atmosphere/melt distribution.
    calc_target_elemental_inventories(dirs, config, hf_row)
    run_outgassing(dirs, config, hf_row)

    # 2. Re-compute structure with updated composition. The
    #    VolatileProfile is rebuilt inside zalmoxis_solver from hf_row.
    cmb_radius, spider_mesh_file = zalmoxis_solver(
        config, outdir, hf_row, num_spider_nodes=num_spider_nodes,
    )

    # 3. M_mantle is not written by zalmoxis_solver; recompute it so
    #    the next CALLIOPE call sees an up-to-date mantle reservoir.
    hf_row['M_mantle'] = hf_row['M_int'] - hf_row['M_core']

    # 4. Convergence check on the two outputs that close the
    #    structure-outgassing loop.
    delta_R = abs(R_new - R_old) / R_old
    delta_P = abs(P_new - P_old) / P_old
    if delta_R < tol and delta_P < tol:
        break
```

The reason this loop exists: the first CALLIOPE call needs $M_\mathrm{mantle}$ to solve volatile partitioning, but $M_\mathrm{mantle}$ comes from Zalmoxis.
The first Zalmoxis call needs $P_\mathrm{surf}$ and the dissolved-volatile inventory to solve structure, but those come from CALLIOPE.
The two converge by iteration; with `equilibrate_tol = 0.01`, $R_\mathrm{int}$ and $P_\mathrm{surf}$ each change by less than 1% per iteration at the fixed point.

After equilibration, `generate_spider_tables()` regenerates the SPIDER P-S lookup tables against the final composition, so SPIDER's first time step (and, when Aragog is the energetics module, Aragog's `_verify_entropy_ic` path) reads tables consistent with the equilibrated structure. The mesh path is also published into `dirs['spider_mesh']`, with a `.prev` copy created so that the very first dynamic-update fall-back has a valid baseline if Zalmoxis fails on iteration 1 of the main loop.

The equilibration loop runs only when `interior_struct.zalmoxis.equilibrate_init = true` (default). With `equilibrate_init = false`, the wrapper performs a single Zalmoxis call and trusts the user's TOML to be self-consistent. Practically, `equilibrate_init = false` is reserved for restart-style runs where the IC file already contains a converged structure and outgassing state, or for benchmark configs where bypassing the loop is part of the test protocol.

### Starting each call from the previous structure

Each Zalmoxis call of the loop solves the same planet again, with a new surface pressure and volatile inventory, so the wrapper (`proteus.interior_struct.zalmoxis`) starts it from the structure of the call before.
The returned `density` and `radii` start the density iteration.
The returned `radii`, `pressure` and `mass_enclosed` go to `main` as `adiabat_seed` when the installed Zalmoxis takes that argument.
With the seed, a re-solve skips the Newton root and the blend ramp; [Secant tail and seeded re-solve](process_flow.md#secant-tail-and-seeded-re-solve) explains how.
The wrapper keeps one structure per planet, which it identifies by `planet.mass_tot`, `interior_struct.core_frac` and `interior_struct.zalmoxis.mantle_mass_fraction`.
The re-solves of the main loop take the interior temperature of the energetics module, so Zalmoxis computes no adiabat there and does not use the seed.

### Equilibration pathologies

Two convergence pathologies show up at the equilibration stage and indicate a deeper config problem rather than a tolerance issue.

First, alternating $R_\mathrm{int}$ across iterations (oscillation rather than damped approach) usually means the volatile EOS extension and the dry mantle EOS produce inconsistent compressibility at the IC P-T, often when an ice-layer EOS is enabled with an inappropriate `mantle_mass_fraction`.

Second, $P_\mathrm{surf}$ stuck at a hard ceiling (typically 1 GPa from the fallback path inside `_get_target_surface_pressure`) means CALLIOPE is producing a runaway pressure that the Zalmoxis structure cannot accommodate; this typically points at a `volatile_mode = "elements"` budget inconsistent with the planet's temperature mode (for instance, a 100-Earth-ocean H budget at $T_\mathrm{surf} = 4000$ K with a non-soluble fO$_2$ buffer).

## Dynamic update triggers

Re-solving Zalmoxis costs 5 to 60 seconds depending on mass and EOS, which is non-negligible if the coupling loop runs $10^4$ to $10^5$ iterations. PROTEUS decides whether to re-solve Zalmoxis from a small set of conditions evaluated at every iteration, composed with OR plus a time-floor AND:

```python
fire_resolve = (
    (mesh_shift_active AND elapsed >= mesh_convergence_interval)
    OR (elapsed >= update_interval)
    OR (Time - last_successful_struct_time >= update_stale_ceiling)
    OR (|Phi_global - last_Phi| >= update_dphi_abs)
    OR (|T_magma - last_Tmagma| / last_Tmagma >= update_dtmagma_frac)
    OR (|d w_volatile| / w_volatile >= 0.05)   # H2 / H2O dissolved fractions
) AND (elapsed >= update_min_interval)
```

| Trigger | Default | Purpose |
|---|---|---|
| `update_interval` | $10^9$ yr | Ceiling on time since last call. The default effectively disables the ceiling for paper runs that update only on the dynamical triggers below; production CHILI runs use $10^4$ to $10^5$ yr. Setting `update_interval = 0` disables dynamic updates entirely. |
| `update_min_interval` | 0 yr | Floor on time since last call. Prevents thrashing when several triggers fire on consecutive iterations. The non-routine triggers (mesh convergence, stale ceiling) bypass this floor. |
| `update_dphi_abs` | 0.05 | Phase-change trigger on $\|\Delta\Phi_\mathrm{global}\|$. |
| `update_dtmagma_frac` | 0.05 | Thermal trigger on $\|\Delta T_\mathrm{magma}\| / T_\mathrm{magma}$. |
| `update_stale_ceiling` | $2.5 \times 10^4$ yr | Recovery trigger: if the time since the last *successful* re-solve (anchored on `interior_o.last_successful_struct_time`, not on every call) exceeds this, fire regardless of the dynamical state. Without this, a streak of fall-backs can keep `last_struct_time` advancing while the cached structure stretches across an entire `update_interval` window. Set to 0 to disable. |
| `mesh_convergence_interval` | 10 yr | When `mesh_max_shift` clamps the per-update radius shift, the resulting partial blend is itself a non-converged state. The wrapper sets `mesh_shift_active = True`, and on the next iteration this short-elapsed trigger fires (bypassing `update_min_interval`) so the mesh continues to converge. |
| Composition (H$_2$, H$_2$O) | $\|\Delta w / w\| \ge 0.05$ | Triggers when the dissolved mass fraction of H$_2$ or H$_2$O shifts by 5% of its previous value, since the volatile-profile-extended mantle EOS density depends on $w$. |

The triggers are evaluated only outside the init stage. During init equilibration, `equilibrate_initial_state` calls Zalmoxis directly and bypasses the trigger logic entirely.

The trigger semantics deserve a worked example.
Imagine a 1 $M_\oplus$ wet run with `update_interval = 5e4` yr, `update_dphi_abs = 0.05`, `update_dtmagma_frac = 0.05`.
In the first $\sim 10^4$ yr after IC, $\Phi_\mathrm{global}$ drops fast (from 1.0 to roughly 0.7) and the $\mathrm{d}\Phi$ trigger fires every few hundred years.
As the rheological transition is approached (around $\Phi \sim 0.4$), $T_\mathrm{magma}$ falls steeply and the $\mathrm{d}T/T$ trigger takes over.
Below the rheological transition, the planet enters the long mushy plateau ($\Phi \sim 0.05$ to $0.1$) where neither $\Phi$ nor $T_\mathrm{magma}$ change much per iteration, and the `update_interval` ceiling (or `update_stale_ceiling` if a fall-back streak intervenes) becomes the dominant trigger.
This is the regime where the wall-time cost of Zalmoxis is most exposed; a too-tight `update_interval` can dominate the run wall, while a too-loose interval lets the structure drift away from the live $T(r)$.

## Mesh handover and blending

When `interior_energetics.module = "aragog"` (or `"spider"`) and `update_interval > 0`, Zalmoxis writes a fresh mesh file `zalmoxis_output.dat` (5-column TSV: `r`, `P`, `rho`, `g`, `T`) on each re-solve. Aragog reads this file inside `solver.reset()` to rebuild its mass-coordinate mesh. SPIDER reads a separately-written mesh file produced by `write_spider_mesh_file`, which includes the same columns sub-sampled to SPIDER's basic-node count.

Three contracts must hold at the file handover boundary, enforced by `validate_zalmoxis_output_schema`:

1. **Top-of-mantle radius equality**: `r_file[-1] == hf_row['R_int']` to relative tolerance $10^{-6}$. This is essentially exact because both come from the same `planet_radius` variable inside `zalmoxis_solver`; a violation indicates file corruption, column-swap, or truncation.
2. **Mantle mass**: `M_int - M_core` equals the mantle mass above `R_core` to relative tolerance $5 \times 10^{-2}$. `zalmoxis_solver` passes as the mantle mass `mass_enclosed[-1] - mass_enclosed[cmb_index]`, from the arrays that give `M_int` and `M_core`. So in a PROTEUS run this contract is an identity check of those 2 writes; it does not check the arrays or the choice of the CMB node. A call without the mantle mass integrates $\int 4 \pi r^2 \rho \, dr$ over the file nodes. No PROTEUS call path makes such a call; for it, the 5 % tolerance stops gross corruption (a column swap, a truncated file). `blend_mesh_files` writes only the SPIDER mesh file, after this check. The mass contract of the coupling is the mass-anchor check of the wrapper, $\lvert M_\mathrm{int} / M_\mathrm{int,target} - 1 \rvert < 3 \times 10^{-3}$ (`_ZALMOXIS_MASS_ANCHOR_TOL`).
3. **Bottom radius**: `r_file[0]` equals `hf_row['R_core']` within the mesh tolerance of Aragog, $\max(1\,\mathrm{m}, 10^{-9} (R_\mathrm{int} - R_\mathrm{core}))$.

With SPIDER, `mesh_max_shift` (default 0.05 = 5%) caps the fractional radius shift of the SPIDER mesh file between consecutive Zalmoxis writes; with Aragog no mesh is blended, so the cap does not act.
The motivation is that SPIDER's BDF integrator penalises abrupt mesh changes; a 30% radius update from one iteration to the next during the rheological transition can spike `T_magma` and `Phi_global` discontinuously, kicking the entropy solver onto a wrong P-S branch.
Capping the per-update shift forces Zalmoxis and SPIDER to converge across several iterations.
The mesh-convergence trigger (above) ensures the unfinished blend gets refined on a fast cadence (default 10 yr) instead of waiting a full `update_interval`.

!!! note "Resume + ULP radius drift"
    Aragog's `_validate_eos_radius_range` in `aragog/src/aragog/solver/entropy_solver.py` (lines ~91-110) checks that the EOS-table radius range agrees with the live mesh `inner_radius` / `outer_radius`. The check uses the mesh tolerance of contract 3 above, $\max(1\,\mathrm{m}, 10^{-9} (R_\mathrm{int} - R_\mathrm{core}))$, in metres. When resuming from a saved snapshot, Zalmoxis recomputes `inner` and `outer` from the live planet state while the EOS table radii are frozen at the launch-time mesh, so single-ULP drift between the two is possible. If you see `External EOS radius range [..., ...] m inconsistent with mesh bounds [..., ...] m` on a resume, regenerate the mesh by re-running Zalmoxis with the current planet radius rather than reusing the stale table.

## EOS table generation

Zalmoxis writes EOS tables for both energetics modules as part of the structure solve.

**SPIDER P-S tables.** `generate_spider_tables(config, outdir)` in `interior_struct/zalmoxis.py` produces P-S lookup tables for density, temperature, heat capacity, thermal expansivity, and the adiabatic gradient, plus solidus/liquidus phase boundaries in S(P) form. The path supports two PALEOS layouts:

1. `paleos_unified` (for example `PALEOS:MgSiO3`): single P-T table covering both phases plus the mushy zone. Solidus is derived from `mushy_zone_factor * liquidus`.
2. `PALEOS-2phase:<solid>` (for example `PALEOS-2phase:MgSiO3`): separate solid + liquid tables. The liquidus is the PALEOS liquidus and the solidus is `mushy_zone_factor * liquidus`, the same curve pair that the structure solve receives for the two-phase density and the mushy-zone adiabatic gradient. Where the written phase boundaries follow the tables, the gap between the solid-table top and the liquid-table bottom sets the latent heat; where they are held at their running maximum (see [the plateau](#liquidus-entropy-plateau)), the held values set it.

### Phase windows of the P-S tables

Which temperatures fill each phase table, and what does Aragog read at the liquidus? Each phase table is filled by inversion of a PALEOS table from temperature to entropy, but only inside the temperature window of that phase. The solid window ends at the solidus. The melt window starts at the liquidus; with the two-phase tables it starts lower, because the PALEOS liquid table also holds the liquid below the liquidus: at the solidus, or at the entropy node below the liquidus entropy when that node is colder, and above that at low pressure ([next section](#the-melt-window-at-low-pressure)). The melt table is filled in 2 passes:

1. The first pass inverts the liquid table from the liquidus upward.
2. The second pass inverts it from the lower end of the window up to the liquidus. It fills only the cells that the first pass leaves empty, so every cell above the liquidus keeps the value of the first pass.

The entropy grid is one regular axis for all pressures, so the liquidus entropy of a pressure column falls inside a cell of the melt table, between 2 entropy nodes. After the second pass both nodes of that cell hold liquid states. In every partly molten cell Aragog reads the melt table at the liquidus entropy (its lever rule): the temperature and the density of the liquid at the liquidus, from which it forms the heat capacity and the thermal expansion of the mush; with its option `cp_blend = 'linear'` it also reads the heat capacity and the adiabatic gradient there. A fully molten cell with an entropy just above the liquidus entropy reads the same cell.

### The melt window at low pressure

Below a few GPa the PALEOS liquid entropy is not monotonic in temperature below the liquidus. At 1 bar it falls from 3552 to 1847 J kg$^{-1}$ K$^{-1}$ between 1595 and 1620 K and rises again to 3201 J kg$^{-1}$ K$^{-1}$ at the liquidus (1831 K). One entropy then belongs to 2 temperatures. The melt window therefore starts at the lowest temperature above which the liquid entropy rises without a drop up to the liquidus (`_rising_branch_start`). With a solidus of 0.8 times the liquidus, this start lies above the solidus on the columns up to about 2.7 GPa.

**Known limit.** An entropy that falls with temperature at constant pressure means a negative heat capacity, so the drop is not physical: the current PALEOS liquid table switches between 2 volume roots there ([PALEOS issue 7](https://github.com/maraattia/PALEOS/issues/7)), and the window start is a guard for this table. On the branch that the window keeps, the liquid at the liquidus is denser than the solid at the same temperature up to about 7 GPa (3616 against 2956 kg m$^{-3}$ at 1 bar), while the liquidus temperature rises with pressure. By the Clausius-Clapeyron relation, a liquidus that rises with pressure needs a liquid that is less dense than the solid.

### Tables without the liquid sub-table

With the unified table alone, the melt window starts at the liquidus, because that table holds solid states below it, and a warning says that the melt table is padded there. PROTEUS takes this path only when it cannot provide both files of the two-phase pair.

### Filled cells and validity masks

Cells outside the window, such as melt-grid entropies below the window or solid-grid entropies above the solidus (the solid entropy axis extends up to the melt range), and cells where PALEOS gives a non-finite value for any other property, are filled from the nearest valid cell in the same pressure column, because SPIDER cannot read NaN. `valid_mask_solid.dat` and `valid_mask_melt.dat` mark each cell 1 where it lies inside the temperature window and PALEOS gives a finite value for all five properties, and 0 where a value was filled. A cell whose temperature inverts but whose table adiabatic gradient is not finite keeps its other values, has the adiabatic gradient written as 0, and is 0 in the mask. Each mask is a plain-text grid of the integers 0 and 1 that `np.loadtxt` reads, with one row per entropy node and one column per pressure node, on the nodes of the property tables of the same phase.

After the inversion, a check stops the table build when the melt cell at the liquidus entropy still has a node without a PALEOS value where the liquid table has states. When the liquid entropy drops or is not finite inside that cell, its lower node lies below the melt window and stays filled from its neighbour; a warning then gives the number of such columns. [Build the SPIDER P-S tables](../Tutorials/spider_tables.md) reads these cells on the real tables.

**Where this is checked.** [SPIDER melt table at the liquidus](../Validation/equation_of_state.md#spider-melt-table-at-the-liquidus).

### Low-temperature solid extension

With `interior_struct.zalmoxis.lowt_extension = true`, PROTEUS extends the solid table below the 300 K edge of the PALEOS solid table. `load_paleos_with_lowt_extension` merges a table of the PALEOS MgSiO3 phase potentials, evaluated on the PALEOS log-T grid down to about 50 K on the rows below 12 GPa (written by `tools/converters/paleos_lowt_extension.py`), under the PALEOS table. On each row an extension cell is used only below the lowest PALEOS temperature, all seven properties at that seam must agree with PALEOS to $10^{-6}$ relative, and the used cells must be complete and finite. The solid entropy axis gains nodes of the same step below its lowest node, down to the lowest node that is not below the lowest entropy a pressure column of the output grid can invert on the merged table, and every cell that PALEOS inverts keeps its value. Near 6.9 GPa a row crosses the boundary between low- and high-pressure clinoenstatite inside the extension. At that boundary PALEOS is inconsistent: its high-pressure clinoenstatite entropy holds a constant of 43.7 J kg$^{-1}$ K$^{-1}$ at 0 K, so the entropy step across the boundary (43 to 47 J kg$^{-1}$ K$^{-1}$ between 60 and 1000 K) is 13 to 14 times what the Clausius-Clapeyron relation gives for the slope of the boundary, and the extension continues this step below 300 K. PALEOS sets the entropy zero of each phase separately, not by the third law: at 2 K the entropy is 0.59 J kg$^{-1}$ K$^{-1}$ for low-pressure clinoenstatite, 0.03 for orthoenstatite, 43.72 for high-pressure clinoenstatite (a constant of 4.389 J mol$^{-1}$ K$^{-1}$), 0 for bridgmanite and $-6.96$ for post-perovskite. The extension keeps these zeros, since PALEOS has priority. On the high-pressure clinoenstatite rows (7.0 to 11.84 GPa) the constant puts an entropy node at a lower temperature than a third-law zero would: $S = 106.1$ J kg$^{-1}$ K$^{-1}$ lies at 91 to 93 K instead of 109 to 113 K, and $S = 186.2$ J kg$^{-1}$ K$^{-1}$ at 124 to 127 K instead of 140 to 144 K; on the low-pressure clinoenstatite rows the shift is about 0.2 %. No extension row reaches the post-perovskite field. The standard data set does not hold the extension file. Write it with `python tools/converters/paleos_lowt_extension.py --paleos-src <PALEOS checkout> --table <PALEOS solid table> --out <folder of the solid table>/paleos_mgsio3_tables_pt_proteus_solid_lowT.dat` from a clean PALEOS checkout whose solid table matches the shipped one. A `--table` under a registry file name that is not the pinned release is fetched again when it sits in its version folder under `FWL_DATA`; otherwise the tool stops before it imports PALEOS. The tool refuses a missing `--table`, an `--out` that is a folder or the `--table` file, a Zalmoxis package other than `src/zalmoxis` of the converter's checkout (install that checkout editable or set `PYTHONPATH` to its `src`), and, unless `--allow-unverified-paleos` is set (the header then records the state), a checkout with uncommitted or untracked files or a commit given with `--paleos-commit`. It writes a temporary file of its own next to the file `--out` names (a link at `--out` is followed and kept), checks the merge on it and only then moves it onto that file, so a failed run keeps an earlier file; the new file gets the mode a new file gets under the umask, not the mode or owner of an earlier one. The header names the PALEOS commit, sha256 of the table data, of `paleos/mgsio3_eos.py` and of the converter, the numpy, scipy, sympy and Python versions, the Zalmoxis commit of the converter and the version of the Zalmoxis package that checks the merge. A point where PALEOS does not converge or gives a non-finite property is left out, and the header and the output give each such point; the merge accepts a point left out at the lowest node of a row, where the row then starts one node higher, and refuses one inside a row, so the tool then stops with an error that names the left-out points and writes no file. PROTEUS reads the file next to the solid table and stops the table build when it is missing.

Aragog reads one table minimum $S_{\min}$ for all pressures, the lowest solid entropy node. For 280 entropy nodes and 1350 pressures up to 350 GPa (1 Earth mass) it falls from 106.1 to 26.0 J kg$^{-1}$ K$^{-1}$; the coldest inverted cell is then at 67 K. An entropy floor with a margin of 100 J kg$^{-1}$ K$^{-1}$ above $S_{\min}$ lies near 112 K at 1 bar. Between the two lowest entropy nodes $S_0$ and $S_1$, a lookup that is linear in $S$ reads a temperature that deviates from a direct inversion of the merged table. The table below gives, per planet mass, the largest deviation $|T_\mathrm{line}/T_\mathrm{direct} - 1|$ over the interval on the pressure columns where both nodes are inverted cells, with $T_\mathrm{line}$ linear in $S$ between the direct temperatures of the two nodes. The deviation depends on the mass: the entropy nodes follow the pressure range of the grid, the extension adds a node below the lowest node of the table only where a whole node step fits, and the columns that invert both nodes differ. A crossing row is a PALEOS row whose phase changes between the two nodes, as the extension row at 6.918 GPa does where it crosses from low- to high-pressure clinoenstatite. A column between the PALEOS rows next to a crossing row (in its band) interpolates with that row, so the table gives the band columns apart, and the deviation on the crossing row itself. The column at the top pressure of a grid that sets $S_0$ at the 300 K edge of the table is not measured, since the direct inversion there starts just above $S_0$. `python -m tools.validation.lowt_extension_accuracy --out docs/assets/lowt_extension_accuracy.txt`, run from the Zalmoxis root (the `--out` path is relative to it), writes the table to that file and prints it; it reads the PALEOS tables under `data/EOS_PALEOS_MgSiO3` and `data/EOS_PALEOS_MgSiO3_unified` and the extension `paleos_mgsio3_tables_pt_proteus_solid_lowT.dat` next to the solid table, or the file given with `--ext`. It builds the default PROTEUS grid (1350 pressures up to $\min(10\ \mathrm{TPa}, (150\,M/M_\oplus + 200)\ \mathrm{GPa})$, 280 entropy nodes, solidus at 0.8 of the PALEOS liquidus).

{!assets/lowt_extension_accuracy.txt!}

On the rows above the last extension row (11.84 GPa), where the table still starts at 300 K, a floor at that margin holds cells only above its level, and a cell between it and the 300 K entropy of its row reads the value of the lowest inverted node of its column, at 300 to 374 K for these tables. For 1 Earth mass, in the lowest entropy interval (26.0 to 106.1 J kg$^{-1}$ K$^{-1}$, 67 to 104 K at 1 bar) Aragog's conductive gradient $(T/c_P)\,\partial S/\partial r$ differs at the two nodes from the slope of the table's own $T(S)$ by $-16$ and $+40$ % on the columns where both nodes are inverted (up to 6.75 GPa), and changes sign inside the interval: the table $T(S)$ has one slope over the interval, while $T/c_P$ falls by a factor of 1.7 across it at 1 bar. In the next interval the difference at the nodes is $-3.4$ to $+5.4$ % on these columns, and $-8$ to $+13$ % on the columns from 7.0 to 11.7 GPa and at 350 GPa, where that interval is the lowest inverted one. The deviations in the table hold for $T$, not for this gradient. Where the lowest node is filled (for 1 Earth mass, above 6.75 GPa), $T$ is flat in the lowest interval while $T/c_P$ is not zero, so there Aragog's conductive gradient does not follow the table. Without a floor, cells can reach this interval.

Below 300 K the extension uses the two-mode Einstein heat capacity of the PALEOS clinoenstatite potentials of Sokolova et al. (2022)[^cite-sokolova2022]. A Debye model with the parameters of Stixrude & Lithgow-Bertelloni (2022)[^cite-stixrude2022] agrees with it in $S(300\,\mathrm{K}) - S(T)$ within 9.5 % up to 5 GPa and 11 % at 10 GPa, and in density within 0.46 %, but its heat capacity is 30 to 52 % lower at and below 100 K; an entropy floor with a margin of 100 J kg$^{-1}$ K$^{-1}$ lies at the upper edge of that temperature range.

### Liquidus entropy plateau

The written solidus and liquidus entropies come from a PCHIP fit through 20 anchors spread over the pressure range of the table, and each curve is then held at its running maximum in pressure, so it is non-decreasing and flat above its highest value. For MgSiO3 the liquid-table entropy along the liquidus peaks near 164 GPa and then falls while the liquidus temperature keeps rising, since $\mathrm{d}S_\mathrm{liq}/\mathrm{d}P = -\alpha/\rho + (c_p/T)\,\mathrm{d}T_\mathrm{liq}/\mathrm{d}P$. With the falling curve, the first solid in a cooling molten mantle forms in a thin layer at the peak above still molten material, and the time step of coupled SPIDER and Aragog runs of 3 and 5 Earth-mass planets collapses at that onset. The plateau is therefore a solver-stability choice, not a property of the tables: the whole range from the peak pressure to the core-mantle boundary reaches the liquidus together.

The numbers below hold for the tables of 1 to 10 Earth-mass planets, sampled in steps of 0.25 Earth masses, with `mushy_zone_factor = 0.8`, the default `lookup_nP = 1350`, and the pressure range $P_\mathrm{max} = \min(10\,\mathrm{TPa},\ 150\,\mathrm{GPa} \cdot M/M_\oplus + 200\,\mathrm{GPa})$. The peak of the smoothed liquidus moves with the table range: it lies between about 110 and 255 GPa and can jump between neighbouring masses. The smoothed solidus can peak lower, between about 78 and 175 GPa, so its plateau can start at a much lower pressure than that of the liquidus. The liquidus plateau lies above the smoothed curve by 64 to 152 J/kg/K at 350 GPa and by 145 to 991 J/kg/K at the table top; the solidus offset reaches 13 to 104 J/kg/K. In temperature, the written liquidus entropy is reached on the liquid table 62 to 149 K above the smoothed curve at 350 GPa (88 to 144 K above the PALEOS liquidus), and at the table top, where the smoothed curve meets the PALEOS liquidus, 142 K above it for 1 Earth mass and 1645 K above it for 10 Earth masses. Material on the liquidus at the table top therefore has a lever-rule melt fraction of 0.98 (1 Earth mass), 0.91 (5) and 0.85 (10), not 1. With both boundaries raised, the lever-rule melt fraction is never higher than the smoothed curves give. Above both peaks the entropy of fusion is $S_\mathrm{liq,peak} - S_\mathrm{sol,peak}$, larger than the smoothed gap by up to 2 % (1 Earth mass) and 15 % (10 Earth masses) at the table top; where the running maximum raises the solidus more than the liquidus, the gap is smaller than the smoothed gap by at most 0.3 %. The smoothing itself departs from the table entropy by up to about 240 J/kg/K on the liquidus and 190 J/kg/K on the solidus, so against the table the melt fraction can be higher or lower.

### Table resolution

The default resolution `lookup_nP = 1350`, `lookup_nS = 280` is calibrated against SPIDER's spline tolerance; halving cuts table-generation wall by roughly $3\times$ but introduces visible interpolation artifacts in the SPIDER adiabat. The `_rectangularize_spider_ps_file` helper snaps the per-slice P drift in SPIDER's bundled tables to a strictly rectangular grid, because Aragog's loader uses `np.unique(P_all)` and scipy's `RegularGridInterpolator` rejects the $\sim 10^{-8}$ relative drift of the un-snapped tables.

### Aragog P-T tables

`generate_aragog_pt_tables[_2phase]` (in `zalmoxis.eos_export`, called from `proteus/interior_energetics/aragog.py` lines ~485-530) writes the P-T tables Aragog reads in its non-uniform grid loader. The output goes to `<outdir>/data/aragog_pt/` as `{density,temperature,heat_capacity,adiabat_temp_grad,thermal_exp}_{melt,solid}.dat`, default resolution $200 \times 200$, P-range $[10^5\,\mathrm{Pa},\ \min(10^{13}\,\mathrm{Pa},\ 150 \cdot M_\oplus + 200\,\mathrm{GPa})]$. The two-phase variant takes separate solid and liquid PALEOS tables; the unified-fallback path uses a single PALEOS table for both phases.

!!! warning "Aragog tables must be strictly rectangular"
    Aragog's loader builds a `RegularGridInterpolator` over the (P, T) grid. Phase-filtering the input PALEOS table (for example, masking out points inside the mushy zone before writing) breaks the rectangularity assumption: scipy then silently falls back to unstructured (linear-ND) interpolation, which is roughly two orders of magnitude slower per call. The table generators in `zalmoxis.eos_export` write the full rectangle for both solid and melt files; do not inject a phase mask between them and disk.

## Volatile-profile coupling

When `dry_mantle = false`, each Zalmoxis re-solve builds a `VolatileProfile` from the dissolved-volatile masses in `hf_row`. The wrapper computes per-phase mass fractions for each species with a Zalmoxis EOS table (currently `Chabrier:H` for H$_2$ and `PALEOS:H2O` for water) and extends the configured mantle EOS string with placeholder fractions:

```text
"PALEOS:MgSiO3"  ->  "PALEOS:MgSiO3:0.97+PALEOS:H2O:0.02+Chabrier:H:0.01"
```

Inside Zalmoxis, `LayerMixture` mixes per-component density via the phase-aware suppressed harmonic mean (see [multi-material mixing](mixing.md)). At each radial shell the volatile profile re-evaluates per-phase mass fractions weighted by $\phi(r)$ from the phase routing, producing a $\phi$-aware structural density that smoothly transitions from a wet liquid mantle to a drier solid mantle as the planet crystallises.

The default `dry_mantle = true` skips `build_volatile_profile()` entirely. The structure is then determined by the canonical solid + liquid mantle tables alone, regardless of dissolved inventory. This is the production setting for paper runs and for cleanly-decoupled module comparisons; it isolates the volatile contribution to the structure from all other physics. Volatile partitioning still happens in the outgassing module, the flag only controls whether dissolved volatile mass shifts the structure-side EOS density.

When `global_miscibility = true`, the wrapper additionally calls `solve_miscible_interior()` instead of the standard structure solve, iterating the H$_2$-MgSiO$_3$ solvus radially until the bulk H$_2$ mass at the interior matches the dissolved inventory. The outputs `R_solvus`, `T_solvus`, `P_solvus`, `X_H2_int` are written to `hf_row`; AGNI subsequently reads the binodal surface as its lower boundary instead of the magma-ocean surface (see [coupling pitfalls](#coupling-pitfalls)).

## Outer solver and JAX path

Zalmoxis offers two outer mass-radius solvers, `picard` and `newton`, with `newton` as the default in PROTEUS coupled runs. The Picard path is a fixed-point iteration on the radius, $R_{n+1} = R_n (M_p / M_n)^{1/3}$, with the planet mass $M_p$ and the computed mass $M_n$ of pass $n$:

- the scale factor $(M_p / M_n)^{1/3}$ is clamped to $[0.5, 2.0]$;
- each density iteration sets the density to $\alpha \rho_\mathrm{EOS} + (1 - \alpha) \rho_\mathrm{old}$, with $\rho_\mathrm{EOS}$ the EOS density and $\rho_\mathrm{old}$ the density of the iteration before. $\alpha$ is 0.5 at the start of each outer pass; at a density oscillation (the mean density change flips sign) it falls by a factor 0.6, to at least 0.1, and otherwise it rises by a factor 1.05, to at most 0.5. A mass-oscillation factor changes after the last density iteration of a pass and is set to 0.5 again before the next pass, so it does not change $\alpha$. With `use_anderson = true` (the PROTEUS default) an Anderson step without damping replaces this blend at each density iteration that has a history and a finite Anderson step. The first density iteration of a pass, the one after a density oscillation and one whose number of nodes from the structure integration differs from that of the iteration before have no history, and they use the blend, as does an iteration with a residual or an Anderson step that is not finite. The Newton path runs the same density loop: each evaluation of $M(R)$ is one outer pass;
- at the end of a blend ramp that `main` starts, the radius update takes secant steps instead (see [Secant tail and seeded re-solve](process_flow.md#secant-tail-and-seeded-re-solve)).

It converges robustly on cool Earth-mass profiles but can hit a basin attractor on hot fully-molten profiles, where the iteration oscillates around the true $R$ without escaping.
The Newton path uses a central-difference $\mathrm{d}M/\mathrm{d}R$ estimate combined with brentq bracketing on $f(R) = M(R) - M_p$, and converges on the hot-profile cases that trap Picard. With the adiabatic temperature modes of the initial structure solve, the Newton root holds the linear first-guess temperature, so Zalmoxis continues with the blend ramp from the Newton profile and returns the full adiabat (see [process flow](process_flow.md)).

Newton requires tighter integrator tolerances than Picard: the Picard default `relative_tolerance = 1e-5` produces $\sim 10^{-3}$ noise in $M(R)$ that swamps the central-difference estimate. The wrapper auto-applies `relative_tolerance = 1e-9` and `absolute_tolerance = 1e-10` whenever `outer_solver = "newton"` is selected, and forwards the Newton-specific settings to Zalmoxis only when the Newton path is active, so a Picard run sees an unchanged config dict.

The structure solve runs through Zalmoxis's JAX + diffrax path by default (`use_jax = true`), with an opt-in Anderson Type-II Picard accelerator (`use_anderson = true`). The JAX path has a known subtlety in coupled mode: the JAX RHS is P-indexed for adiabat tabulation, but PROTEUS's `temperature_function(r, P)` ignores $P$ (it interpolates an interior-solver T(r) from r alone), and the P-indexed JAX path collapses on a P-ignoring callable. The wrapper detects two argument styles:

| Argument style | Caller | JAX behaviour |
|---|---|---|
| `temperature_function: f(r, P) -> T` only | `equilibrate_initial_state` and PROTEUS init | JAX RHS path collapses; wrapper auto-disables `use_jax` and `use_anderson` and falls back to numpy. The one-time cost (~70 s each, 2 to 4 calls) is negligible against a 3 to 4 h full run. |
| `temperature_arrays: (r_arr, T_arr)` | Main-loop `update_structure_from_interior` | r-indexed JAX RHS path, no collapse. The wrapper sorts `r_arr` strictly ascending before passing it, since `jnp.interp` requires monotonic `xp`. |

With `use_jax = true` and `temperature_arrays` supplied, Zalmoxis takes T from the arrays in every part of the solve: the JAX structure integration, its numpy fallback, the density update at the nodes inside `_solve`, and the output temperature profile. Zalmoxis then ignores `temperature_function`, and the wrapper withholds it on JAX-viable EOS and volatile layouts.

## Core temperature from the caller

How does a caller set the temperature of the core, not only of the mantle?

`main` takes `core_temperature_arrays = (P_arr, T_arr)`, a table of the core temperature $T$ in K against the pressure $P$ in Pa. Each core node and each step of the structure integration in the core then reads $T$ from the table. The mantle keeps its own temperature: `temperature_function`, or `temperature_arrays` with `use_jax`.

A core node is a node whose enclosed mass is below the core mass. The same rule picks the core material, so the temperature and the material change at the same node. The table applies in the outer and the inner core, on the numpy and the JAX path, in the core arrays, and in the rule that places the inner-core boundary of a [two-layer core](mixing.md#two-layer-core).

Between the table points, $T$ is linear in $P$. Outside the table, $T$ continues with the slope of the end interval, since the central-pressure search tries pressures beyond the final profile.

In [Step 4 of the two-layer core tutorial](../Tutorials/two_layer_core.md#step-4-give-the-core-temperature-as-a-table), a table that meets the iron melting curve of Anzellini et al. (2013)[^cite-anzellini2013] at 330 GPa puts the inner-core boundary at 330.16 GPa and 0.0423 of the core mass inside it.

The limits:

- `main` raises `ValueError` before the solve for a table that does not have the form of the [API reference](../Reference/api/zalmoxis.solver.md), and for a call with no mantle temperature.
- A core without a temperature-dependent equation of state ignores the table; the result has `core_T_used = False`.
- Core nodes outside the table give a warning. A node beyond the table by more than 0.1 of `P_arr[-1] - P_arr[0]` leaves the result not accepted (`converged` is False).
- `main` accepts `core_liquidus` with `temperature_mode = 'adiabatic_from_cmb'` when a table is given. `validate_config` does not see the table and refuses that pair.
- An accepted result raises `StructureInvariantError` when a core node has $T \le 0$, or when a node differs from its source by more than a relative $10^{-9}$.

**Where this is checked.** [Core temperature from a table given by the caller](../Validation/hydrostatic_structure.md#core-temperature-from-a-table-given-by-the-caller).

## Coupling pitfalls

The function-call coupling is robust at the file boundary, but several edges have known traps. New code paths should re-check these before claiming behavioural neutrality.

!!! warning "`prevent_warming` clamp is energy non-conserving"
    `config.planet.prevent_warming` (default `false`) enables an early ratchet `T_magma = min(new, prev)` in `interior_energetics/wrapper.py`. The clamp suits strictly-cooling regimes but **silently destroys the warming half of any heat-pump cycle** in a coupled magma-ocean run, producing an apparent "T_magma plateau" that is in fact an energy-leak bug. The clamp must remain at the `false` default for production runs. A separate runaway-T fallback (`interior_o.ic == 2` recovery path) remains active independently and is not affected. If you see `T_magma` byte-pinned across hundreds of consecutive iterations with any per-call energy residual growing without bound, check the `prevent_warming` flag first.

### `core_density` echo-back

When Zalmoxis runs as the structure module with SPIDER as the energetics module, Zalmoxis writes a self-consistent `hf_row['core_density'] = M_core / (4/3 \pi R_\mathrm{cmb}^3)` from the converged structure (`interior_struct/zalmoxis.py` line ~1830).
SPIDER's call sequence in `interior_energetics/spider.py` then passes `-rho_core <value>` to the SPIDER C binary (line ~1033), and SPIDER's internal core thermal-budget routine treats this density as authoritative.
The two values are usually consistent because both are derived from the same converged structure, but a divergence is possible if the SPIDER mesh and the Zalmoxis output drift (for instance, after a fall-back where `_saved_structure` has stale `M_core` while the on-disk mesh was rolled back to a `.prev` from one iteration earlier).
The wrapper-level mass-anchor check `|M_int / M_int_target - 1| < 3 \times 10^{-3}` (`wrapper.py` lines ~1752-1768) catches gross mismatches by raising `RuntimeError`, which routes through the fall-back path.
The check is loose enough to tolerate the $\sim 0.3$% margin built into Zalmoxis's outer solver tolerance but tight enough that a column-swap or mesh-blending bug shows up.

### `hf_row` temporary overrides for atmosphere BC

When `global_miscibility = true` and Zalmoxis writes a sub-surface solvus, `proteus.py` overrides `T_surf`, `P_surf`, `R_int`, and `T_magma` in `hf_row` for the duration of the atmosphere step (so AGNI sees the binodal surface as its lower boundary), and restores the originals immediately after `run_atmosphere` returns.
Any new submodule that reads these keys *during* the atmosphere step gets the binodal values; outside the atmosphere step it gets the magma-ocean values.
New code that reads structure quantities should read them where the override is not active, or at minimum check `R_solvus` to disambiguate.

### Determinism

Coupled runs occasionally hit a class of numerical-fragility failures where the same config produces different results across launches: $\sim 10^{-7}$ floating-point noise in early helpfile rows compounds through Aragog's tight tolerances and lands the solver on a wrong P-S branch within $\sim 15$ iterations.
PROTEUS pins BLAS thread counts at `cli.py` import time (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`); BLAS is not the only source of reduction-order non-determinism, JAX/XLA has its own threading model independent of OpenBLAS.
The `--deterministic` flag intercepts itself in raw `sys.argv` *before* any heavy imports, sets `JAX_ENABLE_X64=1` and `XLA_FLAGS=--xla_cpu_enable_fast_math=false`, and self-re-execs once with a sentinel env var to prevent infinite re-exec.
Use sparingly: the flag has a small per-step cost (XLA fast-math disabled) and most coupled runs converge cleanly without it.
It is intended for configs that show noise-floor divergence between launches, typically wet 1 $M_\oplus$ at IW+4 or reduced 1 $M_\oplus$ at IW-2.

## See also

- [PROTEUS coupling how-to](../How-to/proteus_coupling.md): TOML recipe and parameter reference.
- [Process flow](process_flow.md): Zalmoxis's internal three-loop solver (structure ODE / density Picard / mass-radius outer).
- [Code architecture](code_architecture.md): Zalmoxis package layout.
- [Equations of state](eos_physics.md): PALEOS unified tables and the EOS dispatch model.
- [Multi-material mixing](mixing.md): phase-aware suppressed harmonic mean used inside the volatile-profile path.

The wrapper itself lives in the PROTEUS repository, not in Zalmoxis. The single source of truth for the symbol-level API is rendered from PROTEUS source via mkdocstrings:

- [`proteus.interior_struct.zalmoxis`](https://proteus-framework.org/PROTEUS/Reference/api/interior_struct_zalmoxis.html): `zalmoxis_solver`, `load_zalmoxis_configuration`, `validate_zalmoxis_output_schema`, `build_volatile_profile`, `generate_spider_tables`.
- [`proteus.interior_energetics.wrapper`](https://proteus-framework.org/PROTEUS/Reference/api/interior_energetics_wrapper.html): `equilibrate_initial_state`, `solve_structure`, `update_structure_from_interior`, the mass-anchor and fall-back logic.
- [`proteus.config._struct`](https://proteus-framework.org/PROTEUS/Reference/api/config_struct.html): the attrs schema for `[interior_struct]` and `[interior_struct.zalmoxis]`. Every TOML key from the [coupling how-to](../How-to/proteus_coupling.md) maps to a field here.
- [PROTEUS framework documentation](https://proteus-framework.org/PROTEUS): top-level entry.

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy and Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-sokolova2022]: T. S. Sokolova, P. I. Dorogokupets, A. I. Filippova, *[Equations of state of clino- and orthoenstatite and phase relations in the MgSiO$_3$ system at pressures up to 12 GPa and high temperatures](https://doi.org/10.1007/s00269-022-01212-7)*, Physics and Chemistry of Minerals, 49, 37, 2022. [SciX](https://scixplorer.org/abs/2022PCM....49...37S/abstract).
[^cite-stixrude2022]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermal expansivity, heat capacity and bulk modulus of the mantle](https://doi.org/10.1093/gji/ggab394)*, Geophysical Journal International, 228, 1119-1149, 2022. [SciX](https://scixplorer.org/abs/2022GeoJI.228.1119S/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-anzellini2013]: S. Anzellini, A. Dewaele, M. Mezouar, P. Loubeyre, G. Morard, *[Melting of iron at Earth's inner core boundary based on fast X-ray diffraction](https://doi.org/10.1126/science.1233514)*, Science, 340, 464-466, 2013. [SciX](https://scixplorer.org/abs/2013Sci...340..464A/abstract).
