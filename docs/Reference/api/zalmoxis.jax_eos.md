# JAX EOS subpackage

The `zalmoxis.jax_eos` subpackage holds line-by-line JAX ports of the performance-critical EOS kernels and the structure ODE driver. The numpy implementations in `zalmoxis.eos` remain the reference; kernels here must match them within solver tolerance (rtol $\leq 10^{-12}$ on bilinear, rtol $\leq 10^{-6}$ on the full RHS, and $10^{-4}$ in the mass at the outer node on one integration at default tolerance).

`config_params['use_jax']` turns the path on; when False (the default) none of these modules are imported. Float64 is enforced at import via `jax.config.update('jax_enable_x64', True)` because JAX defaults to float32 and would otherwise lose ~$10^{-7}$ precision relative to the numpy reference. The path covers a core of one unified PALEOS table without light elements, a mantle of a unified or a 2-phase PALEOS table, and at most one volatile from a volatile profile, with a unified PALEOS table such as `PALEOS:H2O` (not `Chabrier:H`); other configurations fall back to the numpy path at the caller.

| Submodule | Purpose |
|---|---|
| `bilinear` | `fast_bilinear_jax`, `paleos_clamp_temperature_jax` |
| `paleos` | `get_paleos_unified_density_jax`, mushy-zone branches |
| `tdep` | `get_tdep_density_jax` for the PALEOS-2phase mantle |
| `rhs` | `coupled_odes_jax` (jax-traceable structure RHS) |
| `solver` | `solve_structure_jax` via `diffrax.diffeqsolve(Tsit5)` with event-based pressure-zero termination |
| `wrapper` | `solve_structure_via_jax` (numpy-signature entry point used by `structure_model.solve_structure`); accepts a `temperature_function(r, P)` that states in its attribute `axis` whether it depends on `'radius'` or `'pressure'`, and an explicit `temperature_arrays = (r_arr, T_arr)` |

::: zalmoxis.jax_eos
    options:
      members: true
      inherited_members: false
      show_source: true
