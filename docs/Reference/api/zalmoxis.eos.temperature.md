# Temperature profile

Computes the temperature column of the structure profile. `calculate_temperature_profile` dispatches on the configured mode (`isothermal`, `linear`, `prescribed`, `adiabatic`, `adiabatic_from_cmb`); `compute_adiabatic_temperature` integrates an adiabat using native EOS gradient tables, with two anchor choices: `anchor='surface'` (default) sets $T(R) = T_{\mathrm{surf}}$ and integrates inward, while `anchor='cmb'` sets $T(r_{\mathrm{cmb}}) = T_{\mathrm{cmb}}$ and integrates outward to the surface, without the core (used when an interior energetics solver such as Aragog or SPIDER already sets the CMB temperature). In a layer of several materials `nabla_ad` is the mean over the components, weighted by the mass fraction times the condensed-phase weight and, for `Chabrier:H`, the binodal weight; a component without a valid gradient does not count, and a core alloy takes the value of its iron.

::: zalmoxis.eos.temperature
    options:
      inherited_members: false
      show_source: true
      members:
        - compute_adiabatic_temperature
        - calculate_temperature_profile
        - _compute_paleos_dtdp
