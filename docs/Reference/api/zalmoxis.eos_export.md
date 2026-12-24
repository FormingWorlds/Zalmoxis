# EOS export (Zalmoxis to SPIDER / Aragog)

Converts PALEOS pressure-temperature tables into the entropy-pressure (P-S) coordinates that SPIDER expects, and into the rectangular P-T grids that Aragog expects. Generates the liquidus and a first solidus via direct PALEOS S(P, T) lookup, and full 2D tables for density, temperature, heat capacity, thermal expansion, and adiabatic gradient. Call `generate_spider_phase_boundaries` first and `generate_spider_eos_tables` second, with the same `P_range` and `n_P` (set `n_P`, the defaults differ): with the two-phase tables, the second function replaces the file `solidus_P-S.dat` of the first with the solidus that it reads back from its own solid temperature table ([the written solidus](../../Explanations/ps_tables.md#the-written-solidus)). When fewer than 2 pressures have both entropies, the first function writes no curve and removes both curve files of an earlier build. Solid and melt are written to separate files so SPIDER's mushy-zone mixing has phase-pure endpoints. Also produces the surface-entropy anchor consumed by SPIDER's interior solver.

::: zalmoxis.eos_export
    options:
      inherited_members: false
      show_source: true
      members:
        - load_paleos_all_properties
        - clear_table_cache
        - generate_spider_phase_boundaries
        - generate_spider_eos_tables
        - generate_aragog_pt_tables
        - generate_aragog_pt_tables_2phase
        - compute_surface_entropy
        - compute_entropy_adiabat
