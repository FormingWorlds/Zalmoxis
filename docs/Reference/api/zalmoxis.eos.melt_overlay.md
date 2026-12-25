# Calculated melt for the PALEOS tables

This module selects the MgSiO$_3$ melt of the PALEOS 2-phase tables: `'paleos'`, the default, is the melt of the files, and `'twostate'` is a melt that Zalmoxis calculates from a free energy when it reads the table. The files on disk do not change. [Heat of the MgSiO$_3$ melt](../../Explanations/melt_heat.md) explains the free energy, its constants and its limits.

## Which liquid tables the option accepts

Before Zalmoxis replaces a melt, it reads the entropy of 4 reference states:

- all 4 have the PALEOS v2 entropy: it calculates the melt;
- all 4 have the entropy of the calculated melt: it uses the table as it is;
- anything else, also a table without these nodes: it stops with a `StaleTableError`. Such tables are those of PALEOS v1 and those that Zalmoxis makes itself for `PALEOS-API-2phase:MgSiO3`, whose temperatures lie between the reference nodes.

The unified table `PALEOS:MgSiO3` holds the melting curve of the PALEOS melt. The option refuses it as the mantle of a structure solve, and as the solid or the liquid table of an export.

::: zalmoxis.eos.melt_overlay
    options:
      inherited_members: false
      show_source: true
      members:
        - set_melt_heat
        - get_melt_heat
        - melt_state
        - twostate_grids
        - melt_grids
        - refuse_unified_melt
        - MeltStateError
        - TWOSTATE
