# Water in the melt of a PALEOS MgSiO$_3$ mantle

This module holds the water content of the mantle melt for the whole process. Water lowers the liquidus `'equilibrium'` and adds the entropy of dilution to the melt of the tables. [Water in the melt of the mantle](../../Explanations/mantle_melt_water.md) explains the law and its limits.

`zalmoxis.melting_curves.mantle_liquidus()` returns the liquidus for the selected water content.

::: zalmoxis.eos.mantle_melt_water
    options:
      inherited_members: false
      show_source: true
      members:
        - set_mantle_melt_water
        - get_mantle_melt_water
        - dilution_entropy
        - melting_entropy
        - MIN_WT_PCT
        - WARN_WT_PCT
        - MAX_WT_PCT
