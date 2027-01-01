# Water in the melt of a PALEOS MgSiO$_3$ mantle

This module holds the water content of the mantle melt for the whole process. Water lowers the liquidus `'equilibrium'`, adds the entropy of dilution to the melt of the tables and gives this melt [colder states](../../Explanations/mantle_melt_water.md#colder-melt-than-in-the-paleos-file). [Water in the melt of the mantle](../../Explanations/mantle_melt_water.md) explains the law and its limits.

`zalmoxis.melting_curves.mantle_liquidus()` returns the liquidus for the selected water content.

The 4 constants are limits of the water content, in wt% of the melt with its water. `MIN_WT_PCT` is the smallest content above 0 that is accepted. Above `WARN_WT_PCT` Zalmoxis logs a warning, and above `HOT_WT_PCT` 2 more, which `known_errors` gives as sentences. Above `MAX_WT_PCT` it raises a `ValueError`.

::: zalmoxis.eos.mantle_melt_water
    options:
      inherited_members: false
      show_source: true
      members:
        - set_mantle_melt_water
        - get_mantle_melt_water
        - known_errors
        - dilution_entropy
        - melting_entropy
        - MIN_WT_PCT
        - WARN_WT_PCT
        - HOT_WT_PCT
        - MAX_WT_PCT
