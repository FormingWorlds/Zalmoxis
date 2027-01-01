# Water in the melt of a PALEOS MgSiO$_3$ mantle

This module holds the water content of the mantle melt for the whole process. Water lowers the liquidus `'equilibrium'`, adds the entropy of dilution to the melt of the tables and gives this melt [colder states](../../Explanations/mantle_melt_water.md#colder-melt-than-in-the-paleos-file). [Water in the melt of the mantle](../../Explanations/mantle_melt_water.md) explains the law and its limits.

`zalmoxis.melting_curves.mantle_liquidus()` returns the liquidus for the selected water content.

The water content in wt% is 100 times the mass of the water over the mass of the melt with its water. `set_mantle_melt_water` accepts 0, the default, and all values from 0.01 to 40. 4 constants are the limits:

| Constant | Water \[wt%\] | Effect |
|---|---|---|
| `MIN_WT_PCT` | 0.01 | The smallest content above 0. Negative values and values between 0 and 0.01 raise a `ValueError`. |
| `WARN_WT_PCT` | 15 | Above it, `set_mantle_melt_water` logs a warning. |
| `HOT_WT_PCT` | 24 | Above it, 2 more warnings. `known_errors` returns the sentences. |
| `MAX_WT_PCT` | 40 | The largest content. A larger one raises a `ValueError`. |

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
