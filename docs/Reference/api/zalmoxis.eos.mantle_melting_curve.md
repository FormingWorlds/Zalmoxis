# Liquidus of a PALEOS MgSiO$_3$ mantle

This module selects the liquidus of a mantle of the PALEOS 2-phase tables: `'paleos'`, the default, is the published curve, and `'equilibrium'` is a colder curve below 150 GPa that belongs to the calculated melt and the default bridgmanite. [Melting curve of a MgSiO$_3$ mantle](../../Explanations/mantle_melting_curve.md) explains the law and its limits.

The functions of the 2 curves are [`paleos_liquidus` and `equilibrium_liquidus`](zalmoxis.melting_curves.md). `zalmoxis.melting_curves.mantle_liquidus()` returns the selected one.

::: zalmoxis.eos.mantle_melting_curve
    options:
      inherited_members: false
      show_source: true
      members:
        - set_mantle_melting_curve
        - get_mantle_melting_curve
        - check_mantle_melting_curve
        - MANTLE_MELTING_CURVE_OPTIONS
