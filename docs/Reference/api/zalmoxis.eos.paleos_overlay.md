# Bridgmanite entropy of the PALEOS tables

This module selects the bridgmanite and post-perovskite entropy of the PALEOS MgSiO$_3$ tables: `'debye893'`, the default, is the corrected entropy, and `'paleos'` is that of the files. It corrects a table in memory. The files on disk do not change. [Entropy of bridgmanite](../../Explanations/bridgmanite_entropy.md) explains the correction and its limits.

::: zalmoxis.eos.paleos_overlay
    options:
      inherited_members: false
      show_source: true
      members:
        - set_brg_entropy
        - get_brg_entropy
        - as_in_file
        - debye_shift
        - brg_cells
        - needs_shift
        - shift_table
        - nabla_ad_factor
