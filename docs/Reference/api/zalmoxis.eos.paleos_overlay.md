# Bridgmanite entropy of the PALEOS tables

The choice between the entropy that the PALEOS MgSiO$_3$ files hold and the corrected one, and the functions that correct a table in memory. The files on disk do not change. [Entropy of bridgmanite](../../Explanations/bridgmanite_entropy.md) explains the correction and its limits.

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
