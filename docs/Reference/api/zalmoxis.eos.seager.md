# Seager2007 tabulated EOS

Loaders and interpolators for tabulated equations of state in the Seager et al. (2007)[^cite-seager2007] format, covering the 1D pressure-density tables shipped under `data/EOS_Seager2007/` (Fe via Vinet fit, MgSiO$_3$ perovskite via 4th-order Birch-Murnaghan, H$_2$O ice via experimental + DFT). Also reads the 2D pressure-temperature tables of WolfBower2018, RTPress100TPa and the 2-phase PALEOS mantles. The 1D tables extrapolate linearly outside their range. PALEOS tables use a bilinear lookup with $P$ and $T$ clamped to the valid cells. The other 2D tables clamp $P$ and give no density for a $T$ outside the table.

::: zalmoxis.eos.seager
    options:
      inherited_members: false
      show_source: true
      members:
        - get_tabulated_eos

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
