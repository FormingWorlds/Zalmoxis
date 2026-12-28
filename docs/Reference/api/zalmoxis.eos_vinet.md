# Vinet equation of state

Implements the third-order Rose-Vinet EOS used by White & Li (2025)[^cite-white2025] and Boujibar et al. (2020)[^cite-boujibar2020]. The pressure is expressed in terms of the Eulerian strain parameter $f = (V/V_0)^{1/3}$ as $P(f) = 3 K_0 f^{-2}(1-f)\exp[\eta(1-f)]$ with $\eta = \tfrac{3}{2}(K_0' - 1)$, where $K_0$ is the zero-pressure isothermal bulk modulus and $K_0'$ its pressure derivative. Inversion to $\rho(P)$ uses Brent root-finding. Input is the pressure in Pa, output the density in kg/m$^3$.

| Key | Material | Source of the fit |
|---|---|---|
| `iron_smith2018` | hcp Fe, isentrope | Smith et al. (2018)[^cite-smith2018], p. 453 |
| `iron` | solid Fe | Boujibar et al. (2020), Table 1 |
| `iron_whiteli` | Fe | White & Li (2025), script `dif_constR.m` |
| `iron_liquid` | liquid Fe | Boujibar et al. (2020), Table 1, after Fe-7Si of Wicks et al. (2018)[^cite-wicks2018] |
| `MgSiO3` | bridgmanite | Fei et al. (2021)[^cite-fei2021] |
| `MgSiO3_boujibar` | bridgmanite | Boujibar et al. (2020), Table 1 |
| `MgSiO3_whiteli` | MgSiO$_3$ | White & Li (2025), script `dif_constR.m` |
| `MgSiO3_ppv` | post-perovskite | Sakai et al. (2016)[^cite-sakai2016] |
| `peridotite` | peridotite | Stixrude & Lithgow-Bertelloni (2005)[^cite-stixrude2005] |

The iron entries hold these numbers. The code multiplies the density of the fit by the last column.

| Key | $\rho_0$ (kg/m$^3$) | $K_0$ (GPa) | $K_0'$ | Multiplier |
|---|---|---|---|---|
| `iron_smith2018` | 8430 | 177.7 | 5.64 | 0.875 |
| `iron` | 8160 | 165 | 4.9 | 0.875 |
| `iron_whiteli` | 7874 | 162.5 | 5.5 | 0.875 |
| `iron_liquid` | 7700 | 125 | 5.5 | 1 |

The data of Smith et al. (2018) are for solid iron in its hexagonal close-packed (hcp) form, from 58 GPa to 1.4 TPa. [Vinet fits to compression experiments](../../Explanations/eos_physics.md#vinet-fits-to-compression-experiments) explains the multiplier and the limits of each iron entry.

::: zalmoxis.eos_vinet
    options:
      inherited_members: false
      show_source: true
      members:
        - get_vinet_density

[^cite-boujibar2020]: A. Boujibar, P. Driscoll, Y. Fei, *[Super-Earth internal structures and initial thermal states](https://doi.org/10.1029/2019JE006124)*, Journal of Geophysical Research: Planets, 125, e2019JE006124, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506124B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-sakai2016]: T. Sakai, H. Dekura, N. Hirao, *[Experimental and theoretical thermal equations of state of MgSiO$_3$ post-perovskite at multi-megabar pressures](https://doi.org/10.1038/srep22652)*, Scientific Reports, 6, 22652, 2016. [SciX](https://scixplorer.org/abs/2016NatSR...622652S/abstract).
[^cite-smith2018]: R. F. Smith, D. E. Fratanduono, D. G. Braun, T. S. Duffy, J. K. Wicks, P. M. Celliers, S. J. Ali, A. Fernandez-Pañella, R. G. Kraus, D. C. Swift, G. W. Collins, J. H. Eggert, *[Equation of state of iron under core conditions of large rocky exoplanets](https://doi.org/10.1038/s41550-018-0437-9)*, Nature Astronomy, 2, 452-458, 2018. [SciX](https://scixplorer.org/abs/2018NatAs...2..452S/abstract).
[^cite-stixrude2005]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - I. Physical properties](https://doi.org/10.1111/j.1365-246X.2005.02642.x)*, Geophysical Journal International, 162, 610-632, 2005. [SciX](https://scixplorer.org/abs/2005GeoJI.162..610S/abstract).
[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-wicks2018]: J. K. Wicks, R. F. Smith, D. E. Fratanduono, F. Coppari, R. G. Kraus, M. G. Newman, J. R. Rygg, J. H. Eggert, T. S. Duffy, *[Crystal structure and equation of state of Fe-Si alloys at super-Earth core conditions](https://doi.org/10.1126/sciadv.aao5864)*, Science Advances, 4, eaao5864, 2018. [SciX](https://scixplorer.org/abs/2018SciA....4.5864W/abstract).
