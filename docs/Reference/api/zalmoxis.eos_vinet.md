# Vinet equation of state

Implements the third-order Rose-Vinet EOS used by White & Li (2025) and Boujibar et al. (2020). The pressure is expressed in terms of the Eulerian strain parameter $f = (V/V_0)^{1/3}$ as $P(f) = 3 K_0 f^{-2}(1-f)\exp[\eta(1-f)]$ with $\eta = \tfrac{3}{2}(K_0' - 1)$, where $K_0$ is the zero-pressure isothermal bulk modulus and $K_0'$ its pressure derivative. Inversion to $\rho(P)$ uses Brent root-finding. Input is the pressure in Pa, output the density in kg/m$^3$.

| Key | Material | Source of the fit |
|---|---|---|
| `iron_smith2018` | hcp Fe, isentrope | Smith et al. (2018), p. 453 |
| `iron` | solid Fe | Boujibar et al. (2020), Table 1 |
| `iron_whiteli` | Fe | White & Li (2025), script `dif_constR.m` |
| `iron_liquid` | liquid Fe | Boujibar et al. (2020), Table 1, after Fe-7Si of Wicks et al. (2018) |
| `MgSiO3` | bridgmanite | Fei et al. (2021) |
| `MgSiO3_boujibar` | bridgmanite | Boujibar et al. (2020), Table 1 |
| `MgSiO3_whiteli` | MgSiO$_3$ | White & Li (2025), script `dif_constR.m` |
| `MgSiO3_ppv` | post-perovskite | Sakai et al. (2016) |
| `peridotite` | peridotite | Stixrude & Lithgow-Bertelloni (2005) |

The first 3 entries multiply the density by 0.875. [Vinet fits to compression experiments](../../Explanations/eos_physics.md#vinet-fits-to-compression-experiments) explains this and gives the parameters and limits of the iron entries.

::: zalmoxis.eos_vinet
    options:
      inherited_members: false
      show_source: true
      members:
        - get_vinet_density
