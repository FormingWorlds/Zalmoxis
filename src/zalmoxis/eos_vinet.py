"""Rose-Vinet equation of state for planetary interior materials.

Implements the 3rd-order Vinet (Rose-Vinet) EOS used by White & Li
(2025) and Boujibar et al. (2020) for computing density as a function
of pressure. The Vinet EOS relates pressure to the Eulerian strain
parameter f = (V/V_0)^(1/3):

    P(f) = 3 K_0 f^{-2} (1 - f) exp[eta (1 - f)]

where eta = 3/2 (K_0' - 1), K_0 is the zero-pressure isothermal bulk
modulus, and K_0' is its pressure derivative. Inversion to rho(P) uses
Brent root-finding.

Material parameters from:
    - Fe (solid), ``iron_smith2018``: Smith et al. (2018), p. 453, the
      isentrope of hcp iron from ramp compression at 60 to 1400 GPa.
    - Fe (solid), ``iron``: Boujibar et al. (2020), Table 1, solid Fe.
    - Fe (solid), ``iron_whiteli``: the script of White & Li (2025).
    - Fe (liquid), ``iron_liquid``: Boujibar et al. (2020), Table 1, liquid
      Fe, a model choice after the ramp data of Wicks et al. (2018) on solid
      hcp Fe-7Si. It has no density reduction for heat or melting.
    - MgSiO3 perovskite: Fei et al. (2021); the Boujibar et al. (2020) Table 1
      values are the entry ``MgSiO3_boujibar``.
    - MgSiO3 post-perovskite: Sakai et al. (2016).
    - Peridotite: Stixrude & Lithgow-Bertelloni (2005).

Notes
-----
The 3 solid iron entries carry the density multiplier 0.875 of White & Li
(2025), p. 3: 2% for melting, 4% for the thermal expansion from 300 to
5000 K and 6.5% for light elements. Smith et al. (2018) removed the heat of
the first shock and of plastic work from their curve. Wicks et al. (2018)
put the isentrope of iron less than 0.5% in density from the 300 K isotherm
at 1300 GPa, so at most this part of the 4% is counted twice. Pressures
above the 1400 GPa of the data are an extrapolation.

References
----------
Boujibar, A., Driscoll, P. & Fei, Y. (2020). JGRP, 125, e2019JE006124.
White, N. I. & Li, J. (2025). JGRP, 130, e2024JE008550.
Smith, R. F. et al. (2018). Nature Astronomy, 2, 452-458.
Fei, Y. et al. (2021). Nat. Commun., 12, 876.
Wicks, J. K. et al. (2018). Science Advances, 4, eaao5864.
Sakai, T. et al. (2016). Sci. Rep., 6, 22652.
Stixrude, L. & Lithgow-Bertelloni, C. (2005). Geophys. J. Int., 162, 610-632.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import brentq

logger = logging.getLogger('fwl.' + __name__)


# ── Material parameters ──────────────────────────────────────────────
# Each entry: (rho_0 [kg/m³], K_0 [Pa], K_0' [dimensionless],
#              thermal_correction [dimensionless, multiplied to rho])
#
# thermal_correction < 1 reduces density for heat, melting and light elements (module Notes).
# For MgSiO3 the thermal and iron effects cancel (-3%, +3%; White+Li 2025, p. 3).

VINET_MATERIALS: dict[str, dict] = {
    # Solid Fe of Boujibar+2020 Table 1. They cite Smith+2018, whose own fit differs (below).
    'iron': {
        'rho_0': 8160.0,  # kg/m³
        'K_0': 165.0e9,  # Pa
        'K_prime': 4.9,
        'thermal_correction': 0.875,  # (1 - 0.125)
        'description': 'solid Fe (Boujibar+2020 Table 1), '
        '12.5% density reduction (White+Li 2025)',
    },
    # hcp Fe, Smith+2018 p. 453: Vinet fit to the isentrope, rho_0 fixed from Kerley (1993).
    'iron_smith2018': {
        'rho_0': 8430.0,  # kg/m³
        'K_0': 177.7e9,  # Pa, +- 0.6 GPa
        'K_prime': 5.64,  # +- 0.01
        'thermal_correction': 0.875,
        'description': 'hcp Fe isentrope (Smith+2018 Vinet fit), '
        '12.5% density reduction (White+Li 2025)',
    },
    # White+Li (2025) script dif_constR.m (github.com/wnate1373/superEarth): K_0 and K_0' of its
    # iron calls, rho_0 * 0.875 of its line 10. The calls pass 78740.875, without the `*`.
    'iron_whiteli': {
        'rho_0': 7874.0,  # kg/m³ (ambient alpha-iron)
        'K_0': 162.5e9,  # Pa
        'K_prime': 5.5,
        'thermal_correction': 0.875,
        'description': 'Fe (White+Li 2025 script, dif_constR.m)',
    },
    # MgSiO3 - White+Li (2025) code (differentiated model)
    # rho_0=4103, K_0=265.5, K'=4.16 from their dif_constR.m
    'MgSiO3_whiteli': {
        'rho_0': 4103.0,
        'K_0': 265.5e9,
        'K_prime': 4.16,
        'thermal_correction': 1.0,
        'description': 'MgSiO3 (White+Li 2025 code, dif_constR.m)',
    },
    # Liquid Fe of Boujibar+2020 Table 1; the fit of Wicks+2018 to solid Fe-7Si is
    # 11.658 Å^3 per atom, 136.2 GPa and 5.97.
    'iron_liquid': {
        'rho_0': 7700.0,
        'K_0': 125.0e9,
        'K_prime': 5.5,
        'thermal_correction': 1.0,  # Boujibar+2020 apply no reduction
        'description': 'liquid Fe (Boujibar+2020 Table 1, after Fe-7Si of Wicks+2018)',
    },
    # MgSiO3 perovskite (bridgmanite) - Fei+2021 (Nature Comm. 12:876)
    # Optimized Vinet parameters from shock compression to 1254 GPa.
    # These are the parameters White+Li (2025) use for their structure model.
    'MgSiO3': {
        'rho_0': 4176.0,  # kg/m³ (Fei+2021 p.5)
        'K_0': 265.5e9,  # Pa (Fei+2021 p.5)
        'K_prime': 4.16,  # (Fei+2021 p.5)
        'thermal_correction': 1.0,  # thermal effects cancel (White+Li p.3)
        'description': 'MgSiO3 bridgmanite (Fei+2021, shock to 1254 GPa)',
    },
    # MgSiO3 perovskite - Boujibar+2020 Table 1 (pre-Fei+2021 values)
    # From Dorfman+2013 and Lundin+2008, used in Boujibar's structure model.
    'MgSiO3_boujibar': {
        'rho_0': 4109.0,
        'K_0': 261.0e9,
        'K_prime': 4.0,
        'thermal_correction': 1.0,
        'description': 'MgSiO3 perovskite (Boujibar+2020 Table 1, Dorfman+2013/Lundin+2008)',
    },
    # MgSiO3 post-perovskite - Sakai+2016 / Boujibar+2020 Table 1
    'MgSiO3_ppv': {
        'rho_0': 4260.0,
        'K_0': 324.0e9,
        'K_prime': 3.3,
        'thermal_correction': 1.0,
        'description': 'MgSiO3 post-perovskite (Sakai+2016)',
    },
    # Peridotite (upper mantle) - Stixrude & Lithgow-Bertelloni 2005
    'peridotite': {
        'rho_0': 3226.0,
        'K_0': 128.0e9,
        'K_prime': 4.2,
        'thermal_correction': 1.0,
        'description': 'Peridotite (Stixrude+2005)',
    },
}

VALID_VINET_KEYS: set[str] = set(VINET_MATERIALS.keys())

# Maximum pressure for root-finding bracket [Pa]
P_MAX_VINET = 1e16  # 10,000 TPa


def _vinet_pressure(f, K_0, eta):
    """Vinet EOS: pressure as a function of strain parameter f.

    Parameters
    ----------
    f : float
        Vinet linear compression parameter, f = (V/V_0)^(1/3) = (rho_0/rho)^(1/3).
        f = 1 at zero pressure, f -> 0 at infinite compression.
    K_0 : float
        Zero-pressure isothermal bulk modulus [Pa].
    eta : float
        Vinet parameter eta = 3/2 (K_0' - 1).

    Returns
    -------
    float
        Pressure [Pa].
    """
    if f >= 1.0:
        return 0.0
    if f <= 0.0:
        return np.inf
    return 3.0 * K_0 * f ** (-2) * (1.0 - f) * np.exp(eta * (1.0 - f))


def get_vinet_density(pressure: float, material_key: str) -> float | None:
    """Compute density from the Rose-Vinet EOS.

    Parameters
    ----------
    pressure : float
        Pressure in Pa.
    material_key : str
        One of the keys in VINET_MATERIALS (e.g. 'iron', 'MgSiO3').

    Returns
    -------
    float or None
        Density in kg/m³, or None for invalid input.

    Raises
    ------
    ValueError
        If material_key is not recognized.
    """
    if material_key not in VINET_MATERIALS:
        raise ValueError(
            f"Unknown Vinet material '{material_key}'. Valid keys: {sorted(VALID_VINET_KEYS)}"
        )

    if np.isnan(pressure):
        return None

    mat = VINET_MATERIALS[material_key]
    rho_0 = mat['rho_0']
    K_0 = mat['K_0']
    K_prime = mat['K_prime']
    thermal = mat['thermal_correction']

    if pressure <= 0:
        return float(rho_0 * thermal)

    if pressure > P_MAX_VINET:
        logger.warning(
            'Pressure %.2e Pa exceeds Vinet validity limit %.2e Pa for material %s. Clamping.',
            pressure,
            P_MAX_VINET,
            material_key,
        )
        pressure = P_MAX_VINET

    eta = 1.5 * (K_prime - 1.0)

    # Find f such that P_vinet(f) = pressure, using Brent root-finding.
    # f = 1 at P = 0, f -> 0 at P -> inf.
    # Search bracket: f in [f_min, 1 - epsilon]
    f_min = 0.01  # extreme compression (rho ~ 1e6 * rho_0)

    def residual(f):
        return _vinet_pressure(f, K_0, eta) - pressure

    # Check bracket validity
    if residual(1.0 - 1e-12) > 0:
        # P_target < P(f~1), which means P ~ 0
        return float(rho_0 * thermal)

    if residual(f_min) < 0:
        # P_target > P(f_min), need even more compression
        f_min = 0.001

    try:
        f_solution = brentq(residual, f_min, 1.0 - 1e-12, xtol=1e-14, rtol=1e-12)
    except ValueError:
        logger.warning(
            'Vinet root-finding failed for P=%.2e Pa, material=%s. Bracket: [%.4e, %.4e].',
            pressure,
            material_key,
            residual(f_min),
            residual(1.0 - 1e-12),
        )
        return None

    # rho = rho_0 / f^3, with thermal correction
    density = rho_0 / f_solution**3 * thermal

    return float(density)
