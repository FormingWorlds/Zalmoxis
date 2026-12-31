"""The melting curve of a PALEOS MgSiO3 mantle: which liquidus this process uses.

- ``'paleos'``, the default: Belonoshko et al. (2005) below 2.55 GPa and Fei et al. (2021) above,
  :func:`zalmoxis.melting_curves.paleos_liquidus`.
- ``'equilibrium'``: from 21.6 to 150 GPa the temperature at which the melt and the bridgmanite
  of the tables have one Gibbs energy, :func:`zalmoxis.melting_curves.equilibrium_liquidus`. It
  belongs to the tables with ``melt_heat = 'twostate'`` and ``brg_entropy = 'debye893'`` only.

The option holds for the whole process: :func:`zalmoxis.melting_curves.mantle_liquidus` and the
identifier ``'PALEOS-liquidus'`` give the selected curve to every reader.
"""

from __future__ import annotations

from .mantle_melt_water import get_mantle_melt_water
from .melt_overlay import get_melt_heat
from .paleos_overlay import get_brg_entropy

MANTLE_MELTING_CURVE_OPTIONS = ('paleos', 'equilibrium')

_selected = MANTLE_MELTING_CURVE_OPTIONS[0]


def set_mantle_melting_curve(option):
    """Select the liquidus of this process, for each curve that is read after the call.

    A liquidus function that was read before the call keeps its curve.

    Parameters
    ----------
    option : str
        ``'paleos'`` or ``'equilibrium'``. The order of this call and of ``set_melt_heat`` and
        ``set_brg_entropy`` is free, as :func:`check_mantle_melting_curve` runs at the read.

    Raises
    ------
    ValueError
        For any other value; the selected curve stays as it was.
    """
    global _selected
    if not (isinstance(option, str) and option in MANTLE_MELTING_CURVE_OPTIONS):
        raise ValueError(
            f'mantle_melting_curve must be one of {MANTLE_MELTING_CURVE_OPTIONS}, not {option!r}'
        )
    _selected = option


def get_mantle_melting_curve():
    """Return the selected liquidus, ``'paleos'`` unless it was set."""
    return _selected


def check_mantle_melting_curve():
    """Refuse ``'equilibrium'`` with another melt or bridgmanite than the ones it is made from,
    and water in the melt with another curve.

    Raises
    ------
    ValueError
        When the curve is ``'equilibrium'`` and ``melt_heat`` is not ``'twostate'`` or
        ``brg_entropy`` is not ``'debye893'``. The Gibbs energies of the 2 phases are then equal
        at a temperature that is 631 to 1474 K above the curve at 25 GPa. Also when
        :func:`zalmoxis.eos.mantle_melt_water.get_mantle_melt_water` is not 0 and the curve is
        ``'paleos'``: the fall of the curve uses the entropy of melting of these 2 phases.
    """
    if _selected != 'equilibrium' and (water := get_mantle_melt_water()):
        raise ValueError(
            f"mantle_melt_water = {water} needs mantle_melting_curve = 'equilibrium', "
            f'not {_selected!r}'
        )
    melt, brg = get_melt_heat(), get_brg_entropy()
    if _selected == 'equilibrium' and (melt, brg) != ('twostate', 'debye893'):
        raise ValueError(
            "mantle_melting_curve = 'equilibrium' needs melt_heat = 'twostate' and brg_entropy = "
            f"'debye893', not melt_heat = {melt!r} and brg_entropy = {brg!r}"
        )
