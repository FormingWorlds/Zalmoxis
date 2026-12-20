"""Round-off starts of input/default.toml with the midpoint adiabat.

The centre temperatures must span at most 17 K across 4 starts and less than 1 K
after correction for the CMB and central pressures. See ``docs/Validation/thermal_state.md``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from tests._paleos_helpers import WALL_TIMEOUT
from tools.validation import adiabat_profiles as ap

# At tolerance_outer = 1e-3 the 8 Linux starts span 15.08 K. Add 10 % and round up.
STRUCTURE_SPREAD_K = 17.0
# The largest slope errors (K/GPa) times the pressure spans (GPa) of the 8 starts
# give 1.61 * 0.311 + 0.17 * 0.477 = 0.58 K. Round up to 1 K. The spread is 0.16 K.
RESIDUAL_SPREAD_K = 1.0
CMB_SLOPE_K_PER_GPA = -55.0
CENTRE_SLOPE_K_PER_GPA = 6.0


def _check_spreads(T_c, cmb_gpa, centre_gpa):
    """Check the raw and pressure-corrected centre temperatures in K."""
    corrected = (
        np.asarray(T_c)
        - CMB_SLOPE_K_PER_GPA * (np.asarray(cmb_gpa) - cmb_gpa[0])
        - CENTRE_SLOPE_K_PER_GPA * (np.asarray(centre_gpa) - centre_gpa[0])
    )
    raw_range, corrected_range = np.ptp(T_c), np.ptp(corrected)
    details = (
        f'T_c [K] {T_c}, CMB pressure [GPa] {cmb_gpa}, central pressure [GPa] {centre_gpa}, '
        f'raw range {raw_range:g} K, corrected range {corrected_range:g} K'
    )
    print(details)
    assert raw_range <= STRUCTURE_SPREAD_K, f'raw spread: {details}'
    assert corrected_range < RESIDUAL_SPREAD_K, f'corrected spread: {details}'


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_centre_temperature_spread_at_fixed_pressures():
    """Each pressure shift must explain its own temperature change in K."""
    cmb = [139.0, 139.0]
    centre = [398.0, 398.0]
    _check_spreads([6700.0, 6703.0], cmb, [398.0, 398.5])
    _check_spreads([6700.0, 6694.5], [139.0, 139.1], centre)
    for temperatures in ([6700.0, 6703.0], [6700.0, 6694.5], [6700.0, 6701.0]):
        with pytest.raises(AssertionError, match='^corrected spread'):
            _check_spreads(temperatures, cmb, centre)

    # Report the raw failure first, whether the 3 GPa shift explains all 18 K or not.
    for pressures in ([398.0, 401.0], centre):
        with pytest.raises(AssertionError, match='^raw spread'):
            _check_spreads([6700.0, 6718.0], cmb, pressures)


@pytest.mark.slow
@pytest.mark.paleos_adiabat
@pytest.mark.timeout(4200)
@pytest.mark.physics_invariant
def test_round_off_starts_keep_the_centre_temperature_within_17_k(monkeypatch, request):
    """Compare 4 starts of input/default.toml at 2515 K and a mass tolerance of 1e-3.

    Each solve must reach blend 1 within the mass tolerance, without a timeout or
    a retry. All must end in the same padding state. The 17 K regression limit
    (about 0.25 % of the centre temperature) tests structure reproducibility.
    Mass acceptance leaves the CMB and central pressures free to vary. Remove
    their linear contributions before the 1 K check. Both checks use the adiabat
    recomputed on the returned structure, excluding the lag of the preceding pass.
    """
    import zalmoxis.solver as zs
    from tests.test_adiabat_real_profiles import _need_paleos
    from zalmoxis import get_zalmoxis_root
    from zalmoxis.config import load_material_dictionaries

    _need_paleos()
    native, last = zs.compute_adiabatic_temperature, {}

    def hook(*a, **kw):
        last.update(a=a, kw=kw)
        return native(*a, **kw)

    monkeypatch.setattr(zs, 'compute_adiabatic_temperature', hook)
    tight, retries = zs._tighten_solver_params, []
    monkeypatch.setattr(zs, '_tighten_solver_params', lambda p: retries.append(p) or tight(p))
    md = load_material_dictionaries()
    inp = os.path.join(get_zalmoxis_root(), 'input')
    T_c, T_ret, padded, cmb_gpa, centre_gpa = [], [], [], [], []
    for k in ap.DEFAULT_STARTS:
        cfg = dict(ap._default_config(k), wall_timeout=WALL_TIMEOUT)
        res = zs.main(cfg, md, ap._melt('config', cfg), inp)
        got = (res['converged'], res['adiabat_blend'], res['accepted_on'])
        assert got[:2] == (True, 1.0) and got[2] != 'timeout', (k, got)
        assert not retries, (k, 'retry with tighter parameters')
        err = res['mass_error_at_accept']
        assert err is not None and err <= cfg['tolerance_outer'], (k, err)
        own = native(
            *(res[x] for x in ('radii', 'pressure', 'mass_enclosed')),
            *last['a'][3:],
            **last['kw'],
        )
        # The adiabat locates the CMB by interpolating ln P in enclosed mass.
        mass, pressure = res['mass_enclosed'], res['pressure']
        cmb_mass = res['cmb_mass']
        i = np.searchsorted(mass, cmb_mass)
        assert 0 < i < len(mass) and pressure[i - 1] > pressure[i] > 0, (
            f'Start {k} has no valid CMB bracket at {cmb_mass:g} kg '
            f'(index {i} of {len(mass)}, pressures [Pa] {pressure[max(0, i - 1) : i + 1]})'
        )
        pair = slice(i - 1, i + 1)
        log_p = np.interp(cmb_mass, mass[pair], np.log(pressure[pair]))
        cmb_gpa.append(float(np.exp(log_p) / 1e9))
        centre_gpa.append(float(pressure[0]) / 1e9)
        T_c.append(float(own[0]))
        T_ret.append(float(res['temperature'][0]))
        padded.append(bool(res['padded']))
        print(k, 'returned T_c', float(res['temperature'][0]), 'own adiabat T_c', T_c[-1])
    assert len(set(padded)) == 1, padded
    _check_spreads(T_c, cmb_gpa, centre_gpa)
    assert all(5000.0 < t < 7000.0 for t in T_c)  # scale: an Earth-mass rocky centre

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 3.4))
        c = plt.rcParams['axes.prop_cycle'].by_key()['color']
        k = np.arange(len(T_c))
        upper = min(T_c) + STRUCTURE_SPREAD_K
        ax.axhspan(
            min(T_c),
            upper,
            color=c[2],
            alpha=0.15,
            lw=0,
            label=f'{STRUCTURE_SPREAD_K:g} K bound',
        )
        ax.plot(k, T_c, 'o', color=c[0], label='adiabat of the returned structure')
        ax.plot(k, T_ret, 's', color=c[1], mfc='none', label='returned core T (not bounded)')
        lo, hi = min(T_c + T_ret), max(max(T_c + T_ret), upper)
        ax.set(xlabel='Start $k$', ylabel='$T_\\mathrm{centre}$ [K]', xticks=k)
        ax.set(xlim=(-0.5, k[-1] + 0.5), ylim=(lo - 0.4 * (hi - lo), hi + 0.4 * (hi - lo)))
        ax.grid(False)
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
        fig.tight_layout()
        fig.canvas.draw()
        assert ax.get_legend().get_window_extent().x0 >= ax.get_window_extent().x1
        return fig

    # the values move with round-off on each CPU, so the plot is made only with the option
    if request.config.getoption('validation_plots') is not None:
        request.getfixturevalue('validation_plot')(figure, 'adiabat_start_spread')
