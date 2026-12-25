"""The exact and the flat written liquidus of the P-S tables, synthetic tables.

The liquid entropy along the liquidus rises up to 1 GPa and falls above, as that of PALEOS
MgSiO3 does near 142 GPa.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from tests.test_eos_export import (
    _pdep_liquidus,
    _pdep_solidus,
    _read_spider_1d,
    _read_spider_2d,
    _s,
    _s_liq,
)
from tests.test_eos_export_solidus import _write
from zalmoxis import eos_export

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_P_PEAK = 1e9  # Pa


def _melt_entropy(P, T):
    """Liquid entropy [J/(kg K)] that falls by 200 per decade of pressure above ``_P_PEAK``."""
    return _s_liq(T) - 200.0 * np.maximum(np.log10(P / _P_PEAK), 0.0)


def _build(tmp_path, folder, **option):
    """Write both curves and the tables into ``tmp_path / folder`` in the order PROTEUS uses."""
    solid = _write(tmp_path / 'solid.dat', _s, 'solid')
    liquid = _write(tmp_path / 'liquid.dat', _melt_entropy, 'liquid')
    kw = dict(P_range=(1e6, 1e10), n_P=60, output_dir=tmp_path / folder, **option)
    kw |= dict(solid_eos_file=solid, liquid_eos_file=liquid)
    curves = _pdep_solidus, _pdep_liquidus
    eos_export.generate_spider_phase_boundaries(*curves, solid, **kw)
    return eos_export.generate_spider_eos_tables(solid, *curves, n_S=80, **kw)


def _liquidus_error(folder):
    """T of the written melt table at the written liquidus minus the liquidus [K], bilinear as
    SPIDER and Aragog read it, at 20000 pressures; and the written (P, S)."""
    P, S = _read_spider_1d(folder / 'liquidus_P-S.dat')[:2]
    rows, P_scale, S_scale, T_scale, header = _read_spider_2d(folder / 'temperature_melt.dat')
    n_P, n_S = map(int, header[0].split()[2:4])
    axes = rows[::n_P, 1] * S_scale, rows[:n_P, 0] * P_scale
    read_T = RegularGridInterpolator(axes, rows[:, 2].reshape(n_S, n_P) * T_scale)
    Pq = np.geomspace(1e6, 1e10, 20000).clip(axes[1][0], axes[1][-1])
    Sq = np.interp(Pq, P, S).clip(axes[0][0])
    return Pq, read_T((Sq, Pq)) - _pdep_liquidus(Pq), P, S


@pytest.mark.physics_invariant
def test_exact_liquidus_is_the_liquid_entropy_at_the_melting_curve(tmp_path):
    """The exact curve holds the entropy of the liquid table at the liquidus and falls above
    1 GPa with it. The flat curve stays at its maximum, so the melt table gives a temperature
    at 10 GPa that is over 300 K above the liquidus. With the exact curve it is within 2 K from
    the second table column up, and within 10 K in the column interval that holds the kink of
    the liquid entropy at 1 GPa, which a linear read cuts off."""
    flat, exact = _build(tmp_path, 'flat'), _build(tmp_path, 'exact', liquidus_curve='exact')
    P, error, P_curve, S = _liquidus_error(tmp_path / 'exact')
    liquid = _melt_entropy(P_curve, _pdep_liquidus(P_curve))
    np.testing.assert_allclose(S, liquid, rtol=0, atol=2.0)
    assert S[-1] < S.max() - 100.0
    assert P_curve[S.argmax()] == pytest.approx(_P_PEAK, rel=0.1)
    inside = P > 1.7e8  # the second table column
    kink = np.abs(P / _P_PEAK - 1.0) < 0.2
    assert np.abs(error[inside & ~kink]).max() < 2.0
    assert np.abs(error[kink]).max() < 10.0
    assert _liquidus_error(tmp_path / 'flat')[1][-1] > 300.0
    assert np.diff(_read_spider_1d(tmp_path / 'flat' / 'liquidus_P-S.dat')[1]).min() >= 0.0
    np.testing.assert_allclose(exact['S_curve']['melt'], np.interp(exact['P_Pa'], P_curve, S))
    np.testing.assert_array_equal(exact['S_solidus'], flat['S_solidus'])


def test_the_liquidus_is_flat_unless_exact_is_selected(tmp_path):
    """Without the option every file equals that of ``'flat'``; ``'exact'`` changes the
    liquidus file and keeps the solidus."""
    for folder, option in (('no', {}), ('flat', {'liquidus_curve': 'flat'})):
        _build(tmp_path, folder, **option)
    _build(tmp_path, 'exact', liquidus_curve='exact')
    no, flat, exact = (
        {p.name: p.read_bytes() for p in (tmp_path / f).iterdir()}
        for f in ('no', 'flat', 'exact')
    )
    assert len(no) == 14 and no == flat
    assert exact['liquidus_P-S.dat'] != flat['liquidus_P-S.dat']
    assert exact['solidus_P-S.dat'] == flat['solidus_P-S.dat']


@pytest.mark.parametrize(
    'option, match',
    [
        ({'liquidus_curve': 'Exact'}, "liquidus_curve must be one of .*, not 'Exact'"),
        ({'liquidus_curve': None}, 'liquidus_curve must be one of .*, not None'),
        ({'liquidus_curve': True}, 'liquidus_curve must be one of .*, not True'),
        ({'liquidus_curve': 'exact'}, 'needs the solid and the liquid PALEOS table'),
        ({'liquidus_curve': 'exact', 'liquid_eos_file': 'liquid.dat'}, 'needs the solid and'),
    ],
)
def test_a_liquidus_option_that_cannot_be_met_is_refused(tmp_path, option, match):
    """Both writers refuse an unknown option, and the exact liquidus without both two-phase
    tables, because one table holds the entropy jump of melting at the liquidus."""
    solid = _write(tmp_path / 'solid.dat', _s, 'solid')
    kw = dict(P_range=(1e6, 1e10), n_P=5, output_dir=tmp_path / 'ps', **option)
    curves = _pdep_solidus, _pdep_liquidus
    with pytest.raises(ValueError, match=match):
        eos_export.generate_spider_phase_boundaries(*curves, solid, **kw)
    with pytest.raises(ValueError, match=match):
        eos_export.generate_spider_eos_tables(solid, *curves, **kw)
    assert not (tmp_path / 'ps').exists()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('shift', [-60.0, 60.0])
def test_an_exact_liquidus_that_misses_the_melting_curve_stops_the_build(
    tmp_path, monkeypatch, shift
):
    """60 J/(kg K) are 5.6 % of the liquidus temperature here: the check of the exact curve
    against the written melt table stops the build before a table is written."""
    boundaries = eos_export.generate_spider_phase_boundaries

    def shifted(*args, **kw):
        curve = boundaries(*args, **kw)
        return curve | {'S_liquidus': curve['S_liquidus'] + shift * (curve['P_Pa'] > 5e9)}

    monkeypatch.setattr(eos_export, 'generate_spider_phase_boundaries', shifted)
    with pytest.raises(ValueError, match=r'exact liquidus by up to \d+ K at P = '):
        _build(tmp_path, 'exact', liquidus_curve='exact')
    assert not (tmp_path / 'exact' / 'temperature_melt.dat').exists()
    _build(tmp_path, 'flat')
