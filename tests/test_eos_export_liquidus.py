"""The exact and the flat written liquidus of the P-S tables, synthetic tables.

The liquid entropy along the liquidus rises up to 1 GPa and falls above, as that of PALEOS
MgSiO3 does near 145 GPa.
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


def _build(tmp_path, folder, solid=_s, liquid=_melt_entropy, first=None, **option):
    """Write both curves and the tables into ``tmp_path / folder`` in the order PROTEUS uses.

    ``solid`` and ``liquid`` give the entropies, ``first`` the liquidus of the first call when
    it is not that of the second.
    """
    solid = _write(tmp_path / 'solid.dat', solid, 'solid')
    liquid = _write(tmp_path / 'liquid.dat', liquid, 'liquid')
    kw = dict(P_range=(1e6, 1e10), n_P=60, output_dir=tmp_path / folder)
    kw |= dict(solid_eos_file=solid, liquid_eos_file=liquid)
    curves = _pdep_solidus, _pdep_liquidus
    before = {'liquidus_curve': first} if first else option
    eos_export.generate_spider_phase_boundaries(*curves, solid, **kw, **before)
    return eos_export.generate_spider_eos_tables(solid, *curves, n_S=80, **kw, **option)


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
    """The exact curve holds the entropy of the liquid table at the liquidus at each of the 60
    pressures and falls above 1 GPa with it. The melt table then gives the liquidus within 2 K
    from the second column up. Linear interpolation rounds off the kink at 1 GPa, so 10 K are
    allowed there. The flat curve is over 300 K too hot at 10 GPa."""
    flat, exact = _build(tmp_path, 'flat'), _build(tmp_path, 'exact', liquidus_curve='exact')
    P, error, P_curve, S = _liquidus_error(tmp_path / 'exact')
    np.testing.assert_allclose(P_curve, np.logspace(6, 10, 60), rtol=1e-9)
    liquid = _melt_entropy(P_curve, _pdep_liquidus(P_curve))
    np.testing.assert_allclose(S, liquid, rtol=0, atol=2.0)
    assert S[-1] < S.max() - 100.0
    assert P_curve[S.argmax()] == pytest.approx(_P_PEAK, rel=0.1)
    inside = P > 1.7e8  # the second table column
    kink = np.abs(P / _P_PEAK - 1.0) < 0.2
    assert np.abs(error[inside & ~kink]).max() < 2.0
    assert np.abs(error[kink]).max() < 10.0
    _, flat_error, _, S_flat = _liquidus_error(tmp_path / 'flat')
    assert flat_error[-1] > 300.0
    assert np.diff(S_flat).min() >= 0.0
    np.testing.assert_allclose(exact['S_curve']['melt'], np.interp(exact['P_Pa'], P_curve, S))
    np.testing.assert_array_equal(exact['S_solidus'], flat['S_solidus'])


@pytest.mark.physics_invariant
def test_a_falling_exact_liquidus_uses_no_padded_melt_node(tmp_path):
    """Above the entropy peak the lowest melt node of a read between 2 columns comes from the
    column of the higher pressure. With a solidus at 0.98 times the liquidus the melt window
    holds this node only because of the curve; the read uses no node without a melt state."""
    solid = _write(tmp_path / 'solid.dat', _s, 'solid')
    liquid = _write(tmp_path / 'liquid.dat', _melt_entropy, 'liquid')
    out = eos_export.generate_spider_eos_tables(
        solid,
        lambda P: 0.98 * _pdep_liquidus(P),
        _pdep_liquidus,
        P_range=(1e9, 1e10),
        n_P=10,
        n_S=280,
        solid_eos_file=solid,
        liquid_eos_file=liquid,
        liquidus_curve='exact',
        output_dir=tmp_path / 'ps',
    )
    P_curve, S = _read_spider_1d(tmp_path / 'ps' / 'liquidus_P-S.dat')[:2]
    assert np.diff(S).max() < 0.0
    P = np.linspace(1e9, 1e10, 5001)
    axes = out['S_melt'], out['P_Pa']
    padded = RegularGridInterpolator(axes, ~out['valid']['melt'])
    assert padded((np.interp(P, P_curve, S), P)).max() == 0.0


def test_the_liquidus_is_flat_unless_exact_is_selected(tmp_path):
    """Without the option every file equals that of ``'flat'``; ``'exact'`` changes the
    liquidus file and keeps the solidus."""
    _build(tmp_path, 'no')
    _build(tmp_path, 'flat', liquidus_curve='flat')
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
        ({'liquidus_curve': 'exact', 'solid_eos_file': 'solid.dat'}, 'needs the solid and'),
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


@pytest.mark.parametrize('first, second', [('flat', 'exact'), ('exact', 'flat')])
def test_the_tables_come_with_the_liquidus_that_they_are_built_for(tmp_path, first, second):
    """The second call writes its own liquidus over that of a first call with the other form."""
    _build(tmp_path, 'mixed', first=first, liquidus_curve=second)
    _build(tmp_path, 'same', liquidus_curve=second)
    mixed, same = (
        {p.name: p.read_bytes() for p in (tmp_path / f).iterdir()} for f in ('mixed', 'same')
    )
    assert mixed == same


def _without(entropy, gap):
    """``entropy(P, T)`` without a value where ``gap(P)`` holds."""
    return lambda P, T: np.nan if gap(P) else entropy(P, T)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'entropies, first_P',
    [
        ({'liquid': _without(_melt_entropy, lambda P: P > 8e9)}, r'[6-9]\.\d+e\+09'),
        ({'liquid': _without(_melt_entropy, lambda P: 9e7 < P < 1.1e8)}, r'[5-9]\.\d+e\+07'),
        ({'solid': _without(_s, lambda P: P < 1.1e6)}, r'1e\+06'),
        (
            {
                'liquid': lambda P, T: (
                    _melt_entropy(P, T) - 200.0 * max(np.log10(P / _P_PEAK), 0.0)
                )
            },
            r'\d\.\d+e\+09',
        ),
    ],
    ids=[
        'no_liquid_at_the_top',
        'no_liquid_inside',
        'no_solid_at_the_start',
        'below_the_solidus',
    ],
)
def test_an_exact_liquidus_with_a_gap_or_below_the_solidus_stops(tmp_path, entropies, first_P):
    """The exact liquidus needs an entropy above that of the solidus at each pressure; the first
    pressure without one is named and no file is written. The flat form accepts these tables."""
    match = 'exact liquidus .* above the solidus entropy .* at P = ' + first_P
    with pytest.raises(ValueError, match=match):
        _build(tmp_path, 'exact', liquidus_curve='exact', **entropies)
    assert not (tmp_path / 'exact').exists()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'shift, stops', [(-16.0, True), (-7.0, False), (7.0, False), (16.0, True)]
)
def test_an_exact_liquidus_that_misses_the_melting_curve_stops_the_build(
    tmp_path, monkeypatch, shift, stops
):
    """At fixed pressure the entropy of ``_s_liq`` gives dT/T = exp(dS / 1080) - 1: 16 J/(kg K)
    are 1.5 % of the liquidus temperature and stop the build before a table is written, 7 are
    0.7 % and pass."""
    boundaries = eos_export.generate_spider_phase_boundaries

    def shifted(*args, **kw):
        curve = boundaries(*args, **kw)
        return curve | {'S_liquidus': curve['S_liquidus'] + shift * (curve['P_Pa'] > 5e9)}

    monkeypatch.setattr(eos_export, 'generate_spider_phase_boundaries', shifted)
    if stops:
        with pytest.raises(ValueError, match=r'melt table reads \d+ K at the exact liquidus'):
            _build(tmp_path, 'exact', liquidus_curve='exact')
    else:
        _build(tmp_path, 'exact', liquidus_curve='exact')
    assert (tmp_path / 'exact' / 'temperature_melt.dat').exists() is not stops
    _build(tmp_path, 'flat')


def _melt_grid():
    """(P [Pa], S [J/(kg K)], melt T [K] on (S, P)) with T = S at each pressure, so the liquidus
    entropy equals its temperature."""
    P, S = np.linspace(1e9, 5e9, 5), np.linspace(2000.0, 4000.0, 21)
    return P, S, np.tile(S[:, None], (1, P.size))


@pytest.mark.parametrize(
    'case, message',
    [
        ('exact', None),
        ('rounding', None),
        (
            'between the columns',
            'reads 2624 K at the exact liquidus, which is 2700 K at P = 1.5e.09 Pa',
        ),
        ('relative', 'reads 2028 K at the exact liquidus, which is 2000 K at P = 1e.09 Pa'),
        ('no melt', 'reads nan K at the exact liquidus'),
        ('below the axis', 'reads nan K at the exact liquidus'),
    ],
)
def test_the_melt_table_is_read_at_the_whole_exact_liquidus(case, message):
    """The check reads the melt table on the written curve at the columns and between them, as
    SPIDER and Aragog do. It names the largest relative error, and it stops at a column without
    melt states and at an entropy below the table axis by more than rounding."""
    P, S, T = _melt_grid()
    P_curve, S_curve = P, np.array([2000.0, 2500.0, 3000.0, 3500.0, 4000.0])

    def liquidus(p):
        return float(np.interp(p, P, [2000.0, 2500.0, 3000.0, 3500.0, 4000.0]))

    if case == 'rounding':
        S_curve[0] -= 1e-10
    elif case == 'between the columns':
        P_curve, S_curve = np.insert(P, 1, 1.5e9), np.insert(S_curve, 1, 2624.0)

        def liquidus(p, inner=liquidus):
            return 2700.0 if p == 1.5e9 else float(np.interp(p, P_curve, S_curve))
    elif case == 'relative':
        S_curve += [28.0, 0.0, 0.0, 0.0, -39.0]  # 1.4 % and, larger in K, 0.98 %
    elif case == 'no melt':
        T[:, 2] = np.nan
    elif case == 'below the axis':
        S_curve[0] = 1990.0
    check = eos_export._check_melt_at_liquidus
    if message is None:
        check(P_curve, S_curve, P, S, T, liquidus)
    else:
        with pytest.raises(ValueError, match=message):
            check(P_curve, S_curve, P, S, T, liquidus)
