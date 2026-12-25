"""The exact and the flat written liquidus of the P-S tables, synthetic tables.

The liquid entropy along the liquidus rises up to 1 GPa and falls above, as that of PALEOS
MgSiO3 does near 145 GPa.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext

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


def _build(
    tmp_path, folder, solid_fn=_s, liquid_fn=_melt_entropy, first=None, n_P=60, **option
):
    """Write both curves, then the tables; ``first`` is the liquidus of only the first call.

    Returns the tables and, as ``first_liquidus``, the file of the first call."""
    solid = _write(tmp_path / 'solid.dat', solid_fn, 'solid')
    liquid = _write(tmp_path / 'liquid.dat', liquid_fn, 'liquid')
    kw = dict(P_range=(1e6, 1e10), n_P=n_P, output_dir=tmp_path / folder)
    kw |= dict(solid_eos_file=solid, liquid_eos_file=liquid)
    curves = _pdep_solidus, _pdep_liquidus
    before = {'liquidus_curve': first} if first else option
    eos_export.generate_spider_phase_boundaries(*curves, solid, **kw, **before)
    written = tmp_path / folder / 'liquidus_P-S.dat'
    first_liquidus = written.read_text() if written.exists() else None
    out = eos_export.generate_spider_eos_tables(solid, *curves, n_S=80, **kw, **option)
    return out | {'first_liquidus': first_liquidus}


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
    for folder, out in (('exact', exact), ('flat', flat)):
        assert out['first_liquidus'] == (tmp_path / folder / 'liquidus_P-S.dat').read_text()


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
    out = _build(tmp_path, 'mixed', first=first, liquidus_curve=second)
    _build(tmp_path, 'same', liquidus_curve=second)
    mixed, same = (
        {p.name: p.read_bytes() for p in (tmp_path / f).iterdir()} for f in ('mixed', 'same')
    )
    assert mixed == same
    assert out['first_liquidus'] != mixed['liquidus_P-S.dat'].decode()


def test_only_the_flat_liquidus_is_smoothed(tmp_path, caplog):
    """The log names the smoothed liquidus of the flat form and none for the exact form."""
    caplog.set_level(logging.INFO, logger=eos_export.logger.name)
    _build(tmp_path, 'flat')
    assert 'liquidus dS/dP sign changes' in caplog.text
    caplog.clear()
    _build(tmp_path, 'exact', liquidus_curve='exact')
    assert 'Phase boundary conversion' in caplog.text
    assert 'liquidus dS/dP sign changes' not in caplog.text


def _without(entropy, gap):
    """``entropy(P, T)`` without a value where ``gap(P)`` holds."""
    return lambda P, T: np.nan if gap(P) else entropy(P, T)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'entropies, first_P',
    [
        ({'liquid_fn': _without(_melt_entropy, lambda P: P > 8e9)}, r'[6-9]\.\d+e\+09'),
        ({'liquid_fn': _without(_melt_entropy, lambda P: 9e7 < P < 1.1e8)}, r'[5-9]\.\d+e\+07'),
        ({'solid_fn': _without(_s, lambda P: P < 1.1e6)}, r'1e\+06'),
        (
            {
                'liquid_fn': lambda P, T: (
                    _melt_entropy(P, T) - 200.0 * max(np.log10(P / _P_PEAK), 0.0)
                )
            },
            r'\d\.\d+e\+09',
        ),
        # A step of the solid entropy that only the curve read from the solid table keeps.
        ({'solid_fn': lambda P, T: _s(P, T) + 190.0 * (8.8e9 < P < 9e9)}, r'8\.\d+e\+09'),
    ],
    ids=[
        'no_liquid_at_the_top',
        'no_liquid_inside',
        'no_solid_at_the_start',
        'below_the_solidus',
        'below_the_written_solidus',
    ],
)
def test_an_exact_liquidus_with_a_gap_or_below_the_solidus_stops(tmp_path, entropies, first_P):
    """The exact liquidus needs an entropy above that of the solidus at each pressure. Each of
    the 2 calls names the first pressure without one and writes nothing. The flat form accepts
    these tables."""
    match = 'exact liquidus .* above the solidus entropy .* at P = ' + first_P
    with pytest.raises(ValueError, match=match):
        _build(tmp_path, 'exact', liquidus_curve='exact', **entropies)
    with pytest.raises(ValueError, match=match):
        _build(tmp_path, 'second', first='flat', liquidus_curve='exact', **entropies)
    for folder in ('exact', 'second'):
        assert not (tmp_path / folder / 'temperature_melt.dat').exists()
    assert _build(tmp_path, 'flat', **entropies)['S_curve']['melt'].size == 60


@pytest.mark.parametrize(
    'solidus, liquidus',
    [(1.0, 1.0), (1.0, 0.5), (1.0, np.nan), (1.0, np.inf), (np.nan, 2.0), (-np.inf, 2.0)],
)
def test_the_exact_liquidus_is_finite_and_above_the_solidus(solidus, liquidus):
    """One pressure with an equal, lower or not finite entropy is enough to stop."""
    P, S_sol, S_liq = np.array([1.0, 2.0, 3.0]), np.ones(3), np.full(3, 2.0)
    eos_export._check_exact_liquidus(P, S_sol, S_liq)
    S_sol[1:], S_liq[1:] = solidus, liquidus
    with pytest.raises(ValueError, match='2 of 3 have none, first at P = 2 Pa'):
        eos_export._check_exact_liquidus(P, S_sol, S_liq)


def test_tables_without_any_melt_stop_only_the_exact_form(tmp_path):
    """Without a liquid entropy the flat form returns no tables and the exact form stops."""
    nothing = {'liquid_fn': _without(_melt_entropy, lambda P: True)}
    assert _build(tmp_path, 'flat', **nothing) == {'first_liquidus': None}
    with pytest.raises(ValueError, match='Cannot determine entropy ranges'):
        _build(tmp_path, 'exact', first='flat', liquidus_curve='exact', **nothing)


def test_a_table_column_without_melt_stops_the_exact_form(tmp_path):
    """The liquid table has no value from 5.7 to 7 GPa, where no point of the written curve lies: the
    column there is named, and only the flat form fills it from its neighbours."""
    gap = {'liquid_fn': _without(_melt_entropy, lambda P: 6.2e9 < P < 6.4e9), 'n_P': 30}
    with pytest.raises(ValueError, match=r'melt table has no melt state at P = 5\.\d+e\+09 Pa'):
        _build(tmp_path, 'exact', liquidus_curve='exact', **gap)
    assert not (tmp_path / 'exact' / 'temperature_melt.dat').exists()
    assert _build(tmp_path, 'flat', **gap)['valid']['melt'].any(axis=0).sum() < 30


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
    match = r'melt table reads \d+ K at the exact liquidus'
    with pytest.raises(ValueError, match=match) if stops else nullcontext():
        _build(tmp_path, 'exact', liquidus_curve='exact')
    assert (tmp_path / 'exact' / 'temperature_melt.dat').exists() is not stops
    _build(tmp_path, 'flat')


@pytest.mark.parametrize(
    'point, dS, wrong_P, message',
    [
        (0, 0.0, None, None),
        (0, -1e-10, None, None),  # rounding below the axis
        (0, 20.0, None, None),  # 1 %
        (0, 20.5, None, 'reads 2020 K .* which is 2000 K at P = 1e.09 Pa'),
        (4, -43.0, None, None),
        (4, -45.0, None, 'reads 4355 K .* which is 4400 K at P = 5e.09 Pa'),
        (0, -10.0, None, 'reads nan K .* which is 2000 K at P = 1e.09 Pa'),
        (0, 0.0, 2.0e9, 'reads 2600 K .* which is 2678 K at P = 2e.09 Pa'),
        (0, 0.0, 1.6e9, 'reads 2360 K .* which is 2431 K at P = 1.6e.09 Pa'),
        (0, 0.0, 2.7e9, 'reads 3020 K .* which is 3111 K at P = 2.7e.09 Pa'),
        (4, -43.0, 1.6e9, 'reads 2360 K .* which is 2431 K at P = 1.6e.09 Pa'),
    ],
    ids=[
        'equal',
        'rounding',
        'at_the_limit',
        'over_the_limit',
        'below_the_limit',
        'too_cold',
        'below_the_axis',
        'only_at_a_column',
        'only_at_a_curve_point',
        'only_halfway',
        'largest_of_2',
    ],
)
def test_the_melt_table_is_read_at_the_whole_exact_liquidus(point, dS, wrong_P, message):
    """The check reads T [K] = S + 100 (P / GPa - 1), which a bilinear read gives exactly, at the
    columns, at the points of the curve and halfway between them. It compares with a liquidus
    that is the same line, or 3 % above it at only ``wrong_P``, and names the largest error."""
    P, S = np.linspace(1e9, 5e9, 5), np.linspace(2000.0, 4000.0, 101)
    T = S[:, None] + 100.0 * (P / 1e9 - 1.0)
    P_curve = np.array([1.0, 1.6, 2.4, 3.6, 5.0]) * 1e9
    S_curve = 2000.0 + 500.0 * (P_curve / 1e9 - 1.0)
    S_curve[point] += dS

    def liquidus(p):
        return (2000.0 + 600.0 * (p / 1e9 - 1.0)) * (1.03 if p == wrong_P else 1.0)

    with pytest.raises(ValueError, match=message) if message else nullcontext():
        eos_export._check_melt_at_liquidus(P_curve, S_curve, P, S, T, liquidus)


def test_a_column_without_melt_is_named():
    """The pressure of the empty column is named and not that of the column before it."""
    P, S = np.linspace(1e9, 5e9, 5), np.linspace(2000.0, 4000.0, 21)
    T = np.tile(S[:, None], (1, P.size))
    T[:, 2] = np.nan
    T[:5, 3] = np.nan
    with pytest.raises(ValueError, match='no melt state at P = 3e.09 Pa'):
        eos_export._check_melt_at_liquidus(P, np.linspace(2000.0, 4000.0, 5), P, S, T, float)
