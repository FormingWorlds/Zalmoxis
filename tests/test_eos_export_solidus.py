"""The written solidus entropy against the written solid temperature table, synthetic tables."""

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
from zalmoxis import eos_export

pytestmark = [pytest.mark.unit, pytest.mark.physics_invariant]

_P_NODES = np.logspace(6.0, 10.0, 81)
_T_NODES = np.logspace(3.0, 4.0, 61)
_P_STEP = 4e9  # pressure of the entropy step [Pa]


def _write(path, s_func, phase):
    """Write a two-phase table with entropy ``s_func(P, T)`` and constant other properties."""
    path.write_text(
        f'# {phase}\n'
        + ''.join(
            f'{P:.12e} {T:.12e} 4000 {1e3 * T:.8e} {s_func(P, T):.12e} 1200 1100 1e-5 0.3 '
            f'{phase}\n'
            for P in _P_NODES
            for T in _T_NODES
        )
    )
    return path


def _step_solid(P, T):
    """Solid entropy [J/(kg K)] that falls by 200 at ``_P_STEP``, as at a phase change."""
    return _s(P, T) - 200.0 * (P >= _P_STEP)


def _build(tmp_path, solidus=_pdep_solidus, liquidus=_pdep_liquidus, s_solid=_step_solid, **kw):
    """Write both curves and the tables into ``tmp_path / 'ps'`` in the order PROTEUS uses."""
    solid = _write(tmp_path / 'solid.dat', s_solid, 'solid')
    liquid = _write(tmp_path / 'liquid.dat', lambda P, T: _s_liq(T), 'liquid')
    opts = dict(P_range=(1e6, 1e10), n_P=60, output_dir=tmp_path / 'ps')
    opts |= dict(solid_eos_file=solid, liquid_eos_file=liquid) | kw
    n_S = opts.pop('n_S', 80)
    curve = eos_export.generate_spider_phase_boundaries(solidus, liquidus, solid, **opts)
    return curve, eos_export.generate_spider_eos_tables(
        solid, solidus, liquidus, n_S=n_S, **opts
    )


def _reader(folder):
    """(P, S) of the written solidus and the bilinear T(P, S) of the written solid table."""
    P, S = _read_spider_1d(folder / 'solidus_P-S.dat')[:2]
    rows, P_scale, S_scale, T_scale, header = _read_spider_2d(folder / 'temperature_solid.dat')
    n_P, n_S = map(int, header[0].split()[2:4])
    T = rows[:, 2].reshape(n_S, n_P) * T_scale
    axes = rows[::n_P, 1] * S_scale, rows[:n_P, 0] * P_scale
    return P, S, axes[1], RegularGridInterpolator(axes, T)


def test_written_solidus_reads_the_solidus_temperature_from_the_solid_table(tmp_path):
    """The bilinear read of the written solid table at the written solidus returns the solidus
    temperature: to 1e-6 K at each column of the curve and to 3 K at 20000 pressures between
    them, across an entropy step of -200 J/(kg K) at 4 GPa.

    The curve fitted through 20 anchors and held at its running maximum misses it by over
    100 K at the step.
    """
    curve, _ = _build(tmp_path)
    P, S, P_table, read_T = _reader(tmp_path / 'ps')
    np.testing.assert_allclose(read_T((S, P)), _pdep_solidus(P), rtol=0, atol=1e-6)

    Pq = np.geomspace(1e6, 1e10, 20000).clip(P[0], P[-1])
    error = read_T((np.interp(Pq, P, S), Pq)) - _pdep_solidus(Pq)
    assert np.abs(error).max() < 3.0
    fitted = read_T((np.interp(Pq, curve['P_Pa'], curve['S_solidus']), Pq)) - _pdep_solidus(Pq)
    assert np.abs(fitted).max() > 100.0
    assert np.isin(P_table, P).all() and P.size > P_table.size + 40


def test_written_solidus_falls_where_the_solid_entropy_falls(tmp_path):
    """The written solidus entropy drops across the step by the step of the solid entropy, and
    the returned curve equals the file."""
    _, out = _build(tmp_path)
    P, S = _reader(tmp_path / 'ps')[:2]
    below, above = (np.interp(p, P, S) for p in (3.7e9, 4.8e9))
    expected = _step_solid(4.8e9, _pdep_solidus(4.8e9)) - _step_solid(
        3.7e9, _pdep_solidus(3.7e9)
    )
    assert expected < -180.0
    assert above - below == pytest.approx(expected, abs=5.0)
    np.testing.assert_allclose(out['P_solidus_Pa'], P, rtol=1e-15)
    np.testing.assert_allclose(out['S_solidus'], S, rtol=1e-15)
