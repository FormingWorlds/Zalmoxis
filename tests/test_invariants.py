"""Invariant checks on an accepted structure result (``zalmoxis.invariants``).

A uniform sphere is an exact accepted result: each test breaks one invariant and expects
the error that names it. ``main`` runs the check at its Picard and Newton exits.
"""

from __future__ import annotations

import numbers
from contextlib import nullcontext

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import zalmoxis.solver as zs
from tests._converged_solve import assert_finished
from tests.test_failed_structure_solve import _cfg, _run
from zalmoxis.config import load_material_dictionaries
from zalmoxis.constants import G, earth_mass
from zalmoxis.invariants import (
    _RTOL_LAYER,
    TOLERANCES,
    StructureInvariantError,
    _layer,
    _real_scalar,
    check_accepted,
    deviations,
)
from zalmoxis.mixing import calculate_mixed_density, parse_all_layer_mixtures

RHO, N, CMF, RTOL, ATOL = 5500.0, 50, 0.325, 1e-9, 1e-10
P_T = 101325.0  # target surface pressure [Pa]

_LONG = (pytest.mark.accept_solves_long, pytest.mark.timeout(4800))  # own nightly job


def _sphere(mmf=0.0):
    """Accepted result of a uniform sphere of density RHO and radius 6.4e6 m: exact m, g
    and P; the last node has P = 0 and, as the solver returns a padded surface node, the
    density of the EOS at the target surface pressure (RHO, the reference of ``_check``)."""
    R = 6.4e6
    r = np.linspace(0.0, R, N)
    m = 4 / 3 * np.pi * RHO * r**3
    g = np.zeros(N)
    g[1:] = G * m[1:] / r[1:] ** 2
    rho = np.full(N, RHO)
    result = {
        'radii': r,
        'mass_enclosed': m,
        'gravity': g,
        'pressure': 2 / 3 * np.pi * G * RHO**2 * (R**2 - r**2),
        'density': rho,
        'temperature': np.full(N, 3000.0),
        'cmb_mass': CMF * m[-1],
        'core_mantle_mass': (CMF + mmf) * m[-1],
        'converged': True,
        'accepted_on': 'strict',
        'density_from_eos': True,
    }
    cfg = {
        'planet_mass': m[-1],
        'core_mass_fraction': CMF,
        'mantle_mass_fraction': mmf,
        'target_surface_pressure': P_T,
    }
    return result, cfg


_CORE_CHECKS = ('core_cmb_node', 'core_table_box', 'core_density_eos', 'core_element_mass')


def _sphere_with_core_arrays(icb_frac=0.4):
    """The sphere with core arrays: its core nodes, a node at the core mass, and an inner core
    of ``icb_frac`` of the core mass."""
    result, cfg = _sphere()
    m, cmb = result['mass_enclosed'], result['cmb_mass']
    n = int(np.count_nonzero(m < cmb * (1.0 - _RTOL_LAYER)))
    r_c = (3.0 * cmb / (4.0 * np.pi * RHO)) ** (1.0 / 3.0)
    p_c = 2 / 3 * np.pi * G * RHO**2 * (result['radii'][-1] ** 2 - r_c**2)
    core = {'m': np.r_[m[:n], cmb], 'P': np.r_[result['pressure'][:n], p_c]}
    core['T'] = np.full(n + 1, 3000.0)
    core['rho'] = np.full(n + 1, RHO)
    core['M_ic'] = icb_frac * cmb
    side_m = np.r_[m[:n], cmb * (1.0 - 4.0 * _RTOL_LAYER)]  # the layer rule of core_arrays
    core['phase'] = (side_m < core['M_ic'] * (1.0 - _RTOL_LAYER)).astype(np.int8)
    core['w_S'] = np.where(core['phase'] == 1, 0.02, 0.1)
    core['w_layers'] = {'inner_core': {'S': 0.02}, 'core': {'S': 0.1}}
    result['core'] = core
    return result, cfg


def _no_box(P, T, layer):
    return np.zeros(len(P), dtype=bool)


@pytest.mark.unit
def test_the_core_arrays_of_the_sphere_pass_every_check():
    result, cfg = _sphere_with_core_arrays()
    devs = deviations(result, cfg, 1e-3, RTOL, ATOL, lambda P, T, layer: RHO, box_at=_no_box)
    plain = deviations(*_sphere(), 1e-3, RTOL, ATOL, lambda P, T, layer: RHO)
    assert set(devs) == set(plain) | set(_CORE_CHECKS)
    assert all(dev <= tol for dev, _, tol in devs.values()), devs


@pytest.mark.unit
def test_core_arrays_off_the_core_mass_break_core_cmb_node():
    result, cfg = _sphere_with_core_arrays()
    result['core']['m'][-1] *= 1.0 + 1e-9
    _raises(result, cfg, 'core_cmb_node')


@pytest.mark.unit
def test_a_core_array_density_off_its_layer_eos_breaks_core_density_eos():
    """The node at the core mass with another density than the core EOS at its P and T, as a
    mantle density there, breaks the check; so does an inner-core node off the inner-core EOS."""
    result, cfg = _sphere_with_core_arrays()
    result['core']['rho'][-1] = 0.5 * RHO
    _raises(result, cfg, 'core_density_eos')
    result, cfg = _sphere_with_core_arrays()
    devs = deviations(
        result, cfg, 1e-3, RTOL, ATOL, lambda P, T, lay: RHO * (1 + (lay == 'inner_core'))
    )
    dev, node, tol = devs['core_density_eos']
    assert dev == pytest.approx(0.5) and result['core']['phase'][node] == 1 and tol == 1e-6


@pytest.mark.unit
@pytest.mark.parametrize('icb_frac', [0.0, 0.4, 0.4 + 1e-3, 1.0])
def test_the_core_element_masses_close_against_the_layer_compositions(icb_frac):
    """The trapezoid of w_S over the core-array mass, exact across the step at the ICB, is
    M_ic w_ic + (M_core - M_ic) w_oc, with the ICB on a node, inside a segment or at an end."""
    result, cfg = _sphere_with_core_arrays(icb_frac)
    dev, _, tol = deviations(result, cfg, 1e-3, RTOL, ATOL, box_at=_no_box)['core_element_mass']
    assert dev <= tol == 1e-10


@pytest.mark.unit
@pytest.mark.parametrize('shift', [0.0, 5e-13])
def test_the_element_mass_closes_with_the_icb_on_a_node(shift):
    """An ICB mass on a node, or within 1e-12 above it, puts that node in the outer core by the
    layer rule; the check corrects that segment too and passes."""
    result, cfg = _sphere_with_core_arrays()
    k = 7
    m_ic = result['core']['m'][k] * (1 + shift)
    result, cfg = _sphere_with_core_arrays(m_ic / result['cmb_mass'])
    assert result['core']['phase'][k] == 0 and result['core']['phase'][k - 1] == 1
    dev = deviations(result, cfg, 1e-3, RTOL, ATOL, box_at=_no_box)['core_element_mass'][0]
    assert dev <= 1e-10


@pytest.mark.unit
@pytest.mark.parametrize(('where', 'value'), [('cmb', 0.0), ('centre', 0.1), ('outer', 0.02)])
def test_a_core_node_in_the_wrong_layer_breaks_core_element_mass(where, value):
    """A node with the fractions of another layer, as the node at the core mass in the mantle
    (w_S 0), an outer-core value at the centre or an inner-core value in the outer core."""
    result, cfg = _sphere_with_core_arrays()
    phase = result['core']['phase']
    node = {'cmb': -1, 'centre': 0, 'outer': int(np.argmax(phase == 0)) + 1}[where]
    assert phase[0] == 1 and phase[node] == (where == 'centre')
    result['core']['w_S'][node] = value
    _raises(result, cfg, 'core_element_mass')


@pytest.mark.unit
@pytest.mark.parametrize('layer', [1, 0])
def test_a_whole_layer_off_its_composition_breaks_core_element_mass(layer):
    """Every node of a layer with a fraction other than the composition of that layer, which
    the fractions of the nodes alone cannot show."""
    result, cfg = _sphere_with_core_arrays()
    core = result['core']
    core['w_S'] = np.where(core['phase'] == layer, 0.3, core['w_S'])
    _raises(result, cfg, 'core_element_mass')


@pytest.mark.unit
@pytest.mark.parametrize(
    'fault', ['column without composition', 'composition without column', 'nan']
)
def test_core_element_mass_reads_every_element_column(fault):
    """An element column absent from w_layers, a layer element without a column, or a NaN node
    fraction breaks the check."""
    result, cfg = _sphere_with_core_arrays()
    core = result['core']
    if fault == 'nan':
        core['w_S'][2] = np.nan
    elif fault == 'composition without column':
        del core['w_S']
    else:
        core['w_O'] = np.full(len(core['m']), 0.05)
    dev = deviations(result, cfg, 1e-3, RTOL, ATOL, box_at=_no_box)['core_element_mass'][0]
    assert dev > 1e-10 if fault == 'column without composition' else dev == np.inf


@pytest.mark.unit
def test_an_accepted_structure_without_core_arrays_is_refused():
    """A result that has the core key with no arrays is not an accepted structure."""
    result, cfg = _sphere_with_core_arrays()
    result['core'] = None
    with pytest.raises(StructureInvariantError, match='no core arrays'):
        _check(result, cfg)


@pytest.mark.unit
def test_a_core_node_outside_its_table_breaks_core_table_box():
    """One inner-core node that its table clamps is counted."""
    result, cfg = _sphere_with_core_arrays()
    result['accept_mass_limit'] = 1e-3

    def box_at(P, T, layer):
        out = np.zeros(len(P), dtype=bool)
        out[0] = layer == 'inner_core'
        return out

    with pytest.raises(StructureInvariantError, match='breaks core_table_box:'):
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO, box_at=box_at)


@pytest.mark.unit
def test_inner_core_nodes_are_checked_against_the_inner_core_eos():
    """Below the ICB mass a node takes the inner_core layer: an inner-core EOS that differs from
    the node density breaks density_eos, an outer-core one does not."""
    result, cfg = _sphere_with_core_arrays()
    m = result['mass_enclosed']
    layer = _layer(
        m, result['cmb_mass'], result['core_mantle_mass'], False, result['core']['M_ic']
    )
    assert set(layer[m < result['core']['M_ic'] * (1 - 1e-12)]) == {'inner_core'}
    assert 'inner_core' not in set(layer[m >= result['core']['M_ic']])
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match='breaks density_eos:.*inner_core EOS'):
        check_accepted(
            result, cfg, RTOL, ATOL, lambda P, T, lay: RHO * (1 + (lay == 'inner_core'))
        )
    check_accepted(result, cfg, RTOL, ATOL, lambda P, T, lay: RHO)


def _check(result, cfg, limit=1e-3):
    result['accept_mass_limit'] = limit
    check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO)


def _sphere_off(err):
    """The sphere as the result for a target mass ``1 + err`` times below its mass."""
    result, cfg = _sphere()
    cfg['planet_mass'] = result['mass_enclosed'][-1] / (1 + err)
    result['cmb_mass'] = result['core_mantle_mass'] = CMF * cfg['planet_mass']
    return result, cfg


def _raises(result, cfg, name, limit=1e-3):
    with pytest.raises(StructureInvariantError, match=f'breaks {name}:'):
        _check(result, cfg, limit)


@pytest.mark.unit
def test_the_sphere_passes_with_every_deviation_inside_its_tolerance():
    result, cfg = _sphere(mmf=0.5)
    devs = deviations(result, cfg, 1e-3, RTOL, ATOL, lambda P, T, layer: RHO, ice=True)
    assert set(devs) == set(TOLERANCES) - set(_CORE_CHECKS) | {'mass_closure'}
    assert all(dev <= tol for dev, _, tol in devs.values()), devs
    _check(result, cfg)


@pytest.mark.unit
def test_the_error_is_no_runtime_value_or_arithmetic_error():
    # PROTEUS keeps its previous structure after a RuntimeError of a solve
    for base in (RuntimeError, ValueError, ArithmeticError):
        assert not issubclass(StructureInvariantError, base)


def _break(field, i, factor):
    def edit(result, cfg):
        result[field] = np.array(result[field], float)
        result[field][i] *= factor

    return edit


def _set(field, value):
    def edit(result, cfg):
        result[field] = value(result)

    return edit


def _no_node_at_cmb(result, cfg, f=0.99, deficit=0.02):
    """A planet ``deficit`` below its target mass with core mass fraction ``f``: when no
    node reaches cmb_mass, argmax(m >= cmb_mass) of the caller is 0 and R_core = 0."""
    cfg['core_mass_fraction'], cfg['mantle_mass_fraction'] = f, 0.0
    cfg['planet_mass'] = result['mass_enclosed'][-1] * (1 + deficit)
    result['cmb_mass'] = result['core_mantle_mass'] = f * cfg['planet_mass']


BREAKS = {
    'padding': _break('pressure', N - 3, 0.0),
    'positive': _break('density', 7, -1.0),
    'pressure_monotone': _set(
        'pressure',
        lambda r: np.where(np.arange(N) == 9, r['pressure'][8] * 1.01, r['pressure']),
    ),
    'mass_monotone': _set(
        'mass_enclosed',
        lambda r: np.where(np.arange(N) == 9, r['mass_enclosed'][8] * 0.99, r['mass_enclosed']),
    ),
    'cmb_mass': _set('cmb_mass', lambda r: r['cmb_mass'] * (1 + 1e-9)),
    'core_mantle_mass': _set('core_mantle_mass', lambda r: r['core_mantle_mass'] * (1 + 1e-9)),
    'cmb_node': _no_node_at_cmb,
    'gravity': _break('gravity', N // 2, 1 + 1e-5),
    'density_eos': _break('density', N // 2, 1 + 1e-5),
}


@pytest.mark.unit
@pytest.mark.parametrize('name', BREAKS)
def test_a_broken_invariant_raises_the_error_that_names_it(name):
    result, cfg = _sphere(mmf=0.5)
    BREAKS[name](result, cfg)
    _raises(result, cfg, name)


@pytest.mark.unit
def test_cmb_mass_zero_raises():
    result, cfg = _sphere()
    result['cmb_mass'] = 0.0
    _raises(result, cfg, 'cmb_mass')


@pytest.mark.unit
def test_mass_closure_reads_the_limit_of_the_accept_path():
    result, cfg = _sphere()
    cfg['planet_mass'] *= 1.02
    result['cmb_mass'] *= 1.02
    result['core_mantle_mass'] *= 1.02
    _check(result, cfg, limit=0.03)
    _raises(result, cfg, 'mass_closure', limit=0.01)


@pytest.mark.unit
def test_a_nan_raises():
    result, cfg = _sphere()
    result['gravity'][N - 2] = np.nan
    _raises(result, cfg, 'gravity')


@pytest.mark.unit
def test_a_nan_gravity_reports_an_infinite_deviation():
    result, cfg = _sphere()
    result['gravity'][N - 2] = np.nan
    dev, node, _ = deviations(result, cfg, 1e-3, RTOL, ATOL)['gravity']
    assert dev == np.inf and node == N - 2


@pytest.mark.unit
@pytest.mark.parametrize('key', ['cmb_mass', 'core_mantle_mass'])
def test_a_nan_layer_boundary_raises_the_error_that_names_it(key):
    result, cfg = _sphere(mmf=0.5)
    result[key] = np.nan
    _raises(result, cfg, key)


@pytest.mark.unit
def test_a_node_of_negative_mass_has_an_infinite_gravity_deviation():
    """g = G m / r^2 holds at a negative m too, so only the sign of m marks the node."""
    result, cfg = _sphere()
    result['mass_enclosed'][5] *= -1
    result['gravity'][5] *= -1
    dev, node, _ = deviations(result, cfg, 1e-3, RTOL, ATOL)['gravity']
    assert dev == np.inf and node == 5


@pytest.mark.unit
def test_density_layer_follows_cmb_mass():
    result, cfg = _sphere(mmf=0.5)
    m, P = result['mass_enclosed'], result['pressure'].copy()
    P[-1] = P_T  # the padded node N - 1 is looked up at the target surface pressure
    calls, result['accept_mass_limit'] = {}, 1e-3

    def density_at(P, T, layer):  # one call per layer, with the nodes of that layer
        calls[layer] = np.array(P)
        return np.full(len(P), RHO)

    check_accepted(result, cfg, RTOL, ATOL, density_at, ice=True)
    assert set(calls) == {'core', 'mantle', 'ice_layer'}
    core, ice = m < result['cmb_mass'], m >= result['core_mantle_mass']
    for layer, nodes in (('core', core), ('mantle', ~core & ~ice), ('ice_layer', ice)):
        assert nodes.any() and np.array_equal(calls[layer], P[nodes]), layer


@pytest.mark.unit
def test_an_unconverged_result_or_a_picard_density_is_not_checked():
    result, cfg = _sphere()
    result['density'][N // 2] *= 2
    result['density_from_eos'] = False
    _check(result, cfg)
    result['converged'], result['cmb_mass'] = False, 0.0
    _check(result, cfg)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(
    field=st.sampled_from(['gravity', 'density', 'cmb_mass']),
    node=st.integers(1, N - 2),
    over=st.floats(2.0, 1e6),
    sign=st.sampled_from([-1, 1]),
)
def test_a_change_above_the_code_tolerance_raises_and_one_below_does_not(
    field, node, over, sign
):
    """A relative change of ``over`` times the tolerance that the code reports raises, one of 1/4
    of it does not; test_the_tolerances_are_the_documented_values pins the values."""
    name = {'gravity': 'gravity', 'density': 'density_eos', 'cmb_mass': 'cmb_mass'}[field]
    tol = deviations(*_sphere(), 1e-3, RTOL, ATOL, lambda P, T, layer: RHO)[name][2]
    for factor, raises in ((over, True), (0.25, False)):
        result, cfg = _sphere()
        x = 1 + sign * min(factor * tol, 0.5)
        if field == 'cmb_mass':
            result['cmb_mass'] *= x
        else:
            result[field][node] *= x
        if raises:
            with pytest.raises(StructureInvariantError):
                _check(result, cfg)
        else:
            _check(result, cfg)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_cmb_mass_is_the_layer_boundary_of_the_returned_profile(monkeypatch):
    """Every pass splits the layers at cmf * planet_mass; at cmf 0.3 and 200 nodes a node
    lies between that mass and cmf * M[-1], so a cmb_mass of cmf * M[-1] puts it in the
    wrong layer."""
    used, real = [], zs.solve_structure
    monkeypatch.setattr(
        zs, 'solve_structure', lambda *a, **k: (used.append(a[1]), real(*a, **k))[1]
    )
    cfg = _cfg(core_mass_fraction=0.3, num_layers=200, relative_tolerance=1e-8)
    r = _run({**cfg, 'wall_timeout': np.inf})
    assert_finished(r)
    m, P = np.asarray(r['mass_enclosed']), np.asarray(r['pressure'])
    target, last = 0.3 * earth_mass, 0.3 * m[-1]
    assert set(used) == {target}
    assert np.any((min(target, last) <= m) & (m < max(target, last)))  # the case discriminates
    assert r['cmb_mass'] == pytest.approx(target, rel=1e-12)
    mixes, md = (
        parse_all_layer_mixtures(_cfg()['layer_eos_config']),
        load_material_dictionaries(),
    )
    for i in np.flatnonzero(P > 0):
        layer = 'core' if m[i] < r['cmb_mass'] * (1 - 1e-12) else 'mantle'
        ref = calculate_mixed_density(
            P[i], r['temperature'][i], mixes[layer], md, None, None, {}
        )
        assert r['density'][i] == pytest.approx(ref, rel=1e-8), (i, layer)


def _spy_limits(monkeypatch):
    """Record the accept label and mass limit of every check that main runs."""
    limits, real = [], zs.check_accepted

    def spy(result, *args, **kwargs):
        limits.append((result['accepted_on'], result.get('accept_mass_limit')))
        return real(result, *args, **kwargs)

    monkeypatch.setattr(zs, 'check_accepted', spy)
    return limits


def _canned(label, converged=True, **flags):
    """The sphere as a ``_solve`` result with the accept label and flags given."""
    result, cfg = _sphere()
    result.update(accepted_on=label, converged=converged, density_from_eos=False, **flags)
    return result, cfg


SKIP = {'converged_density': True, 'converged_pressure': True, 'mass_error_at_accept': 0.05}


@pytest.mark.unit
def test_main_checks_retry_skip_with_its_own_limit(monkeypatch):
    monkeypatch.setattr(zs, '_solve', lambda *a, **k: _canned(None, False, **SKIP)[0])
    limits = _spy_limits(monkeypatch)
    _run(_cfg(planet_mass=_sphere()[1]['planet_mass']))
    assert limits == [('retry_skip', 0.07)]


@pytest.mark.unit
@pytest.mark.parametrize('label', ['strict', 'mass_only', 'max_iter', 'timeout'])
@pytest.mark.parametrize('limit', [0.0123, None])
def test_main_checks_the_limit_that_the_solve_wrote(monkeypatch, label, limit):
    """main does not derive a limit from the label; a result without one fails."""
    result = _canned(label)[0]
    if limit is not None:
        result['accept_mass_limit'] = limit
    monkeypatch.setattr(zs, '_solve', lambda *a, **k: result)
    limits = _spy_limits(monkeypatch)
    cfg = _cfg(planet_mass=_sphere()[1]['planet_mass'])
    if limit is None:
        with pytest.raises(StructureInvariantError, match='accept_mass_limit'):
            _run(cfg)
    else:
        _run(cfg)
    assert limits == [(label, limit)]


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_main_checks_a_picard_result_with_tolerance_outer(monkeypatch):
    limits = _spy_limits(monkeypatch)
    r = _run(_cfg(wall_timeout=np.inf, tolerance_outer=2e-3))
    assert limits == [(r['accepted_on'], 2e-3)] and r['accepted_on'] in ('strict', 'mass_only')


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_main_raises_on_a_broken_picard_result(monkeypatch):
    real = zs._report_table_bands

    def bands(result, *args):
        result['cmb_mass'] = 0.0
        return real(result, *args)

    monkeypatch.setattr(zs, '_report_table_bands', bands)
    with pytest.raises(StructureInvariantError, match='breaks cmb_mass:'):
        _run(_cfg(wall_timeout=np.inf))


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_main_checks_a_newton_result_with_newton_tol(monkeypatch):
    limits = _spy_limits(monkeypatch)
    cfg = _cfg(
        wall_timeout=np.inf,
        outer_solver='newton',
        newton_tol=2e-4,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-10,
    )
    r = _run(cfg)
    assert_finished(r)
    assert limits == [(r['accepted_on'], 2e-4)]


@pytest.mark.unit
@pytest.mark.parametrize(
    'limit', ['missing', None, True, 0, 0.0, -1e-3, np.nan, np.inf, '0.05']
)
def test_an_accept_without_a_valid_mass_limit_raises(limit):
    result, cfg = _sphere()
    if not isinstance(limit, str) or limit != 'missing':
        result['accept_mass_limit'] = limit
    with pytest.raises(StructureInvariantError, match='accept_mass_limit'):
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO)


@pytest.mark.unit
@pytest.mark.parametrize(
    'limit, raises', [(0.06, False), (0.0401, False), (0.0399, True), (0.03, True)]
)
def test_mass_closure_reads_the_limit_of_the_result(limit, raises):
    """A 4 % mass error against the limit that the accept path wrote."""
    result, cfg = _sphere_off(0.04)
    if raises:
        _raises(result, cfg, 'mass_closure', limit)
    else:
        _check(result, cfg, limit)


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(
    limit=st.one_of(
        st.none(),
        st.booleans(),
        st.text(max_size=4),
        st.integers(max_value=0),
        st.integers(min_value=1, max_value=10**6),
        st.floats(max_value=0.0),
        st.floats(min_value=1e-300, max_value=0.0399),
        st.floats(min_value=0.0401, max_value=1e300),
        st.sampled_from(
            [np.nan, np.inf, -np.inf, np.float64(0.05), np.float32(0.05), np.int64(1)]
        ),
    )
)
def test_accept_mass_limit_domain(limit):
    """Only a finite positive number is a limit; it then decides the 4 % mass error."""
    result, cfg = _sphere_off(0.04)
    result['accept_mass_limit'] = limit
    number = isinstance(limit, numbers.Real) and not isinstance(limit, bool)
    if not (number and 0 < limit < np.inf):
        with pytest.raises(StructureInvariantError, match='accept_mass_limit'):
            check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO)
    elif limit < 0.04:
        with pytest.raises(StructureInvariantError, match='breaks mass_closure:'):
            check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO)
    else:
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO)


def _sphere_core(f):
    """The sphere with a core mass fraction ``f`` and no ice layer."""
    result, cfg = _sphere()
    cfg['core_mass_fraction'] = f
    result['cmb_mass'] = result['core_mantle_mass'] = f * cfg['planet_mass']
    return result, cfg


@pytest.mark.unit
def test_a_core_below_the_first_node_passes():
    """The caller's CMB index is 1 and R_core = r[1] > 0."""
    m = _sphere()[0]['mass_enclosed']
    _check(*_sphere_core(0.5 * m[1] / m[-1]))


@pytest.mark.unit
@pytest.mark.parametrize('deficit, raises', [(0.0, False), (1e-4, True)])
def test_a_core_of_the_whole_mass_needs_a_node_at_cmb_mass(deficit, raises):
    result, cfg = _sphere()
    _no_node_at_cmb(result, cfg, f=1.0, deficit=deficit)
    with (
        pytest.raises(StructureInvariantError, match='breaks cmb_node:')
        if raises
        else nullcontext()
    ):
        _check(result, cfg, limit=0.03)


@pytest.mark.unit
@pytest.mark.parametrize('ice', [True, False])
def test_the_top_of_the_mantle_needs_a_node_only_with_an_ice_layer(ice):
    result, cfg = _sphere(mmf=0.4)
    cfg['planet_mass'] = result['mass_enclosed'][-1] * 1.02
    cfg['core_mass_fraction'], cfg['mantle_mass_fraction'] = 0.39, 0.6
    result['cmb_mass'] = 0.39 * cfg['planet_mass']
    result['core_mantle_mass'] = 0.99 * cfg['planet_mass']
    result['accept_mass_limit'] = 0.03
    with (
        pytest.raises(StructureInvariantError, match='breaks core_mantle_node:')
        if ice
        else nullcontext()
    ):
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO, ice=ice)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(f=st.floats(1e-9, 1.0), deficit=st.floats(0.0, 0.029))
def test_cmb_node_over_the_core_mass_fraction_and_the_mass_deficit(f, deficit):
    """The check raises exactly when no node reaches cmb_mass, as argmax of the caller sees it."""
    result, cfg = _sphere()
    _no_node_at_cmb(result, cfg, f=f, deficit=deficit)
    reached = result['mass_enclosed'][-1] >= result['cmb_mass']
    with nullcontext() if reached else pytest.raises(StructureInvariantError, match='cmb_node'):
        _check(result, cfg, limit=0.03)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_a_real_solve_with_a_core_below_the_first_node_passes():
    """core_mass_fraction 2e-6: cmb_mass lies below m[1], so the CMB index is 1."""
    r = _run(_cfg(wall_timeout=np.inf, core_mass_fraction=2e-6))
    m = np.asarray(r['mass_enclosed'])
    assert_finished(r)
    assert m[1] >= r['cmb_mass']


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_a_planet_of_core_only_passes_every_invariant():
    """core_mass_fraction 1.0: every node is core, with no mantle node."""
    r = _run(_cfg(wall_timeout=np.inf, core_mass_fraction=1.0))
    assert_finished(r)
    assert r['cmb_mass'] == pytest.approx(earth_mass, rel=1e-12)
    # passes only with a mass surplus: no node reaches cmb_mass on a deficit
    assert r['mass_enclosed'][-1] >= r['cmb_mass']


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
@pytest.mark.parametrize('n', [150, 2000])  # the PROTEUS default node count, and a fine grid
@pytest.mark.parametrize('factor', [2.0, 0.5])
def test_a_gravity_error_at_one_inner_node_against_the_bound(monkeypatch, n, factor):
    """A real solve; the gravity of one inner node moves to ``factor`` times the bound of that
    node off G M / r^2: twice the bound raises, half of it passes."""
    real = zs._report_table_bands

    def bands(result, *args):
        result = real(result, *args)
        g, r, m = (np.array(result[k], float) for k in ('gravity', 'radii', 'mass_enclosed'))
        i = n // 2
        bound = TOLERANCES['gravity'] * (RTOL + ATOL * (1 / m[i] + 1 / g[i]))
        g[i] = G * m[i] / r[i] ** 2 * (1 + factor * bound)
        result['gravity'] = g
        return result

    monkeypatch.setattr(zs, '_report_table_bands', bands)
    cfg = _cfg(
        wall_timeout=np.inf, num_layers=n, relative_tolerance=RTOL, absolute_tolerance=ATOL
    )
    if factor > 1:
        with pytest.raises(
            StructureInvariantError, match=f'breaks gravity: .* at node {n // 2}'
        ):
            _run(cfg)
    else:
        assert_finished(_run(cfg))


@pytest.mark.unit
def test_a_density_reference_of_none_raises():
    result, cfg = _sphere()
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match='breaks density_eos:'):
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: None)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.accept_solves_long
@pytest.mark.timeout(4800)
def test_a_chabrier_h2_mantle_passes_every_invariant():
    """The 3 % H2 mantle of input/grids/h2_mixing.toml with a PALEOS iron core."""
    from tests.test_spider_coupling_convergence import _has_paleos_data

    if not _has_paleos_data():
        pytest.skip('PALEOS tables not on disk')
    layers = {'core': 'PALEOS:iron', 'mantle': 'PALEOS:MgSiO3:0.97+Chabrier:H:0.03'}
    r = _run(_cfg(wall_timeout=np.inf, layer_eos_config=layers))
    assert_finished(r)
    assert r['density_from_eos']


@pytest.mark.unit
def test_the_tolerances_are_the_documented_values():
    assert TOLERANCES == {
        'padding': 0,
        'centre': 0,
        'positive': 0,
        'pressure_monotone': 0.0,
        'mass_monotone': 0.0,
        'cmb_mass': 1e-12,
        'core_mantle_mass': 1e-12,
        'cmb_node': 0,
        'core_mantle_node': 0,
        'gravity': 100.0,
        'density_eos': 1e-6,
        'core_cmb_node': 1e-10,
        'core_table_box': 0,
        'core_density_eos': 1e-6,
        'core_element_mass': 1e-10,
    }
    assert _RTOL_LAYER == 1e-12


@pytest.mark.unit
@pytest.mark.parametrize(
    'key, value', [('gravity', 0.0), ('mass_enclosed', 0.0), ('gravity', np.nan)]
)
def test_a_first_node_without_gravity_or_mass_does_not_turn_the_gravity_check_off(key, value):
    """A node with a gravity or a mass of 0 or NaN breaks the check at that node. (A NaN M_1
    breaks mass_monotone first.)"""
    result, cfg = _sphere()
    result[key][1] = value
    _raises(result, cfg, 'gravity')


@pytest.mark.unit
@pytest.mark.parametrize(
    'field, node, value, name',
    [
        ('temperature', 7, 0.0, 'positive'),
        ('temperature', 7, -5.0, 'positive'),
        ('temperature', 7, np.nan, 'positive'),
        ('temperature', 7, np.inf, 'positive'),
        ('density', 7, 0.0, 'positive'),
        ('density', 7, np.nan, 'positive'),
        ('density', 7, np.inf, 'positive'),
        ('pressure', 20, np.inf, 'padding'),
    ],
)
def test_an_edge_value_at_one_node_raises(field, node, value, name):
    result, cfg = _sphere()
    result[field] = np.array(result[field], float)
    result[field][node] = value
    _raises(result, cfg, name)


@pytest.mark.unit
def test_a_profile_with_pressure_only_at_the_centre_raises_positive():
    result, cfg = _sphere()
    result['pressure'][1:] = 0.0
    _raises(result, cfg, 'positive')


@pytest.mark.unit
def test_the_layer_of_a_node_on_each_boundary():
    cmb, top = 2.0e24, 4.0e24
    assert _layer(cmb * (1 - 5e-12), cmb, top, True) == 'core'
    assert _layer(cmb * (1 - 1e-12), cmb, top, True) == 'mantle'
    assert _layer(cmb, cmb, top, True) == 'mantle'
    assert _layer(top * (1 - 5e-12), cmb, top, True) == 'mantle'
    assert _layer(top * (1 - 1e-12), cmb, top, True) == 'ice_layer'
    assert _layer(top, cmb, top, False) == 'mantle'


@pytest.mark.unit
def test_main_checks_a_retry_with_its_own_integration_tolerances(monkeypatch):
    """The retry runs with rtol and atol tightened 10x; the check reads those."""
    retry = {**_canned('strict')[0], 'accept_mass_limit': 1e-3}
    calls = [_canned(None, False)[0], retry]
    monkeypatch.setattr(zs, '_solve', lambda *a, **k: calls.pop(0))
    seen = []
    monkeypatch.setattr(
        zs, 'check_accepted', lambda r, c, rtol, atol, *a, **k: seen.append((rtol, atol))
    )
    cfg = _cfg(
        planet_mass=_sphere()[1]['planet_mass'],
        relative_tolerance=1e-9,
        absolute_tolerance=1e-10,
    )
    r = _run(cfg)
    assert seen == [(pytest.approx(1e-10, rel=1e-12), pytest.approx(1e-11, rel=1e-12))]
    assert r['integration_tolerances'] == seen[0]


@pytest.mark.unit
def test_the_density_check_gives_the_volatile_profile_only_to_the_mantle(monkeypatch):
    """One batch call per layer of a 3-layer planet; only the mantle call gets the profile."""
    result, cfg = _sphere(mmf=0.5)
    result['accept_mass_limit'] = 1e-3
    layers = {'core': 'Analytic:iron', 'mantle': 'Analytic:MgSiO3', 'ice_layer': 'Analytic:H2O'}
    mixes, seen, vp = parse_all_layer_mixtures(layers), {}, object()

    def batch(P, T, mix, *args, volatile_profile=None, **kwargs):
        seen[next(name for name, x in mixes.items() if x is mix)] = volatile_profile
        return np.full(len(P), RHO)

    monkeypatch.setattr(zs, 'calculate_mixed_density_batch', batch)
    run = {'relative_tolerance': RTOL, 'absolute_tolerance': ATOL}
    zs._check_accepted(result, run, {**cfg, 'layer_eos_config': layers}, {}, None, mixes, vp)
    assert seen == {'core': None, 'mantle': vp, 'ice_layer': None}


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_a_max_iter_accept_returns_the_pass_it_tested(monkeypatch):
    """Two passes at 1.25 % and 10.1 % mass error (mass and gravity scaled together, so the
    gravity invariant holds): max_iter accepts on the best pass and returns that pass."""
    radius, real_tp, real = [], zs.calculate_temperature_profile, zs.solve_structure
    errors = (0.0125, 0.101)

    def tp(radii, *args, **kwargs):
        radius.append(radii[-1])
        return real_tp(radii, *args, **kwargs)

    def solve(*args, **kwargs):
        m, g, P = real(*args, **kwargs)
        f = earth_mass * (1 + errors[min(len(radius), 2) - 1]) / m[-1]
        return m * f, g * f, P

    monkeypatch.setattr(zs, 'calculate_temperature_profile', tp)
    monkeypatch.setattr(zs, 'solve_structure', solve)
    r = _run(_cfg(wall_timeout=np.inf, max_iterations_outer=2))
    assert r['converged'] and r['accepted_on'] == 'max_iter' and len(radius) == 2
    assert r['radii'][-1] == pytest.approx(radius[0], rel=1e-12)
    assert r['mass_error_at_accept'] == pytest.approx(0.0125, rel=1e-9)
    assert r['mass_error_at_accept'] == pytest.approx(r['best_mass_error'], rel=1e-12)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_a_1_percent_gravity_error_is_caught_on_a_fine_grid(monkeypatch):
    """2000 nodes at the default tolerances (rtol 1e-5, atol 1e-6): a 1 % gravity error at a
    node near the surface raises."""
    real = zs._report_table_bands

    def bands(result, *args):
        result = real(result, *args)
        result['gravity'] = np.array(result['gravity'], float)
        result['gravity'][1990] *= 1.01
        return result

    monkeypatch.setattr(zs, '_report_table_bands', bands)
    cfg = _cfg(
        wall_timeout=np.inf, num_layers=2000, relative_tolerance=1e-5, absolute_tolerance=1e-6
    )
    with pytest.raises(StructureInvariantError, match='breaks gravity: .* at node 1990'):
        _run(cfg)


@pytest.mark.unit
@pytest.mark.parametrize(
    'rtol, atol', [(1e-9, 1e-10), (1e-5, 1e-6), (1e-9, 1e-30), (1e-30, 1e-10)]
)
@pytest.mark.parametrize('node', [2, N // 2, N - 2])
@pytest.mark.parametrize('factor, raises', [(1.05, True), (0.95, False)])
def test_the_gravity_tolerance_of_each_node(rtol, atol, node, factor, raises):
    """The tolerance at node i is 100 (rtol + atol (1/M_i + 1/g_i))."""
    result, cfg = _sphere()
    m, g = result['mass_enclosed'], result['gravity']
    g[node] *= 1 + factor * 100.0 * (rtol + atol * (1 / m[node] + 1 / g[node]))
    result['accept_mass_limit'] = 1e-3
    run = lambda: check_accepted(result, cfg, rtol, atol, lambda P, T, layer: RHO)  # noqa: E731
    if raises:
        with pytest.raises(StructureInvariantError, match=f'breaks gravity: .* at node {node}'):
            run()
    else:
        run()


@pytest.mark.unit
@pytest.mark.parametrize('name', ['cmb_mass', 'core_mantle_mass', 'density_eos'])
@pytest.mark.parametrize('factor, raises', [(1.05, True), (0.95, False)])
def test_each_tolerance_5_percent_above_and_below_its_value(name, factor, raises):
    result, cfg = _sphere(mmf=0.5)
    tol = {'cmb_mass': 1e-12, 'core_mantle_mass': 1e-12, 'density_eos': 1e-6}[name]
    if name == 'density_eos':
        result['density'][N // 2] *= 1 + factor * tol
    else:
        result[name] *= 1 + factor * tol
    if raises:
        _raises(result, cfg, name)
    else:
        _check(result, cfg)


@pytest.mark.unit
@pytest.mark.parametrize('which', ['rtol', 'atol'])
@pytest.mark.parametrize('value', [0.0, -1e-9, np.nan, np.inf, None, True, '1e-9'])
def test_an_invalid_integration_tolerance_raises(which, value):
    result, cfg = _sphere()
    result['accept_mass_limit'] = 1e-3
    tols = {'rtol': RTOL, 'atol': ATOL, which: value}
    with pytest.raises(StructureInvariantError, match='integration tolerances'):
        check_accepted(result, cfg, tols['rtol'], tols['atol'], lambda P, T, layer: RHO)


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(
    rtol=st.floats(1e-12, 1e-3),
    atol=st.floats(1e-14, 1e-3),
    node=st.integers(1, N - 2),
    raises=st.booleans(),
)
def test_the_per_node_gravity_bound_over_the_tolerance_domain(rtol, atol, node, raises):
    """Twice the bound of a node raises at that node, half of it passes."""
    result, cfg = _sphere()
    m, g = result['mass_enclosed'], result['gravity']
    g[node] *= 1 + (2.0 if raises else 0.5) * 100.0 * (
        rtol + atol * (1 / m[node] + 1 / g[node])
    )
    result['accept_mass_limit'] = 1e-3
    expect = pytest.raises(StructureInvariantError, match=f'breaks gravity: .* at node {node}')
    with expect if raises else nullcontext():
        check_accepted(result, cfg, rtol, atol, lambda P, T, layer: RHO)


@pytest.mark.unit
def test_the_gravity_check_reports_the_node_with_the_largest_ratio():
    """A deviation of 0.9 times the loose bound of an inner node and of 2 times the tight bound
    of an outer node: the outer node breaks the check, though its deviation is smaller."""
    result, cfg = _sphere()
    m, g = result['mass_enclosed'], result['gravity']
    rtol, atol = 1e-9, 1e-8
    bound = lambda i: 100.0 * (rtol + atol * (1 / m[i] + 1 / g[i]))  # noqa: E731
    assert 0.9 * bound(2) > 2 * bound(N - 2)
    g[2] *= 1 + 0.9 * bound(2)
    g[N - 2] *= 1 + 2 * bound(N - 2)
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match=f'breaks gravity: .* at node {N - 2}'):
        check_accepted(result, cfg, rtol, atol, lambda P, T, layer: RHO)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.accept_solves_long
@pytest.mark.timeout(4800)
def test_a_relative_tolerance_below_the_floor_of_the_integrator_passes():
    """scipy raises an rtol below 100 eps to 100 eps; the check uses the rtol the integration
    ran with."""
    cfg = _cfg(
        wall_timeout=np.inf, relative_tolerance=1e-15, absolute_tolerance=1e-20, num_layers=150
    )
    assert_finished(_run(cfg))


@pytest.mark.unit
def test_the_mass_closure_uses_the_form_of_the_accept_test():
    """|M - M_p| / M_p is just below 1e-3 here while |M / M_p - 1| rounds above it: a result
    that the accept test takes at 1e-3 must pass the closure at 1e-3."""
    M, Mp = 2.9831139e25, 2.9861e25
    assert abs(M - Mp) / Mp < 1e-3 < abs(M / Mp - 1)
    result, cfg = _sphere()
    f = M / result['mass_enclosed'][-1]
    result['mass_enclosed'] = result['mass_enclosed'] * f
    result['gravity'] = result['gravity'] * f
    result['mass_enclosed'][-1] = M  # the padded node: m and g scaled by one factor
    cfg['planet_mass'] = Mp
    result['cmb_mass'] = result['core_mantle_mass'] = CMF * Mp
    _check(result, cfg, 1e-3)


@pytest.mark.unit
def test_the_layer_rule_is_that_of_the_structure_model():
    from zalmoxis.structure_model import get_layer_mixture

    cmb, top = 2.0e24, 4.0e24
    mixes = {'core': 'core', 'mantle': 'mantle', 'ice_layer': 'ice_layer'}
    for x in (cmb, top):
        for m in x * (1 + np.array([-1e-11, -5e-12, -1e-12, -5e-13, 0.0, 1e-12])):
            for ice in (True, False):
                layers = mixes if ice else {k: v for k, v in mixes.items() if k != 'ice_layer'}
                assert _layer(m, cmb, top, ice) == get_layer_mixture(m, cmb, top, layers), (
                    m,
                    ice,
                )


@pytest.mark.unit
@pytest.mark.parametrize('node', [1, N // 2, N - 2])
def test_a_gravity_near_zero_breaks_the_check(node):
    """The atol term uses G M_i / r_i^2, not the gravity under test, so a gravity scaled
    down by 1e-6 does not widen its own tolerance."""
    result, cfg = _sphere()
    result['gravity'][node] *= 1e-6
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match=f'breaks gravity: .* at node {node}'):
        check_accepted(result, cfg, 1e-5, 1e-6, lambda P, T, layer: RHO)


def _malformed_arrays(result):
    result['pressure'] = result['pressure'].reshape(5, 10)


def _short_radii(result):
    result['radii'] = result['radii'][:-1]


def _one_node(result):
    for key in ('radii', 'mass_enclosed', 'gravity', 'pressure', 'density', 'temperature'):
        result[key] = result[key][:1]


def _vector_cmb(result):
    result['cmb_mass'] = np.array([result['cmb_mass']] * 2)


def _string_cmb(result):
    result['cmb_mass'] = str(result['cmb_mass'])


def _bool_core_mantle(result):
    result['core_mantle_mass'] = True


def _text_pressure(result):
    result['pressure'] = ['abc'] * N


@pytest.mark.unit
@pytest.mark.parametrize(
    'edit',
    [
        _malformed_arrays,
        _short_radii,
        _one_node,
        _vector_cmb,
        _string_cmb,
        _bool_core_mantle,
        _text_pressure,
    ],
)
def test_a_malformed_result_raises_the_invariant_error(edit):
    """A ValueError, IndexError or TypeError would be caught and rolled back by the caller."""
    result, cfg = _sphere()
    edit(result)
    with pytest.raises(StructureInvariantError, match='malformed'):
        _check(result, cfg)


def _broken(P, T, layer):
    raise ValueError('table lookup failed')


@pytest.mark.unit
def test_a_failing_density_lookup_breaks_density_eos_with_its_error_and_label():
    result, cfg = _sphere()
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match='breaks density_eos:') as info:
        check_accepted(result, cfg, RTOL, ATOL, _broken)
    msg = str(info.value)
    assert 'density lookup of the core layer failed: ValueError: table lookup failed' in msg
    assert "accepted_on='strict'" in msg
    assert isinstance(info.value.__cause__, ValueError)


@pytest.mark.unit
def test_a_failing_density_lookup_does_not_hide_an_earlier_invariant():
    """A NaN temperature breaks positive, which comes first, even when the lookup fails."""
    result, cfg = _sphere()
    result['temperature'][3] = np.nan
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match='breaks positive:'):
        check_accepted(result, cfg, RTOL, ATOL, _broken)


@pytest.mark.unit
@pytest.mark.parametrize('value', [-1.0, np.nan])
def test_a_padding_node_without_zero_pressure_raises(value):
    result, cfg = _sphere()
    result['pressure'][-1] = value
    _raises(result, cfg, 'padding')


def _padded(n_pad):
    """The sphere cut at node N - 1 - n_pad and padded as the solver pads a surface stop: zero
    pressure, the mass at the stop, the gravity of that mass at each node's radius and the
    density of the EOS at the target surface pressure."""
    result, cfg = _sphere()
    k = N - 1 - n_pad
    result['pressure'][k:] = 0.0
    result['mass_enclosed'][k:] = result['mass_enclosed'][k]
    result['gravity'][k:] = G * result['mass_enclosed'][k] / result['radii'][k:] ** 2
    cfg['planet_mass'] = result['mass_enclosed'][-1]
    result['cmb_mass'] = result['core_mantle_mass'] = CMF * cfg['planet_mass']
    return result, cfg


@pytest.mark.unit
def test_a_padding_of_constant_mass_and_the_gravity_of_that_mass_passes():
    _check(*_padded(3))


@pytest.mark.unit
def test_a_padding_where_the_mass_changes_raises():
    result, cfg = _padded(3)
    result['mass_enclosed'][-1] *= 1.001
    cfg['planet_mass'] = result['mass_enclosed'][-1]
    result['cmb_mass'] = result['core_mantle_mass'] = CMF * cfg['planet_mass']
    _raises(result, cfg, 'padding')


@pytest.mark.unit
def test_a_mass_that_falls_at_the_first_padding_node_raises():
    result, cfg = _sphere()
    result['mass_enclosed'][-1] = 0.99 * result['mass_enclosed'][-2]
    result['gravity'][-1] = G * result['mass_enclosed'][-1] / result['radii'][-1] ** 2
    cfg['planet_mass'] = result['mass_enclosed'][-1]
    result['cmb_mass'] = result['core_mantle_mass'] = CMF * cfg['planet_mass']
    _raises(result, cfg, 'mass_monotone')


@pytest.mark.unit
@pytest.mark.parametrize('key', ['radii', 'mass_enclosed', 'gravity'])
def test_a_centre_node_off_zero_raises(key):
    result, cfg = _sphere()
    result[key][0] = 1.0
    _raises(result, cfg, 'centre')


@pytest.mark.unit
@pytest.mark.parametrize('value, raises', [(0.0, False), (1e-30, True)])
def test_a_layer_mass_at_a_zero_fraction_must_be_zero(value, raises):
    result, cfg = _sphere()
    cfg['core_mass_fraction'] = 0.0
    result['cmb_mass'] = value
    result['core_mantle_mass'] = 0.0
    with (
        pytest.raises(StructureInvariantError, match='breaks cmb_mass:')
        if raises
        else nullcontext()
    ):
        _check(result, cfg)


def _message(result, cfg, limit=1e-3):
    with pytest.raises(StructureInvariantError) as info:
        _check(result, cfg, limit)
    return str(info.value)


@pytest.mark.unit
def test_a_scalar_invariant_names_its_value_and_the_expected_value_without_a_node():
    result, cfg = _sphere()
    result['cmb_mass'] *= 1 + 1e-9
    msg = _message(result, cfg)
    assert f'cmb_mass {result["cmb_mass"]:.13e}' in msg
    assert f'expected {CMF * cfg["planet_mass"]:.13e}' in msg
    assert 'tolerance 1.000e-12' in msg and 'node' not in msg


@pytest.mark.unit
def test_mass_closure_names_the_mass_the_target_and_the_limit_in_3_digits():
    result, cfg = _sphere_off(0.05)
    msg = _message(result, cfg, limit=0.0399)
    assert f'{result["mass_enclosed"][-1]:.6e}' in msg and f'{cfg["planet_mass"]:.6e}' in msg
    assert 'tolerance 3.990e-02' in msg and 'node' not in msg


@pytest.mark.unit
def test_gravity_names_the_value_and_g_m_over_r2_at_its_node():
    result, cfg = _sphere()
    result['gravity'][N // 2] *= 1 + 1e-5
    m, r = result['mass_enclosed'][N // 2], result['radii'][N // 2]
    msg = _message(result, cfg)
    assert f'at node {N // 2}' in msg and f'gravity {result["gravity"][N // 2]:.6e}' in msg
    assert f'expected {G * m / r**2:.6e}' in msg


@pytest.mark.unit
def test_padding_names_a_node_inside_the_profile():
    result, cfg = _sphere()
    result['pressure'][N - 3] = 0.0
    msg = _message(result, cfg)
    assert f'at node {N - 2}' in msg and 'pressure' in msg


@pytest.mark.unit
def test_cmb_node_names_cmb_mass_and_the_largest_enclosed_mass():
    result, cfg = _sphere()
    _no_node_at_cmb(result, cfg)
    msg = _message(result, cfg, limit=0.03)
    assert f'cmb_mass {result["cmb_mass"]:.6e}' in msg and 'at node' not in msg
    assert f'largest mass_enclosed {result["mass_enclosed"].max():.6e}' in msg


def _paleos_eos_cfg(**kwargs):
    """PALEOS iron core and unified PALEOS MgSiO3 mantle on a linear 3000 to 6000 K profile."""
    from tests.test_spider_coupling_convergence import _has_paleos_data

    if not _has_paleos_data():
        pytest.skip('PALEOS tables not on disk')
    base = dict(
        wall_timeout=np.inf,
        layer_eos_config={'core': 'PALEOS:iron', 'mantle': 'PALEOS:MgSiO3'},
        temperature_mode='linear',
        num_layers=100,
    )
    return _cfg(**{**base, **kwargs})


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.parametrize(
    'kwargs',
    [
        pytest.param({'mushy_zone_factor': 0.8}, id='mushy_zone_factor', marks=_LONG),
        pytest.param(
            {
                'mushy_zone_factors': {
                    'PALEOS:iron': 1.0,
                    'PALEOS:MgSiO3': 0.8,
                    'PALEOS:H2O': 1.0,
                }
            },
            id='mushy_zone_factors',
            marks=pytest.mark.timeout(2400),
        ),
        pytest.param(
            {
                'layer_eos_config': {
                    'core': 'PALEOS:iron',
                    'mantle': 'PALEOS:MgSiO3:0.97+Chabrier:H:0.03',
                },
                'binodal_T_scale': 500.0,
            },
            id='binodal_T_scale',
            marks=_LONG,
        ),
    ],
)
def test_the_density_reference_takes_the_eos_parameters_of_the_solve(kwargs):
    """The reference density is the EOS of the solve with its parameters; a reference at the
    default parameters breaks density_eos on these planets."""
    r = _run(_paleos_eos_cfg(**kwargs))
    assert_finished(r)
    assert r['density_from_eos']


def _spy_checks(monkeypatch):
    """Record the ``ice`` argument of every check that main runs."""
    seen, real = [], zs.check_accepted

    def spy(result, cfg, rtol, atol, density_at=None, ice=False, box_at=None):
        seen.append(ice)
        return real(result, cfg, rtol, atol, density_at, ice, box_at)

    monkeypatch.setattr(zs, 'check_accepted', spy)
    return seen


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.accept_solves_long
@pytest.mark.timeout(4800)
def test_an_ice_planet_passes_the_check_with_its_mantle_top_node(monkeypatch):
    """A real 3-layer solve (PALEOS iron, MgSiO3, H2O): main checks it with the ice layer, and
    a node reaches core_mantle_mass, the mantle top that PROTEUS reads."""
    seen = _spy_checks(monkeypatch)
    layers = {'core': 'PALEOS:iron', 'mantle': 'PALEOS:MgSiO3', 'ice_layer': 'PALEOS:H2O'}
    r = _run(
        _paleos_eos_cfg(
            layer_eos_config=layers, core_mass_fraction=0.3, mantle_mass_fraction=0.4
        )
    )
    assert_finished(r)
    assert r['density_from_eos'] and seen and all(seen)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_a_jax_solve_through_main_runs_the_kernel_and_the_check(monkeypatch):
    """A real solve with use_jax runs the JAX kernel and main checks its accepted result."""
    import zalmoxis.jax_eos.wrapper as jw

    ran, real = [], jw.solve_structure_via_jax

    def kernel(*args, **kwargs):
        out = real(*args, **kwargs)
        ran.append(1)
        return out

    monkeypatch.setattr(jw, 'solve_structure_via_jax', kernel)
    seen = _spy_checks(monkeypatch)
    r = _run(_paleos_eos_cfg(outer_solver='picard', use_jax=True, relative_tolerance=1e-8))
    assert_finished(r)
    assert r['density_from_eos']
    assert ran and seen == [False]
    assert not zs._interpolation_cache.get('_jax_fell_back')


@pytest.mark.unit
@pytest.mark.parametrize('ice', [False, True])
def test_the_layer_nodes_use_the_exact_comparison_of_the_caller(ice):
    """PROTEUS takes argmax(m >= mass) with no tolerance: a last node 5e-13 below the layer
    mass reaches no node there, so the check stops."""
    result, cfg = _sphere(mmf=0.6 if ice else 0.0)
    cmf = 0.4 if ice else 1.0
    cfg['core_mass_fraction'], cfg['mantle_mass_fraction'] = cmf, 1.0 - cmf
    cfg['planet_mass'] = result['core_mantle_mass'] = result['mass_enclosed'][-1] * (1 + 5e-13)
    result['cmb_mass'] = cmf * cfg['planet_mass']
    result['accept_mass_limit'] = 1e-3
    name = 'core_mantle_node' if ice else 'cmb_node'
    with pytest.raises(StructureInvariantError, match=f'breaks {name}:'):
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: RHO, ice=ice)


@pytest.mark.unit
@pytest.mark.filterwarnings('error')
def test_the_gravity_message_of_a_node_at_radius_zero_gives_no_warning():
    """G m / r^2 for the message is computed with the arithmetic warnings off."""
    result, cfg = _sphere()
    result['radii'][3] = 0.0
    assert 'breaks gravity:' in _message(result, cfg)


@pytest.mark.smoke
@pytest.mark.accept_solves
@pytest.mark.timeout(2400)
def test_the_gravity_margin_of_the_paleos_adiabat_fixture():
    """Check the peak gravity residual on a PALEOS v2 adiabat with a Seager iron core.

    At half an Earth mass the peak must exceed 10 local integration tolerances to exercise the gravity
    check and stay below half its limit of 100.
    """
    from tests._paleos_helpers import _paleos_data_available, _run_paleos

    if not _paleos_data_available():
        pytest.skip('PALEOS data files not found')
    mass = 0.5
    r = _run_paleos(mass, temperature_mode='adiabatic')
    assert r['converged'] and r['accepted_on'] == 'strict'
    rtol, atol = r['integration_tolerances']  # those of a retry, if there was one
    cfg = dict(planet_mass=mass * earth_mass, core_mass_fraction=0.325, mantle_mass_fraction=0)
    dev, _, tol = deviations(r, cfg, r['accept_mass_limit'], rtol, atol)['gravity']
    ratio = dev / (tol / TOLERANCES['gravity'])
    assert 10.0 < ratio < 50.0


@pytest.mark.unit
@pytest.mark.parametrize(
    'value, real',
    [
        pytest.param(int(1.96e24), True, id='python_int_above_int64'),
        pytest.param(np.float32(1.96e24), True, id='float32'),
        pytest.param(np.int64(7), True, id='int64'),
        pytest.param(np.asarray(1.96e24), True, id='zero_d_array'),
        pytest.param(1.96e24, True, id='float'),
        pytest.param(True, False, id='bool'),
        pytest.param(np.bool_(True), False, id='numpy_bool'),
        pytest.param('1.96e24', False, id='string'),
        pytest.param(np.array([1.0, 2.0]), False, id='vector'),
        pytest.param(1 + 2j, False, id='complex'),
        pytest.param(10**400, False, id='int_beyond_float'),
    ],
)
def test_a_layer_mass_is_one_real_number_of_any_numeric_type(value, real):
    assert _real_scalar(value) is real


@pytest.mark.unit
def test_a_layer_mass_beyond_the_float_range_is_malformed():
    """A Python int that no float holds is a malformed result, not an OverflowError."""
    result, cfg = _sphere()
    result['cmb_mass'] = 10**400
    with pytest.raises(StructureInvariantError, match='malformed'):
        _check(result, cfg)


@pytest.mark.unit
def test_an_invariant_error_keeps_the_context_it_was_raised_in():
    """A broken invariant without a cause of its own leaves the handled exception as context."""
    result, cfg = _sphere()
    result['gravity'][N // 2] *= 1.01
    try:
        raise KeyError('outer')
    except KeyError:
        with pytest.raises(StructureInvariantError) as info:
            _check(result, cfg)
    assert isinstance(info.value.__context__, KeyError)
    assert info.value.__suppress_context__ is False and info.value.__cause__ is None


@pytest.mark.unit
def test_the_integration_tolerances_are_those_after_the_rk45_floor(monkeypatch):
    """A relative tolerance below 100 eps is checked, and recorded, at the floor of RK45."""
    monkeypatch.setattr(
        zs, '_solve', lambda *a, **k: {**_canned('strict')[0], 'accept_mass_limit': 1e-3}
    )
    monkeypatch.setattr(zs, 'check_accepted', lambda *a, **k: None)
    r = _run(_cfg(planet_mass=_sphere()[1]['planet_mass'], relative_tolerance=1e-20))
    assert r['integration_tolerances'] == (100 * np.finfo(float).eps, 1e-10)


@pytest.mark.unit
def test_an_unconverged_result_has_no_integration_tolerances(monkeypatch):
    """The check, and the record of its tolerances, run only on a converged result."""
    calls = [_canned(None, False)[0], _canned(None, False)[0]]
    monkeypatch.setattr(zs, '_solve', lambda *a, **k: calls.pop(0))
    r = _run(_cfg(planet_mass=_sphere()[1]['planet_mass']))
    assert not r['converged'] and 'integration_tolerances' not in r


def _newton_main(monkeypatch, result, cfg, melt):
    """Run main with outer_solver='newton' on a stubbed Newton result; the batch density
    lookup returns RHO and records its arguments."""
    calls = []

    def batch(P, T, *args, volatile_profile=None):
        calls.append(args)
        return np.full(np.shape(P), RHO)

    monkeypatch.setattr(zs, '_solve_newton_outer', lambda *a, **k: result)
    monkeypatch.setattr(zs, '_report_table_bands', lambda r, *a: r)
    monkeypatch.setattr(zs, 'calculate_mixed_density_batch', batch)
    config = {
        **cfg,
        'outer_solver': 'newton',
        'layer_eos_config': {'core': 'PALEOS:iron', 'mantle': 'PALEOS:MgSiO3'},
        'temperature_mode': 'isothermal',
        'surface_temperature': 3000.0,
        'num_layers': N,
        'relative_tolerance': RTOL,
        'absolute_tolerance': ATOL,
        'mushy_zone_factor': 0.8,
    }
    result['accepted_on'], result['accept_mass_limit'] = 'newton_tol', 1e-4
    return zs.main(config, {}, melt, '/tmp'), calls, config


@pytest.mark.unit
def test_main_checks_the_newton_result():
    """A Newton result that breaks an invariant raises at the Newton exit of main."""
    mp = pytest.MonkeyPatch()
    result, cfg = _sphere()
    BREAKS['mass_monotone'](result, cfg)
    try:
        with pytest.raises(StructureInvariantError, match='breaks mass_monotone:'):
            _newton_main(mp, result, cfg, None)
    finally:
        mp.undo()


@pytest.mark.unit
def test_the_newton_check_reads_the_melt_curves_and_eos_parameters_of_the_solve(monkeypatch):
    """The density reference of the Newton check gets the melting curves and the EOS
    parameters of the solve, not None or the defaults."""
    solidus, liquidus = (lambda P: 2000.0), (lambda P: 2500.0)
    result, cfg = _sphere()
    out, calls, config = _newton_main(monkeypatch, result, cfg, (solidus, liquidus))
    assert out['converged'] and calls
    for args in calls:
        assert args[2:4] == (solidus, liquidus)
        assert args[5:] == zs._eos_params(config)
    assert zs._eos_params(config) != zs._eos_params({})


@pytest.mark.unit
@pytest.mark.parametrize(
    'error', [ValueError, KeyError, TypeError, ZeroDivisionError, RuntimeError]
)
def test_any_error_of_the_density_lookup_breaks_density_eos(error):
    """Every exception of the lookup becomes the density_eos break with that cause."""

    def lookup(P, T, layer):
        raise error('lookup failed')

    result, cfg = _sphere()
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(Exception) as info:
        check_accepted(result, cfg, RTOL, ATOL, lookup)
    assert type(info.value) is StructureInvariantError
    assert 'breaks density_eos:' in str(info.value)
    assert type(info.value.__cause__) is error


@pytest.mark.unit
def test_without_a_density_lookup_density_eos_is_not_checked():
    """density_at None skips the density check: a density 1 % off the EOS passes."""
    result, cfg = _sphere()
    result['density'] = np.array(result['density']) * 1.01
    assert 'density_eos' not in deviations(result, cfg, 1e-3, RTOL, ATOL, None)
    result['accept_mass_limit'] = 1e-3
    check_accepted(result, cfg, RTOL, ATOL, None)


@pytest.mark.unit
@pytest.mark.parametrize(
    'key',
    ['radii', 'mass_enclosed', 'gravity', 'pressure', 'density', 'temperature']
    + ['cmb_mass', 'core_mantle_mass'],
)
def test_a_result_without_a_profile_array_or_layer_mass_names_it(key):
    result, cfg = _sphere()
    del result[key]
    with pytest.raises(Exception) as info:
        _check(result, cfg)
    assert type(info.value) is StructureInvariantError
    assert f'has no {key}' in str(info.value)


@pytest.mark.unit
@pytest.mark.parametrize('value', [0.0, -1.0, np.nan, np.inf])
def test_a_padded_node_without_a_finite_positive_density_raises_positive(value):
    result, cfg = _padded(3)
    result['density'][-1] = value
    _raises(result, cfg, 'positive')


@pytest.mark.unit
@pytest.mark.parametrize('lookup, raises', [(P_T, False), (0.0, True)])
def test_density_eos_reads_a_padded_node_at_the_target_surface_pressure(lookup, raises):
    """The reference depends on P, so a padded density from a lookup at P = 0 breaks it."""
    result, cfg = _padded(3)
    k = N - 4

    def rho(P):
        return RHO * (1.0 + np.asarray(P, float) / 1e7)

    result['density'] = rho(np.where(np.arange(N) < k, result['pressure'], lookup))
    result['accept_mass_limit'] = 1e-3
    with (
        pytest.raises(StructureInvariantError, match='breaks density_eos:')
        if raises
        else nullcontext()
    ):
        check_accepted(result, cfg, RTOL, ATOL, lambda P, T, layer: rho(P))


@pytest.mark.unit
def test_a_padded_node_with_the_gravity_at_the_stop_raises_padding():
    """A padded node must carry G m / r^2 of the stop mass, not the gravity at the stop."""
    result, cfg = _padded(3)
    k = N - 4
    result['gravity'][k:] = result['gravity'][k]
    with pytest.raises(
        StructureInvariantError, match=r'breaks padding:.*expected 0, the mass of node'
    ):
        _check(result, cfg)


@pytest.mark.unit
def test_a_padded_node_with_the_gravity_at_a_stop_3_km_below_raises_padding_at_rtol_1e5():
    """At the Picard tolerance the gravity check allows about 1e-3, so padding itself holds
    the padded gravity to G m_stop / r^2: the fill with the gravity at a stop 3 km below R
    breaks it."""
    result, cfg = _sphere()
    r_s = result['radii'][-1] - 3.0e3
    m_s = 4 / 3 * np.pi * RHO * r_s**3
    result['mass_enclosed'][-1] = m_s
    result['gravity'][-1] = G * m_s / r_s**2
    cfg['planet_mass'] = m_s
    result['cmb_mass'] = result['core_mantle_mass'] = CMF * m_s
    result['accept_mass_limit'] = 1e-3
    with pytest.raises(StructureInvariantError, match='breaks padding:'):
        check_accepted(result, cfg, 1e-5, 1e-6, lambda P, T, layer: RHO)


@pytest.mark.unit
def test_a_padded_gravity_1e9_off_g_r2_equal_g_m_raises_padding():
    """padding holds a padded node to g r^2 = G m_stop within rounding, not within a loose
    bound: a relative error of 1e-9 breaks it."""
    result, cfg = _padded(3)
    result['gravity'][-1] *= 1.0 + 1e-9
    _raises(result, cfg, 'padding')
