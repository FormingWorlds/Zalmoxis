"""Shared test fixtures for the Zalmoxis test suite.

Provides session-scoped fixtures for common resources:
- ZALMOXIS_ROOT validation and access (lazy, skips for pure-math unit tests)
- Cached planetary structure solver to avoid redundant runs

References:
    - docs/test_infrastructure.md
    - docs/test_categorization.md
"""

from __future__ import annotations

import pytest

from tests import _paleos_mock

# Install the in-process ``paleos`` mock at conftest collection time, before
# ``tests/test_paleos_api.py`` (or anything else) imports
# ``zalmoxis.eos.paleos_api``. The mock is a no-op when the real PALEOS
# package is importable; on CI runners where it is not, the mock injects
# the minimum surface the producer exercises so the 60+ tests in
# ``test_paleos_api.py`` run on every push instead of being skipped.
_paleos_mock.install_if_missing()


def pytest_sessionstart(session):
    """Build the matplotlib font cache before the first plotting test and its time limit."""
    from matplotlib import font_manager  # noqa: F401


_worker_died = pytest.StashKey[bool]()


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Record in this run that a pytest-xdist worker process died."""
    if error:
        node.config.stash[_worker_died] = True


def pytest_sessionfinish(session, exitstatus):
    """Fail a run with a dead worker: after a crash during collection, xdist reports success or
    an empty test selection."""
    passed_or_empty = (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED)
    if _worker_died in session.config.stash and exitstatus in passed_or_empty:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def _fresh_paleos_key(monkeypatch):
    """Each test starts as a new process: no PALEOS code key is recorded yet."""
    monkeypatch.setattr('zalmoxis.eos.paleos_api._KEY_AT_IMPORT', {})


@pytest.fixture(autouse=True)
def _default_brg_entropy(monkeypatch):
    """After each test the bridgmanite entropy is the one that was selected before it."""
    from zalmoxis.eos import paleos_overlay

    monkeypatch.setattr(paleos_overlay, '_selected', paleos_overlay._selected)


@pytest.fixture(autouse=True)
def _default_melt_heat(monkeypatch):
    """After each test the MgSiO3 melt is the one that was selected before it."""
    from zalmoxis.eos import melt_overlay

    monkeypatch.setattr(melt_overlay, '_selected', melt_overlay._selected)


@pytest.fixture(autouse=True)
def _default_mantle_melting_curve(monkeypatch):
    """After each test the mantle liquidus is the one that was selected before it."""
    from zalmoxis.eos import mantle_melting_curve

    monkeypatch.setattr(mantle_melting_curve, '_selected', mantle_melting_curve._selected)


@pytest.fixture(autouse=True)
def _default_mantle_melt_water(monkeypatch):
    """After each test the water in the melt is the one that was selected before it."""
    from zalmoxis.eos import mantle_melt_water

    monkeypatch.setattr(mantle_melt_water, '_selected', mantle_melt_water._selected)


@pytest.fixture(scope='session')
def zalmoxis_root():
    """Root directory of the Zalmoxis repository.

    Resolved lazily via get_zalmoxis_root(). Skips the test session
    if the root cannot be determined (ZALMOXIS_ROOT not set and
    auto-detection fails).
    """
    from zalmoxis import get_zalmoxis_root

    try:
        return get_zalmoxis_root()
    except RuntimeError:
        pytest.skip('ZALMOXIS_ROOT not set and auto-detection failed')


@pytest.fixture(scope='session')
def cached_solver():
    """Session-scoped cached solver runner.

    Wraps run_zalmoxis_rocky_water so that identical parameter combinations
    reuse the same output files instead of re-running the full solver.

    Returns
    -------
    callable
        Same signature as run_zalmoxis_rocky_water, with transparent caching.
    """
    from tools.setup.setup_tests import run_zalmoxis_rocky_water

    _cache = {}

    def _run(mass, config_type, cmf, immf, layer_eos_override=None):
        eos_key = tuple(sorted(layer_eos_override.items())) if layer_eos_override else None
        key = (mass, config_type, cmf, immf, eos_key)
        if key not in _cache:
            _cache[key] = run_zalmoxis_rocky_water(
                mass, config_type, cmf, immf, layer_eos_override
            )
        return _cache[key]

    return _run
