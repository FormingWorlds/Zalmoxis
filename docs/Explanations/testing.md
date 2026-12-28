# Testing suite

[![codecov](https://img.shields.io/codecov/c/github/FormingWorlds/Zalmoxis?label=coverage&logo=codecov)](https://app.codecov.io/gh/FormingWorlds/Zalmoxis)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/Zalmoxis/CI.yml?branch=main&label=Unit%20Tests)](https://github.com/FormingWorlds/Zalmoxis/actions/workflows/CI.yml)
[![Integration Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/Zalmoxis/nightly.yml?branch=main&label=Integration%20Tests)](https://github.com/FormingWorlds/Zalmoxis/actions/workflows/nightly.yml)
[![tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/FormingWorlds/Zalmoxis/badges/tests-total.json)](https://proteus-framework.org/testing)
[![unit tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/FormingWorlds/Zalmoxis/badges/tests-unit.json)](https://proteus-framework.org/testing)
[![integration tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/FormingWorlds/Zalmoxis/badges/tests-integration.json)](https://proteus-framework.org/testing)


This page is about *running* the existing test suite. For guidance on *writing*
new tests see [How to build tests](../How-to/build_tests.md).

Tests verify that the code does what was written; physical correctness is
judged by data, not by tests. A test passing tells the developer that the
implementation matches the design intent (the Picard loop converges, the
binodal sigmoid is symmetric, the helpfile schema has the expected columns);
it does not tell anyone that the planet model is right. That judgement
comes from comparing model output against published data and observations,
which is a separate workflow.

Zalmoxis uses [pytest](https://docs.pytest.org/) with
[pytest-xdist](https://pytest-xdist.readthedocs.io/) for parallel execution.
Tests are categorised by speed and purpose into four pytest markers.

## Prerequisites

Install the development extras (pytest, pytest-xdist, pytest-cov, pytest-timeout, ruff):

```console
pip install -e ".[develop]"
```

`ZALMOXIS_ROOT` is auto-detected by the package. If auto-detection fails, set
it explicitly (see [Installation](../How-to/installation.md#step-3-set-the-environment-variable)).
Tests that use mocked EOS functions, including the first-principles tier, run
without `ZALMOXIS_ROOT` being set.

## Markers

| Marker | Wall | Scope |
|---|---|---|
| `unit` | ~1.5 min | EOS helpers, config validation, mixing, binodal, melting curves, PALEOS loaders, JAX parity, structure-model branches, mocked-solver branch coverage. No real solver call (a handful of analytic-EOS smoke tests excepted). |
| `smoke` | ~5 to 10 min | Single 1 $M_\oplus$ full-solver runs that exercise the whole code path under relaxed cost. |
| `integration` | ~10 to 20 min | PALEOS rocky 1 + 5 $M_\oplus$ against published references. |
| `slow` | minutes each (2 ice-layer solves: ~150 s and ~250 s), time limit up to 130 min | Composition grid sweeps, grid/tolerance convergence studies and long single solves. See [CI tiers](#ci-tiers) for the job that runs each test. |

The badges at the top of this page give the number of tests on `main` in the
[public scheme](#public-2-category-scheme);
`pytest -o "addopts=" --collect-only -q -m <marker>` reports the number for one
marker in a checkout.

The `wolfbower` marker is added to the tier marker of a full solve on the
Wolf & Bower tables and moves it into its own nightly job. The four tier
markers (`unit`, `smoke`, `integration`, `slow`) are identical to the PROTEUS
main repo's, so a developer moving between Zalmoxis and the
parent project works against one mental model. Zalmoxis additionally enforces
`--strict-markers` and `--strict-config` so a typo'd marker fails the run
instead of silently passing as an "unknown marker" warning.

### Public 2-category scheme

Public-facing badges (README, website) collapse `smoke` + `integration` +
`slow` into a single "Integration Tests" category, because a 4-way taxonomy
is confusing to non-developer readers. The 4-marker internal scheme remains
for CI infrastructure granularity (different timeouts, different schedules,
push vs nightly tier separation).

The ecosystem-wide testing standard, of which the 2-category public scheme
and the 4-marker internal scheme are part, is documented at
[proteus-framework.org/PROTEUS/Explanations/ecosystem_testing_standard/](https://proteus-framework.org/PROTEUS/Explanations/ecosystem_testing_standard/).

## Running tests

### By marker

```console
pytest -m unit                       # Fast feedback during development
pytest -m smoke                      # Single-mass full-solver smoke
pytest -m integration                # Published-reference comparisons
pytest -m "(unit or smoke or integration) and not slow"   # All tiers except slow
pytest -m slow                       # Composition sweeps and long solves
```

### Single test

```console
pytest tests/test_MR_rocky.py::test_rocky_1Mearth_vs_zeng_and_seager
```

### Without parallelization

The default `addopts` in `pyproject.toml` includes `-n auto --dist loadfile`,
which distributes test files across CPU cores. To force serial execution
(useful when debugging a flaky test), override `addopts`:

```console
pytest -o "addopts=-ra -v" -m unit
```

The command replaces the default options. Push and pull request CI also replace them,
but pass `-n auto` to run the unit tests in parallel.

## CI tiers

| Trigger | Markers | Budget | Coverage |
|---|---|---|---|
| Push / PR (`CI.yml`) | `unit and not slow and not skip` | < 10 min | [Threshold check](#coverage-gate) only |
| Nightly cron (`nightly.yml`, 02:00 UTC) | all tiers, each test in one of the jobs below | see below | The job `main` fails below 90%. Each job has a Codecov upload step with the `nightly` flag. |
| Manual `workflow_dispatch` | as above | as above | Yes |

Push and pull request CI run the unit tests. The nightly workflow also runs the longer
solver tests with coverage.

### Which nightly job runs a test

A dedicated mark such as `wolfbower` takes precedence. Without one, the file determines
which of the two jobs runs a test marked `slow`. For example, the slow tests in
`test_convergence_TdepEOS.py` run in `slow`. The remaining `unit`, `smoke` and
`integration` tests run in `main`.

The checks in `tests/test_nightly_selection.py` include the following tests.

- On pushes and pull requests, `test_the_two_slow_jobs_select_complementary_files`
  checks that `slow` excludes exactly the files that `slow_convergence` takes.
- At night, `test_each_slow_id_runs_once` runs in `main`. It compares the test IDs
  from both jobs with the full slow selection. Each ID includes the test parameters.
  A missing or repeated ID fails the check.

### Time limits for individual tests

A test that runs longer than its time limit ends its pytest worker process. No nightly job replaces a
dead worker (`--max-worker-restart=0`). The other workers finish the tests in their queues. In a job
with `--dist loadgroup` or `loadfile`, one of them can also run the interrupted test once more. Then the
job fails with the name of that test. Every run of the test suite fails when a worker dies, also when
this happens while pytest still collects the tests.

### Nightly jobs

The job limit includes setup and all test workers. The first three rows apply to tests
without a dedicated mark.

| Nightly job | Tests | Job limit |
|---|---|---|
| `main` | `unit`, `smoke` and `integration` tests without `slow` | 170 min |
| `slow_convergence` | Slow tests in `test_convergence.py` and `test_convergence_RTPress100TPa.py` | 170 min |
| `slow` | Other slow tests, including those in new files. `test_anderson_is_faster` compares run times and skips itself in CI. | 170 min |
| `wolfbower` | full solves on the Wolf & Bower tables | 170 min |
| `paleos_adiabat` | adiabatic PALEOS solves: 5 $M_\oplus$, and at 1 $M_\oplus$ the ice layer, the top shell and the round-off starts | 90 min |
| `accept_solves_*`, 3 jobs with a test file each | real solves in `tests/test_invariants.py`, `tests/test_accepted_on.py` and `tests/test_pressure_root_solves.py` | 90 min |
| `accept_solves_long` | the longest of these solves, from the whole test tree | 150 min |
| `accept_solves_newton_setups`, 4 jobs split by test id | the sweep over every Newton setup and the PALEOS Newton solve within the allowed error of the surface pressure | 170 min |
| `accept_solves_reference` | the solve of the stored grid start-up reference and the first solve at a planet mass $2 \times 10^{-12}$ higher | 150 min |
| `core_two_phase` | solves of the two-layer core | 170 min |
| `core_two_phase_icb_cross` | the two-layer core test whose adiabat crosses the inner-core boundary | 120 min |
| `default_invariance` | the default solve against its stored bit-identical reference | 90 min |

## Coverage gate

On pushes and pull requests, `CI.yml` checks the coverage threshold on `ubuntu-latest`.
It reads `[tool.coverage.report].fail_under` from `pyproject.toml` with `tomllib`.
The lower bound is the smaller of 90 and the value on `origin/main`. The upper bound
is 90. If either file lacks the key, CI skips this check.

Zalmoxis enforces a hard `--cov-fail-under=90` in the nightly CI invocation.
The threshold lives in `[tool.coverage.report] fail_under` of
`pyproject.toml` and is fixed at the 90% PROTEUS-ecosystem ceiling: it is
not raised above 90% even if real coverage exceeds it. Aim for **~92% real
coverage** so small future code additions do not trip the gate.

```toml
# pyproject.toml
[tool.coverage.report]
show_missing = true
precision = 2
exclude_lines = [
    "pragma: no cover",
    "def __repr__",
    "raise AssertionError",
    "raise NotImplementedError",
    "if __name__ == .__main__.:",
    "if TYPE_CHECKING:",
    "if typing.TYPE_CHECKING:",
    "@abstractmethod",
    "@abc.abstractmethod",
]
fail_under = 90.0
```

The `exclude_lines` list, the `omit` list under `[tool.coverage.run]`, and
the markers list under `[tool.pytest.ini_options]` all match the PROTEUS
main repo verbatim. The intentional divergence is the threshold style:
PROTEUS uses an auto-ratcheting `fail_under` that only ever increases,
while Zalmoxis uses a hard gate at 90%. This matches the ecosystem-wide
policy that **90% is the maximum coverage threshold for any PROTEUS
module**: above 90% you are tracking style and pragma usage, not
bug-finding signal.

## `# pragma: no cover` usage

Inline `# pragma: no cover` annotations should mark only code that is
genuinely defensive and not productively unit-tested. The exclusion list
above already captures the common cases (`def __repr__`, `if TYPE_CHECKING:`,
`@abstractmethod`, etc.); inline pragmas cover the rest:

- Numerical pathology recovery (LinAlgError on `lstsq`, RuntimeError on a
  non-finite mass evaluation, `brentq` raising on a same-sign bracket).
- Dev-gated diagnostic blocks (e.g. `if _PROFILE:` blocks behind
  `ZALMOXIS_JAX_PROFILE`).
- Branches reachable only from a tier outside the nightly coverage filter
  (e.g. solver paths that fire only on a slow-tier full-solve and would
  cost minutes per unit run).

Do not mark normal-execution code paths. Every inline pragma should carry a
one-line justification:

```python
except np.linalg.LinAlgError:  # pragma: no cover - lstsq with rcond=None is robust; defensive
    return None
```

## Fixtures

Shared fixtures are defined in `tests/conftest.py` and the helpers package
in `tests/_paleos_helpers.py` and `tests/_paleos_mock.py`.

### `zalmoxis_root` (session)

Returns the Zalmoxis root path via `get_zalmoxis_root()`. Skips the test if
the root cannot be determined (auto-detection fails and `ZALMOXIS_ROOT` is
not set).

### `cached_solver` (session)

A session-scoped callable that wraps the rocky and water full-solver runs
with transparent caching keyed by
`(mass, config_type, cmf, immf, eos_override_tuple)`. With `--dist loadfile`
all tests in one file share an xdist worker and therefore one cache, so
identical parameter combinations re-use the same output without re-running
the solver.

## Parallelization

`--dist loadfile` groups all tests from the same file onto one worker. This
ensures (a) the `cached_solver` fixture works correctly because it is
session-scoped per worker, (b) module-level imports and setup run once per
file, (c) different test files run concurrently on separate cores.

The nightly jobs `slow`, `slow_convergence` and `wolfbower` use `--dist loadgroup`.
This lets workers share the tests of a single file while keeping each marked group
on one worker. For example, the `wolfbower` job can distribute the tests of
`tests/test_accepted_on.py` across workers. In that job, the three tests
of `TestWolfBowerSolves` in `tests/test_table_band_report.py` carry one
`xdist_group` mark, so the two Wolf & Bower solves of `wb_solves` run once.

## Local coverage runs

To match the nightly CI measurement locally:

```console
pytest -o "addopts=" --cov=zalmoxis --cov-report=html -m "(unit or smoke or integration) and not slow"
```

Open `htmlcov/index.html` to inspect line-by-line coverage. The nightly CI
uses `--cov-report=xml --cov-fail-under=90` and uploads the result to
Codecov with the `nightly` flag.

Branch coverage (`branch = true` in `[tool.coverage.run]`) is on by default,
matching PROTEUS. The `omit` list excludes `tests/`, `test_*.py`,
`__pycache__/`, and `conftest.py` from the percentage so coverage reflects
the production code only.

## Test count badges

Three shields.io endpoint-badge JSON files are published to the dedicated
`badges` branch:

- `tests-total.json`: count of all tests excluding `skip`.
- `tests-unit.json`: count of `@pytest.mark.unit` tests.
- `tests-integration.json`: combined count of `@pytest.mark.smoke`,
  `@pytest.mark.integration`, and `@pytest.mark.slow` tests.

The `Refresh test count badges` GitHub Actions workflow regenerates the
counts on every push to `main` whose paths touch `tests/`, `src/`,
`pyproject.toml`, the workflow YAML, or `tools/generate_test_badges.py`,
and publishes the JSON to the `badges` branch. The `badges` branch holds
only these three files and is kept separate from `main` so the badge
refresh never needs a direct push to the protected default branch.
Shields.io fetches the JSON from the raw GitHub URL of that branch and
renders the badge live at the top of this page and on the PROTEUS
framework website at
[proteus-framework.org/testing](https://proteus-framework.org/testing).

## Linting

Before committing, format and check all files:

```console
ruff check --fix src/ tests/ tools/
ruff format src/ tests/ tools/
```

The local ruff (often 0.12.x) and the CI ruff (0.15.x) sometimes disagree on
formatting drift; CI is canonical.
