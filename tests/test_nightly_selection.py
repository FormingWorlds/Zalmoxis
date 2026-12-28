"""The per-file nightly jobs that select ``accept_solves`` name their files, so a marked test
elsewhere would run in no job; the ``accept_solves_long`` and ``accept_solves_newton_setups``
jobs select over the whole tree, the latter split by test id (``-k``) over several jobs. See
docs/How-to/build_tests.md for the test tiers."""

from __future__ import annotations

import argparse
import ast
import itertools
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


WORKFLOW = ROOT / '.github' / 'workflows' / 'nightly.yml'


def _matrix(workflow):
    """The job matrix, up to the first line that is no comment and has 6 spaces or less."""
    start = workflow.index('      matrix:\n') + 6
    return re.split(r'\n {0,6}[^ #\n]', workflow[start:], maxsplit=1)[0]


def _suites(workflow):
    """Matrix entry of each nightly suite, by suite name."""
    entries = re.split(r'\n\s*- suite:', _matrix(workflow))[1:]
    return {entry.split('\n', 1)[0].strip(): entry for entry in entries}


def _job_limit(job):
    """The job_timeout [min] of one matrix entry (quotes and a trailing comment allowed)."""
    limit = re.search(r'^ +job_timeout:\s*["\']?(\d+)["\']?\s*(#.*)?$', job, re.M)
    assert limit, f'no job_timeout in {job.splitlines()[0].strip()}'
    return int(limit.group(1))


def _entry(job):
    """(select, test files named in the job) of one matrix entry."""
    select = re.search(r'select:(.*)', job)
    return select.group(1).strip() if select else '', re.findall(r'tests/([\w/]+\.py)', job)


def _keyword(job):
    """The ``-k`` expression that pytest reads from the args of one matrix entry (after the
    YAML comment and quotes; the last ``-k``, also in a flag group such as ``-xk``), or None."""
    args = re.search(r'^\s*args:(.*)$', job, re.M)
    words = shlex.split(args.group(1), comments=True) if args else []
    if len(words) == 1:
        words = shlex.split(words[0])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('-k')
    for flag in 'lqsvx':
        parser.add_argument(f'-{flag}', action='count')
    for flag in 'cmnopr':
        parser.add_argument(f'-{flag}')
    return parser.parse_known_args(words)[0].k


def _jobs(workflow):
    """Return (marker expression, test files) for each nightly selection.

    Count jobs split by keyword or ID once. Treat both slow jobs as one
    selection over the whole tree and check their file split separately.
    """
    jobs = []
    for name, job in _suites(workflow).items():
        if name == 'slow_convergence':
            continue
        entry = _entry(job)
        if name == 'slow':
            entry = (entry[0], [])
        if (_keyword(job) is None and _split(job) is None) or entry not in jobs:
            jobs.append(entry)
    return jobs


def _split(job):
    """The ``split`` field of one matrix entry (``deselect`` or ``only``: the job runs its select
    without or with only the test id ``CORE_SPLIT`` of the workflow env), or None."""
    split = re.search(r'^\s*split:\s*(\S+)', job, re.M)
    return split.group(1) if split else None


def _split_faults(workflow):
    """Selects split by ``CORE_SPLIT`` whose entries are not exactly one ``deselect`` and one
    ``only`` job, and a split without ``CORE_SPLIT`` in the workflow env."""
    groups = {}
    for job in _suites(workflow).values():
        if _split(job) is not None:
            sel, files = _entry(job)
            groups.setdefault((sel, tuple(files)), []).append(_split(job))
    faults = [
        (sel, sorted(s)) for (sel, _), s in groups.items() if sorted(s) != ['deselect', 'only']
    ]
    if groups and not re.search(
        r'^env:\n(\s+#.*\n)*\s+CORE_SPLIT: tests/\S+::\w+$', workflow, re.M
    ):
        faults.append(('CORE_SPLIT', None))
    return faults


@pytest.mark.unit
def test_a_split_select_runs_in_one_deselect_and_one_only_job():
    """The core tier is split over 2 jobs by one test id: the select of a split comes in exactly
    one job without that id and one job with only it, the workflow env names the id, and the
    run step and the id check read the split of the matrix entry."""
    workflow = WORKFLOW.read_text()
    assert any(_split(job) for job in _suites(workflow).values())
    assert _split_faults(workflow) == []
    assert '[ "${{ matrix.split }}" = deselect ] && split="--deselect=$CORE_SPLIT"' in workflow
    assert '[ "${{ matrix.split }}" = only ] && split="$CORE_SPLIT"' in workflow
    assert "if: matrix.split == 'only'" in workflow and '${{ matrix.args }} $split' in workflow
    assert _split_faults(workflow.replace('split: only', 'split: deselect'))
    assert _split_faults(workflow.replace('  CORE_SPLIT:', '  CORE_SPLITS:'))


def _accept_select(workflow):
    """The one select of the jobs that name files and take accept_solves."""
    selects = {sel for sel, files in _jobs(workflow) if files and _takes_accept(sel)}
    assert len(selects) == 1, selects
    return selects.pop()


def _takes_accept(select):
    return bool(re.search(r'(?<!not )\baccept_solves\b', select))


def _wolfbower_covered(workflow):
    """Whether accept_solves tests with the wolfbower mark run: the accept jobs leave them out
    and a job selects wolfbower over the whole test tree."""
    whole = any(sel == 'wolfbower' and not files for sel, files in _jobs(workflow))
    return whole and 'not wolfbower' in _accept_select(workflow)


_COLLECT_IDS = """
import sys, pytest
class Collected:
    def pytest_collection_finish(self, session):
        for item in session.items:
            print('NODEID', item.nodeid)
sys.exit(pytest.main(sys.argv[1:], plugins=[Collected()]))
"""


def _collected_ids(tests_dir, select, *paths, timeout=600):
    """Count complete pytest IDs, with a timeout in seconds for the collection process."""
    done = subprocess.run(
        [sys.executable, '-c', _COLLECT_IDS, '--collect-only', '-q', '-m', select]
        + ['-o', 'addopts=', '-p', 'no:cacheprovider', '--rootdir', str(tests_dir), *paths],
        cwd=tests_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert done.returncode in (0, 5), done.stdout[-2000:] + done.stderr[-2000:]
    ids = Counter(line[7:] for line in done.stdout.splitlines() if line.startswith('NODEID '))
    assert ids or done.returncode == 5, done.stdout[-2000:]
    return ids


def _marked(tests_dir, select):
    """Files under ``tests_dir`` with a collected test that matches ``-m select``."""
    return {node.split('::')[0] for node in _collected_ids(tests_dir, select, '.')}


def _unselected(marked, workflow):
    """Files of ``marked`` that no nightly job whose select takes accept_solves names."""
    named = {f for sel, files in _jobs(workflow) if _takes_accept(sel) for f in files}
    return sorted(marked - named)


@pytest.mark.smoke
def test_every_accept_solves_file_runs_in_a_nightly_job():
    """Collects the whole test tree (about 20 s), so it runs with the smoke tests."""
    workflow = WORKFLOW.read_text()
    marked = _marked(ROOT / 'tests', _accept_select(workflow))
    assert {'test_invariants.py', 'test_accepted_on.py'} <= marked
    assert _unselected(marked, workflow) == []


def _in_no_job(tests_dir, workflow):
    """Files under ``tests_dir`` with a test that the select of no nightly job takes; a test
    with the skip mark runs in no job on purpose (tests/AGENTS.md)."""
    selects = {sel for sel, _ in _jobs(workflow)}
    return _marked(
        tests_dir, ' and '.join(['not skip'] + [f'not ({sel})' for sel in sorted(selects)])
    )


@pytest.mark.smoke
def test_every_collected_test_runs_in_a_nightly_job():
    """No test of the tree is outside the selects of all nightly jobs, a test without a tier
    mark included; the file arguments of the accept jobs are checked above."""
    assert _in_no_job(ROOT / 'tests', WORKFLOW.read_text()) == set()


@pytest.mark.unit
def test_a_test_in_no_nightly_job_is_found(tmp_path):
    """A test without a mark is in no job; one with only the slow mark is in no job as soon as
    the workflow drops the slow job."""
    workflow = WORKFLOW.read_text()
    (tmp_path / 'test_slow.py').write_text(
        'import pytest\n\n\n@pytest.mark.slow\ndef test_x():\n    pass\n'
    )
    (tmp_path / 'test_plain.py').write_text('def test_y():\n    pass\n')
    (tmp_path / 'test_skipped.py').write_text(
        'import pytest\n\n\n@pytest.mark.skip\ndef test_z():\n    pass\n'
    )
    assert _in_no_job(tmp_path, workflow) == {'test_plain.py'}
    dropped = workflow.replace('select: slow and', 'select: unit and slow and')
    assert _in_no_job(tmp_path, dropped) == {'test_plain.py', 'test_slow.py'}


@pytest.mark.unit
def test_a_marked_file_outside_the_named_jobs_is_found(tmp_path):
    workflow = WORKFLOW.read_text()
    for name in ('test_invariants.py', 'test_accepted_on.py', 'test_third.py'):
        (tmp_path / name).write_text(
            'import pytest\n\n@pytest.mark.accept_solves\ndef test_x(): pass\n'
        )
    (tmp_path / 'test_plain.py').write_text('def test_y(): pass\n')
    assert _unselected(_marked(tmp_path, _accept_select(workflow)), workflow) == [
        'test_third.py'
    ]


_FORMS = {
    'list': 'import pytest\n\npytestmark = [\n    pytest.mark.unit,\n'
    '    pytest.mark.accept_solves,\n]\n\n\ndef test_x():\n    pass\n',
    'param': 'import pytest\n\n\n@pytest.mark.parametrize(\n'
    '    "a", [pytest.param(1, marks=pytest.mark.accept_solves)]\n)\n'
    'def test_x(a):\n    pass\n',
    'alias': 'from pytest import mark\n\n\n@mark.accept_solves\ndef test_x():\n    pass\n',
    'sub/': 'import pytest\n\n\n@pytest.mark.accept_solves\ndef test_x():\n    pass\n',
}


@pytest.mark.unit
@pytest.mark.parametrize('form', sorted(_FORMS))
def test_every_form_of_the_marker_is_found(tmp_path, form):
    """A pytestmark list, a marked pytest.param, an aliased mark and a file in a subfolder all
    put a test in the accept_solves selection, so each is found when no job names it."""
    workflow = WORKFLOW.read_text()
    name = 'sub/test_third.py' if form == 'sub/' else 'test_third.py'
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_text(_FORMS[form])
    (tmp_path / 'test_plain.py').write_text('def test_y():\n    pass\n')
    assert _unselected(_marked(tmp_path, _accept_select(workflow)), workflow) == [name]


@pytest.mark.unit
def test_a_marked_wolfbower_test_runs_in_the_wolfbower_job(tmp_path):
    """A test with both marks is collected by accept_solves alone (the canary) but not by
    the select of the accept jobs, and the workflow has a whole-tree wolfbower job."""
    workflow = WORKFLOW.read_text()
    (tmp_path / 'test_third.py').write_text(
        'import pytest\n\n\n@pytest.mark.accept_solves\n@pytest.mark.wolfbower\n'
        'def test_x():\n    pass\n'
    )
    assert _marked(tmp_path, 'accept_solves') == {'test_third.py'}
    assert _unselected(_marked(tmp_path, _accept_select(workflow)), workflow) == []
    assert _wolfbower_covered(workflow)


@pytest.mark.unit
@pytest.mark.parametrize(
    'old, new',
    [
        pytest.param(
            'select: wolfbower\n', 'select: wolfbower and slow\n', id='no_wolfbower_job'
        ),
        pytest.param(
            'not accept_solves_newton_setups and not wolfbower',
            'not accept_solves_newton_setups',
            id='accept_takes_wolfbower',
        ),
    ],
)
def test_a_workflow_that_drops_the_wolfbower_split_is_caught(old, new):
    """Without the whole-tree wolfbower job, or with accept jobs that take wolfbower tests,
    the both-marked tests are not covered as this file assumes."""
    workflow = WORKFLOW.read_text()
    assert old in workflow
    assert not _wolfbower_covered(workflow.replace(old, new))


_MARKS = (
    'unit',
    'smoke',
    'integration',
    'slow',
    'wolfbower',
    'paleos_adiabat',
    'accept_solves',
    'accept_solves_long',
    'accept_solves_newton_setups',
    'core_two_phase',
    'default_invariance',
    'accept_solves_reference',
)


def _partition_faults(workflow):
    """Marker sets, with each named file and an unnamed one, that no job or more than one job
    selects. Every set with a mark counts. In an unnamed file, a set that the per-file accept
    jobs take runs in no job; the collection tests above cover that case."""
    from _pytest.mark.expression import Expression

    jobs = [(Expression.compile(sel), files) for sel, files in _jobs(workflow)]
    accept = Expression.compile(_accept_select(workflow))
    named = sorted({f for _, files in jobs for f in files})
    faults = []
    for bits in itertools.product((False, True), repeat=len(_MARKS)):
        marks = {m for m, on in zip(_MARKS, bits) if on}
        if not marks:
            continue
        for f in named + ['other.py']:
            n = sum(
                e.evaluate(marks.__contains__) for e, files in jobs if not files or f in files
            )
            if n != 1 and not (
                n == 0 and f == 'other.py' and accept.evaluate(marks.__contains__)
            ):
                faults.append((sorted(marks), f, n))
    return faults


@pytest.mark.unit
def test_the_nightly_jobs_select_each_marked_test_once():
    """Each marker combination belongs to one selection.

    Each expression uses registered markers and each named file exists.
    """
    import tomllib

    workflow = WORKFLOW.read_text()
    jobs = _jobs(workflow)
    assert all(sel for sel, _ in jobs)  # pytest -m '' would run every test
    names = {w for sel, _ in jobs for w in re.findall(r'\w+', sel)}
    assert names - {'and', 'or', 'not'} <= set(_MARKS)
    ini = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['pytest']['ini_options']
    assert set(_MARKS) <= {m.split(':')[0] for m in ini['markers']}
    assert all((ROOT / 'tests' / f).is_file() for _, files in jobs for f in files)
    assert _partition_faults(workflow) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    'old, new',
    [
        pytest.param('select: paleos_adiabat', 'select: paleos_adiabatt', id='typo'),
        pytest.param('(unit or smoke or integration)', '(unit or smoke)', id='no_integration'),
        pytest.param(
            'suite: paleos_adiabat\n            select:',
            'suite: paleos_adiabat\n            selected:',
            id='no_paleos_job',
        ),
        pytest.param(
            'and not accept_solves and not accept_solves_long'
            ' and not accept_solves_newton_setups',
            'and not accept_solves',
            id='main_takes_sub_marks',
        ),
        pytest.param(
            'select: accept_solves and not accept_solves_long',
            'select: (accept_solves or unit) and not accept_solves_long',
            id='file_job_takes_unit',
        ),
        pytest.param(
            'select: accept_solves_long and not accept_solves_newton_setups and',
            'select: accept_solves_long and',
            id='long_takes_newton',
        ),
        pytest.param('            split: only\n', '', id='split_job_runs_the_whole_tier'),
        pytest.param('select: slow and', 'select: slow and unit and', id='plain_slow'),
    ],
)
def test_a_gap_in_the_nightly_partition_is_found(old, new):
    """A typo in a select, a tier dropped from the main job, a job without a select or a job
    that takes another job's marks leaves a combination of marks in no job or in two."""
    workflow = WORKFLOW.read_text()
    assert old in workflow
    assert _partition_faults(workflow.replace(old, new))


# The arguments of the matrix entries that this file reads or that select no tests.
_KNOWN_ARGS = (
    r'--dist load(?:group|file|scope)?|--loadscope-reorder|--cov-fail-under=\d+|--durations=\d+'
    r'|-v|-rP|-n \d+|-k "[^"]*"|tests/\w+\.py'
)
# The options of the pytest command that all jobs share.
_COMMAND_OPTIONS = (
    '-m -n -o -rs --max-worker-restart --timeout --timeout-method --durations'
    ' --cov --cov-report --cov-report'
)
# Each entry starts with its suite, and each other line is a comment or one key with its value.
_MATRIX_LINE = re.compile(
    r' {10}- suite: \w+| *#.*| {12}(?:select|args|job_timeout|test_timeout|threads|split): .*'
)


def _argument_faults(workflow):
    """Matrix lines that this file would misread (a line that YAML joins to the one above),
    suites named twice, suites with an argument outside ``_KNOWN_ARGS``, and a pytest command
    with a test file or with other options than ``_COMMAND_OPTIONS``."""
    matrix = _matrix(workflow)
    header, *lines = matrix.split('\n')[1:]
    faults = [line for line in lines if not _MATRIX_LINE.fullmatch(line)]
    faults += [header] * (header != '        include:')
    command = re.search(r'\n +pytest (.*?[^\\])\n', workflow, re.S).group(1)
    if re.findall(r'(?<!\S)--?[\w-]+', command) != _COMMAND_OPTIONS.split() or '.py' in command:
        faults.append(command)
    counts = Counter(re.findall(r'- suite: (\w+)', matrix))
    faults += sorted(name for name, count in counts.items() if count > 1)
    for name, job in _suites(workflow).items():
        args = re.search(r'^\s*args:(.*)$', job, re.M)
        allowed = _KNOWN_ARGS
        if name == 'slow':
            allowed += r'|--ignore=tests/\w+\.py'
        if not args or not re.fullmatch(rf'(\s+({allowed}))*\s*', args.group(1)):
            faults.append(name)
    return faults


@pytest.mark.unit
def test_the_nightly_jobs_take_no_other_selection_argument():
    assert _argument_faults(WORKFLOW.read_text()) == []


@pytest.mark.unit
@pytest.mark.parametrize('fold', ['', '\n              ', '\n            '])
@pytest.mark.parametrize(
    'added',
    [
        '--deselect=tests/test_convergence.py',
        "--ignore-glob='*convergence*'",
        '-m slow',
        '--dist each',
    ],
)
def test_an_argument_that_changes_the_tests_is_found(added, fold):
    """The slow job is named with an argument that drops, repeats or replaces its tests, also
    on a line of its own, which YAML joins to the arguments."""
    workflow = WORKFLOW.read_text()
    job = _suites(workflow)['slow']
    assert workflow.count(job) == 1 and '--durations=0' in job
    changed = job.replace('--durations=0', f'--durations=0 {fold}{added}')
    assert _argument_faults(workflow.replace(job, changed))


@pytest.mark.unit
@pytest.mark.parametrize(
    'entry',
    [
        '- suite: slow\n            select: slow',
        '- select: slow\n            suite: slow',
        '- "suite": slow\n            select: slow',
        '- suite: "slow"\n            select: slow',
    ],
)
def test_a_suite_that_is_in_the_matrix_twice_is_found(entry):
    workflow = WORKFLOW.read_text()
    first = '          - suite: main\n'
    assert workflow.count(first) == 1
    assert _argument_faults(workflow.replace(first, f'          {entry}\n{first}'))


@pytest.mark.unit
@pytest.mark.parametrize(
    'old, new',
    [
        pytest.param(
            '\n    # 90 min',
            '\n    # note\n          - suite: again\n            select: slow\n'
            '            args: --dist load\n    # 90 min',
            id='suite_after_a_comment',
        ),
        pytest.param(
            '        include:\n', '        suite: [again]\n        include:\n', id='key'
        ),
        pytest.param('        include:\n', '        exclude:\n', id='exclude'),
        pytest.param('=xml \\\n', '=xml --deselect=tests/test_eos.py \\\n', id='deselect'),
        pytest.param('=xml \\\n', '=xml -k ternary \\\n', id='keyword'),
        pytest.param('=xml \\\n', '=xml -m slow \\\n', id='second_select'),
        pytest.param('=xml \\\n', '=xml tests/test_eos.py \\\n', id='file'),
        pytest.param('=xml \\\n', '=xml --dist each \\\n', id='dist'),
    ],
)
def test_a_change_of_the_selection_outside_the_matrix_entries_is_found(old, new):
    """A suite behind a comment, another key of the matrix, and an argument on the pytest
    command that all jobs share."""
    workflow = WORKFLOW.read_text()
    assert workflow.count(old) == 1
    changed = workflow.replace(old, new)
    assert _argument_faults(changed) or _partition_faults(changed)


@pytest.mark.unit
def test_every_file_with_the_accept_solves_mark_is_named_in_the_workflow():
    """A text scan with no collection: each test file that uses the accept_solves mark appears
    in nightly.yml, so a renamed or new file is not left out of the accept jobs."""
    workflow = WORKFLOW.read_text()
    marked = sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / 'tests').rglob('test_*.py')
        if p != Path(__file__) and re.search(r'\bmark\.accept_solves\b', p.read_text())
    )
    assert 'tests/test_invariants.py' in marked and 'tests/test_accepted_on.py' in marked
    assert [m for m in marked if m not in workflow] == []


NEWTON_MARK = 'accept_solves_newton_setups'
SOLVES = ['test_pressure_root_solves.py']


# pytest-timeout applies the closest timeout marker of a test; this run prints it per test.
_TIMEOUTS = """
import sys, pytest
class Closest:
    def pytest_collection_finish(self, session):
        for item in session.items:
            m = item.get_closest_marker('timeout')
            print('TIMEOUT', item.nodeid, m.args[0] if m else None)
sys.exit(pytest.main(sys.argv[1:], plugins=[Closest()]))
"""


def _timeouts(select, keyword=None, files=()):
    """Closest timeout marker [s] of each test in ``files`` (the whole tree if none) that
    ``select`` and ``keyword`` take."""
    done = subprocess.run(
        [sys.executable, '-c', _TIMEOUTS, '--collect-only', '-q', '-m', select]
        + (['-k', keyword] if keyword else [])
        + ['-o', 'addopts=', '-p', 'no:cacheprovider', '--rootdir', str(ROOT / 'tests')]
        + list(files),
        cwd=ROOT / 'tests',
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode in (0, 5), done.stdout[-2000:] + done.stderr[-2000:]
    rows = [
        line.split()[1:] for line in done.stdout.splitlines() if line.startswith('TIMEOUT ')
    ]
    return {node: None if t == 'None' else float(t) for node, t in rows}


def _newton_faults(workflow):
    """Faults of the jobs that take the Newton setup mark: each of its tests (in one file, see
    the smoke test below) runs in exactly one of them, each selects over the whole tree, no
    other job has a ``-k``, and the closest timeout markers of the tests of one job add up to
    less than its limit. The sum is the time of the tests run one after the other; they run
    at the same time on separate workers, so the rest of the sum is room for the job steps."""
    suites = _suites(workflow)
    entries = {n: _entry(job) for n, job in suites.items()}
    pattern = rf'(?<!not )\b{NEWTON_MARK}\b'
    split = [n for n, (select, _) in entries.items() if re.search(pattern, select)]
    faults = [('selects over named files', n) for n in split if entries[n][1]]
    faults += [
        ('-k outside the Newton jobs', n)
        for n, job in suites.items()
        if n not in split and _keyword(job) is not None
    ]
    marks = {
        n: _timeouts(entries[n][0], _keyword(suites[n]), entries[n][1] or SOLVES) for n in split
    }
    for node in sorted(_timeouts(NEWTON_MARK, files=SOLVES)):
        runs = [n for n, m in marks.items() if node in m]
        if len(runs) != 1:
            faults.append(('runs in', node, runs))
    for n, m in marks.items():
        if not m or None in m.values():
            faults.append(('no timeout marker', n, m))
        elif sum(m.values()) >= 60 * _job_limit(suites[n]):
            faults.append(('timeouts over the job limit', n, sum(m.values())))
    return faults


@pytest.mark.unit
def test_the_newton_setup_sweep_is_split_over_its_jobs():
    """The Newton setup sweep and the PALEOS solve within the cap are the longest real solves:
    each of their tests runs in one Newton job, and in the long job each closest timeout
    marker fires before the job limit. One matrix line sets the job limits."""
    workflow = WORKFLOW.read_text()
    assert _newton_faults(workflow) == []
    suites = _suites(workflow)
    assert len([n for n in suites if n.startswith(NEWTON_MARK)]) == 4
    assert not _entry(suites['accept_solves_long'])[1], 'the long job selects over the tree'
    key = r'^( *)["\']?timeout-minutes["\']?:\s*(.*?)\s*(?:#.*)?$'
    limits = re.findall(key, workflow, re.M)
    assert limits == [('    ', '${{ matrix.job_timeout || 90 }}')], limits
    marks = _timeouts(_entry(suites['accept_solves_long'])[0])
    assert marks and None not in marks.values(), marks
    assert max(marks.values()) < 60 * _job_limit(suites['accept_solves_long']), marks


@pytest.mark.unit
@pytest.mark.parametrize(
    'old, new, kind',
    [
        pytest.param(
            '"paleos_5_numpy or paleos_1_jax"', '"paleos_5_numpy"', 'runs in', id='dropped_id'
        ),
        pytest.param(
            '"within_the_cap"', '"within_the_cap or analytic_1"', 'runs in', id='id_in_2_jobs'
        ),
        pytest.param(
            '-k "paleos_1_numpy or paleos_3_jax"\n            job_timeout: 170',
            '-k "paleos_1_numpy or paleos_3_jax"\n            job_timeout: 120',
            'timeouts over the job limit',
            id='timeouts_over_limit',
        ),
        pytest.param(
            '-k "within_the_cap"',
            '-k "within_the_cap" tests/test_pressure_root_solves.py',
            'selects over named files',
            id='named_files',
        ),
        pytest.param(
            '-k "within_the_cap"', '-k "no_such_test"', 'no timeout marker', id='empty_job'
        ),
        pytest.param(
            '--durations=0 tests/test_pressure_root_solves.py',
            '--durations=0 -k "smooth_kink" tests/test_pressure_root_solves.py',
            '-k outside the Newton jobs',
            id='k_outside_newton',
        ),
        pytest.param(
            '--durations=0 tests/test_pressure_root_solves.py',
            "--durations=0 -k 'smooth_kink' tests/test_pressure_root_solves.py",
            '-k outside the Newton jobs',
            id='k_single_quotes',
        ),
        pytest.param(
            '--durations=0 tests/test_pressure_root_solves.py',
            '--durations=0 -k=smooth_kink tests/test_pressure_root_solves.py',
            '-k outside the Newton jobs',
            id='k_equals',
        ),
        pytest.param(
            'args: --dist load --cov-fail-under=0 --durations=0 tests/test_pressure_root_solves.py',
            'args: "--dist load --cov-fail-under=0 --durations=0 -k smooth_kink'
            ' tests/test_pressure_root_solves.py"',
            '-k outside the Newton jobs',
            id='k_in_quoted_args',
        ),
        pytest.param(
            '--durations=0 tests/test_pressure_root_solves.py',
            '--durations=0 -xk smooth_kink tests/test_pressure_root_solves.py',
            '-k outside the Newton jobs',
            id='k_grouped',
        ),
        pytest.param(
            '--durations=0 tests/test_pressure_root_solves.py',
            "--durations=0 -k smooth_kink tests/test_pressure_root_solves.py  # the kink's tests",
            '-k outside the Newton jobs',
            id='k_and_comment',
        ),
        pytest.param(
            '-k "within_the_cap"', '-k "within_the_cap" -k analytic_1', 'runs in', id='k_twice'
        ),
    ],
)
def test_a_fault_in_the_newton_split_is_found(old, new, kind):
    """A setup in no Newton job or in 2 of them, a job whose tests' timeouts add up to its
    limit or more, a Newton job that names files or runs no test, or a -k in any form on any
    other job is a fault."""
    workflow = WORKFLOW.read_text()
    assert workflow.count(old) == 1
    assert kind in {f[0] for f in _newton_faults(workflow.replace(old, new))}


@pytest.mark.unit
def test_each_newton_setup_timeout_covers_its_clock_and_the_retry():
    """The pytest timeout of each Newton setup ends after its own clock and the 600 s retry
    clock of ``main``, and a setup whose timeout equals its clock is found."""
    from tests.test_pressure_root_solves import NEWTON_SETUPS

    def short(setups):
        return [s[0] for s in setups if s[5] < s[4] + 600]

    assert short(NEWTON_SETUPS) == []
    assert short([s[:5] + (s[4],) for s in NEWTON_SETUPS]) == [s[0] for s in NEWTON_SETUPS]


@pytest.mark.smoke
def test_only_the_newton_setup_sweep_carries_its_mark():
    """The Newton setup jobs select over the whole tree (about 20 s to collect), and the
    mark is on one file only; the unit test above checks the tests of that file."""
    assert _marked(ROOT / 'tests', 'accept_solves_newton_setups') == {
        'test_pressure_root_solves.py'
    }


def _check_nightly_steps(workflow):
    """Check worker settings and the steps that report the CPU, kernel log and coverage."""
    command = re.search(r'\n +pytest (.*?[^\\])\n', workflow, re.S).group(1)
    assert re.findall(r'--max-worker-restart=(\S+)', command) == ['0']
    assert re.findall(r'(?<!\S)-n\s+(\S+)', command) == ['auto']
    steps = dict(re.findall(r'^      - name: (.+?)\n((?:        [^\n]*\n)*)', workflow, re.M))
    cpu = steps['Show the runner CPU']
    assert 'if:' not in cpu and 'lscpu' in cpu and 'Model name' in cpu
    kernel = steps['Print the kernel out-of-memory lines']
    assert re.findall(r'^        if: (.*)', kernel, re.M) == [
        "${{ always() && (startsWith(matrix.suite, 'slow')"
        " || startsWith(matrix.suite, 'core_two_phase')) }}"
    ]
    upload = steps['Upload coverage to Codecov']
    assert re.findall(r'^        if: (.*)', upload, re.M) == ['${{ !cancelled() }}']
    assert 'files: coverage.xml' in upload and 'flags: nightly' in upload
    for name in ('slow', 'slow_convergence'):
        assert '-v' in _slow_args(_suites(workflow)[name])


@pytest.mark.unit
def test_a_dead_test_process_ends_each_nightly_job():
    """No job replaces dead workers. Both slow jobs print test names and request kernel logs."""
    _check_nightly_steps(WORKFLOW.read_text())


@pytest.mark.unit
@pytest.mark.parametrize('dies, late', [('gw1', 'gw1'), ('gw1', 'gw0'), ('', '')])
def test_a_run_whose_process_dies_before_the_first_test_fails(tmp_path, dies, late):
    """A process that dies while it collects, after or before the other process has collected,
    fails the run (``tests/conftest.py``); the same run with 2 living processes passes."""
    (tmp_path / 'test_one.py').write_text(
        'import os, time\n'
        'worker = os.environ["PYTEST_XDIST_WORKER"]\n'
        f'time.sleep(2 * (worker == "{late}"))\n'
        f'if worker == "{dies}":\n'
        '    os._exit(1)\n'
        'def test_one():\n'
        '    pass\n'
    )
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-c', '/dev/null', '--rootdir', str(tmp_path)]
        + ['-o', f'pythonpath={ROOT / "src"}', '-p', 'tests.conftest', '-p', 'no:cacheprovider']
        + ['-n', '2', '--max-worker-restart=0', str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    log = done.stdout + done.stderr
    assert ('[gw1] node down' in log) == bool(dies), log
    assert ('no tests ran' if dies else '1 passed') in log, log
    assert done.returncode == int(bool(dies)), log


@pytest.mark.unit
def test_a_dead_process_fails_its_own_run_only():
    """The record of a dead process belongs to one run, and a run with its own error keeps it."""
    from tests import conftest

    def end(status, error):
        config = SimpleNamespace(stash=pytest.Stash())
        session = SimpleNamespace(config=config, exitstatus=status)
        node = SimpleNamespace(config=config, gateway=SimpleNamespace(id='gw1'))
        conftest.pytest_testnodedown(node, error)
        conftest.pytest_sessionfinish(session, status)
        return session.exitstatus

    code = pytest.ExitCode
    assert end(code.OK, 'Not properly terminated') == code.TESTS_FAILED
    assert end(code.INTERNAL_ERROR, 'Not properly terminated') == code.INTERNAL_ERROR
    assert end(code.OK, None) == code.OK


@pytest.mark.unit
def test_the_shared_wolf_bower_solves_run_once_in_the_wolfbower_job():
    """The wolfbower job spreads its tests by xdist group, and every test that asks for the
    module fixture wb_solves sits in the one class with the wb_solves group."""
    args = re.search(r'args:(.*)', _suites(WORKFLOW.read_text())['wolfbower']).group(1).split()
    assert args[args.index('--dist') + 1] == 'loadgroup'
    tree = ast.parse((ROOT / 'tests' / 'test_table_band_report.py').read_text())
    users = {
        getattr(cls, 'name', 'module')
        for cls in [tree, *(c for c in ast.walk(tree) if isinstance(c, ast.ClassDef))]
        for f in cls.body
        if isinstance(f, ast.FunctionDef) and 'wb_solves' in [a.arg for a in f.args.args]
    }
    assert users == {'TestWolfBowerSolves'}, users
    cls = next(c for c in tree.body if getattr(c, 'name', '') == 'TestWolfBowerSolves')
    groups = [ast.unparse(d) for d in cls.decorator_list if 'xdist_group' in ast.unparse(d)]
    assert groups == ["pytest.mark.xdist_group('wb_solves')"], groups


def _slow_args(job):
    """Return the arguments from a slow job in the nightly matrix."""
    return shlex.split(re.search(r'^ +args:(.*)$', job, re.M).group(1))


def _slow_paths(job):
    """Return the file arguments that pytest receives from a slow job."""
    return [arg for arg in _slow_args(job) if arg.startswith(('tests/', '--ignore='))]


def _check_slow_jobs(workflow):
    """Check the file split, worker distribution and time limits of the slow jobs."""
    jobs = _suites(workflow)
    rest, part = jobs['slow'], jobs['slow_convergence']
    assert _entry(rest)[0] == _entry(part)[0], 'markers'
    assert _job_limit(rest) == _job_limit(part) == 170, 'job limit'
    for job in (rest, part):
        args = _slow_args(job)
        assert not any(a.startswith(('-n', '--numprocesses')) for a in args), 'workers'
        assert not re.search(r'^ +test_timeout:', job, re.M), 'test limit'
        limits = [a for a in args if a.startswith('--cov-fail-under')]
        assert limits == ['--cov-fail-under=0'], 'coverage'
        assert args.count('--dist') == 1, 'distribution'
        assert args[args.index('--dist') + 1] == 'loadgroup', 'distribution'
    files = _slow_paths(part)
    assert files and len(files) == len(set(files)), 'duplicate or empty file list'
    assert all((ROOT / f).is_file() for f in files)
    assert sorted(_slow_paths(rest)) == sorted(f'--ignore={f}' for f in files), 'complement'


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_the_two_slow_jobs_select_complementary_files():
    """The jobs split the files and share the markers, time limits and worker settings."""
    _check_slow_jobs(WORKFLOW.read_text())


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    'suite, old, new, fault',
    [
        ('slow', '--dist loadgroup', '--dist loadfile', 'distribution'),
        ('slow_convergence', '--dist loadgroup', '--dist loadfile', 'distribution'),
        ('slow', 'args:', 'args: -n 1', 'workers'),
        ('slow_convergence', 'args:', 'args: -n 1', 'workers'),
        ('slow', 'job_timeout: 170', 'job_timeout: 90', 'job limit'),
        ('slow_convergence', 'job_timeout: 170', 'job_timeout: 90', 'job limit'),
        ('slow', 'args:', 'test_timeout: 60\n            args:', 'test limit'),
        ('slow_convergence', '--cov-fail-under=0', '--cov-fail-under=90', 'coverage'),
        ('slow_convergence', 'select: slow and', 'select: slow and unit and', 'markers'),
        ('slow_convergence', ' tests/test_convergence.py', '', 'complement'),
        ('slow', ' --ignore=tests/test_convergence.py', '', 'complement'),
        ('slow', 'args:', 'args: --ignore=tests/test_convergence_TdepEOS.py', 'complement'),
        ('slow_convergence', 'args:', 'args: tests/test_convergence.py', 'duplicate'),
    ],
)
def test_a_fault_in_the_slow_jobs_is_found(suite, old, new, fault):
    """Check that each change fails for the expected reason."""
    workflow = WORKFLOW.read_text()
    job = _suites(workflow)[suite]
    assert workflow.count(job) == job.count(old) == 1
    assert old != new
    with pytest.raises(AssertionError, match=fault):
        _check_slow_jobs(workflow.replace(job, job.replace(old, new)))


@pytest.mark.unit
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    'old, new',
    [
        ('-n auto -o', '-n 1 -o'),
        ('run: nproc', 'if: false\n        run: nproc'),
        ('always() && (startsWith', 'false && (startsWith'),
        ('!cancelled()', "matrix.suite == 'main'"),
        ('        env:', "        if: matrix.suite == 'main'\n        env:"),
        ('codecov/codecov-action@v4', 'actions/checkout@v4'),
    ],
    ids=['one_worker', 'no_cpu', 'no_kernel_log', 'only_main_uploads', 'skip_slow', 'action'],
)
def test_a_fault_in_the_shared_steps_is_found(old, new):
    """Detect a single worker or a step that excludes the slow jobs."""
    workflow = WORKFLOW.read_text()
    assert workflow.count(old) == 1 and old != new
    with pytest.raises(AssertionError):
        _check_nightly_steps(workflow.replace(old, new))


def _check_slow_ids(full, part, rest):
    """Reject an empty job, a missing ID or more than one copy of any ID."""
    assert part and rest
    assert full == part + rest
    assert max(full.values()) == 1


@pytest.mark.smoke
@pytest.mark.timeout(600)
def test_each_slow_id_runs_once():
    """Compare both jobs with the complete slow selection, including parametrized tests."""
    jobs = _suites(WORKFLOW.read_text())
    full = _collected_ids(ROOT, _entry(jobs['slow'])[0], timeout=180)
    part, rest = (
        _collected_ids(ROOT, _entry(job)[0], *_slow_paths(job), timeout=180)
        for job in (jobs['slow_convergence'], jobs['slow'])
    )
    _check_slow_ids(full, part, rest)


@pytest.mark.unit
@pytest.mark.timeout(30)
def test_invalid_slow_id_counts_are_rejected():
    """Reject an empty job and any repeated, missing or shared ID."""
    part, rest = Counter(['a', 'b']), Counter(['c'])
    full = part + rest
    _check_slow_ids(full, part, rest)
    for fault in (
        (full, Counter(), full),
        (full, full, Counter()),
        (full + rest, part, rest + rest),  # c twice in the full selection
        (full, Counter(a=1), rest),  # b in neither job
        (full, part, rest + part),  # a and b in both jobs
    ):
        with pytest.raises(AssertionError):
            _check_slow_ids(*fault)


@pytest.mark.smoke
@pytest.mark.timeout(60)
def test_new_slow_file_joins_the_other_slow_tests(tmp_path):
    """Collect a new file beside the convergence files without editing the workflow."""
    jobs = _suites(WORKFLOW.read_text())
    paths = _slow_paths(jobs['slow_convergence'])
    select = _entry(jobs['slow'])[0]
    (tmp_path / 'tests').mkdir()
    for name in [*paths, 'tests/test_new.py']:
        (tmp_path / name).write_text(
            'import pytest\n@pytest.mark.slow\n@pytest.mark.parametrize("i", [1, 2])\n'
            'def test_value(i): pass\n'
        )
    full = _collected_ids(tmp_path, select, 'tests', timeout=15)
    part = _collected_ids(tmp_path, select, *paths, timeout=15)
    rest = _collected_ids(tmp_path, select, *_slow_paths(jobs['slow']), timeout=15)
    assert rest == Counter(f'tests/test_new.py::test_value[{i}]' for i in (1, 2))
    _check_slow_ids(full, part, rest)
