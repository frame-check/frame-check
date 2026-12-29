"""
Random programs on which the checker must agree with pandas.

The programs only depend on the seeds, which avoid the known failures, so
these tests catch regressions. To look for new differences, use `explore.py`,
which covers more seeds.
"""

from pathlib import Path

import pytest
from harness import MAX_CELLS, MAX_LINES, PRELUDE, execute
from programs import FEATURES, Generator, assemble, find_problem, minimize

BATCH = 50


@pytest.mark.parametrize(
    "features, first_seed",
    [
        (features, seed)
        for features, first, last in [
            ("", 100, 300),
            ("flow", 0, 200),
            ("helpers", 0, 200),
            ("flow,helpers", 0, 300),
            ("unknown", 0, 200),
            ("unknown,flow", 0, 200),
            ("flow,exits", 0, 100),
            ("flow,helpers,conditional,maybe", 0, 100),
            ("flow,index-names", 0, 100),
            (",".join(FEATURES), 100, 300),
        ]
        for seed in range(first, last, BATCH)
    ],
)
def test_random_programs(features: str, first_seed: int, tmp_path: Path):
    enabled = frozenset(filter(None, features.split(",")))
    for seed in range(first_seed, first_seed + BATCH):
        if (result := find_problem(seed, enabled, tmp_path)) is not None:
            statements, found = result
            code = assemble(minimize(statements, found, enabled, tmp_path), enabled)
            pytest.fail(f"seed {seed}: {found}\n\n{code}")


@pytest.mark.parametrize(
    "body, error",
    [
        ("df = df.merge(df, how='cross')", "LimitExceeded: df has"),
        ("pass", f"LimitExceeded: ran more than {MAX_LINES} lines"),
    ],
)
def test_runaway_programs_are_stopped(body: str, error: str, tmp_path: Path):
    code = f"{PRELUDE}df = pd.DataFrame({{'a': [1, 2]}})\nwhile True:\n    {body}\n"
    outcome = execute(code, tmp_path, trace=True)
    assert outcome.error is not None and outcome.error.startswith(error)
    assert outcome.names["df"].size < MAX_CELLS**2


def test_reduced_loops_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """minimize() may remove any line of a loop, but must not make it endless."""
    monkeypatch.setattr(Generator, "simple_statement", lambda self: "pass")
    loops = [
        statement
        for seed in range(500)
        for statement in [Generator(seed, frozenset({"flow"})).statement()]
        if statement[-1] != "pass" and any("while" in line for line in statement)
    ]
    assert loops
    for loop in loops:
        for i in range(len(loop)):
            code = assemble([loop[:i] + loop[i + 1 :]])
            error = execute(code, tmp_path, trace=True).error or ""
            assert not error.startswith("LimitExceeded"), code
