"""
Short programs on which the checker must agree with pandas.

To add one, append it to a file in `snippets/`. When a fix makes a snippet
marked `[known failure]` pass, its test fails until the marker is removed.
"""

from pathlib import Path

import pytest
from harness import Snippet, difference, execute, load_snippets

SNIPPETS = Path(__file__).parent / "snippets"


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Where the snippets run, with the file some of them read."""
    path = tmp_path_factory.mktemp("snippets")
    (path / "abc.csv").write_text("a,b,c\n1,3,5\n2,4,6\n")
    return path


def _params() -> list:
    return [
        pytest.param(
            snippet,
            id=f"{path.stem}-{snippet.name}",
            marks=(
                [pytest.mark.xfail(raises=AssertionError, strict=True)]
                if snippet.known_failure
                else []
            ),
        )
        for path in sorted(SNIPPETS.glob("*.txt"))
        for snippet in load_snippets(path)
    ]


@pytest.mark.parametrize("snippet", _params())
def test_checker_agrees_with_pandas(snippet: Snippet, directory: Path):
    outcome = execute(snippet.code, directory)
    if outcome.error is not None and not outcome.missing_column:
        pytest.fail(f"The snippet is broken: {outcome.error}")
    problem = difference(snippet.code, outcome)
    assert problem is None, f"{problem}\n\n{snippet.code}"
