"""Tests for combinations of features developed separately."""

import pytest
from frame_check_core.checker import Checker


def check(body: str) -> Checker:
    return Checker.check(
        "import pandas as pd\n"
        'df = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n' + body
    )


def missing(fc: Checker) -> list[str]:
    return [d.message.splitlines()[0] for d in fc.diagnostics]


# --- shape-preserving methods x column arguments / index tracking ---


@pytest.mark.parametrize(
    "body",
    [
        'df.shift().explode("zz")',
        '(df * 2).duplicated(subset=["zz"])',
        'd = df.cumsum()\nd.at[0, "zz"]',
        # set_index moves "a" into the index, shift keeps it there
        'd = df.set_index("a").shift()\nd.at[0, "a"]',
        'd = df.set_index("a")\nd.shift().explode("a")',
        'd = df.set_index("a").reset_index().shift()\nd["zz"]',
        'o = pd.read_csv("f", names=["p", "q"])\n(o + 1)["zz"]',
    ],
)
def test_shape_preserving_with_column_arguments_flagged(body: str):
    assert len(check(body).diagnostics) == 1


@pytest.mark.parametrize(
    "body",
    [
        # reset_index after a shape-preserving step restores the key column
        'd = df.set_index("a").shift().reset_index()\nd["a"]',
        'd = df.set_index("a").cumsum().reset_index()\nd["a"]\nd["b"]',
        'd = df.set_index("a").rolling(2).mean().reset_index()\nd["a"]',
        'd = (df.set_index("a") * 2).reset_index()\nd["a"]',
        'd = df.set_index("a").describe().reset_index()\nd["index"]',
        'd = df.set_index("k").corr().reset_index()\nd["index"]',
        'd = df.set_index(["a", "k"]).diff().reset_index(level="a")\nd["a"]',
        'd = df.set_index("a").abs()\nd.reset_index()["a"]',
        'o = pd.read_csv("f", names=["p", "q"])\n(o + 1)["p"]',
    ],
)
def test_shape_preserving_with_column_arguments_silent(body: str):
    assert missing(check(body)) == []
