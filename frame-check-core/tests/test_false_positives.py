"""Code that runs without a missing column, and close variants that don't."""

import pytest
from frame_check_core.checker import Checker

HEADER = """\
import pandas as pd
df = pd.DataFrame({"a": [1], "k": [1]})
other = pd.DataFrame({"k": [1], "v": [2]})
"""


def lines(body: str) -> list[int]:
    """The lines of `body` with a diagnostic."""
    found = Checker.check(HEADER + body).diagnostics
    return [d.region.start.row - HEADER.count("\n") for d in found]


@pytest.mark.parametrize(
    "body",
    [
        # Conditions on the columns
        'if "b" in df.columns:\n    print(df["b"])\n',
        'if "b" not in df:\n    df["b"] = 0\nprint(df["b"])\n',
        'has_b = "b" in df.columns\nif has_b:\n    print(df["b"])\n',
        'x = df["b"] if "b" in df else 0\n',
        '"b" in df and print(df["b"])\n',
        'if {"a", "b"}.issubset(df.columns):\n    print(df["b"])\n',
        'if hasattr(df, "b"):\n    print(df.b)\n',
        # A caught KeyError
        'try:\n    df["b"]\nexcept KeyError:\n    pass\n',
        'import contextlib\nwith contextlib.suppress(KeyError):\n    df["b"]\n',
        # Ways out of a loop
        (
            'for i in range(3):\n    if i:\n        df["b"] = 1\n        break\n'
            'else:\n    df["b"] = 2\nprint(df["b"])\n'
        ),
        'while True:\n    df["b"] = 1\n    if c():\n        break\nprint(df["b"])\n',
        # A loop renaming what it renamed before
        'for i in range(3):\n    df = df.add_suffix("_x")\nprint(df["a_x_x_x"])\n',
    ],
)
def test_code_that_does_not_run_is_not_reported(body: str):
    assert lines(body) == []


@pytest.mark.parametrize(
    "body, line",
    [
        ('if "a" in df.columns:\n    print(df["b"])\n', 2),
        ('if "b" not in df:\n    print(df["b"])\n', 2),
        ('try:\n    df["b"]\nexcept ValueError:\n    pass\n', 2),
        ('try:\n    df["b"]\nexcept KeyError:\n    raise\n', 2),
        ('for i in range(3):\n    df["b"] = 1\n    df["c"]\n', 3),
        (
            'while True:\n    df["b"] = 1\n    if c():\n        break\nprint(df["c"])\n',
            5,
        ),
    ],
)
def test_code_that_runs_is_reported(body: str, line: int):
    assert lines(body) == [line]


@pytest.mark.parametrize(
    "body",
    [
        # Through a list, an attribute, a dict, a function
        'for d in [df, other]:\n    d["b"] = 1\nprint(df["b"])\n',
        'frames = {"x": df}\nframes["x"]["b"] = 1\nprint(df["b"])\n',
        'class A: pass\no = A()\no.df = df\no.df["b"] = 1\nprint(df["b"])\n',
        'def f(*args):\n    args[0]["b"] = 1\nf(df)\nprint(df["b"])\n',
        'def f():\n    df["b"] = 1\ndf = df.copy()\nf()\nprint(df["b"])\n',
        'best = df if c() else other\nbest["b"] = 1\nprint(df["b"])\n',
        # In an expression
        'c() and df.insert(0, "b", 1)\nprint(df["b"])\n',
        '[df.insert(0, c, 0) for c in ["b", "d"]]\nprint(df["b"])\n',
        # In a dict that is used later
        'row = {"a": 1}\nrows = [row]\nrow["b"] = 2\nprint(pd.DataFrame(rows)["b"])\n',
    ],
)
def test_frames_changed_without_their_name(body: str):
    assert lines(body) == []


def test_functions_are_noted_before_and_after_pandas_is_imported():
    code = (
        'def f():\n    df["b"] = 1\n'
        'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\nf()\nprint(df["b"])\n'
        'print(df["c"])\n'
    )
    assert [d.region.start.row for d in Checker.check(code).diagnostics] == [7]


@pytest.mark.parametrize(
    "body",
    [
        'df.rename(columns={"a": "b"}, inplace=flag())\nprint(df["a"], df["b"])\n',
        'opts = load()\ndf.rename(columns={"a": "b"}, **opts)\nprint(df["b"])\n',
        'df.drop(columns="b", errors=load())\n',
        'df.drop(columns="b", **load())\n',
        'print(df.set_index("k", drop=flag())["k"])\n',
        "df.dropna(axis=1, subset=[0])\n",
        "df.sort_values(0, axis=load())\n",
        'df.rename({"a": "b"}, axis=load())["b"]\n',
        "print(pd.concat([df, other], axis=1, ignore_index=flag())[0])\n",
        'pd.read_excel("x", usecols=["a"], sheet_name=None)["Sheet1"]\n',
        "args = load()\ndf.drop(*args, columns='b')\n",
    ],
)
def test_options_that_are_not_known(body: str):
    assert lines(body) == []


@pytest.mark.parametrize(
    "body",
    [
        'df.drop(columns="b", errors="raise")\n',
        'df.dropna(subset=["b"], inplace=flag())\n',
        'df.rename(columns={"a": "b"}, inplace=flag())["c"]\n',
        'df.set_index("k", drop=True)["k"]\n',
        'df.sort_values("b", axis=0)\n',
    ],
)
def test_options_that_do_not_matter(body: str):
    assert lines(body) == [1]


MAYBE = 'if c():\n    df["v"] = 1\n'


@pytest.mark.parametrize(
    "body, found",
    [
        # `v` gets a suffix only if both frames have it
        (MAYBE + 'm = df.merge(other, on="k")\nm["v"]\nm["v_x"]\n', []),
        (MAYBE + 'm = pd.merge(df, other, on="k")\nm["v"]\nm["v_y"]\n', []),
        (MAYBE + 'm = df[df["a"] > 0].merge(other, on="k")\nm["v"]\n', []),
        (MAYBE + 'x = df.rename(columns={"v": "w"})\n'
         'm = x.merge(x.copy(), on="k")\nm["w"]\n', []),
        (MAYBE + 'def f(x):\n    return x.merge(other, on="k")\nf(df)["v"]\n', []),
        # It has it for sure
        ('df["v"] = 1\nm = df.merge(other, on="k")\nm["v"]\n', [3]),
        (MAYBE + 'df["v"] = 1\nm = df.merge(other, on="k")\nm["v"]\n', [5]),
        (MAYBE + 'm = df[["k", "v"]].merge(other, on="k")\nm["v"]\n', [4]),
    ],
)  # fmt: skip
def test_merge_of_a_column_that_a_frame_may_lack(body: str, found: list[int]):
    assert lines(body) == found


@pytest.mark.parametrize(
    "body, found",
    [
        ('df[df.columns[0] + "_x"] = 1\nprint(df["a_x"])\n', []),
        ('df[[c + "_x" for c in df]] = 1\nprint(df["a_x"])\n', []),
        ('df.loc[:, f"{df.columns[0]}_x"] = 1\nprint(df["a_x"])\n', []),
        # These don't add columns
        ('df[df["a"] > 0] = 0\nprint(df["b"])\n', [2]),
        ('df[df.columns[1:]] = 0\nprint(df["b"])\n', [2]),
        ('df[[c for c in df if c != "k"]] = 0\nprint(df["b"])\n', [2]),
        ('df.loc[:, df.columns != "k"] = 0\nprint(df["b"])\n', [2]),
        ('df[df.select_dtypes("number").columns] = 0\nprint(df["b"])\n', [2]),
    ],
)
def test_keys_made_from_the_frame(body: str, found: list[int]):
    assert lines(body) == found


@pytest.mark.parametrize(
    "body, found",
    [
        ('df.assign(z=lambda d: d["b"] if "b" in d else 0)\n', []),
        ('df.assign(z=lambda d: [d["b"] for d in [{"b": 1}]])\n', []),
        ('df.assign(z=lambda d: d["a"] + d["b"])\n', [1]),
        ('df.merge(df, left_on=["a", "k"], right_on=["k", "a"])["a_x"]\n', []),
        ('df.merge(df, left_on=["a", "k"], right_on=["a", "k"])["a_x"]\n', [1]),
        ('df.groupby("k").quantile([0.1]).reset_index()["level_1"]\n', []),
        ('df.groupby("k").quantile(0.1).reset_index()["level_1"]\n', [1]),
        # The index is shared with the frame it's made from
        ('d = df * 2\nd.index.name = "id"\ndf.reset_index()["id"]\n', []),
        ('i = df.index\ni.name = "id"\ndf.reset_index()["id"]\n', []),
    ],
)
def test_other_cases(body: str, found: list[int]):
    assert lines(body) == found
