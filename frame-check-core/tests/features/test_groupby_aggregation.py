"""Feature tests for groupby aggregations.

Differential: each expression runs through pandas and through the checker on
the same frame, and the resulting column sets must match. Results whose
columns depend on the data or the dtypes (MultiIndex columns, numeric_only,
functions) must be untracked, and labels pandas rejects with a KeyError are
reported.
"""

import pytest
from frame_check_core.checker import Checker
from frame_check_core.labels import Label

SETUP = """
import pandas as pd
df = pd.DataFrame({"a": [1, 2], "b": [2.0, 3.0], "s": ["x", "y"], "k": ["x", "x"], "j": [1, 1]})
"""


def _pandas_columns(expr: str) -> set:
    """Run `expr` with real pandas on the SETUP frame (test-only snippets)."""
    namespace: dict = {}
    exec(SETUP, namespace)  # noqa: S102
    return set(eval(expr, namespace).columns)


def _check(body: str) -> Checker:
    return Checker.check(SETUP + body)


def _checker_columns(expr: str) -> set[Label] | None:
    fc = _check(f"out = {expr}\n")
    assert fc.diagnostics == []
    tracker = fc.dfs.get("out")
    return None if tracker is None else set(tracker.columns)


def _messages(fc: Checker) -> list[str]:
    return [d.message.splitlines()[0] for d in fc.diagnostics]


AGGREGATION_CASES = [
    # Named aggregation
    'df.groupby("k").agg(total=("a", "sum"))',
    'df.groupby("k", as_index=False).agg(total=("a", "sum"))',
    'df.groupby("k").agg(total=("a", "sum"), top=("s", "max"))',
    'df.groupby("k").agg(t=("k", "count"))',
    'df.groupby("k", as_index=False).agg(k=("b", "sum"))',
    'df.groupby("k").aggregate(total=("a", lambda x: 1))',
    'df.groupby("k")["a"].agg(total="sum", top="max")',
    'df.groupby("k", as_index=False)["a"].agg(total="sum")',
    'df.groupby(["k", "j"]).agg(n=("a", "count"))',
    # Dicts
    'df.groupby("k").agg({"a": "sum"})',
    'df.groupby("k", as_index=False).agg({"a": "sum", "b": "max"})',
    'df.groupby("k").agg({"k": "count"})',
    'df.groupby("k", as_index=False).agg({"k": "count"})',
    'df.groupby("k").agg({"a": "sum", "b": lambda x: x.max()})',
    'df.groupby("k")[["a", "b"]].agg({"a": "sum"})',
    'df.groupby("k").agg(func={"a": "sum"})',
    # Strings
    'df.groupby("k").agg("sum")',
    'df.groupby("k", as_index=False).agg("max")',
    'df.groupby("k")[["a"]].agg("nunique")',
    # Reductions
    'df.groupby("k").sum()',
    'df.groupby("k", as_index=False).sum()',
    'df.groupby(by="k").min()',
    'df.groupby(["k", "j"]).max()',
    'df.groupby(["k", "j"], as_index=False).count()',
    'df.groupby("k").first()',
    'df.groupby("k").last(skipna=False)',
    'df.groupby("k").nunique()',
    'df.groupby("k").sum(min_count=1)',
    'df.groupby("k").sum(numeric_only=False)',
    'df.groupby("k", sort=False, dropna=False, observed=True, group_keys=False).sum()',
    'df.groupby("k")[["a", "b"]].mean()',
    'df.groupby("k", as_index=False)[["a", "b"]].std()',
    'df.groupby("k")[["a", "k"]].sum()',
    'df.groupby("k", as_index=False)["a"].median()',
    'df.groupby("k", as_index=False)["k"].count()',
    'df.groupby("k", as_index=False).size()',
    'df.groupby("k", as_index=False)["a"].size()',
    'df.groupby("k", as_index=False).value_counts()',
    'df.groupby("k", as_index=False)["a"].value_counts(normalize=True)',
    # Transforms and filters
    'df.groupby("k")[["a", "b"]].cumsum()',
    'df.groupby("k").shift(1)',
    'df.groupby("k").rank(method="first")',
    'df.groupby("k").ffill()',
    'df.groupby("k").transform("max")',
    'df.groupby("k")[["a"]].transform("sum")',
    'df.groupby("k").head(1)',
    'df.groupby("k").tail()',
    'df.groupby("k").nth(0)',
    'df.groupby("k")[["a"]].head()',
    'df.groupby("k").filter(lambda g: True)',
    "df.groupby(level=0).head()",
    # Series made frames
    'df.groupby("k")["a"].sum().reset_index()',
    'df.groupby("k")["a"].sum().reset_index(name="t")',
    'df.groupby(["k", "j"])["a"].sum().reset_index()',
    'df.groupby("k")["a"].sum().to_frame()',
    'df.groupby("k")["a"].sum().to_frame("t")',
    'df.groupby("k")["a"].mean().to_frame(name="t")',
    'df.groupby("k").size().reset_index()',
    'df.groupby("k").size().reset_index(name="n")',
    'df.groupby("k").size().to_frame()',
    'df.groupby("k")["a"].size().reset_index()',
    'df.groupby("k")["a"].value_counts().reset_index()',
    'df.groupby("k").value_counts().reset_index()',
    'df.groupby("k")["a"].unique().reset_index()',
    'df["a"].value_counts().reset_index()',
    'df["a"].value_counts(normalize=True).reset_index()',
    'df["a"].value_counts(True).to_frame()',
    "df.value_counts().reset_index()",
    'df.value_counts(["a", "b"]).reset_index()',
    'df.value_counts("a", True).reset_index()',
    # Frames with a known index
    'df.groupby("k").sum().reset_index()',
    'df.groupby(["k", "j"]).agg(t=("a", "sum")).reset_index()',
    'df.groupby("k").agg({"a": "sum"}).reset_index(drop=True)',
    'df.groupby("k", as_index=False).agg(t=("a", "sum")).reset_index()',
    'df.groupby("k").sum().reset_index().drop(columns="k")',
]


@pytest.mark.support(code="#CAM-27")
@pytest.mark.parametrize("expr", AGGREGATION_CASES)
def test_cam_26_groupby_aggregation_matches_pandas(expr: str):
    assert _checker_columns(expr) == _pandas_columns(expr)


@pytest.mark.parametrize(
    "expr",
    [
        # MultiIndex columns
        'df.groupby("k").agg(["sum", "max"])',
        'df.groupby("k").agg({"a": ["sum"]})',
        'df.groupby("k").agg({"a": ("sum", "max")})',
        'df.groupby("k")["a"].agg(["sum", "max"])',
        "df.groupby('k').describe()",
        # Columns depending on dtypes or functions
        'df.groupby("k").sum(numeric_only=True)',
        'df.groupby("k").sum(True)',
        'df.groupby("k").agg({"a": np.sum})',
        'df.groupby("k").agg(f)',
        'df.groupby("k").apply(f)',
        'df.groupby("k").transform(f)',
        'df.groupby("k").shift([1, 2])',
        'df.groupby("k").pipe(f)',
        # Unknown keys
        'df.groupby(["k", "Z"]).sum()',
        'df.groupby(df["k"]).sum()',
        "df.groupby(key_func).sum()",
        "df.groupby(level=0).sum()",
        'df.groupby("k", False).sum()',
        'df.groupby(["k", "k"]).sum()',
        'df.groupby("k", as_index=flag).sum()',
        "df.groupby(keys).sum()",
        # Series
        'df.groupby("k")["a"].sum()',
        'df.groupby("k").size()',
        'df["a"].value_counts()',
        # Unknown index levels or names
        'df.groupby("k")["a"].cumsum().reset_index()',
        'df.groupby("k").head().reset_index()',
        'df.groupby("k")["a"].sum().to_frame(None)',
        'df.groupby("k")["k"].sum().reset_index()',
        'df.groupby("k").sum().reset_index(level=0)',
        'df["a"].value_counts(bins=2).reset_index()',
        'df.groupby("k")["a"].sum().reset_index(name=n)',
    ],
)
def test_unknown_groupby_results_are_not_tracked(expr: str):
    fc = _check(f"out = {expr}\n")
    assert fc.diagnostics == []
    assert "out" not in fc.dfs


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ('df.groupby("k")["zz"].sum()', "column 'zz' does not exist"),
        ('df.groupby("k")[["a", "zz"]].sum()', "column 'zz' does not exist"),
        ('df.groupby(df["k"])["zz"].sum()', "column 'zz' does not exist"),
        ('df.groupby(level=0)[["zz", "yy"]]', "columns 'zz', 'yy' do not exist"),
        ('df.groupby("k").agg(t=("zz", "sum"))', "column 'zz' does not exist"),
        ('df.groupby("k")[["a"]].agg(t=("b", "sum"))', "column 'b' does not exist"),
        ('df.groupby("k").agg({"zz": "sum"})', "column 'zz' does not exist"),
        ('df.groupby("k")[["a"]].agg({"k": "sum"})', "column 'k' does not exist"),
        ('df.groupby("k").sum()["k"]', "Column 'k' does not exist"),
        ('df.groupby("k").agg(t=("a", "sum"))["a"]', "Column 'a' does not exist"),
        ('df.groupby("k")["a"].sum().reset_index()["b"]', "Column 'b' does not exist"),
        ('df["a"].value_counts().reset_index()["a_count"]', "'a_count' does not"),
    ],
)
def test_missing_columns_are_reported(expr: str, message: str):
    with pytest.raises(KeyError):
        _pandas_columns(expr)
    fc = _check(f"{expr}\n")
    assert len(fc.diagnostics) == 1
    assert message in fc.diagnostics[0].message


def test_bound_aggregation_is_tracked():
    fc = _check(
        'g = df.groupby("k").agg(total=("a", "sum"), n=("b", "count"))\n'
        'g["total"]\n'
        'g["a"]\n'
    )
    assert set(fc.dfs["g"].columns) == {"total", "n"}
    assert _messages(fc) == ["Column 'a' does not exist on DataFrame 'g'."]


def test_rebinding_to_an_aggregation():
    fc = _check('df = df.groupby("k", as_index=False).sum()\ndf["s"]\ndf["zz"]\n')
    assert set(fc.dfs["df"].columns) == {"k", "a", "b", "s", "j"}
    assert _messages(fc) == ["Column 'zz' does not exist on DataFrame 'df'."]


def test_aggregation_index_is_named_by_the_keys():
    # The keys are index levels: groupby, merge and reset_index see them
    fc = _check(
        'g = df.groupby("k").sum()\n'
        'g.groupby("k").sum()\n'
        'g.merge(df, on="k")\n'
        "r = g.reset_index()\n"
        'r["k"]\n'
    )
    assert fc.diagnostics == []
    assert "r" not in fc.dfs


def test_reset_index_gives_a_default_index():
    fc = _check('g = df.groupby("k").sum().reset_index()\ng.groupby("zz").sum()\n')
    assert _messages(fc) == [
        "g.groupby(): column 'zz' does not exist on DataFrame 'g'."
    ]


def test_errors_in_loops_are_reported_once():
    fc = _check('for i in range(3):\n    x = df.groupby("k").agg(t=("zz", "sum"))\n')
    assert len(fc.diagnostics) == 1


def test_selection_after_a_column_is_added():
    fc = _check(
        'if c:\n    df["zz"] = 1\n'
        'x = df.groupby("k")["zz"].sum()\n'
        'y = df.groupby("k").agg(t=("zz", "sum"))\n'
    )
    assert fc.diagnostics == []
