"""Tests for DataFrame methods that keep all columns."""

import pytest
from frame_check_core.checker import Checker


@pytest.mark.parametrize(
    "call",
    [
        "copy()",
        "head(5)",
        "tail()",
        "sample(n=2)",
        "sort_values('A')",
        "sort_index()",
        "drop_duplicates()",
        "dropna()",
        "fillna(0)",
        "ffill()",
        "bfill()",
        "replace(1, 2)",
        "astype(float)",
        "round(2)",
        "abs()",
        "clip(0, 1)",
        "query('A > 0')",
        "nlargest(3, 'A')",
        "nsmallest(3, 'A')",
    ],
)
def test_method_keeps_columns(call: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{"A": [1], "B": [2]}})
df2 = df.{call}
df2["X"]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df2"].columns.keys()) == {"A", "B"}
    assert len(fc.diagnostics) == 1


def test_inplace_variant_returns_none():
    """df2 = df.fillna(0, inplace=True) binds None, not a DataFrame."""
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1]})
df2 = df.fillna(0, inplace=True)
"""
    fc = Checker.check(code)
    assert "df2" not in fc.dfs
    assert set(fc.dfs["df"].columns.keys()) == {"A"}


def test_chain_through_column_preserving_methods():
    """Chains through common methods keep being checked."""
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1], "B": [2]})
top = df.dropna().sort_values("A").head(10).assign(C=lambda x: x["A"] + x["Z"])
"""
    fc = Checker.check(code)
    assert set(fc.dfs["top"].columns.keys()) == {"A", "B", "C"}
    assert len(fc.diagnostics) == 1
    assert "column 'Z' does not exist" in fc.diagnostics[0].message


@pytest.mark.support(code="#CAM-16")
def test_cam_16_from_query_results():
    """df['new'] = df.query('A > 0')['B']"""
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1], "B": [2]})
df["new"] = df.query("A > 0")["B"]
df["other"] = df.query("A > 0")["Missing"]
df["new"]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns.keys()) == {"A", "B", "new", "other"}
    assert len(fc.diagnostics) == 1
    assert "Column 'Missing' does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "call",
    [
        "sort_values('X')",
        "sort_values(by=['A', 'X'])",
        "drop_duplicates(subset=['X'])",
        "drop_duplicates('X')",
        "dropna(subset=['X'])",
        "nlargest(3, 'X')",
        "nsmallest(3, columns=['X'])",
        "astype({'X': float})",
    ],
)
def test_missing_column_argument_is_reported(call: str):
    """These raise KeyError at runtime for unknown column labels."""
    code = f"""
import pandas as pd
df = pd.DataFrame({{"A": [1], "B": [2]}})
df2 = df.{call}
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 1
    assert "column 'X' does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "call",
    [
        "fillna({'X': 0})",
        "replace({'X': {1: 2}})",
        "round({'X': 1})",
        "sort_values(0, axis=1)",
        "sort_values(['A', 'B'])",
        "astype(float)",
    ],
)
def test_ignored_or_valid_column_argument_is_not_reported(call: str):
    """Unknown labels are ignored by these calls, or the labels exist."""
    code = f"""
import pandas as pd
df = pd.DataFrame({{"A": [1], "B": [2]}})
df2 = df.{call}
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 0


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("df.reset_index()", {"a", "index"}),
        ("df.reset_index(drop=True)", {"a"}),
        ("df.assign(index=1).reset_index()", {"a", "index", "level_0"}),
        ("df.reset_index(names='row')", {"a", "row"}),
    ],
)
def test_reset_index_matches_pandas(call: str, expected: set[str]):
    import pandas as pd

    assert set(eval(call, {"df": pd.DataFrame({"a": [1]})}).columns) == expected

    code = f"""
import pandas as pd
df = pd.DataFrame({{"a": [1]}})
out = {call}
"""
    fc = Checker.check(code)
    assert set(fc.dfs["out"].columns) == expected


def test_reset_index_then_read_index_column():
    """df = df.reset_index() adds the index column (was a false positive)."""
    code = """
import pandas as pd
df = pd.DataFrame({"a": [1]})
df = df.reset_index()
df["index"]
df.reset_index(inplace=True)
df["level_0"]
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 0


def test_reset_index_with_level_stops_tracking():
    code = """
import pandas as pd
df = pd.DataFrame({"a": [1]})
out = df.reset_index(level=0)
"""
    fc = Checker.check(code)
    assert "out" not in fc.dfs


SHAPE_PRESERVING = [
    "shift()",
    "shift(-1)",
    "shift(2, fill_value=0)",
    "shift(1, axis=1)",
    "shift(freq='D')",
    "diff()",
    "pct_change()",
    "cumsum()",
    "cumprod(axis=1)",
    "cummax()",
    "cummin()",
    "rank(pct=True)",
    "isna()",
    "isnull()",
    "notna()",
    "notnull()",
    "map(str)",
    "where(df > 0)",
    "where(df > 0, 0)",
    "mask(df.isna(), -1)",
    "interpolate()",
    "convert_dtypes()",
    "infer_objects()",
    "astype(str)",
    "add(1)",
    "mul(-2.5)",
    "rsub(1)",
    "gt(0)",
    "eq('x')",
    "add(df, fill_value=0)",
    "rolling(2).mean()",
    "rolling(3, min_periods=1).sum()",
    "expanding().max()",
    "ewm(span=2).mean()",
    "rolling(2).apply(sum)",
    "rolling(2).quantile(0.5)",
    "corr()",
    "cov(numeric_only=True)",
    "describe()",
    "describe(include='all')",
    "agg(['sum', 'mean'])",
    "aggregate(['min'])",
]


@pytest.mark.support(code="#EC-12")
@pytest.mark.parametrize("call", SHAPE_PRESERVING)
def test_shape_preserving_method_keeps_tracking(call: str):
    """The result has the same columns, or a subset (corr, describe, rolling)."""
    code = f"""
import pandas as pd
df = pd.DataFrame({{"a": [1], "b": [2.0], "k": ["x"]}})
d = df.{call}
d["zz"]
d["a"]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["d"].columns.keys()) == {"a", "b", "k"}
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "value",
    [
        "df + 1",
        "1 - df",
        "df * -1",
        "df ** 2",
        "-df",
        "~(df > 0)",
        "df > 0",
        "df == 'x'",
        "(df - 1) / 2",
        "df * df[['a']]",
    ],
)
def test_operation_with_scalar_or_frame_keeps_tracking(value: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{"a": [1], "b": [2.0]}})
d = {value}
d["zz"]
({value})["zz"]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["d"].columns.keys()) == {"a", "b"}
    assert len(fc.diagnostics) == 2


def test_operation_between_frames_aligns_on_the_union():
    code = """
import pandas as pd
df = pd.DataFrame({"a": [1]})
other = pd.DataFrame({"b": [1]})
d = df + other
e = df.mul(other)
d["b"]
e["b"]
d["zz"]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["d"].columns.keys()) == {"a", "b"}
    assert set(fc.dfs["e"].columns.keys()) == {"a", "b"}
    assert len(fc.diagnostics) == 1


def test_agg_dict_keys_must_be_columns():
    code = """
import pandas as pd
df = pd.DataFrame({"a": [1], "b": [2]})
d = df.agg({"a": ["sum", "mean"], "b": "max"})
s = df.agg({"zz": "sum"})
d["b"]
d["zz"]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["d"].columns.keys()) == {"a", "b"}
    assert "s" not in fc.dfs  # a Series
    assert len(fc.diagnostics) == 2
    assert "df.agg()" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "value",
    [
        # A list of periods gives suffixed columns ("a_1", "a_2")
        "df.shift([1, 2])",
        "df.shift(periods=[1, 2])",
        "df.shift(n)",
        # A Series aligns on the columns
        "df + s",
        "df.sub(df['a'], axis=0)",
        "df.add(other)",
        "df.add(1, level=0)",
        "df @ m",
        # Not reductions: MultiIndex columns, or a Series
        "df.agg([f])",
        "df.agg(['cumsum'])",
        "df.agg('sum')",
        "df.agg({'a': 'sum'})",
        "df.agg({'a': ['cumsum']})",
        "df.agg(['sum'], axis=1)",
        "df.rolling(2).agg(['sum', 'mean'])",
        "df.rolling(2).corr(other)",
        "df.rolling(2).mean(**kw)",
        "df.groupby('a').rolling(2).mean()",
        "df.pipe(lambda x: x)",
        "df.transform(f)",
        "df.where(df > 0, inplace=True)",
        # Not element-wise
        "'%s' % df",
        "df is df",
        "'a' in df",
        "0 < df < 1",
        "not df",
    ],
)
def test_unknown_result_columns_are_not_tracked(value: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{"a": [1], "b": [2]}})
d = {value}
d["a_1"]
d["zz"]
"""
    fc = Checker.check(code)
    assert "d" not in fc.dfs
    assert fc.diagnostics == []


def test_operation_on_outer_frame_is_quiet_in_function():
    """Inside a function, the frame may have changed before the call."""
    code = """
import pandas as pd
df = pd.DataFrame({"a": [1]})
def f():
    return (df + 1)["b"], (1 + df)["b"]
df["b"] = 1
f()
"""
    fc = Checker.check(code)
    assert fc.diagnostics == []


def test_corr_index_is_named_like_the_columns_axis():
    """reset_index names the column after the columns axis: unknown."""
    code = """
import pandas as pd
df = pd.read_csv("f.csv")
d = df.corr().reset_index()
d["index"]
"""
    fc = Checker.check(code)
    assert "d" not in fc.dfs
    assert fc.diagnostics == []


def test_operation_keeps_named_index():
    """(df + 1).reset_index() adds the index's name, which isn't known."""
    code = """
import pandas as pd
df = pd.DataFrame({"a": [1]}).set_index("a")
d = (df * 2).reset_index()
d["a"]
"""
    fc = Checker.check(code)
    assert "d" not in fc.dfs
    assert fc.diagnostics == []
