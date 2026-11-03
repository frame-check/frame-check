"""Tests for frames rebound to values derived from themselves (df = df...)."""

import pytest
from frame_check_core.checker import Checker


def check(body: str) -> Checker:
    return Checker.check(
        'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2]})\n' + body
    )


def messages(fc: Checker) -> list[str]:
    return [d.message for d in fc.diagnostics]


@pytest.mark.parametrize(
    "value",
    [
        # Column-changing steps whose result can't be computed
        "df[df['a'] > 0].rename(columns=str.upper)",
        "df[pick(df)].rename(columns={'a': 'A'})",
        "df[pick(df)].assign(A=1)",
        "df[pick(df)].reset_index()",
        "df.apply(lambda r: r, axis=1)",
        "df.pipe(f)",
        "df.dropna().pipe(f)",
        "df.foo()",
        "df.groupby('a').apply(f)",
        "df.groupby('a').agg(['sum'])",
        "df.agg([f])",
        "df.transform(f)",
        "df - df.mean(axis=1)",
        # Not derived through column-preserving steps
        "clean(df)",
        "df * weights",
        "df.a",
        "df.dropna() if x else other",
    ],
)
def test_unknown_result_stops_tracking(value: str):
    fc = check(f"df = {value}\ndf['A']\n")
    assert "df" not in fc.dfs
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "value",
    [
        "df[pick(df)]",
        "df[pick(df)].dropna().sort_values('a')",
        "df[pick(df)].reset_index(drop=True)",
        "df[pick(df)].rename(index={0: 1})",
        "df.interpolate().convert_dtypes()",
        "df.where(df > 0).shift(1)",
        "df.set_index('a')",
        "(df - df.mean()) / df.std()",
        "df > 0",
        "-df",
        "df.dropna() if x else df",
        "df.agg(['sum'])",
    ],
)
def test_column_subset_keeps_tracking(value: str):
    """These keep a subset of the columns: reads of other labels still fail."""
    fc = check(f"df = {value}\ndf['zz']\n")
    assert "df" in fc.dfs
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


def test_mask_then_rename_with_callable():
    """The schema doesn't go stale after a mask and an unknown rename."""
    fc = check("df = df[df['a'] > 0].rename(columns=str.upper)\nprint(df['A'])\n")
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "mask",
    [
        "df['a'] > 0",
        "~(df['a'] > 0)",
        "(df['a'] > 0) & (df['b'] < 1)",
        "df['a'].isin([1])",
        "df['a'].notna()",
        "df.a.between(0, 1)",
        "1:",
    ],
)
def test_row_selection_is_evaluated(mask: str):
    fc = check(f"df = df[{mask}].rename(columns={{'a': 'c'}})\ndf['c']\ndf['zz']\n")
    assert set(fc.dfs["df"].columns) == {"b", "c"}
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


def test_loc_row_selection_is_evaluated():
    fc = check("df2 = df.loc[df['a'] > 0]\ndf2['zz']\n")
    assert set(fc.dfs["df2"].columns) == {"a", "b"}
    assert len(fc.diagnostics) == 1


def test_masks_over_the_columns_are_not_row_selections():
    fc = check("df = df[df.columns != 'a']\n")
    assert "df" not in fc.dfs


def test_chained_read_after_row_selection():
    fc = check("df[df['a'] > 0]['b']\ndf.loc[df['a'] > 0]['zz']\n")
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


def test_chained_assignment_after_row_selection_is_not_a_read():
    """df[mask]["new"] = 1 sets a column on a copy: no KeyError."""
    fc = check("df[df['a'] > 0]['new'] = 1\n")
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "value",
    [
        "df.drop(columns='a').fillna(df['a'].mean())",
        "df.rename(columns={'a': 'c'}).assign(d=df['a'])",
        "df[df['a'] > 0].drop(columns='a')",
        "df.loc[df['a'] > 0, ['b']]",
    ],
)
def test_value_reads_see_the_frame_before_the_assignment(value: str):
    fc = check(f"df = {value}\n")
    assert fc.diagnostics == []


def test_value_errors_are_reported_once():
    fc = check("s = df.pop('zz')\ndf = df.drop(columns='zz')\n")
    assert len(fc.diagnostics) == 2
