"""Methods whose arguments name columns: explode, subset=, columns=, .at."""

import pytest
from frame_check_core.checker import Checker

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n'


def check(code: str) -> Checker:
    return Checker.check(FRAME + code)


def columns(fc: Checker, name: str) -> set:
    return set(fc.dfs[name].columns.keys())


# --- EC-13: column arguments ---


@pytest.mark.support(code="#EC-13")
def test_ec_12_column_arguments_must_exist():
    fc = check(
        'df.explode("zz")\n'
        'df.duplicated(subset=["a", "yy"])\n'
        'df.value_counts(subset="xx")\n'
        'df.at[0, "ww"]\n'
        'df.to_csv("out.csv", columns=["a", "vv"])\n'
    )
    assert len(fc.diagnostics) == 5
    for label, diag in zip(["zz", "yy", "xx", "ww", "vv"], fc.diagnostics, strict=True):
        assert f"'{label}'" in diag.message


@pytest.mark.parametrize(
    "call",
    [
        'df.explode("zz")',
        'df.explode(["a", "zz"])',
        'df.explode(column="zz")',
        'df.duplicated("zz")',
        'df.duplicated(subset=["a", "zz"])',
        'df.drop_duplicates(subset=["zz"])',
        'df.value_counts("zz")',
        'df.value_counts(subset="zz")',
        'df.at[0, "zz"]',
        'df.assign(z=1).at[0, "zz"]',
        'df.to_csv(columns=["zz"])',
        'df.to_string(columns=["a", "zz"])',
        'df.to_html(columns=["zz"])',
        'df.to_excel("f.xlsx", columns=["zz"])',
    ],
)
def test_missing_column_arguments_are_reported(call: str):
    fc = check(f"x = {call}\n")
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "call",
    [
        'df.explode("a")',
        'df.explode(["a", "b"])',
        "df.explode(col)",
        'df.duplicated(["a", "b"])',
        "df.duplicated()",
        'df.value_counts(["a", "k"])',
        # A list as long as the frame is used as group labels
        'df.value_counts(["zz"])',
        "df.value_counts()",
        'df.at[0, "a"]',
        "df.at[0, col]",
        'df.to_csv("out.csv")',
        'df.to_csv(columns=["a", "b"])',
        # A string is iterated over
        'df.to_csv(columns="ab")',
        "df.iat[0, 5]",
    ],
)
def test_valid_or_unknown_column_arguments_are_not_reported(call: str):
    fc = check(f"x = {call}\n")
    assert fc.diagnostics == []


def test_value_counts_accepts_index_level_names():
    fc = check('d = df.rename_axis("lvl")\nx = d.value_counts("lvl")\n')
    assert fc.diagnostics == []


def test_explode_keeps_columns():
    fc = check('d = df.explode("a")\nd["zz"]\n')
    assert columns(fc, "d") == {"a", "b", "k"}
    assert len(fc.diagnostics) == 1


def test_duplicated_and_value_counts_return_series():
    fc = check('d = df.duplicated()\ne = df.value_counts()\nd["zz"]\ne["zz"]\n')
    assert "d" not in fc.dfs and "e" not in fc.dfs
    assert fc.diagnostics == []


def test_at_assignment_creates_column():
    """pandas enlarges the frame: df.at[0, "new"] = 1 adds the column."""
    fc = check('df.at[0, "new"] = 1\ndf["new"]\nx = df.at[0, "new"]\n')
    assert "new" in columns(fc, "df")
    assert fc.diagnostics == []
