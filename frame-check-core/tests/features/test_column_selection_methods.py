"""Feature tests for column selections (CRM-9, CRM-11, CRM-13), compared with pandas."""

import pandas as pd
import pytest
from frame_check_core.checker import Checker
from frame_check_core.labels import Label


def _pandas_columns(expr: str) -> set[str]:
    df = pd.DataFrame({"A": [1], "B": [2], "AB": [3]})
    return set(eval(expr, {"df": df}).columns)


def _checker_columns(expr: str) -> set[Label] | None:
    code = f"""
import pandas as pd
df = pd.DataFrame({{"A": [1], "B": [2], "AB": [3]}})
out = {expr}
"""
    fc = Checker.check(code)
    assert fc.diagnostics == []
    tracker = fc.dfs.get("out")
    return None if tracker is None else set(tracker.columns)


REINDEX_CASES = [
    'df.reindex(columns=["A", "Q"])',
    'df.reindex(["B", "Q"], axis=1)',
    'df.reindex(["B"], axis="columns")',
    "df.reindex(index=[0, 1])",
    "df.reindex([0, 1])",
]


@pytest.mark.support(code="#CRM-13")
@pytest.mark.parametrize("expr", REINDEX_CASES)
def test_crm_13_reindex_matches_pandas(expr: str):
    assert _checker_columns(expr) == _pandas_columns(expr)


def test_reindex_then_read_dropped_column():
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1], "B": [2]})
df = df.reindex(columns=["A"])
df["B"]
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 1
    assert "Column 'B' does not exist" in fc.diagnostics[0].message


def test_reindex_with_unresolved_labels_is_not_tracked():
    assert _checker_columns("df.reindex(columns=wanted)") is None


FILTER_CASES = [
    'df.filter(items=["A", "Q"])',
    'df.filter(["B"])',
    'df.filter(like="A")',
    'df.filter(regex="^A")',
    'df.filter(regex="B$")',
    "df.filter(items=[0], axis=0)",
    'df.filter(like="A", axis=1)',
]


@pytest.mark.support(code="#CRM-11")
@pytest.mark.parametrize("expr", FILTER_CASES)
def test_crm_11_filter_matches_pandas(expr: str):
    assert _checker_columns(expr) == _pandas_columns(expr)


@pytest.mark.parametrize(
    "expr",
    ["df.filter(items=wanted)", "df.filter(regex=pattern)", 'df.filter(regex="[")'],
)
def test_unresolvable_filter_is_not_tracked(expr: str):
    assert _checker_columns(expr) is None


@pytest.mark.parametrize(
    ("call", "missing"),
    [
        ('df.groupby("Z").sum()', "'Z'"),
        ('df.groupby(by="Z")["A"].mean()', "'Z'"),
    ],
)
def test_groupby_with_missing_key_is_reported(call: str, missing: str):
    with pytest.raises(KeyError):
        eval(call, {"df": pd.DataFrame({"A": [1], "B": [2]})})
    fc = Checker.check(
        f'import pandas as pd\ndf = pd.DataFrame({{"A": [1], "B": [2]}})\nx = {call}\n'
    )
    assert len(fc.diagnostics) == 1
    assert f"column {missing} does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "call",
    [
        'df.groupby("A").sum()',
        'df.groupby(["A", df["B"]]).sum()',
        'df.groupby(["A", "Z"]).sum()',  # a list may be group labels
        "df.groupby(level=0).sum()",
        "df.groupby(key_func).sum()",
        'df["C"] = df.groupby("A")["B"].transform("mean")',
    ],
)
def test_groupby_valid_keys_are_not_reported(call: str):
    stmt = call if call.startswith("df[") else f"x = {call}"
    fc = Checker.check(
        f'import pandas as pd\ndf = pd.DataFrame({{"A": [1], "B": [2]}})\n{stmt}\n'
    )
    assert fc.diagnostics == []


def _check(body: str) -> Checker:
    return Checker.check(
        f'import pandas as pd\ndf = pd.DataFrame({{"A": [1], "B": [2], "C": [3]}})\n{body}\n'
    )


# --- CRM-9: iloc selection ---


@pytest.mark.support(code="#CRM-9")
def test_crm_9_iloc_column_selection_stops_tracking():
    """df = df.iloc[:, [0, 1]]: column order isn't tracked, so the frame is dropped."""
    fc = _check('df = df.iloc[:, [0, 1]]\ndf["C"]\ndf["Z"]')
    assert "df" not in fc.dfs
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "selection",
    [
        "df.iloc[:, [0, 1]]",
        "df.iloc[:, 0:2]",
        "df.iloc[:, -1]",
        "df.iloc[0]",
        "df.iloc[0, :]",
        "df.iloc[rows]",
        "df.iloc[:, [0]].copy()",
        "df.iloc[:, [0]].rename(columns=str.lower)",
        "df[df.columns[:2]]",
        "df[list(df.columns[1:])]",
        'df["A"]',
        "df.at[0, 'A']",
        "df.iat[0, 0]",
    ],
)
def test_unknown_column_subset_stops_tracking(selection: str):
    """No stale schema: a column dropped by the selection isn't kept around."""
    fc = _check(
        f'df = {selection}\nother = pd.DataFrame({{"A": [1], "C": [2]}})\nm = df.merge(other, on="A")\nm["C"]'
    )
    assert "df" not in fc.dfs
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "selection",
    ["df.iloc[:2]", "df.iloc[[0, 1]]", "df.iloc[1:, :]", "df.iloc[[0], :].copy()"],
)
def test_iloc_row_selection_keeps_columns(selection: str):
    data = pd.DataFrame({"A": [1, 2], "B": [3, 4], "C": [5, 6]})
    expected = set(eval(selection, {"df": data}).columns)
    fc = _check(f'out = {selection}\nout["Z"]')
    out = fc.dfs.get("out")
    assert out is not None and set(out.columns) == expected
    assert len(fc.diagnostics) == 1
    assert "'Z' does not exist" in fc.diagnostics[0].message


def test_iloc_selection_into_new_name_is_not_tracked():
    fc = _check('out = df.iloc[:, [0]]\nout["B"]')
    assert "out" not in fc.dfs
    assert fc.diagnostics == []


# --- CRM-10: boolean mask over df.columns ---

MASK_CASES = [
    "df.loc[:, ~df.columns.str.startswith('temp')]",
    "df.loc[:, df.columns.str.startswith(('temp', 'A'))]",
    "df.loc[:, df.columns.str.endswith('2')]",
    "df.loc[:, df.columns.str.contains('^t.*1$')]",
    "df.loc[:, df.columns.str.contains('.', regex=False)]",
    "df.loc[:, df.columns.str.contains('b', case=False)]",
    "df.loc[:, df.columns != 'A']",
    "df.loc[:, df.columns == 'A']",
    "df.loc[:, 'B' != df.columns]",
    "df.loc[:, df.columns.isin(['A', 'Q'])]",
    "df.loc[:, ~df.columns.isin(('A',))]",
    "df.loc[:, (df.columns != 'A') & ~df.columns.str.endswith('2')]",
    "df.loc[:, (df.columns == 'A') | df.columns.str.startswith('temp')]",
    "df.loc[df['A'] > 0, df.columns != 'B']",
]


def _masked_frame() -> pd.DataFrame:
    return pd.DataFrame({"A": [1], "B": [2], "temp1": [3], "temp2": [4], "x.y": [5]})


@pytest.mark.support(code="#CRM-10")
def test_crm_10_boolean_mask():
    """df = df.loc[:, ~df.columns.str.startswith('temp')]"""
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1], "B": [2], "temp1": [3], "temp2": [4]})
df = df.loc[:, ~df.columns.str.startswith('temp')]
df["A"]
df["temp1"]
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns) == {"A", "B"}
    assert len(fc.diagnostics) == 1
    assert "'temp1' does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize("expr", MASK_CASES)
def test_column_mask_matches_pandas(expr: str):
    expected = set(eval(expr, {"df": _masked_frame()}).columns)
    code = f"""
import pandas as pd
df = pd.DataFrame({{"A": [1], "B": [2], "temp1": [3], "temp2": [4], "x.y": [5]}})
out = {expr}
"""
    fc = Checker.check(code)
    assert fc.diagnostics == []
    out = fc.dfs.get("out")
    assert out is not None and set(out.columns) == expected


def test_column_mask_after_if_keeps_possible_columns():
    """Columns that may exist before the mask may still exist after it."""
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1], "temp1": [2]})
if flag:
    df["B"] = 1
df = df.loc[:, ~df.columns.str.startswith("temp")]
df["B"]
df["temp1"]
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 1
    assert "'temp1' does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "mask",
    [
        "mask",
        "df.columns.str.startswith(prefix)",
        "df.columns.str.startswith(['temp'])",
        "df.columns.str.contains('[')",
        "df.columns.str.contains('temp', flags=2)",
        "df.columns.str.match('temp')",
        "other.columns != 'A'",
        "df.columns.isin(names)",
        "df.columns != 'A' if flag else df.columns == 'A'",
        "[True, False, True]",
        "lambda d: d.columns != 'A'",
        "df.columns[:2]",
        "'A':'B'",
        "['A', 'Q'][0]",
    ],
)
def test_unresolved_column_mask_stops_tracking(mask: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{"A": [1], "B": [2], "temp1": [3]}})
other = pd.DataFrame({{"A": [1]}})
df = df.loc[:, {mask}]
df["B"]
df["Z"]
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert fc.diagnostics == []


def test_loc_single_missing_column_is_reported():
    with pytest.raises(KeyError):
        pd.DataFrame({"A": [1]}).loc[:, "Z"]
    fc = _check('s = df.loc[:, "Z"]\nt = df.loc[0, "A"]')
    assert len(fc.diagnostics) == 1
    assert "column 'Z' does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "rows",
    [
        ":",
        "1:",
        "[0]",
        "df['A'] > 0",
        "~(df['A'] > 0)",
        "(df['A'] > 0) & (df['A'] < 5)",
    ],
)
def test_loc_missing_column_with_row_selection_is_reported(rows: str):
    # pandas raises KeyError: "Z" can only be a column here, even with a
    # MultiIndex
    frame = pd.DataFrame({"A": [1]})
    with pytest.raises(KeyError):
        frame.loc[frame["A"] > 0, "Z"]
    fc = _check(f'df.loc[{rows}, "Z"]')
    assert len(fc.diagnostics) == 1


def test_loc_scalar_row_and_label_may_be_a_multiindex_row():
    """With a MultiIndex, df.loc["x", "z"] is the row ("x", "z")."""
    index = pd.MultiIndex.from_tuples([("x", "z")])
    assert isinstance(pd.DataFrame({"A": [1]}, index=index).loc["x", "z"], pd.Series)
    code = """
import pandas as pd
df = pd.DataFrame({"jim": [0, 1], "joe": ["x", "z"], "A": [1, 2]})
df = df.set_index(["jim", "joe"])
df.loc[(1, "z")]
df.loc[1, "z"]
df.loc[key, "z"]
"""
    fc = Checker.check(code)
    assert fc.diagnostics == []


# --- CRM-12: drop_duplicates on the transposed frame ---


@pytest.mark.support(code="#CRM-12")
def test_crm_12_transposed_drop_duplicates_stops_tracking():
    """df = df.T.drop_duplicates().T: which columns survive depends on the data."""
    code = """
import pandas as pd
df = pd.DataFrame({"A": [1], "B": [1], "C": [2]})
df = df.T.drop_duplicates().T
df["B"]
df["Z"]
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "expr",
    [
        "df.T.drop_duplicates().T",
        "df.transpose().drop_duplicates().transpose()",
        "df.T.drop_duplicates(keep='last').T.copy()",
    ],
)
def test_transposed_drop_duplicates_is_not_tracked(expr: str):
    fc = _check(f'out = {expr}\nout["Z"]\ndf = {expr}\ndf["Z"]')
    assert "out" not in fc.dfs and "df" not in fc.dfs
    assert fc.diagnostics == []


def test_row_drop_duplicates_keeps_columns():
    fc = _check('df = df.drop_duplicates(subset=["A"])\ndf["B"]\ndf["Z"]')
    df = fc.dfs.get("df")
    assert df is not None and set(df.columns) == {"A", "B", "C"}
    assert len(fc.diagnostics) == 1
    assert "'Z' does not exist" in fc.diagnostics[0].message
