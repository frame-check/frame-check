"""Non-string column labels (integers), and labels that aren't supported."""

import pytest
from frame_check_core.checker import Checker
from frame_check_core.formatting import format_diagnostic_rich
from frame_check_core.labels import Label, format_label, is_label, sorted_labels

SETUP = "import pandas as pd\n"


def _columns(code: str, name: str = "df") -> set[Label] | None:
    fc = Checker.check(SETUP + code)
    tracker = fc.dfs.get(name)
    return None if tracker is None else set(tracker.columns)


def _messages(code: str) -> list[str]:
    return [d.message for d in Checker.check(SETUP + code).diagnostics]


# --- Labels ---


def test_is_label_excludes_bool():
    assert is_label("A") and is_label(0)
    assert not any(is_label(v) for v in (True, False, 1.0, None, ("a", "b")))


def test_format_label_distinguishes_int_and_str():
    assert format_label(0) == "0"
    assert format_label("0") == "'0'"


def test_sorted_labels_mixed():
    assert sorted_labels(["b", 10, "a", 2]) == [2, 10, "a", "b"]


# --- Construction ---


@pytest.mark.parametrize(
    "code, expected",
    [
        ("df = pd.DataFrame({0: [1], 'a': [2]})", {0, "a"}),
        ("df = pd.DataFrame([{0: 1}, {'0': 2}])", {0, "0"}),
        ("df = pd.DataFrame([[1, 2], [3, 4]])", {0, 1}),
        ("df = pd.DataFrame([(1, 2), (3, 4)])", {0, 1}),
        # Shorter rows are padded with NaN
        ("df = pd.DataFrame([[1], [1, 2, 3]])", {0, 1, 2}),
        ("df = pd.DataFrame(['a', 'b'])", {0}),
        ("df = pd.DataFrame([])", set()),
        ("rows = [[1, 2]]\ndf = pd.DataFrame(rows)", {0, 1}),
        ("df = pd.DataFrame([[1, 2]], columns=['a', 0])", {"a", 0}),
        ("df = pd.DataFrame.from_records([(1, 2)])", {0, 1}),
        ("df = pd.DataFrame.from_dict({0: [1]})", {0}),
        ("df = pd.read_csv('f.csv', header=None, usecols=[0, 2])", {0, 2}),
    ],
)
def test_integer_columns_are_tracked(code: str, expected: set[Label]):
    assert _columns(code) == expected


@pytest.mark.parametrize(
    "code",
    [
        # Labels that aren't supported: the frame isn't tracked
        "df = pd.DataFrame({True: [1]})",
        "df = pd.DataFrame({1.5: [1]})",
        "df = pd.DataFrame({None: [1]})",
        "df = pd.DataFrame({-1: [1]})",
        "df = pd.DataFrame([[1, 2]], columns=[1.5, 2])",
        # Row widths that aren't literally known
        "df = pd.DataFrame([row, row])",
        "df = pd.DataFrame([[*row], [1]])",
        "df = pd.DataFrame([1.5, 2.5])",
        # Integers in usecols are positions; with a header the names are unknown
        "df = pd.read_csv('f.csv', usecols=[0, 'A'])",
        "df = pd.read_csv('f.csv', usecols=[0, 1])",
        "df = pd.read_csv('f.csv', header=None, names=['a', 'b'], usecols=[0, 1])",
        "df = pd.read_csv('f.csv', usecols=[*cols, 'A'])",
    ],
)
def test_unsupported_labels_are_not_tracked(code: str):
    assert _columns(code) is None


def test_bool_and_float_reads_are_not_checked():
    # True == 1 and 1.0 == 1: such keys aren't treated as labels
    code = "df = pd.DataFrame({1: [1]})\ndf[True]\ndf[1.0]\ndf[None]\n"
    assert _messages(code) == []


# --- Reads and diagnostics ---


def test_missing_integer_read_message():
    code = "df = pd.DataFrame({0: [1], 'a': [2], 10: [3]})\ndf[1]\n"
    assert _messages(code) == [
        "Column 1 does not exist on DataFrame 'df'.\n  Available columns: 0, 10, 'a'"
    ]


def test_suggestion_across_label_types():
    fc = Checker.check(SETUP + "df = pd.DataFrame({0: [1]})\ndf['0']\n")
    [diag] = fc.diagnostics
    assert "  Did you mean: 0?" in diag.message.splitlines()
    # Quick fixes replace the text between quotes, so only str -> str
    assert diag.name_suggestion is None
    rich = format_diagnostic_rich(diag, "x.py", color=False)
    assert "Did you mean 0?" in rich.splitlines()[0]


def test_suggestion_between_strings_unchanged():
    fc = Checker.check(SETUP + "df = pd.DataFrame({'Name': [1], 0: [2]})\ndf['Nmae']\n")
    [diag] = fc.diagnostics
    assert diag.message.splitlines()[1] == "  Did you mean: 'Name'?"
    assert diag.name_suggestion == "Name"


def test_read_on_method_chain():
    code = "df = pd.DataFrame({0: [1]})\ndf.assign(a=1)[0]\ndf.assign(a=1)[1]\n"
    [message] = _messages(code)
    assert message.startswith("Column 1 does not exist on DataFrame 'df.assign(...)'")


def test_assign_lambda_reads_integer_columns():
    code = "df = pd.DataFrame({0: [1]})\ndf = df.assign(b=lambda x: x[0] + x[1])\n"
    [message] = _messages(code)
    assert message.startswith("df.assign(): column 1 does not exist")


# --- Methods ---


@pytest.mark.parametrize(
    "stmt, expected",
    [
        ("df = df.rename(columns={0: 'z'})", {"z", 1, "a"}),
        ("df = df.rename(columns={'a': 2})", {0, 1, 2}),
        ("df = df.drop(columns=[0])", {1, "a"}),
        ("df.pop(0)", {1, "a"}),
        ("del df[0]", {1, "a"}),
        ("df.insert(0, 5, [1])", {0, 1, "a", 5}),
        ("df = df.set_axis(['x', 3], axis=1)", {"x", 3}),
        ("df = df.set_axis(['x'], axis=0)", {0, 1, "a"}),
        ("df = df.add_prefix('c')", {"c0", "c1", "ca"}),
        ("df = df.add_suffix('_s')", {"0_s", "1_s", "a_s"}),
        ("df = df.add_prefix('c', axis=0)", {0, 1, "a"}),
        ("df = df.filter(like='1')", {1}),
        ("df = df.filter(regex='^0')", {0}),
        ("df = df.reindex(columns=[0, 'b'])", {0, "b"}),
        ("df = df.melt(id_vars=[0])", {0, "variable", "value"}),
        ("df.loc[:, 7] = 1", {0, 1, "a", 7}),
    ],
)
def test_methods_with_integer_labels(stmt: str, expected: set[Label] | None):
    code = f"df = pd.DataFrame({{0: [1], 1: [2], 'a': [3]}})\n{stmt}\n"
    fc = Checker.check(SETUP + code)
    assert fc.diagnostics == []
    assert set(fc.dfs["df"].columns) == expected


@pytest.mark.parametrize(
    "stmt",
    [
        # A label we can't resolve may add any column
        "df.insert(0, name, [1])",
        "df = df.set_axis(names, axis=1)",
        # The chain before add_prefix can't be evaluated
        "df = df.foo().add_prefix('c')",
        "df = df.rename(columns={0: 1.5})",
        "df = df.rename(columns={0: name})",
    ],
)
def test_methods_with_unknown_labels_stop_tracking(stmt: str):
    assert _columns(f"df = pd.DataFrame({{0: [1]}})\n{stmt}\n") is None


@pytest.mark.parametrize(
    "stmt, message",
    [
        ("df.drop(columns=[5])", "df.drop(): column 5 does not exist"),
        ("df.sort_values(by=[1, 5])", "df.sort_values(): column 5 does not exist"),
        ("df.groupby(5)", "df.groupby(): column 5 does not exist"),
        ("df.dropna(subset=['0'])", "df.dropna(): column '0' does not exist"),
        ("df[[0, 5]]", "df[[...]]: column 5 does not exist"),
        ("df.melt(id_vars=[5])", "df.melt(): column 5 does not exist"),
    ],
)
def test_missing_integer_labels_in_methods(stmt: str, message: str):
    [reported] = _messages(f"df = pd.DataFrame({{0: [1], 1: [2]}})\n{stmt}\n")
    assert reported.startswith(message)


@pytest.mark.parametrize(
    "selector, expected",
    [
        ("df.columns != 0", {1, "a"}),
        ("df.columns == 'a'", {"a"}),
        ("df.columns.isin([0, 'a'])", {0, "a"}),
        ("df.columns.isin(['0'])", set()),
        # .str gives NaN for integer labels, which .loc rejects
        ("df.columns.str.startswith('a')", None),
        ("~df.columns.str.contains('a')", None),
    ],
)
def test_column_masks_with_integer_labels(selector: str, expected: set[Label] | None):
    code = (
        f"df = pd.DataFrame({{0: [1], 1: [2], 'a': [3]}})\ndf = df.loc[:, {selector}]\n"
    )
    assert _columns(code) == expected


def test_loc_single_integer_label_must_exist():
    code = "df = pd.DataFrame({0: [1]})\ndf.loc[:, 0]\ndf.loc[:, 5]\n"
    [reported] = _messages(code)
    assert reported.startswith("df.loc[...]: column 5 does not exist")


def test_merge_suffixes_format_integer_labels():
    code = """
a = pd.DataFrame({0: [1], 1: [2]})
b = pd.DataFrame({0: [1], 1: [3], 2: [4]})
m = a.merge(b, on=0)
j = a.join(b, lsuffix='_l', rsuffix='_r')
"""
    fc = Checker.check(SETUP + code)
    assert fc.diagnostics == []
    assert set(fc.dfs["m"].columns) == {0, "1_x", "1_y", 2}
    assert set(fc.dfs["j"].columns) == {"0_l", "1_l", "0_r", "1_r", 2}


def test_query_and_eval_with_integer_columns():
    code = "df = pd.DataFrame({0: [1], 'a': [2]})\ndf.query('a > 0')\ndf.eval('b = a + 1')\n"
    assert _messages(code) == []


# --- Values that change after their definition ---


@pytest.mark.parametrize(
    "code",
    [
        "rows = []\nfor i in range(3):\n    rows.append([i, i])\ndf = pd.DataFrame(rows)\ndf[1]\n",
        "rows = [[1]]\nrows[0].append(2)\ndf = pd.DataFrame(rows)\ndf[1]\n",
        "rows = [[1]]\nrows += [[1, 2]]\ndf = pd.DataFrame(rows)\ndf[1]\n",
    ],
)
def test_rows_built_after_their_definition(code: str):
    assert _messages(code) == []


def test_selecting_a_column_rebinds_to_a_series():
    # df is now a Series: df[0] is a row, not a column
    code = "df = pd.DataFrame({'A': [1, 2]})\ndf = df['A']\ndf[0]\n"
    assert _messages(code) == []
