"""Feature tests for Edge Cases (EC)."""

import pandas as pd
import pytest
from frame_check_core.checker import Checker

# --- EC-1: MultiIndex columns ---


@pytest.mark.support(code="#EC-1")
def test_ec_1_multiindex_columns():
    """Assigning MultiIndex columns replaces the flat schema.

    Hierarchical labels aren't modeled, so the frame stops being tracked:
    reads by top-level label, by full tuple or level by level are not
    reported, and neither are the old flat names.
    """
    code = """
import pandas as pd
df = pd.DataFrame({'a': [1], 'b': [2], 'c': [3]})
df.columns = pd.MultiIndex.from_tuples([('A', 'one'), ('A', 'two'), ('B', 'one')])
df['A']
df[('A', 'one')]
df['A', 'two']
df['A']['one']
df.loc[:, ('B', 'one')]
df['B'] = df['A']['one'] * 2
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-1-1")
@pytest.mark.parametrize(
    "assignment",
    [
        "df.columns = pd.MultiIndex.from_tuples([('A', 'x'), ('B', 'y')])",
        "df.columns = pd.MultiIndex.from_product([['A'], ['x', 'y']])",
        "df.columns = pd.MultiIndex.from_arrays([['A', 'B'], ['x', 'y']])",
        "df.columns = pd.MultiIndex(levels=[['A'], ['x', 'y']], codes=[[0, 0], [0, 1]])",
        "df.columns = MultiIndex.from_tuples([('A', 'x'), ('B', 'y')])",
        "df.columns = [('A', 'x'), ('B', 'y')]",
        "df.columns = columns",
        "df = df.set_axis(pd.MultiIndex.from_tuples([('A', 'x'), ('B', 'y')]), axis=1)",
        "df = df.set_axis([('A', 'x'), ('B', 'y')], axis='columns')",
    ],
)
def test_ec_1_1_multiindex_constructors_stop_tracking(assignment: str):
    code = f"""
import pandas as pd
from pandas import MultiIndex
df = pd.DataFrame({{'a': [1], 'b': [2]}})
columns = pd.MultiIndex.from_tuples([('A', 'x'), ('B', 'y')])
{assignment}
df['A']
df[('A', 'x')]
df['A']['x']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-1-2")
@pytest.mark.parametrize(
    "creation",
    [
        "df = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([('A', 'x'), ('A', 'y')]))",
        "df = pd.DataFrame({('A', 'x'): [1], ('A', 'y'): [2]})",
    ],
)
def test_ec_1_2_frames_created_with_multiindex_columns_are_not_tracked(creation: str):
    code = f"""
import pandas as pd
{creation}
df['A']
df['A']['x']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-1-3")
@pytest.mark.parametrize(
    "block",
    [
        "if flag:\n    df.columns = pd.MultiIndex.from_tuples([('A', 'x'), ('B', 'y')])",
        "def f():\n    df.columns = pd.MultiIndex.from_tuples([('A', 'x'), ('B', 'y')])",
    ],
)
def test_ec_1_3_multiindex_assigned_in_a_branch_or_function(block: str):
    """The columns may or may not be a MultiIndex afterwards: untracked."""
    code = f"""
import pandas as pd
df = pd.DataFrame({{'a': [1], 'b': [2]}})
{block}
df['A']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


# --- EC-2: Rename operation ---


@pytest.mark.support(code="#EC-2")
def test_ec_2_rename_operation_columns():
    """df.rename"""
    code = """
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
df = df.rename(columns={'col1': 'cola', 'col2': 'colb'})
df['cola']
df['colb']
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns.keys()) == {"cola", "colb"}
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-1")
def test_ec_2_1_rename_inplace():
    """df.rename(columns=..., inplace=True)"""
    code = """
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
df.rename(columns={'col1': 'cola'}, inplace=True)
df['cola']
df['col2']
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns.keys()) == {"cola", "col2"}
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-2")
def test_ec_2_2_rename_mapper_axis_int():
    """df.rename({...}, axis=1)"""
    code = """
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
df = df.rename({'col1': 'cola'}, axis=1)
df['cola']
df['col2']
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns.keys()) == {"cola", "col2"}
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-3")
def test_ec_2_3_rename_mapper_axis_columns_str():
    """df.rename({...}, axis='columns')"""
    code = """
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
df = df.rename({'col1': 'cola'}, axis='columns')
df['cola']
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns.keys()) == {"cola", "col2"}
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-4")
def test_ec_2_4_rename_index_only_leaves_columns():
    """df.rename(index={...}) must not touch columns"""
    code = """
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
df = df.rename(index={0: 'first'})
df['col1']
df['col2']
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns.keys()) == {"col1", "col2"}
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-5")
def test_ec_2_5_rename_nonexistent_column_is_noop():
    """Renaming a key not in df.columns leaves df unchanged (errors='ignore' default)."""
    code = """
import pandas as pd
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
df = df.rename(columns={'missing': 'whatever'})
df['col1']
df['col2']
"""
    fc = Checker.check(code)
    df = fc.dfs.get("df")
    assert df is not None
    assert set(df.columns.keys()) == {"col1", "col2"}
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-6")
def test_ec_2_6_rename_with_opaque_mapping_no_false_positives():
    """When the mapping can't be resolved statically, the renamed columns are
    unknown, so the result is no longer tracked and nothing is reported."""
    code = """
import pandas as pd
import json
df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
mapping = json.loads('{"col1": "cola"}')
df = df.rename(columns=mapping)
df['cola']
df['col2']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-2-7")
@pytest.mark.parametrize(
    "call",
    [
        "df = df.rename(columns=str.upper)",
        "df = df.rename(str.upper, axis=1)",
        "df.rename(columns=str.upper, inplace=True)",
    ],
)
def test_ec_2_7_rename_with_callable_stops_tracking(call: str):
    """A callable renames every column; reading the new names isn't flagged."""
    code = f"""
import pandas as pd
df = pd.DataFrame({{'a': [1]}})
{call}
df['A']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


# --- EC-3: Set operations (df.columns = [...]) ---


@pytest.mark.support(code="#EC-3")
def test_ec_3_set_columns():
    """df.columns = ['A', 'B', 'C'] replaces the schema."""
    code = """
import pandas as pd
df = pd.DataFrame({'a': [1], 'b': [2], 'c': [3]})
df.columns = ['A', 'B', 'C']
df['A']
df['a']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns.keys()) == {"A", "B", "C"}
    assert len(fc.diagnostics) == 1
    assert "Column 'a' does not exist" in fc.diagnostics[0].message


@pytest.mark.support(code="#EC-3-1")
@pytest.mark.parametrize(
    "value",
    ["('A', 'B')", "names", "['x', 'y']"],
)
def test_ec_3_1_set_columns_from_tuple_or_variable(value: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{'a': [1], 'b': [2]}})
names = ('A', 'B')
df.columns = {value}
"""
    fc = Checker.check(code)
    expected = {"x", "y"} if "x" in value else {"A", "B"}
    assert set(fc.dfs["df"].columns.keys()) == expected


@pytest.mark.support(code="#EC-3-2")
@pytest.mark.parametrize(
    "value",
    [
        "df.columns.str.lower()",
        "[c.upper() for c in df.columns]",
        "load_names()",
    ],
)
def test_ec_3_2_unresolvable_names_stop_tracking(value: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{'a': [1], 'b': [2]}})
df.columns = {value}
df['A']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-3-3")
def test_ec_3_3_set_axis_columns():
    """df.set_axis([...], axis=1) returns a frame with the new labels."""
    code = """
import pandas as pd
df = pd.DataFrame({'a': [1], 'b': [2]})
renamed = df.set_axis(['A', 'B'], axis='columns')
same = df.set_axis(['r1'])
renamed['A']
renamed['a']
same['a']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["renamed"].columns) == {"A", "B"}
    assert set(fc.dfs["same"].columns) == {"a", "b"}
    assert len(fc.diagnostics) == 1
    assert "Column 'a' does not exist on DataFrame 'renamed'" in (
        fc.diagnostics[0].message
    )


@pytest.mark.support(code="#EC-3-4")
@pytest.mark.parametrize(
    "call",
    [
        "df = df.set_axis(names, axis=1)",
        "df = df.set_axis(load(), axis=1)",
        "df = df[pick(df)].set_axis(['A', 'B'], axis=1)",
        "df.set_axis(['A', 'B'], axis=1, inplace=True)",
    ],
)
def test_ec_3_4_set_axis_with_unknown_labels_stops_tracking(call: str):
    code = f"""
import pandas as pd
df = pd.DataFrame({{'a': [1], 'b': [2]}})
names = load_names()
{call}
df['A']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


# --- EC-4: Arithmetic operations ---


@pytest.mark.support(code="#EC-4")
def test_ec_4_arithmetic_operations():
    """df['C'] = df['A'] + df['B'] checks both operands."""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1], 'B': [2]})
df['C'] = df['A'] + df['B']
df['D'] = df['A'] * df['Z']
df['C']
"""
    fc = Checker.check(code)
    assert fc.dfs["df"].columns["C"] == {"A", "B"}
    assert len(fc.diagnostics) == 1
    assert "column 'Z' does not exist" in fc.diagnostics[0].message


# --- EC-5: String accessor ---


@pytest.mark.support(code="#EC-5")
def test_ec_5_string_accessor():
    """df[['first', 'last']] = df['name'].str.split(expand=True)"""
    code = """
import pandas as pd
df = pd.DataFrame({'name': ['Ada Lovelace']})
df[['first', 'last']] = df['name'].str.split(expand=True)
df['first']
df['last']
"""
    fc = Checker.check(code)
    assert {"first", "last"} <= set(fc.dfs["df"].columns.keys())
    assert len(fc.diagnostics) == 0


# --- EC-6: JSON normalization ---


@pytest.mark.support(code="#EC-6")
def test_ec_6_json_normalize():
    """pd.json_normalize(data) flattens nested keys into 'parent.child' columns."""
    code = """
import pandas as pd
data = [
    {'id': 1, 'name': {'first': 'Ada', 'last': 'Lovelace'}, 'tags': ['x']},
    {'id': 2, 'address': {'city': 'London', 'geo': {'lat': 51.5}}},
]
df = pd.json_normalize(data)
df['name.first']
df['address.geo.lat']
df['tags']
df['name']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {
        "id",
        "name.first",
        "name.last",
        "tags",
        "address.city",
        "address.geo.lat",
    }
    assert len(fc.diagnostics) == 1
    assert "Column 'name' does not exist" in fc.diagnostics[0].message


@pytest.mark.support(code="#EC-6-1")
@pytest.mark.parametrize(
    "args",
    [
        "{'a': 1, 'b': {'c': 2.5, 'd': {'e': None}}}",
        "[{'a': 1}, {'b': {'c': True}}]",
        "[{'a': 1, 'b': {}}, {'x': {'y': 'z'}}]",
        "{'a': {'b': {'c': 1}}}, sep='_'",
        "{'a': {'b': {'c': 1}}}, max_level=0",
        "{'a': {'b': {'c': 1}}}, max_level=1",
        "{'a': {'b': {'c': {}}}}, max_level=2",
        "{'a': {'b': {'c': {}}}}, max_level=3",
        "data={'a': {'b': 1}}, sep='/', max_level=None",
        "[]",
        "{}",
        "{'a.b': 1, 'a': {'b': 2}}",
        "{'a': [{'b': 1}], 'c': (1, 2)}",
        "{'a': {'b': 1}}, None, None, None, None, 'raise', '__'",
    ],
)
def test_ec_6_1_json_normalize_matches_pandas(args: str):
    """The flattened column names are the ones pandas creates."""
    expected = set(eval(f"pd.json_normalize({args})", {"pd": pd}).columns)
    fc = Checker.check(f"import pandas as pd\ndf = pd.json_normalize({args})\n")
    assert set(fc.dfs["df"].columns) == expected


@pytest.mark.support(code="#EC-6-2")
def test_ec_6_2_json_normalize_imported_from_pandas():
    code = """
from pandas import json_normalize
df = json_normalize({'a': {'b': 1}})
df['a.b']
df['a']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {"a.b"}
    assert len(fc.diagnostics) == 1
    assert "Column 'a' does not exist" in fc.diagnostics[0].message


@pytest.mark.support(code="#EC-6-3")
@pytest.mark.parametrize(
    "args",
    [
        # Data that isn't a literal
        "load()",
        "response.json()['items']",
        "records",
        # A value that may be a dict to flatten
        "{'a': payload}",
        "[{'a': 1}, {'b': fetch()}]",
        # Keys that aren't literal strings
        "{key: 1}",
        "{1: {'b': 2}}",
        "{'': {'b': 2}}",
        # Nested records, meta columns and prefixes
        "{'a': [{'b': 1}]}, record_path='a'",
        "{'a': [{'b': 1}]}, 'a'",
        "{'a': 1}, meta=['a']",
        "{'a': 1}, record_prefix='r_'",
        "{'a': 1}, meta_prefix='m_'",
        # Separator or depth that doesn't resolve
        "{'a': {'b': 1}}, sep=separator",
        "{'a': {'b': 1}}, max_level=depth",
        "{'a': {'b': 1}}, **options",
        # Items that aren't records
        "[{'a': 1}, None]",
        "['a', 'b']",
    ],
)
def test_ec_6_3_unknown_json_normalize_result_is_not_tracked(args: str):
    """When the flattened names can't be known, nothing is reported."""
    code = f"""
import pandas as pd
df = pd.DataFrame({{'old': [1]}})
df = pd.json_normalize({args})
df['a']
df['a.b']
df['r_a']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


@pytest.mark.support(code="#EC-6-4")
def test_ec_6_4_json_normalize_of_records_built_in_place():
    """Records appended after their definition make the result unknown."""
    code = """
import pandas as pd
records = []
for item in items:
    records.append({'id': item.id, 'meta': {'size': item.size}})
df = pd.json_normalize(records)
df['meta.size']
"""
    fc = Checker.check(code)
    assert "df" not in fc.dfs
    assert len(fc.diagnostics) == 0


# --- EC-10: Column assignment in chain ---


@pytest.mark.support(code="#EC-10")
def test_ec_10_column_assignment_in_chain():
    """df.assign(B=1).assign(C=lambda x: x['B']*2)"""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1]})
df = df.assign(B=1).assign(C=lambda x: x['B'] * 2)
df['C']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns.keys()) == {"A", "B", "C"}
    assert len(fc.diagnostics) == 0


# --- EC-11: Non-string column labels ---


@pytest.mark.support(code="#EC-11")
def test_ec_11_integer_dict_keys():
    """pd.DataFrame({0: [1], 1: [2]}): 0 and '0' are different columns"""
    code = """
import pandas as pd
df = pd.DataFrame({0: [1], 1: [2]})
df[0]
df[[0, 1]]
df[2]
df['0']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {0, 1}
    assert [d.message.splitlines()[0] for d in fc.diagnostics] == [
        "Column 2 does not exist on DataFrame 'df'.",
        "Column '0' does not exist on DataFrame 'df'.",
    ]


@pytest.mark.support(code="#EC-11")
def test_ec_11_positional_data():
    """pd.DataFrame([[1, 2], [3, 4]]) has columns 0 and 1"""
    code = """
import pandas as pd
df = pd.DataFrame([[1, 2], [3, 4]])
df[0] + df[1]
s = pd.DataFrame([1, 2, 3])
s[0]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {0, 1}
    assert set(fc.dfs["s"].columns) == {0}
    assert fc.diagnostics == []


@pytest.mark.support(code="#EC-11")
def test_ec_11_columns_set_to_integers():
    """df.columns = [0, 1]"""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1], 'B': [2]})
df.columns = [0, 1]
df[1]
df['A']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {0, 1}
    assert len(fc.diagnostics) == 1
    assert fc.diagnostics[0].message.startswith("Column 'A' does not exist")


@pytest.mark.support(code="#EC-11")
def test_ec_11_read_csv_without_header():
    """pd.read_csv(..., header=None, usecols=[0, 2]) keeps the positions as labels"""
    code = """
import pandas as pd
df = pd.read_csv('file.csv', header=None, usecols=[0, 2])
df[0]
df[2]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {0, 2}
    assert fc.diagnostics == []


@pytest.mark.support(code="#EC-11")
def test_ec_11_integer_column_assignment():
    """df[0] = ..., df['total'] = df[0] + df[1]"""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1]})
df[0] = 1
df[1] = df[0] * 2
df['total'] = df[0] + df[5]
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {"A", 0, 1}
    assert len(fc.diagnostics) == 1
    assert fc.diagnostics[0].message.startswith(
        "Cannot assign to df['total']: column 5 does not exist."
    )


# --- EC-14: Attribute-style column access ---


@pytest.mark.support(code="#EC-14")
def test_ec_14_attribute_access():
    """df.a reads column 'a'; df.zz raises AttributeError"""
    code = """
import pandas as pd
df = pd.DataFrame({'a': [1], 'b': [2]})
df['c'] = df.a + df.b
df.c.sum()
df.shape, df.T, df.sum()
df.zz
"""
    fc = Checker.check(code)
    assert fc.dfs["df"].columns["c"] == {"a", "b"}
    assert [d.message.splitlines()[0] for d in fc.diagnostics] == [
        "Column 'zz' does not exist on DataFrame 'df' (attribute access)."
    ]
    df = pd.DataFrame({"a": [1], "b": [2]})
    df["c"] = df.a + df.b
    with pytest.raises(AttributeError):
        _ = df.zz


# --- EC-15: Frames returned by local functions ---


@pytest.mark.support(code="#EC-15")
def test_ec_15_function_return():
    """A function defined in the module returning a frame it builds"""
    code = """
import pandas as pd
def load(path):
    df = pd.read_csv(path, usecols=['A', 'B'])
    return df.assign(C=df['A'] + df['B'])
df = load('file.csv')
df['C']
df['D']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {"A", "B", "C"}
    assert len(fc.diagnostics) == 1
    assert fc.diagnostics[0].message.startswith("Column 'D' does not exist")


@pytest.mark.support(code="#EC-15")
def test_ec_15_function_return_from_parameter():
    """A parameter inherits the schema of a known argument"""
    code = """
import pandas as pd
def clean(df):
    return df.dropna()
df = clean(pd.DataFrame({'A': [1]}))
df['D']
"""
    fc = Checker.check(code)
    assert set(fc.dfs["df"].columns) == {"A"}
    assert len(fc.diagnostics) == 1
    assert fc.diagnostics[0].message.startswith("Column 'D' does not exist")


# --- EC-16: Labels from named constants and loops ---


@pytest.mark.support(code="#EC-16")
def test_ec_16_named_constant_collections():
    """cols = ['A', 'X']; df[cols], df.drop(columns=cols); c = 'X'; df[c]"""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1], 'B': [2]})
cols = ['A', 'X']
c = 'Y'
df[cols]
df.loc[:, cols]
df.drop(columns=cols)
df[c]
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 4
    assert all("'X'" in d.message for d in fc.diagnostics[:3])
    assert "'Y'" in fc.diagnostics[3].message


@pytest.mark.support(code="#EC-16")
def test_ec_16_loops_over_literal_collections():
    """for c in ['A', 'X']: df[c]; [df[c] for c in cols]; df[c] = ... adds each label"""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1], 'B': [2]})
for c in ['A', 'X']:
    print(df[c].sum())
totals = [df[c].sum() for c in ('B', 'Y')]
for c in ['C', 'D']:
    df[c] = 0
df['C'] + df['D']
for c in df.columns:
    df[c]
"""
    fc = Checker.check(code)
    assert len(fc.diagnostics) == 2
    assert "'X'" in fc.diagnostics[0].message
    assert "'Y'" in fc.diagnostics[1].message
    assert set(fc.dfs["df"].columns) == {"A", "B", "C", "D"}


@pytest.mark.support(code="#EC-16")
def test_ec_16_guarded_or_changed_labels_stay_silent():
    """Guarded reads (if c in df), lists changed in place or passed on are unknown"""
    code = """
import pandas as pd
df = pd.DataFrame({'A': [1], 'B': [2]})
for c in ['A', 'X']:
    if c in df.columns:
        df[c] = df[c].fillna(0)
cols = ['A', 'X']
cols.remove('X')
df[cols]
other = ['A', 'Y']
fix(other)
df[other]
"""
    fc = Checker.check(code)
    assert fc.diagnostics == []
