"""Attribute-style column access: `df.a` reads the column 'a'."""

import pytest
from frame_check_core.attributes import PANDAS_ATTRIBUTES, may_be_column
from frame_check_core.checker import Checker

SETUP = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n'


def check(body: str) -> Checker:
    return Checker.check(SETUP + body)


def messages(fc: Checker) -> list[str]:
    return [d.message.splitlines()[0] for d in fc.diagnostics]


MISSING = "Column 'zz' does not exist on DataFrame 'df' (attribute access)."


@pytest.mark.parametrize(
    "body",
    [
        "df.zz",
        "x = df.zz",
        "df.zz.sum()",
        "print(df.zz)",
        "df.a + df.zz",
        "df.zz.name = 'x'",
        "df.zz[0]",
        "y = df.a.where(df.zz > 0)",
    ],
)
def test_missing_column_is_reported(body: str):
    assert messages(check(body)) == [MISSING]


def test_diagnostic_points_at_the_attribute():
    fc = check("x = df.zz")
    (diag,) = fc.diagnostics
    assert (diag.region.start.row, diag.region.start.col) == (3, 4)
    assert diag.region.col_span == len("df.zz")
    assert "Available columns: 'a', 'b', 'k'" in diag.message
    # The quick fix replaces a quoted label, which `df.zz` doesn't have
    assert diag.name_suggestion is None


def test_suggests_similar_column():
    fc = Checker.check(
        "import pandas as pd\ndf = pd.DataFrame({'price': [1]})\ndf.prices\n"
    )
    assert "Did you mean: 'price'?" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "body",
    [
        "df.a",
        "df.a.sum()",
        "df.a + df.b",
        "df['c'] = 1\ndf.c",
        "df = df.assign(c=1)\ndf.c",
        "df.assign(c=1).c",
        "df[df.a > 0].b",
        "df[['a', 'b']].a",
    ],
)
def test_existing_column_is_silent(body: str):
    assert messages(check(body)) == []


def test_attribute_reads_are_dependencies():
    fc = check("df['c'] = df.a + df.b")
    assert fc.diagnostics == []
    assert fc.dfs["df"].columns["c"] == {"a", "b"}


def test_missing_attribute_in_column_assignment():
    fc = check("df['c'] = df.a + df.zz")
    assert messages(fc) == ["Cannot assign to df['c']: column 'zz' does not exist."]
    assert "c" not in fc.dfs["df"].columns


def test_other_frame_attribute_in_column_assignment():
    fc = check("other = pd.DataFrame({'x': [1]})\ndf['c'] = other.x + other.zz")
    assert messages(fc) == [
        "Column 'zz' does not exist on DataFrame 'other' (attribute access)."
    ]
    assert "c" in fc.dfs["df"].columns


@pytest.mark.parametrize(
    "body",
    [
        "df['c'] = df.a + np.pi",
        "df['c'] = df['a'] + obj.value",
        "df['c'] = undefined.zz",
    ],
)
def test_non_frame_attributes_in_column_assignment(body: str):
    fc = check("import numpy as np\n" + body)
    assert fc.diagnostics == []
    assert "c" in fc.dfs["df"].columns


@pytest.mark.parametrize(
    "name",
    [
        "shape",
        "columns",
        "index",
        "T",
        "loc",
        "iloc",
        "at",
        "iat",
        "values",
        "dtypes",
        "empty",
        "size",
        "ndim",
        "sum",
        "plot",
        "style",
        "attrs",
        "flags",
        "sparse",
        # Series attributes: a tracked name may hold a Series (df = df.sum())
        "str",
        "dt",
        "name",
        # Removed in pandas 2 or 3
        "iteritems",
        "applymap",
        "swapaxes",
        # Registered by common libraries
        "hvplot",
        "progress_apply",
    ],
)
def test_pandas_attributes_are_silent(name: str):
    assert messages(check(f"x = df.{name}")) == []


@pytest.mark.parametrize("name", ["_zz", "__zz", "__dict__", "_mgr"])
def test_private_names_are_silent(name: str):
    assert messages(check(f"x = df.{name}")) == []


def test_columns_shadowing_methods():
    """A column named like a method isn't reachable as an attribute."""
    fc = Checker.check(
        "import pandas as pd\n"
        "df = pd.DataFrame({'sum': [1], 'count': [2]})\n"
        "df.sum()\n"
        "df.count\n"
    )
    assert fc.diagnostics == []


def test_called_attributes_are_silent():
    """Libraries add methods to DataFrames (pyjanitor, pandas_flavor)."""
    assert messages(check("df.clean_names()\ndf.zz(1).a")) == []


def test_invalid_identifier_label():
    """'my col' can't be read as an attribute: df.my_col is missing."""
    fc = Checker.check(
        "import pandas as pd\ndf = pd.DataFrame({'my col': [1]})\ndf.my_col\n"
    )
    assert messages(fc) == [
        "Column 'my_col' does not exist on DataFrame 'df' (attribute access)."
    ]


@pytest.mark.parametrize(
    "body",
    [
        # Sets an attribute, not a column (pandas warns for list-likes)
        "df.zz = 1",
        "df.zz = 1\nprint(df.zz)",
        "print(df.zz)\ndf.zz = 1",
        "df.zz += 1",
        "del df.zz",
        "setattr(df, 'zz', 1)\ndf.zz",
        "if hasattr(df, 'zz'):\n    df.zz",
        "x = getattr(df, 'zz', None) or df.zz",
        # The attribute may be set elsewhere (another object, another function)
        "def f(d):\n    d.zz = 1\nf(df)\ndf.zz",
    ],
)
def test_set_attributes_are_silent(body: str):
    assert messages(check(body)) == []


def test_unrelated_names_still_report():
    """Only attributes set on objects count, not variables named alike."""
    assert messages(check("zz = 1\nclass A:\n    zz = 1\ndf.zz")) == [MISSING]


@pytest.mark.parametrize(
    "body",
    [
        "try:\n    df.zz\nexcept AttributeError:\n    pass",
        "try:\n    df.zz\nexcept (KeyError, AttributeError):\n    pass",
        "try:\n    df.zz\nexcept Exception:\n    pass",
        "try:\n    df.zz\nexcept:\n    pass",
        "import pytest\nwith pytest.raises(AttributeError):\n    df.zz",
        "import contextlib\nwith contextlib.suppress(AttributeError):\n    df.zz",
    ],
)
def test_caught_attribute_errors_are_silent(body: str):
    assert messages(check(body)) == []


def test_key_error_handler_does_not_hide_attribute_errors():
    assert messages(check("try:\n    df.zz\nexcept KeyError:\n    pass")) == [MISSING]


@pytest.mark.parametrize(
    "registration",
    [
        "@pd.api.extensions.register_dataframe_accessor('zz')\nclass Z:\n    pass",
        "@register_dataframe_method\ndef zz(df):\n    pass",
        "pd.api.extensions.register_dataframe_accessor('zz')(object)",
    ],
)
def test_registered_extensions_are_silent(registration: str):
    assert messages(check(registration + "\ndf.zz.run")) == []


@pytest.mark.parametrize(
    "body",
    [
        # Unknown columns
        "df = pd.read_csv('f.csv')\ndf.zz",
        "df = load()\ndf.zz",
        "df = df.T\ndf.zz",
        "df.T.zz",
        "df.groupby('k').zz",
        "df.rolling(2).zz",
        "df.pipe(f).zz",
        # Not frames
        "s = df['a']\ns.zz",
        "df.a.zz",
        "df.iloc[0].zz",
        "df.loc[0, 'a'].zz",
        "for row in df.itertuples():\n    row.zz",
        "for i, row in df.iterrows():\n    row.zz",
        "obj.zz",
        "pd.zz",
    ],
)
def test_unknown_or_non_frames_are_silent(body: str):
    assert messages(check(body)) == []


def test_aliases_share_columns():
    assert messages(check("df2 = df\ndf2['c'] = 1\ndf.c\ndf2.zz")) == [
        "Column 'zz' does not exist on DataFrame 'df2' (attribute access)."
    ]


def test_quiet_in_function_bodies():
    """Enclosing frames are quiet in a function body, which may run later."""
    assert messages(check("def f():\n    return df.zz")) == []


def test_function_parameter_shadows_frame():
    assert messages(check("def f(df):\n    return df.zz")) == []


def test_reduction_series_is_indexed_by_columns():
    """df = df.sum() keeps the columns, as the index of a Series."""
    assert messages(check("df = df.sum()\ndf.a\ndf.zz")) == [MISSING]


def test_chained_frames():
    fc = check("df.assign(q=1).zz\ndf[df.a > 0].zz")
    assert messages(fc) == [
        "Column 'zz' does not exist on DataFrame 'df.assign(...)' (attribute access).",
        "Column 'zz' does not exist on DataFrame 'df[...]' (attribute access).",
    ]


def test_dropped_column():
    assert messages(check("df = df.drop(columns='a')\ndf.a")) == [
        "Column 'a' does not exist on DataFrame 'df' (attribute access)."
    ]


def test_allowlist_is_generous():
    assert len(PANDAS_ATTRIBUTES) > 200
    assert all(not name.startswith("_") for name in PANDAS_ATTRIBUTES)
    assert not may_be_column("shape")
    assert may_be_column("price")
