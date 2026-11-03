"""set_index: keys must be columns; reset_index restores them."""

import pytest
from frame_check_core.checker import Checker

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n'


def check(code: str) -> Checker:
    return Checker.check(FRAME + code)


def columns(fc: Checker, name: str) -> set:
    return set(fc.dfs[name].columns.keys())


# --- CRM-14: set_index ---


@pytest.mark.support(code="#CRM-14")
def test_crm_14_set_index_moves_column_into_index():
    fc = check('d = df.set_index("a")\nd["a"]\nd["b"]\n')
    assert columns(fc, "d") == {"b", "k"}
    assert len(fc.diagnostics) == 1
    assert "'a'" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "call",
    ['df.set_index("zz")', 'df.set_index(["a", "zz"])', 'df.set_index(keys="zz")'],
)
def test_set_index_reports_missing_keys(call: str):
    fc = check(f"d = {call}\n")
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "call",
    [
        'df.set_index(pd.Series([1], name="zz"))',
        'df.set_index(pd.Index([1], name="zz"))',
        "df.set_index([[1]])",
        'df.set_index(["a", pd.Series([1], name="zz")])',
        "df.set_index(keys)",
        "df.set_index(df.index)",
    ],
)
def test_set_index_non_label_keys_are_not_reported(call: str):
    fc = check(f"d = {call}\n")
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ('df.set_index("a")', {"b", "k"}),
        ('df.set_index(["a", "b"])', {"k"}),
        ('df.set_index("a", drop=False)', {"a", "b", "k"}),
        ('df.set_index("a", append=True)', {"b", "k"}),
        # Unresolved keys may name columns: keeping them is a superset
        ("df.set_index(keys)", {"a", "b", "k"}),
    ],
)
def test_set_index_columns_match_pandas(call: str, expected: set):
    fc = check(f"d = {call}\n")
    assert columns(fc, "d") == expected


def test_set_index_inplace():
    fc = check('df.set_index("a", inplace=True)\ndf["a"]\n')
    assert columns(fc, "df") == {"b", "k"}
    assert len(fc.diagnostics) == 1


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ('d = df.set_index("a").reset_index()', {"a", "b", "k"}),
        ('d = df.set_index(["a", "b"]).reset_index()', {"a", "b", "k"}),
        (
            'd = df.set_index("a", append=True).reset_index()',
            {"level_0", "a", "b", "k"},
        ),
        ('d = df.set_index("a").reset_index(names="p")', {"p", "b", "k"}),
        ('d = df.set_index(["a", "b"]).reset_index(names=["p", "q"])', {"p", "q", "k"}),
        ('d = df.set_index("a").reset_index(drop=True)', {"b", "k"}),
        ('i = df.set_index("a")\nd = i.reset_index()', {"a", "b", "k"}),
        ('i = df.set_index("a")\ni = i.head()\nd = i.reset_index()', {"a", "b", "k"}),
        ('d = df.set_index("a").assign(z=1).reset_index()', {"a", "b", "k", "z"}),
        # Replacing the index drops the old one
        ('d = df.set_index("a").set_index("b").reset_index()', {"b", "k"}),
        (
            'd = df.set_index("a").set_index("b", append=True).reset_index()',
            {"a", "b", "k"},
        ),
        ('d = df.set_index("a").reset_index().reset_index()', {"index", "a", "b", "k"}),
        (
            'd = df.copy()\nd.set_index("a", inplace=True)\nd = d.reset_index()',
            {"a", "b", "k"},
        ),
        ('d = df.set_index("a")\nd.reset_index(inplace=True)', {"a", "b", "k"}),
    ],
)
def test_reset_index_restores_set_index_columns(code: str, expected: set):
    """Verified against pandas: the index levels become columns again."""
    fc = check(code + '\nd["zz"]\n')
    assert columns(fc, "d") == expected
    assert len(fc.diagnostics) == 1


@pytest.mark.parametrize(
    "code",
    [
        # "cannot insert a, already exists" (ValueError)
        'd = df.set_index("a", drop=False).reset_index()',
        # Only some levels are moved
        'd = df.set_index(["a", "b"]).reset_index(level="a")',
        # The rows are renumbered: the index isn't "a" anymore
        'd = df.set_index("a").sort_values("b", ignore_index=True).reset_index()',
        'd = df.set_index("a").merge(df, on="b").reset_index()',
        "d = df.set_index(s).reset_index()",
        # The index is renamed in place, or may be
        'i = df.set_index("a")\ni.index.name = "q"\nd = i.reset_index()',
        'i = df.set_index("a")\ni.rename_axis("q", inplace=True)\nd = i.reset_index()',
        (
            'i = df.set_index("a")\n'
            'i.sort_values("b", inplace=True, ignore_index=True)\n'
            "d = i.reset_index()"
        ),
        (
            'i = df.set_index("a")\n'
            'def f():\n    i.set_index("b", inplace=True)\n'
            "d = i.reset_index()"
        ),
        'i = df.set_index("a")\nif c:\n    i = df.set_index("b")\nd = i.reset_index()',
        'i = df.set_index("a")\ni = i.groupby("k").first()\nd = i.reset_index()',
    ],
)
def test_reset_index_with_unknown_index_names_stops_tracking(code: str):
    fc = check(code + '\nd["zz"]\n')
    assert "d" not in fc.dfs
    assert fc.diagnostics == []


def test_reset_index_on_alias_changed_in_place():
    fc = check(
        'i = df.set_index("a")\nj = i\nj.reset_index(inplace=True)\n'
        'd = i.reset_index()\nd["index"]\n'
    )
    assert columns(fc, "i") == {"a", "b", "k"}
    assert columns(fc, "d") == {"index", "a", "b", "k"}
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "call",
    [
        'd.groupby("a").sum()',
        'd.sort_values("a")',
        'd.query("a > 0")',
        'd.value_counts("a")',
        'd.join(d, on="a", rsuffix="_r")',
    ],
)
def test_index_level_keys_after_set_index_are_not_reported(call: str):
    fc = check(f'd = df.set_index("a")\nx = {call}\n')
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "call",
    [
        'd.explode("a")',
        'd.duplicated("a")',
        'd.dropna(subset=["a"])',
        'd.drop(columns="a")',
        'd.at[1, "a"]',
        'd.to_csv(columns=["a"])',
    ],
)
def test_index_level_is_not_a_column_after_set_index(call: str):
    """These only accept columns (KeyError for an index level name)."""
    fc = check(f'd = df.set_index("a")\nx = {call}\n')
    assert len(fc.diagnostics) == 1
