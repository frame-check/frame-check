"""Column labels written as f-strings whose parts are known (`f"c_{i}"`)."""

import pytest
from frame_check_core.checker import Checker


def check(body: str) -> Checker:
    return Checker.check('import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n' + body)


def messages(fc: Checker) -> list[str]:
    return [d.message for d in fc.diagnostics]


def test_assignment_adds_the_formatted_label():
    fc = check('i = 1\ndf[f"c_{i}"] = 1\ndf["c_1"]\ndf["zz"]\n')
    assert set(fc.dfs["df"].columns) == {"a", "c_1"}
    assert len(fc.diagnostics) == 1
    assert "'zz'" in fc.diagnostics[0].message


def test_reads_are_checked():
    fc = check('i = 1\ndf[f"a"]\ndf[f"c_{i}"]\ndf.assign(b=1)[f"c_{i}"]\n')
    assert len(fc.diagnostics) == 2
    assert all("'c_1'" in m for m in messages(fc))


def test_assignment_does_not_read():
    fc = check('i = 1\ndf[f"c_{i}"] = 1\n')
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    ("setup", "fstring", "label"),
    [
        ('p = "x"; i = 3', 'f"{p}_{i:02d}"', "x_03"),
        ("i = 3", 'f"a{i!r}"', "a3"),
        ('s = "b"', 'f"a{s!r}"', "a'b'"),
        ("w = 4", 'f"c{w:{w}}"', "c   4"),
        ("", "f\"{'lit'}\"", "lit"),
    ],
)
def test_formatting(setup: str, fstring: str, label: str):
    fc = check(f"{setup}\ndf = df.assign(**{{{fstring}: 1}})\n")
    assert set(fc.dfs["df"].columns) == {"a", label}


@pytest.mark.parametrize(
    ("setup", "fstring"),
    [
        ("", 'f"c_{load()}"'),
        ("v = 1.5", 'f"c_{v}"'),
        ("i = 1", 'f"c_{i + 1}"'),
        ('w = "a"', 'f"c_{w:d}"'),
        ("i = 1\nfor i in range(3):\n    pass", 'f"c_{i}"'),
    ],
)
def test_unknown_parts_stop_tracking(setup: str, fstring: str):
    fc = check(f"{setup}\ndf[{fstring}] = 1\ndf['zz']\n")
    assert "df" not in fc.dfs
    assert fc.diagnostics == []


@pytest.mark.parametrize("key", ['f"c_{i}"', "i"])
def test_loop_target_is_unknown_in_the_body(key: str):
    """The loop target takes every item, whatever it was before the loop."""
    fc = check(f'i = "c_1"\nfor i in ["c_0", "c_1"]:\n    df[{key}] = 1\ndf["c_0"]\n')
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "body",
    [
        'for df in frames:\n    print(df["zz"])\n',
        'for i, df in enumerate(frames):\n    print(df["zz"])\n',
        # Rebinding an alias leaves the other name's frame alone
        'df2 = df\nfor df2 in frames:\n    del df2["a"]\nprint(df["a"])\n',
    ],
)
def test_loop_target_frame_is_unknown(body: str):
    """A loop target holding a frame takes other values in the body."""
    assert messages(check(body)) == []
