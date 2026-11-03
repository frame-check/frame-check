"""Text readers given names=: read_csv, read_table, read_fwf."""

import pytest
from frame_check_core.checker import Checker

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n'


def check(code: str) -> Checker:
    return Checker.check(FRAME + code)


def columns(fc: Checker, name: str) -> set:
    return set(fc.dfs[name].columns.keys())


# --- DCMS-17: read_csv with names= ---


@pytest.mark.support(code="#DCMS-17")
def test_dcms_17_read_csv_names():
    fc = Checker.check(
        'import pandas as pd\ndf = pd.read_csv("f.csv", names=["a", "b"])\n'
        'df["a"]\ndf["zz"]\n'
    )
    assert columns(fc, "df") == {"a", "b"}
    assert len(fc.diagnostics) == 1


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ('pd.read_csv("f.csv", names=["a", "b"])', {"a", "b"}),
        ('pd.read_csv("f.csv", names=("a", "b"))', {"a", "b"}),
        ('pd.read_csv("f.csv", names=["a", "b"], header=0)', {"a", "b"}),
        ('pd.read_csv("f.csv", names=["a", "b"], header=None)', {"a", "b"}),
        ('pd.read_csv("f.csv", names=["a", "b"], index_col=False)', {"a", "b"}),
        ('pd.read_csv("f.csv", names=[0, 1])', {0, 1}),
        ('pd.read_csv("f.csv", names=["a", "b"], usecols=["a"])', {"a"}),
        ('pd.read_table("f.tsv", names=["a", "b"])', {"a", "b"}),
        ('pd.read_fwf("f.txt", names=["a", "b"])', {"a", "b"}),
        ('pd.read_table("f.tsv", usecols=["a", "b"])', {"a", "b"}),
    ],
)
def test_read_text_names_match_pandas(call: str, expected: set):
    fc = Checker.check(f"import pandas as pd\ndf = {call}\n")
    assert columns(fc, "df") == expected


@pytest.mark.parametrize(
    "call",
    [
        # Some names move into the index
        'pd.read_csv("f.csv", names=["a", "b"], index_col=0)',
        'pd.read_csv("f.csv", names=["a", "b"], index_col="a")',
        # Positions into the names (or the file)
        'pd.read_csv("f.csv", names=["a", "b"], usecols=[0])',
        'pd.read_csv("f.csv", names=["a", "b"], usecols=lambda c: c != "b")',
        # "Duplicate names are not allowed" (ValueError)
        'pd.read_csv("f.csv", names=["a", "a"])',
        # A TextFileReader, not a frame
        'pd.read_csv("f.csv", names=["a", "b"], chunksize=10)',
        'pd.read_csv("f.csv", names=["a", "b"], iterator=True)',
        'pd.read_csv("f.csv", names=cols)',
        'pd.read_csv("f.csv", names=["a", "b"], **opts)',
        # Excel column letters, not names
        'pd.read_excel("f.xlsx", usecols="A:C")',
    ],
)
def test_read_text_unknown_columns_stay_untracked(call: str):
    fc = Checker.check(f'import pandas as pd\ndf = {call}\ndf["zz"]\n')
    assert "df" not in fc.dfs
    assert fc.diagnostics == []
