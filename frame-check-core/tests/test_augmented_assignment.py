"""`x op= y` reads `x` before writing it."""

import pytest
from frame_check_core import Checker

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2]})\n'


def headers(code: str) -> list[str]:
    return [d.message.splitlines()[0] for d in Checker.check(FRAME + code).diagnostics]


@pytest.mark.parametrize(
    "code",
    [
        'df["zz"] += 1',
        'df["zz"] |= 1',
        'key = "zz"\ndf[key] += 1',
        'df[["a", "zz"]] += 1',
        'df.loc[:, "zz"] += 1',
        'df.loc[df["a"] > 0, ["a", "zz"]] += 1',
        'df.at[0, "zz"] += 1',
        'x = df\nx["zz"] += 1',
        'for _ in range(2):\n    df["zz"] += 1',
        'def f(x):\n    x["zz"] += 1\nf(df)',
        'df.assign(q=1)["zz"] += 1',
        'df[df["zz"] > 0] += 1',
        'df["a"] += df["zz"]',
    ],
)
def test_missing_target_is_reported_once(code: str):
    with pytest.raises(KeyError):
        exec(FRAME + code, {})  # noqa: S102
    (header,) = headers(code)
    assert "'zz'" in header


@pytest.mark.parametrize(
    "code",
    [
        'df["a"] += 1\ndf["a"]',
        'df[["a", "b"]] += 1',
        'df.loc[0, "a"] += 1',
        'df.at[0, "a"] += 1',
        "df.a += 1",
        'df[df["a"] > 0] += 1',
        "df.index += 1",
        "df.iloc[0, 0] += 1",
        'df += 1\ndf["a"]',
        'counts = {"zz": 0}\ncounts["zz"] += 1',
        # Changing a list of labels
        'cols = ["a"]\ncols[0] += "x"\ndf["ax"] = 1\ndf[cols]',
        # The new names aren't known
        'df.columns += "_x"\ndf["a_x"]',
    ],
)
def test_valid_code_is_quiet(code: str):
    exec(FRAME + code, {})  # noqa: S102
    assert headers(code) == []
