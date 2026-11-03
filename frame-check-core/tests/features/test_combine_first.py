"""combine_first: the union of both frames' columns."""

import pytest
from frame_check_core.checker import Checker

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n'


def check(code: str) -> Checker:
    return Checker.check(FRAME + code)


def columns(fc: Checker, name: str) -> set:
    return set(fc.dfs[name].columns.keys())


# --- CAM-26: combine_first ---


@pytest.mark.support(code="#CAM-26")
def test_cam_26_combine_first_unions_columns():
    fc = check(
        'o = pd.DataFrame({"b": [1.0], "z": [3]})\n'
        'd = df.combine_first(o)\nd["z"]\nd["a"]\nd["zz"]\n'
    )
    assert columns(fc, "d") == {"a", "b", "k", "z"}
    assert len(fc.diagnostics) == 1


@pytest.mark.parametrize(
    "call",
    ["df.combine_first(other)", "df.combine_first(pd.Series([1]))"],
)
def test_combine_first_with_unknown_other_is_untracked(call: str):
    fc = check(f'd = {call}\nd["zz"]\n')
    assert "d" not in fc.dfs
    assert fc.diagnostics == []
