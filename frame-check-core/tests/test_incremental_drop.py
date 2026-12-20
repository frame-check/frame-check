"""Regression cases for incremental schema updates."""

from frame_check_core.checker import Checker


def test_repeated_drop_preserves_alias_dependencies_and_order():
    checked = Checker.check("""
import pandas as pd
df = pd.DataFrame({"z": [1], "a": [2], "b": [3], "c": [4]})
df["z"] = df["b"]
other = df
df = df.drop(columns="a")
df = df.drop(["c"], axis=1)
other["a"]
df["c"]
""")
    assert checked.dfs["other"].order == ("z", "a", "b", "c")
    assert checked.dfs["df"].order == ("z", "b")
    assert checked.dfs["df"].columns["z"] == {"b"}
    assert len(checked.diagnostics) == 1
    assert "'c' does not exist" in checked.diagnostics[0].message


def test_drop_then_readd_does_not_restore_stale_order():
    checked = Checker.check("""
import pandas as pd
df = pd.DataFrame({"a": [1], "b": [2]})
df = df.drop(columns="a")
df["a"] = 3
""")
    assert checked.dfs["df"].order is None


def test_missing_drop_and_nested_read_report_once_each():
    checked = Checker.check("""
import pandas as pd
df = pd.DataFrame({"a": [1]})
df = df.drop(columns="missing")
df = df.assign(b=df["bad"])
""")
    assert len(checked.diagnostics) == 2
    assert "missing" in checked.diagnostics[0].message
    assert "bad" in checked.diagnostics[1].message
