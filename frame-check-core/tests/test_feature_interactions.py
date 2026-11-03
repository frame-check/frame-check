"""Tests for combinations of features developed separately."""

import pytest
from frame_check_core.checker import Checker


def check(body: str) -> Checker:
    return Checker.check(
        "import pandas as pd\n"
        'df = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n' + body
    )


def missing(fc: Checker) -> list[str]:
    return [d.message.splitlines()[0] for d in fc.diagnostics]


# --- shape-preserving methods x column arguments / index tracking ---


@pytest.mark.parametrize(
    "body",
    [
        'df.shift().explode("zz")',
        '(df * 2).duplicated(subset=["zz"])',
        'd = df.cumsum()\nd.at[0, "zz"]',
        # set_index moves "a" into the index, shift keeps it there
        'd = df.set_index("a").shift()\nd.at[0, "a"]',
        'd = df.set_index("a")\nd.shift().explode("a")',
        'd = df.set_index("a").reset_index().shift()\nd["zz"]',
        'o = pd.read_csv("f", names=["p", "q"])\n(o + 1)["zz"]',
    ],
)
def test_shape_preserving_with_column_arguments_flagged(body: str):
    assert len(check(body).diagnostics) == 1


@pytest.mark.parametrize(
    "body",
    [
        # reset_index after a shape-preserving step restores the key column
        'd = df.set_index("a").shift().reset_index()\nd["a"]',
        'd = df.set_index("a").cumsum().reset_index()\nd["a"]\nd["b"]',
        'd = df.set_index("a").rolling(2).mean().reset_index()\nd["a"]',
        'd = (df.set_index("a") * 2).reset_index()\nd["a"]',
        'd = df.set_index("a").describe().reset_index()\nd["index"]',
        'd = df.set_index("k").corr().reset_index()\nd["index"]',
        'd = df.set_index(["a", "k"]).diff().reset_index(level="a")\nd["a"]',
        'd = df.set_index("a").abs()\nd.reset_index()["a"]',
        'o = pd.read_csv("f", names=["p", "q"])\n(o + 1)["p"]',
    ],
)
def test_shape_preserving_with_column_arguments_silent(body: str):
    assert missing(check(body)) == []


# --- groupby aggregations x set_index / reset_index / shape-preserving ---


@pytest.mark.parametrize(
    "body",
    [
        # "a" went into the index, so it's neither aggregated nor restored
        'd = df.set_index("a")\nd.groupby("k").sum().reset_index()["a"]',
        'd = df.set_index("a")\nd.groupby("k").agg(t=("a", "sum"))',
        # set_index replaces the group keys index
        'g = df.groupby("k").sum()\ng.set_index("a").reset_index()["k"]',
        'g = df.groupby("k").sum()\ng.at["x", "k"]',
        'g = df.groupby("k").sum()\ng.explode("k")',
        'g = df.groupby("k").cumsum()\ng["k"]',
        (
            'g = df.groupby("k", as_index=False).sum().set_index("k")\n'
            'g.reset_index()["zz"]'
        ),
    ],
)
def test_groupby_with_index_tracking_flagged(body: str):
    assert len(check(body).diagnostics) == 1


@pytest.mark.parametrize(
    "body",
    [
        # Grouping by an index level
        'd = df.set_index("a")\nr = d.groupby("a").sum().reset_index()\nr["a"]',
        'd = df.set_index("a")\nd.groupby("a")[["b"]].sum().reset_index()["a"]',
        (
            'd = df.set_index("a")\nd.groupby(["a", "k"]).agg(t=("b", "sum"))'
            '.reset_index()["a"]'
        ),
        'd = df.set_index("a")\nd.groupby("k").sum().reset_index()["k"]',
        # Shape-preserving steps keep the group keys index
        'g = df.groupby("k").sum().shift()\ng.reset_index()["k"]',
        'g = df.groupby("k").sum() * 2\ng.reset_index()["k"]',
        'g = df.groupby("k")[["a"]].rolling(2).mean()\ng.reset_index()["k"]',
        (
            'g = df.groupby("k", as_index=False).sum().set_index("k")\n'
            'g.reset_index()["k"]'
        ),
        'g = df.groupby(["k", "a"]).sum()\ng.reset_index(level="k")["k"]',
    ],
)
def test_groupby_with_index_tracking_silent(body: str):
    assert missing(check(body)) == []


# --- attribute access x shape-preserving / groupby / set_index ---


@pytest.mark.parametrize(
    "body",
    [
        "df.shift().zz",
        "d = df.shift()\nd.zz",
        "df.rolling(2).mean().zz",
        'g = df.groupby("k").sum()\ng.zz',
        # Index levels aren't attributes
        'g = df.groupby("k").sum()\ng.k',
        'd = df.set_index("a")\nd.a',
        'df.groupby("k").agg(t=("a", "sum")).zz',
        'o = pd.read_csv("f", names=["p", "q"])\no.zz',
        "df.combine_first(df).zz",
    ],
)
def test_attribute_access_with_other_features_flagged(body: str):
    assert len(check(body).diagnostics) == 1


@pytest.mark.parametrize(
    "body",
    [
        "d = df.shift()\nd.a",
        'g = df.groupby("k").sum()\ng.a',
        'd = df.set_index("a").reset_index()\nd.a',
        'df.groupby("k").a.sum()',
        'df.groupby("k").sum().reset_index().k',
        'df.groupby("k").agg(t=("a", "sum")).t',
        'o = pd.read_csv("f", names=["p", "q"])\no.p',
        "df.value_counts().reset_index().count",
        "df.cumsum().cumsum",
        'df.groupby("k").sum().index',
        'd = df.set_index("a")\nd.index.name',
    ],
)
def test_attribute_access_with_other_features_silent(body: str):
    assert missing(check(body)) == []
