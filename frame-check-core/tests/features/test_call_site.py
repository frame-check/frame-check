"""Call-site analysis for functions taking DataFrames."""

from textwrap import dedent

import pytest
from frame_check_core.checker import Checker

HEADER = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'


def check(body: str, *missing: str) -> None:
    diagnostics = Checker.check(HEADER + dedent(body)).diagnostics
    assert len(diagnostics) == len(missing), diagnostics
    for diagnostic, label in zip(diagnostics, missing, strict=True):
        assert diagnostic.message.startswith(f"Column '{label}' does not exist")


def test_read_inside_helper():
    check(
        """
        def read(frame):
            return frame["a"] + frame["typo"]
        read(df)
        """,
        "typo",
    )


@pytest.mark.parametrize("call", ["rename(df)", "df.pipe(rename)", "rename(frame=df)"])
def test_rename_result(call: str):
    check(
        f"""
        def rename(frame):
            return frame.rename(columns={{"a": "b"}})
        out = {call}
        out["b"]
        out["a"]
        df["a"]
        """,
        "a",
    )


def test_inplace_write_through_alias():
    check(
        """
        def add(frame):
            frame["b"] = frame["a"]
        alias = df
        add(alias)
        df["b"]
        alias["b"]
        df["missing"]
        """,
        "missing",
    )


def test_different_schemas_do_not_leak():
    check(
        """
        def enrich(frame):
            return frame.assign(extra=1)
        other = pd.DataFrame({"b": [1]})
        first = enrich(df)
        second = enrich(other)
        first["a"]
        second["b"]
        first["b"]
        second["a"]
        """,
        "b",
        "a",
    )


def test_early_return():
    check(
        """
        def enrich(frame, flag):
            if flag:
                return frame.assign(left=1)
            return frame.assign(right=1)
        result = enrich(df, flag=unknown)
        result["left"]
        result["right"]
        result["neither"]
        """,
        "neither",
    )


@pytest.mark.parametrize("call", ["second(first(df))", "df.pipe(first).pipe(second)"])
def test_nested_calls(call: str):
    check(
        f"""
        def first(x):
            return x.assign(b=1)
        def second(x):
            return x.drop(columns="a")
        out = {call}
        out["b"]
        out["a"]
        """,
        "a",
    )


def test_keyword_only_default_and_override():
    check(
        """
        def trim(frame, *, column="a"):
            return frame.drop(columns=column)
        data = pd.DataFrame({"a": [1], "b": [2]})
        left = trim(data)
        right = trim(data, column="b")
        left["b"]
        right["a"]
        left["a"]
        right["b"]
        """,
        "a",
        "b",
    )


def test_recursive_helper_stays_conservative():
    check(
        """
        def recurse(frame, count):
            if count:
                return recurse(frame.assign(b=1), count - 1)
            return frame
        result = recurse(df, 2)
        result["b"]
        """
    )


def test_unknown_caller_does_not_inherit_known_schema():
    check(
        """
        def enrich(frame):
            return frame.assign(extra=1)
        known = enrich(df)
        unknown = enrich(load())
        unknown["b"]
        known["b"]
        """,
        "b",
    )


def test_helper_calls_another_helper():
    check(
        """
        def inner(frame):
            return frame.rename(columns={"a": "b"})
        def outer(frame):
            return inner(frame).assign(c=1)
        result = outer(df)
        result["b"]
        result["c"]
        result["a"]
        """,
        "a",
    )


def test_local_rebinding_does_not_mutate_caller():
    check(
        """
        def update(frame):
            frame = frame.copy()
            frame["b"] = 1
        update(df)
        df["b"]
        """,
        "b",
    )


def test_identity_and_copy_remain_distinct():
    check(
        """
        def identity(x):
            return x
        def wrapper(x):
            return identity(x)
        def clone(x):
            return x.copy()
        temp = identity(pd.DataFrame({"a": [1]}))
        shared = wrapper(df)
        separate = clone(df)
        shared["b"] = 1
        df["b"]
        separate["b"]
    """,
        "b",
    )


def test_mutations_across_returns_and_aliases():
    check(
        """
        def change(x, flag):
            if flag:
                x["b"] = 1
                return
            x["c"] = 1
        alias = df
        change(df, unknown)
        alias["b"]
        alias["c"]
        alias["typo"]
    """,
        "typo",
    )


def test_same_frame_passed_twice():
    check(
        """
        def update(x, y):
            x["b"] = 1
            y["b"]
            y.drop(columns="a", inplace=True)
        update(df, df)
        df["b"]
        df["a"]
    """,
        "a",
    )


def test_argument_reads_precede_mutations():
    check(
        """
        def remove(x, before):
            x.drop(columns="a", inplace=True)
        remove(df, df["a"])
        df["a"]
    """,
        "a",
    )


def test_index_metadata():
    check(
        """
        def indexed(x):
            return x.set_index("a")
        out = indexed(df).reset_index()
        out["a"]
        out["bad"]
    """,
        "bad",
    )


@pytest.mark.parametrize(
    "body",
    [
        "def f(x): return f(x)",
        "def f(x): return g(x)\ndef g(x): return f(x)",
        "def f(x): return x\nf = other",
        "@decorate\ndef f(x): return x",
        "async def f(x): return x",
        "def f(x): yield x",
        "def f(x):\n    if condition: return x",
        "def f(x):\n    if condition: return x\n    return unknown()",
    ],
)
def test_unresolved_results(body):
    check(body + '\nout = f(df)\nout["unknown"]')


def test_direct_and_piped_diagnostics_are_deduplicated():
    check(
        """
        def read(x):
            return x["typo"]
        read(df)
        df.pipe(read)
    """,
        "typo",
    )


def test_order_survives_calls_without_cross_contaminating_cache():
    fc = Checker.check(
        HEADER
        + """
def clone(x):
    return x.copy()
first = pd.DataFrame({"b": [1], "a": [2]})
second = pd.DataFrame({"a": [1], "b": [2]})
one = clone(first)
two = second.pipe(clone)
three = clone(first)
"""
    )
    assert fc.dfs["one"].order == fc.dfs["three"].order == ("b", "a")
    assert fc.dfs["two"].order == ("a", "b")
    assert len(fc._summaries) == 2


def test_conflicting_order_keeps_labels():
    fc = Checker.check(
        HEADER
        + """
def select(x, flag):
    if flag:
        return x[["a", "b"]]
    return x[["b", "a"]]
out = select(pd.DataFrame({"a": [1], "b": [2]}), flag)
out["bad"]
"""
    )
    assert fc.dfs["out"].order is None
    assert set(fc.dfs["out"].columns) == {"a", "b"}
    assert len(fc.diagnostics) == 1


def test_order_invalidated_by_mutation():
    fc = Checker.check(
        HEADER
        + """
def change(x):
    x["b"] = 1
change(df)
"""
    )
    assert fc.dfs["df"].order is None


def test_pipeline_example():
    check(
        """
        def clean(df):
            return df.drop(columns=["internal_id"])
        def enrich(df):
            return df.assign(total=df["price"] * df["quantity"])
        sales = pd.DataFrame({"internal_id": [1], "price": [10], "quantity": [2]})
        result = sales.pipe(clean).pipe(enrich)
        result["total"]
        result["internal_id"]
        result["totla"]
    """,
        "internal_id",
        "totla",
    )


def test_conditional_alias_does_not_leave_stale_inputs():
    check(
        """
        def pick(left, right, flag):
            if flag:
                return left
            return right
        other = pd.DataFrame({"b": [2]})
        selected = pick(df, other, flag)
        selected["added"] = 1
        df["added"]
        other["added"]
        # Nor a stale result: df["late"] = 1 may add a column to it
        df["late"] = 1
        selected["late"]
    """
    )
