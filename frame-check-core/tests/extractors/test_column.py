import ast

import pytest
from frame_check_core.extractors.column import (
    extract_column_ref,
    extract_single_column_ref,
)


def test_extract_column_ref_single_column_ref():
    expr = ast.parse("df['amount']", mode="eval").body
    res = extract_column_ref(expr)
    assert res is not None
    assert len(res) == 1
    assert res[0].df_name == "df"
    assert res[0].col_names == ["amount"]


def test_extract_column_ref_list_column_ref():
    expr = ast.parse("df[['amount', 'price']]", mode="eval").body
    res = extract_column_ref(expr)
    assert res is not None
    assert len(res) == 1
    assert res[0].df_name == "df"
    assert res[0].col_names == ["amount", "price"]


def test_extract_column_ref_non_subscript_returns_none():
    expr = ast.parse("df.column", mode="eval").body
    res = extract_column_ref(expr)
    assert res is None


def test_extract_column_ref_integer_subscript():
    expr = ast.parse("df[0]", mode="eval").body
    res = extract_column_ref(expr)
    assert res is not None
    assert res[0].col_names == [0]


def test_extract_column_ref_mixed_label_list():
    expr = ast.parse("df[[0, 'a']]", mode="eval").body
    res = extract_column_ref(expr)
    assert res is not None
    assert res[0].col_names == [0, "a"]


@pytest.mark.parametrize("key", ["True", "1.5", "None", "('a', 'b')"])
def test_extract_column_ref_unsupported_label_returns_none(key: str):
    expr = ast.parse(f"df[{key}]", mode="eval").body
    assert extract_column_ref(expr) is None


def test_extract_column_ref_variable_subscript_returns_none():
    expr = ast.parse("df[col_name]", mode="eval").body
    res = extract_column_ref(expr)
    assert res is None


# Tests for extract_single_column_ref which returns a single ColumnRef.


def test_extract_single_column_ref_single_column_ref():
    expr = ast.parse("df['amount']", mode="eval").body
    res = extract_single_column_ref(expr)
    assert res is not None
    assert res.df_name == "df"
    assert res.col_names == ["amount"]


def test_extract_single_column_ref_list_column_ref():
    expr = ast.parse("df[['amount', 'price']]", mode="eval").body
    res = extract_single_column_ref(expr)
    assert res is not None
    assert res.df_name == "df"
    assert res.col_names == ["amount", "price"]


def test_extract_single_column_ref_non_subscript_returns_none():
    expr = ast.parse("df.column", mode="eval").body
    res = extract_single_column_ref(expr)
    assert res is None


def test_extract_single_column_ref_integer_subscript():
    expr = ast.parse("df[0]", mode="eval").body
    res = extract_single_column_ref(expr)
    assert res is not None
    assert res.col_names == [0]
