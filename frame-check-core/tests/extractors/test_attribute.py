import ast

import pytest
from frame_check_core.extractors import extract
from frame_check_core.extractors.attribute import extract_attribute_ref


def test_extract_attribute_ref():
    expr = ast.parse("df.amount", mode="eval").body
    res = extract_attribute_ref(expr)
    assert res is not None
    assert len(res) == 1
    assert res[0].df_name == "df"
    assert res[0].col_names == ["amount"]
    assert res[0].node is expr


@pytest.mark.parametrize(
    "code", ["df.shape", "df.sum", "df._private", "df.__dict__", "df.a.b", "f().a"]
)
def test_extract_attribute_ref_no_match(code: str):
    expr = ast.parse(code, mode="eval").body
    assert extract_attribute_ref(expr) is None


def test_extract_attribute_ref_store_context():
    target = ast.parse("df.amount = 1").body[0].targets[0]  # type: ignore[attr-defined]
    assert extract_attribute_ref(target) is None


def test_binop_mixes_subscripts_and_attributes():
    expr = ast.parse("df.price * df['quantity']", mode="eval").body
    refs = extract(expr)
    assert refs is not None
    assert sorted(col for ref in refs for col in ref.col_names) == [
        "price",
        "quantity",
    ]


def test_binop_with_pandas_attribute_does_not_match():
    expr = ast.parse("df.price * df.size", mode="eval").body
    assert extract(expr) is None
