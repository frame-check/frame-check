"""Recognize what gives a DataFrame, whatever its columns are."""

import ast

# pandas functions returning a DataFrame. With some arguments a few return
# something else, like a dict or an iterator (`sheet_name=None`,
# `chunksize=...`), but nothing that a list of labels can be selected from.
# Not read_pickle, which returns any object.
FRAME_FUNCTIONS = frozenset(
    {
        "DataFrame",
        "DataFrame.from_dict",
        "DataFrame.from_records",
        "concat",
        "crosstab",
        "get_dummies",
        "json_normalize",
        "melt",
        "merge",
        "merge_asof",
        "merge_ordered",
        "pivot",
        "pivot_table",
        "read_clipboard",
        "read_csv",
        "read_excel",
        "read_feather",
        "read_fwf",
        "read_gbq",
        "read_json",
        "read_orc",
        "read_parquet",
        "read_sas",
        "read_spss",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_stata",
        "read_table",
        "read_xml",
        "wide_to_long",
    }
)

# DataFrame methods returning a DataFrame, unless `inplace=True`
FRAME_METHODS = frozenset(
    {
        "abs",
        "add_prefix",
        "add_suffix",
        "assign",
        "astype",
        "bfill",
        "clip",
        "combine_first",
        "convert_dtypes",
        "copy",
        "corr",
        "cov",
        "describe",
        "diff",
        "drop",
        "drop_duplicates",
        "dropna",
        "explode",
        "ffill",
        "fillna",
        "filter",
        "head",
        "infer_objects",
        "interpolate",
        "isin",
        "isna",
        "isnull",
        "join",
        "mask",
        "melt",
        "merge",
        "nlargest",
        "notna",
        "notnull",
        "nsmallest",
        "pivot",
        "pivot_table",
        "query",
        "rank",
        "reindex",
        "rename",
        "rename_axis",
        "replace",
        "reset_index",
        "round",
        "sample",
        "select_dtypes",
        "set_axis",
        "set_index",
        "shift",
        "sort_index",
        "sort_values",
        "tail",
        "transpose",
        "truncate",
        "tz_convert",
        "tz_localize",
        "where",
    }
)


def returns_new_frame(call: ast.Call, method: str) -> bool:
    """Whether `call`, of the frame method `method`, returns a DataFrame."""
    return method in FRAME_METHODS and not any(
        # **kwargs may hold inplace=True
        kw.arg is None
        or (
            kw.arg == "inplace"
            and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
        )
        for kw in call.keywords
    )
