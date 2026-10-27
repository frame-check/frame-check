from .dataframe import (
    MELT_PARAMS,
    MERGE_PARAMS,
    PIVOT_TABLE_PARAMS,
    bind_positional,
    melt_columns,
    merge_columns,
    pivot_error,
    pivot_table_error,
    reshape_error,
)
from .models import DF, PD, UNPACKED, PDFuncResult, Result, Unknown, idx_or_key


@PD.register("DataFrame")
def pd_dataframe(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    # columns= defines the result exactly, whatever the data: it names the
    # columns of list/array data and selects (or adds as NaN) for dicts/frames
    if len(args) > 2 or "columns" in keywords:
        columns_arg = idx_or_key(args, keywords, idx=2, key="columns")
        if columns_arg is not None:
            labels = _string_list(columns_arg)
            return (set(labels) if labels is not None else None), None

    if not args and "data" not in keywords:
        # pd.DataFrame() / pd.DataFrame(index=[...]): no columns yet
        return set(), None

    data = idx_or_key(args, keywords, idx=0, key="data")
    match data:
        case DF():
            # Copy constructor: pd.DataFrame(other_df)
            return set(data.columns), None
        case dict():
            return _dict_columns(data), None
        case list():
            columns: set[str] = set()
            for item in data:
                if not isinstance(item, dict):
                    return None, None
                if (item_columns := _dict_columns(item)) is None:
                    return None, None
                columns |= item_columns
            return columns, None
        case _:
            return None, None


# Note: both read_csv and read_excel have the same usecols handling
# hence we can re-use the same function
@PD.register("read_csv")
@PD.register("read_excel")
def pd_read_csv_and_excel(
    args: list[Result], keywords: dict[str, Result]
) -> PDFuncResult:
    usecols = idx_or_key(args, keywords, key="usecols")
    match usecols:
        case str():
            return {usecols}, None
        case list():
            # Flatten and resolve variables (if a variable is a list, expand it)
            cols = set()
            for col in usecols:
                if isinstance(col, str):
                    cols.add(col)
                elif isinstance(col, list):
                    cols.update(x for x in col if isinstance(x, str))
            return cols, None
        case _:
            return None, None


@PD.register("read_json")
def pd_read_json(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.read_json() - cannot determine columns statically."""
    # read_json doesn't have usecols parameter
    # Columns depend on the JSON data which we can't know statically
    return None, None


@PD.register("read_parquet")
def pd_read_parquet(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.read_parquet() - uses 'columns' parameter."""
    columns = idx_or_key(args, keywords, key="columns")
    match columns:
        case list():
            cols = {col for col in columns if isinstance(col, str)}
            return cols, None
        case _:
            # No columns specified - all columns loaded but we don't know which
            return None, None


@PD.register("merge")
def pd_merge(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.merge(left, right, ...) like left.merge(right, ...)."""
    left = idx_or_key(args, keywords, idx=0, key="left")
    if not isinstance(left, DF):
        return None, None
    right = idx_or_key(args, keywords, idx=1, key="right")
    params = bind_positional(args[2:], keywords, MERGE_PARAMS)
    return merge_columns(left.columns, left.label, right, params)


@PD.register("concat")
def pd_concat(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.concat([df1, df2, ...]) for tracked frames."""
    objs = idx_or_key(args, keywords, idx=0, key="objs")
    if UNPACKED in keywords:
        return None, None
    if not (isinstance(objs, list) and objs and all(isinstance(o, DF) for o in objs)):
        # Series, dicts or unresolved frames: columns unknown
        return None, None
    frames = [o.columns for o in objs if isinstance(o, DF)]

    axis = keywords.get("axis", 0)
    if axis in (0, "index"):
        if keywords.get("join", "outer") == "inner":
            return set.intersection(*frames), None
        return set.union(*frames), None
    if axis in (1, "columns"):
        if "keys" in keywords or keywords.get("ignore_index") is True:
            # MultiIndex or renumbered columns
            return None, None
        return set.union(*frames), None
    return None, None


def _dict_columns(data: dict) -> set[str] | None:
    """
    Column labels from the keys of a dict of columns.

    None when a key can't be resolved (a variable we don't know, or a tuple
    key creating MultiIndex columns): the columns are then unknown.
    """
    if any(key is Unknown for key in data):
        return None
    return {key for key in data if isinstance(key, str)}


def _string_list(value: Result) -> list[str] | None:
    """Return `value` as a list of column names if it is one, else None."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return [v for v in value if isinstance(v, str)]
    return None


@PD.register("DataFrame.from_dict")
def pd_dataframe_from_dict(
    args: list[Result], keywords: dict[str, Result]
) -> PDFuncResult:
    """Handle pd.DataFrame.from_dict(data, orient="columns", dtype, columns)."""
    data = idx_or_key(args, keywords, idx=0, key="data")
    given = "orient" in keywords or len(args) > 1
    orient = idx_or_key(args, keywords, idx=1, key="orient") if given else "columns"
    if orient == "columns" and isinstance(data, dict):
        return _dict_columns(data), None
    if orient == "index":
        # Keys become the index; columns come from columns= if given
        labels = _string_list(idx_or_key(args, keywords, idx=3, key="columns"))
        return (set(labels) if labels is not None else None), None
    return None, None


@PD.register("DataFrame.from_records")
def pd_dataframe_from_records(
    args: list[Result], keywords: dict[str, Result]
) -> PDFuncResult:
    """Handle pd.DataFrame.from_records(data, index, exclude, columns, ...)."""
    data = idx_or_key(args, keywords, idx=0, key="data")
    if "columns" in keywords or len(args) > 3:
        labels = _string_list(idx_or_key(args, keywords, idx=3, key="columns"))
        if labels is None:
            return None, None
        columns = set(labels)
    elif isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        columns = {
            k
            for row in data
            if isinstance(row, dict)
            for k in row
            if isinstance(k, str)
        }
    else:
        return None, None

    for key, idx in (("exclude", 2), ("index", 1)):
        if key in keywords or len(args) > idx:
            value = idx_or_key(args, keywords, idx=idx, key=key)
            if value is None:
                continue
            # exclude= drops columns; index= moves a column into the index
            labels = _string_list(value)
            if labels is None:
                return None, None
            columns -= set(labels)
    return columns, None


@PD.register("melt")
def pd_melt(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.melt(frame, id_vars, value_vars, var_name, value_name, ...)."""
    frame = idx_or_key(args, keywords, idx=0, key="frame")
    if not isinstance(frame, DF):
        return None, None
    params = bind_positional(args[1:], keywords, MELT_PARAMS)
    return melt_columns(frame.columns, frame.label, params)


@PD.register("get_dummies")
def pd_get_dummies(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.get_dummies(data, prefix, prefix_sep, dummy_na, columns, ...)."""
    # The new column names come from the values of the encoded columns, so the
    # result is unknown. Labels in columns= must exist (KeyError).
    data = idx_or_key(args, keywords, idx=0, key="data")
    if not isinstance(data, DF) or UNPACKED in keywords:
        return None, None
    columns = idx_or_key(args, keywords, idx=4, key="columns")
    if not isinstance(columns, list):
        # A string raises TypeError; no columns= encodes the text columns
        return None, None
    labels = [c for c in columns if isinstance(c, str)]
    return None, reshape_error(data.columns, data.label, labels)


@PD.register("pivot")
def pd_pivot(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.pivot(data, *, columns, index, values): columns are unknown."""
    data = idx_or_key(args, keywords, idx=0, key="data")
    if not isinstance(data, DF):
        return None, None
    return None, pivot_error(data.columns, data.label, keywords)


@PD.register("pivot_table")
def pd_pivot_table(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """Handle pd.pivot_table(data, values, index, columns, ...): columns are unknown."""
    data = idx_or_key(args, keywords, idx=0, key="data")
    if not isinstance(data, DF):
        return None, None
    params = bind_positional(args[1:], keywords, PIVOT_TABLE_PARAMS)
    return None, pivot_table_error(data.columns, data.label, params)


# Positions of the json_normalize parameters after `data`
_JSON_NORMALIZE_PARAMS = {
    "record_path": 1,
    "meta": 2,
    "meta_prefix": 3,
    "record_prefix": 4,
    "sep": 6,
    "max_level": 7,
}


@PD.register("json_normalize")
def pd_json_normalize(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    """
    Handle pd.json_normalize(data, ..., sep=".", max_level=None).

    For literal records, the columns are the keys, with nested dicts
    flattened into `parent<sep>child` names. Anything that can't be resolved
    (non-literal data, record_path/meta, a value that may be a dict) leaves
    the result untracked.
    """
    if UNPACKED in keywords:
        return None, None

    def param(key: str, default: Result) -> Result:
        idx = _JSON_NORMALIZE_PARAMS[key]
        given = key in keywords or len(args) > idx
        return idx_or_key(args, keywords, idx=idx, key=key) if given else default

    # record_path extracts nested records and adds meta columns; how
    # record_prefix applies without it differs between pandas versions
    if any(
        param(key, None) is not None
        for key in ("record_path", "meta", "meta_prefix", "record_prefix")
    ):
        return None, None
    sep = param("sep", ".")
    max_level = param("max_level", None)
    if not isinstance(sep, str) or not (
        max_level is None or (type(max_level) is int and max_level >= 0)
    ):
        return None, None

    data = idx_or_key(args, keywords, idx=0, key="data")
    records = [data] if isinstance(data, dict) else data
    if not isinstance(records, list):
        return None, None
    columns: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            return None, None
        if not _flatten_record(record, "", sep, 0, max_level, columns):
            return None, None
    return columns, None


def _flatten_record(
    record: dict,
    prefix: str,
    sep: str,
    level: int,
    max_level: int | None,
    columns: set[str],
) -> bool:
    """
    Add the flattened column names of `record` to `columns`.

    Nested dicts are flattened while `level < max_level` (an empty one adds
    no column); deeper values are kept as-is. Returns False when a name
    can't be known: a key that isn't a string, or a value that may be a dict
    but didn't resolve.
    """
    for key, value in record.items():
        if not isinstance(key, str) or not key:
            # Unresolved keys, non-string keys (pandas turns them into str)
            # and empty keys (named differently between pandas versions)
            return False
        name = f"{prefix}{sep}{key}" if level else key
        if max_level is not None and level >= max_level:
            columns.add(name)
        elif isinstance(value, dict):
            if not _flatten_record(value, name, sep, level + 1, max_level, columns):
                return False
        elif value is None or isinstance(value, (str, int, float, list)):
            # bool is an int; lists aren't flattened
            columns.add(name)
        else:
            # A variable or call that may evaluate to a dict
            return False
    return True
