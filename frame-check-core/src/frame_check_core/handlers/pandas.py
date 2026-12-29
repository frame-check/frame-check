from ..labels import Label, is_label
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
from .models import (
    DF,
    PD,
    UNPACKED,
    PDFuncResult,
    Result,
    Unknown,
    idx_or_key,
    option,
)


@PD.register("DataFrame")
def pd_dataframe(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    # columns= defines the result exactly, whatever the data: it names the
    # columns of list/array data and selects (or adds as NaN) for dicts/frames
    if UNPACKED in keywords and "columns" not in keywords:
        return None, None
    if len(args) > 2 or "columns" in keywords:
        columns_arg = idx_or_key(args, keywords, idx=2, key="columns")
        if columns_arg is not None:
            labels = _labels(columns_arg)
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
        case list() if any(isinstance(item, dict) for item in data):
            columns: set[Label] = set()
            for item in data:
                if not isinstance(item, dict):
                    return None, None
                if (item_columns := _dict_columns(item)) is None:
                    return None, None
                columns |= item_columns
            return columns, None
        case list():
            return _positional_columns(data), None
        case _:
            return None, None


@PD.register("read_excel")
def pd_read_excel(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    sheet = option(args, keywords, "sheet_name", 0, idx=1)
    if not isinstance(sheet, (str, int)):
        # Several sheets give a dict of frames
        return None, None
    if isinstance(keywords.get("usecols"), str):
        # Excel column letters and ranges ("A:C"), not names
        return None, None
    return _usecols_columns(keywords), None


# read_table and read_fwf parse text like read_csv and share its arguments
@PD.register("read_csv")
@PD.register("read_fwf")
@PD.register("read_table")
def pd_read_text(args: list[Result], keywords: dict[str, Result]) -> PDFuncResult:
    if UNPACKED in keywords or keywords.get("chunksize") is not None:
        # A TextFileReader, not a frame
        return None, None
    if keywords.get("iterator", False) is not False:
        return None, None
    if "usecols" in keywords:
        return _usecols_columns(keywords), None
    if "names" in keywords:
        return _names_columns(keywords), None
    return None, None


def _names_columns(keywords: dict[str, Result]) -> set[Label] | None:
    """
    The columns of a text reader given `names=`.

    They are exactly the names, whatever the file holds: missing fields are
    NaN, and extra leading fields become the index. Unless index_col= moves
    some into the index, or names repeat (ValueError).
    """
    names = keywords["names"]
    index_col = keywords.get("index_col")
    if index_col is not None and index_col is not False:
        return None
    if not isinstance(names, list) or not all(is_label(n) for n in names):
        return None
    columns = {n for n in names if is_label(n)}
    if len(columns) < len(names):
        return None
    return columns


def _usecols_columns(keywords: dict[str, Result]) -> set[Label] | None:
    """The columns of a reader given `usecols=` (read_csv, read_excel)."""
    usecols = keywords.get("usecols")
    match usecols:
        case str():
            return {usecols}
        case list():
            # Flatten and resolve variables (if a variable is a list, expand it)
            cols: set[Label] = set()
            for col in usecols:
                if isinstance(col, list):
                    cols.update(x for x in col if is_label(x))
                elif is_label(col):
                    cols.add(col)
            if all(isinstance(col, str) for col in cols):
                return cols
            # Integers select columns by position: without a header row
            # (header=None, no names=) they keep their position as label;
            # otherwise the selected names aren't known
            if (
                keywords.get("header", Unknown) is None
                and "names" not in keywords
                and UNPACKED not in keywords
                and all(isinstance(col, int) for col in cols)
            ):
                return cols
            return None
        case _:
            return None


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
            labels = _labels(columns)
            return (set(labels) if labels is not None else None), None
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
        if "keys" in keywords or keywords.get("ignore_index", False) is not False:
            # MultiIndex or renumbered columns
            return None, None
        return set.union(*frames), None
    return None, None


def _dict_columns(data: dict) -> set[Label] | None:
    """
    Column labels from the keys of a dict of columns.

    None when a key isn't a supported label (a variable we don't know, a
    tuple key creating MultiIndex columns, a float, None or a bool): the
    columns are then unknown.
    """
    if not all(is_label(key) for key in data):
        return None
    return set(data)


def _labels(value: Result) -> list[Label] | None:
    """Return `value` as a list of column labels if it is one, else None."""
    if is_label(value):
        return [value]
    if isinstance(value, list) and all(is_label(v) for v in value):
        return [v for v in value if is_label(v)]
    return None


def _positional_columns(rows: list[Result]) -> set[Label] | None:
    """
    Columns of a frame built from a list of rows without `columns=`.

    pandas numbers them 0..n-1 (a RangeIndex), where n is the length of the
    longest row: `pd.DataFrame([[1, 2], [3, 4]])` has columns 0 and 1. A list
    of scalars is a single column 0. None when a row isn't a literal list or
    tuple (a variable, an array, a Series), since its length isn't known.
    """
    if all(isinstance(row, list) for row in rows):
        width = max((len(row) for row in rows if isinstance(row, list)), default=0)
        return set(range(width))
    if all(is_label(row) or isinstance(row, bool) for row in rows):
        return {0}
    return None


@PD.register("DataFrame.from_dict")
def pd_dataframe_from_dict(
    args: list[Result], keywords: dict[str, Result]
) -> PDFuncResult:
    """Handle pd.DataFrame.from_dict(data, orient="columns", dtype, columns)."""
    data = idx_or_key(args, keywords, idx=0, key="data")
    orient = option(args, keywords, "orient", "columns", idx=1)
    if orient == "columns" and isinstance(data, dict):
        return _dict_columns(data), None
    if orient == "index":
        # Keys become the index; columns come from columns= if given
        labels = _labels(idx_or_key(args, keywords, idx=3, key="columns"))
        return (set(labels) if labels is not None else None), None
    return None, None


@PD.register("DataFrame.from_records")
def pd_dataframe_from_records(
    args: list[Result], keywords: dict[str, Result]
) -> PDFuncResult:
    """Handle pd.DataFrame.from_records(data, index, exclude, columns, ...)."""
    if UNPACKED in keywords:
        return None, None
    data = idx_or_key(args, keywords, idx=0, key="data")
    if "columns" in keywords or len(args) > 3:
        labels = _labels(idx_or_key(args, keywords, idx=3, key="columns"))
        if labels is None:
            return None, None
        columns = set(labels)
    elif isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        columns = set()
        for row in data:
            if not isinstance(row, dict) or (keys := _dict_columns(row)) is None:
                return None, None
            columns |= keys
    elif isinstance(data, list) and data and all(isinstance(r, list) for r in data):
        # Tuples (or lists) of values: columns numbered by position
        if (positions := _positional_columns(data)) is None:
            return None, None
        columns = positions
    else:
        return None, None

    for key, idx in (("exclude", 2), ("index", 1)):
        if key in keywords or len(args) > idx:
            value = idx_or_key(args, keywords, idx=idx, key=key)
            if value is None:
                continue
            # exclude= drops columns; index= moves a column into the index
            labels = _labels(value)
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
    labels = [c for c in columns if is_label(c)]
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
    columns: set[Label] = set()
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
    columns: set[Label],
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
