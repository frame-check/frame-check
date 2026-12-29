import re

from ..diagnostic import IllegalAccess
from ..labels import Label, is_label, sorted_labels
from .expressions import missing_reads, parse_expression
from .models import (
    DF,
    UNPACKED,
    ColumnLambda,
    DFFuncResult,
    Result,
    Unknown,
    idx_or_key,
    option,
)

# The values of `axis` for the rows
_ROWS = (0, "index", "rows")


def _column_labels(value: Result) -> set[Label] | None:
    """Resolve a column label argument (`"A"`, `0` or `["A", 0]`) to known labels."""
    match value:
        case _ if is_label(value):
            return {value}
        case list():
            return {label for label in value if is_label(label)}
        case _:
            return None


@DF.register("assign")
def df_assign(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    if UNPACKED in keywords:
        # assign(**mapping) with a mapping we can't resolve: columns unknown
        return columns, None, None

    # Keywords are assigned in order; a callable sees the columns created by
    # the keywords before it, so validate lambda reads against that state.
    returned = set(columns)
    missing: list[Label] = []
    for name, value in keywords.items():
        if isinstance(value, ColumnLambda):
            missing.extend(
                col
                for col in value.columns
                if col not in returned and col not in missing
            )
        returned.add(name)

    error = IllegalAccess(missing=missing) if missing else None
    return columns, returned, error


@DF.register("insert")
def df_insert(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    column = idx_or_key(args, keywords, idx=1, key="column")
    if not is_label(column):
        # A label we can't resolve: the frame gains an unknown column
        return None, None, None
    columns.add(column)
    return columns, None, None


@DF.register("rename")
def df_rename(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    inplace = idx_or_key(args, keywords, key="inplace")

    if "columns" in keywords:
        col_mapping = keywords["columns"]
    else:
        # Mapper+axis form: df.rename({"a": "b"}, axis=1) / axis="columns"
        axis = option(args, keywords, "axis", 0, idx=1)
        if axis in _ROWS:
            # Only the index is renamed
            return columns, None if inplace is True else columns, None
        col_mapping = Unknown
        if axis in (1, "columns"):
            col_mapping = idx_or_key(args, keywords, idx=0, key="mapper")

    if not isinstance(col_mapping, dict) or Unknown in col_mapping:
        # A callable (str.upper), an unresolved mapping or an unresolved key
        # renames columns in ways we can't know: the result is unknown
        if inplace is True:
            return None, None, None
        return columns, None, None

    new_columns = set()
    for col in columns:
        if col not in col_mapping:
            new_columns.add(col)
        elif is_label(new := col_mapping[col]):
            new_columns.add(new)
        else:
            # Renamed to a value we can't resolve (a variable, a float, ...)
            return (None, None, None) if inplace is True else (columns, None, None)

    if inplace is True:
        return new_columns, None, None
    return columns, new_columns, None


def _add_affix(
    columns: set[Label], args: list[Result], keywords: dict[str, Result], key: str
) -> DFFuncResult:
    """Columns of add_prefix/add_suffix; pandas formats labels, so 0 -> "c0"."""
    affix = idx_or_key(args, keywords, idx=0, key=key)
    axis = args[1] if len(args) > 1 else keywords.get("axis")
    if UNPACKED in keywords or not isinstance(affix, str):
        return columns, None, None
    if axis in (0, "index", "rows"):
        return columns, columns, None
    if axis not in (None, 1, "columns"):
        return columns, None, None
    if key == "prefix":
        return columns, {f"{affix}{c}" for c in columns}, None
    return columns, {f"{c}{affix}" for c in columns}, None


@DF.register("add_prefix")
def df_add_prefix(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    return _add_affix(columns, args, keywords, "prefix")


@DF.register("add_suffix")
def df_add_suffix(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    return _add_affix(columns, args, keywords, "suffix")


def drop_labels(args: list[Result], keywords: dict[str, Result]) -> set[Label] | None:
    """Resolve the column labels removed by either form of drop."""
    labels = _column_labels(idx_or_key(args, keywords, key="columns"))

    # Labels+axis form: df.drop(["a"], axis=1) / axis="columns"
    if labels is None:
        axis = idx_or_key(args, keywords, key="axis")
        if axis == 1 or axis == "columns":
            labels = _column_labels(idx_or_key(args, keywords, idx=0, key="labels"))

    return labels


@DF.register("drop")
def df_drop(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    labels = drop_labels(args, keywords)
    inplace = idx_or_key(args, keywords, key="inplace")

    # Unresolvable labels (or index-only drop) leave columns untouched
    new_columns = columns - labels if labels else columns

    # Missing labels raise KeyError unless errors="ignore"
    error = None
    errors = option(args, keywords, "errors", "raise")
    if labels and errors == "raise" and (missing := labels - columns):
        error = IllegalAccess(missing=sorted_labels(missing))

    if inplace is True:
        return new_columns, None, error
    return columns, new_columns, error


@DF.register("pop")
def df_pop(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # Removes the column in place and returns it as a Series
    column = idx_or_key(args, keywords, idx=0, key="item")
    if not is_label(column):
        return columns, None, None
    if column not in columns:
        return columns, None, IllegalAccess(missing=[column])
    columns.remove(column)
    return columns, None, None


# Methods that return a frame with exactly the same columns, and take no
# column labels: row selection and reordering, value transforms (element-wise,
# or along the rows or columns, as in cumsum(axis=1)). Those with inplace=True
# return None.
_SAME_COLUMNS_METHODS = frozenset(
    {
        # Rows
        "copy",
        "head",
        "tail",
        "sample",
        "sort_index",
        # Values
        "abs",
        "round",
        "clip",
        "fillna",
        "ffill",
        "bfill",
        "replace",
        "interpolate",
        "where",
        "mask",
        "map",
        "applymap",  # removed in pandas 3
        "convert_dtypes",
        "infer_objects",
        "isna",
        "isnull",
        "notna",
        "notnull",
        "diff",
        "pct_change",
        "cumsum",
        "cumprod",
        "cummax",
        "cummin",
        "rank",
    }
)


def df_same_columns(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    return _same_columns(columns, args, keywords)


for _method in _SAME_COLUMNS_METHODS:
    DF.register(_method)(df_same_columns)


@DF.register("shift")
def df_shift(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # A list of periods gives one column per label and period ("a_1", "a_2")
    periods = idx_or_key(args, keywords, idx=0, key="periods")
    if periods is not Unknown and type(periods) is not int:
        return columns, None, None
    if periods is Unknown and (args or "periods" in keywords or UNPACKED in keywords):
        return columns, None, None
    return columns, columns, None


# Flexible arithmetic and comparison methods: df.add(other), df.lt(other)
_BINARY_METHODS = frozenset(
    {
        *("add", "sub", "mul", "div", "truediv", "floordiv", "mod", "pow"),
        *("radd", "rsub", "rmul", "rdiv", "rtruediv", "rfloordiv", "rmod", "rpow"),
        *("eq", "ne", "lt", "le", "gt", "ge"),
    }
)


def binary_op_columns(columns: set[Label], other: Result) -> set[Label] | None:
    """
    The columns of an element-wise operation between a frame and `other`.

    A scalar keeps the columns; another frame aligns on the union of both
    frames' columns. Anything else (a Series, aligned on the columns, a
    dict, an unknown value) gives unknown columns.
    """
    match other:
        case DF():
            return columns | other.columns
        case bool() | int() | float() | str():
            return set(columns)
    return None


def df_binary_op(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    if UNPACKED in keywords or keywords.get("level") is not None:
        # Broadcasting across a level of MultiIndex columns
        return columns, None, None
    other = idx_or_key(args, keywords, idx=0, key="other")
    return columns, binary_op_columns(columns, other), None


for _method in _BINARY_METHODS:
    DF.register(_method)(df_binary_op)


# Summaries keeping a subset of the columns: the numeric ones (corr, cov,
# describe by default), or those a reduction supports. The dtypes aren't
# tracked, so the result keeps the receiver's columns, a superset of the
# real ones.
@DF.register("corr")
@DF.register("cov")
@DF.register("describe")
def df_column_summary(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    return columns, columns, None


# Aggregations by name reducing a column to a scalar, as in df.agg(["sum",
# "mean"]). Others, like "cumsum" or a function, may return a Series per
# column, giving MultiIndex columns.
_REDUCTION_NAMES = frozenset(
    {
        *("sum", "mean", "median", "min", "max", "std", "var", "sem"),
        *("skew", "kurt", "count", "nunique", "prod", "any", "all"),
        *("first", "last", "size"),
    }
)


def _reductions(funcs: Result) -> bool:
    """Whether `funcs` is a reduction name or a list of reduction names."""
    if isinstance(funcs, list):
        return all(isinstance(f, str) and f in _REDUCTION_NAMES for f in funcs)
    return isinstance(funcs, str) and funcs in _REDUCTION_NAMES


@DF.register("agg")
@DF.register("aggregate")
def df_agg(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    """
    Handle df.agg(func, axis=0).

    A list of reductions gives a frame with a subset of the columns (those
    supporting them). With a dict, the keys must be columns (KeyError), and
    the result is a frame of those columns if some value is a list, a
    Series otherwise.
    """
    if UNPACKED in keywords or args[1:]:
        return columns, None, None
    if keywords.get("axis", 0) not in _ROWS:
        return columns, None, None
    func = idx_or_key(args, keywords, idx=0, key="func")
    if isinstance(func, list):
        return columns, (columns if _reductions(func) else None), None
    if not isinstance(func, dict):
        return columns, None, None

    error = None
    labels = [key for key in func if is_label(key)]
    if missing := [label for label in labels if label not in columns]:
        error = IllegalAccess(missing=sorted_labels(missing))
    known = len(labels) == len(func)
    if (
        known
        and all(_reductions(value) for value in func.values())
        and any(isinstance(value, list) for value in func.values())
    ):
        return columns, set(labels), error
    return columns, None, error


def _same_columns(
    columns: set[Label],
    args: list[Result],
    keywords: dict[str, Result],
    required: Result = Unknown,
) -> DFFuncResult:
    """Keep all columns; report `required` labels that don't exist (KeyError)."""
    error = None
    labels = _column_labels(required)
    if labels and (missing := labels - columns):
        error = IllegalAccess(missing=sorted_labels(missing))

    if idx_or_key(args, keywords, key="inplace") is True:
        return columns, None, error
    return columns, columns, error


def _expression(args: list[Result], keywords: dict[str, Result]) -> Result:
    return idx_or_key(args, keywords, idx=0, key="expr")


def _expression_scope_is_plain(keywords: dict[str, Result]) -> bool:
    """Whether names in the expression resolve to the frame's columns only.

    `resolvers=` adds extra names and `target=` redirects assignments (bare
    names never see local or global variables, so `local_dict`/`global_dict`
    don't matter).
    """
    return (
        UNPACKED not in keywords
        and "resolvers" not in keywords
        and "target" not in keywords
        and keywords.get("parser", "pandas") == "pandas"
    )


@DF.register("query")
def df_query(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # Keeps the columns; names in the expression must be columns or index levels
    # (`@var` refers to a local variable). Anything we can't analyze is ignored.
    expr = _expression(args, keywords)
    error = None
    if isinstance(expr, str) and _expression_scope_is_plain(keywords):
        lines = parse_expression(expr, multiline=False)
        if (
            lines is not None
            and lines[0].target is None
            and (missing := missing_reads(lines[0], columns))
        ):
            error = IllegalAccess(missing=missing)
    updated, returned, _ = _same_columns(columns, args, keywords)
    return updated, returned, error


@DF.register("eval")
def df_eval(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # Assignments ("C = A * 2") add columns, to a copy or in place; a plain
    # expression evaluates to a Series (or scalar) instead of a frame.
    inplace = keywords.get("inplace", False)
    # What an assignment we can't resolve does to the original frame
    unknown = None if inplace is True else columns

    expr = _expression(args, keywords)
    lines = None
    if isinstance(expr, str) and _expression_scope_is_plain(keywords):
        lines = parse_expression(expr, multiline=True)
    if lines is None:
        return unknown, None, None

    assigns = [line.target is not None for line in lines]
    if len(lines) > 1 and not all(assigns):
        return columns, None, None  # pandas raises; nothing to track

    new_columns = set(columns)
    missing: list[Label] = []
    for line in lines:
        missing.extend(
            name for name in missing_reads(line, new_columns) if name not in missing
        )
        if line.target_quoted:
            # pandas stores backtick-quoted targets under a mangled name
            return unknown, None, None
        if line.target is not None:
            new_columns.add(line.target)
    error = IllegalAccess(missing=missing) if missing else None

    if not assigns[0]:
        return columns, None, error  # a Series, not a frame
    if inplace is True:
        return new_columns, None, error
    return columns, new_columns, error


# The column-preserving methods below raise KeyError for unknown labels in
# their column arguments (unlike e.g. fillna/replace/round with a dict).


@DF.register("sort_values")
def df_sort_values(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    if option(args, keywords, "axis", 0) not in _ROWS:
        # Sorting columns by row labels
        return _same_columns(columns, args, keywords)
    by = idx_or_key(args, keywords, idx=0, key="by")
    return _same_columns(columns, args, keywords, required=by)


@DF.register("drop_duplicates")
def df_drop_duplicates(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    subset = idx_or_key(args, keywords, idx=0, key="subset")
    return _same_columns(columns, args, keywords, required=subset)


@DF.register("dropna")
def df_dropna(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # Rows are dropped by default; dropna(axis=1) may remove columns, but
    # keeping the full set can't produce false positives.
    subset = idx_or_key(args, keywords, key="subset")
    if option(args, keywords, "axis", 0) not in _ROWS:
        # The subset is of row labels
        subset = Unknown
    return _same_columns(columns, args, keywords, required=subset)


@DF.register("explode")
def df_explode(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # The columns to explode must exist (KeyError, even for an index level)
    column = idx_or_key(args, keywords, idx=0, key="column")
    return _same_columns(columns, args, keywords, required=column)


@DF.register("duplicated")
def df_duplicated(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # A boolean Series; the subset labels must be columns (KeyError)
    subset = idx_or_key(args, keywords, idx=0, key="subset")
    _, _, error = _same_columns(columns, args, keywords, required=subset)
    return columns, None, error


@DF.register("value_counts")
def df_value_counts(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # A Series. The subset is grouped by, like groupby keys: a single label
    # must be a column or an index level (KeyError). A list isn't checked: one
    # as long as the frame is used as group labels instead.
    subset = idx_or_key(args, keywords, idx=0, key="subset")
    error = None
    if is_label(subset) and subset not in columns:
        error = IllegalAccess(missing=[subset])
    return columns, None, error


# Writers whose columns= selects the columns to write: every label must be a
# column (KeyError). A string is iterated over, so only lists are checked.
@DF.register("to_csv")
@DF.register("to_excel")
@DF.register("to_html")
@DF.register("to_string")
def df_writer(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    selected = keywords.get("columns")
    error = None
    if isinstance(selected, list):
        labels = [label for label in selected if is_label(label)]
        if missing := [label for label in labels if label not in columns]:
            error = IllegalAccess(missing=list(dict.fromkeys(missing)))
    return columns, None, error


@DF.register("nlargest")
@DF.register("nsmallest")
def df_nlargest_nsmallest(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    required = idx_or_key(args, keywords, idx=1, key="columns")
    return _same_columns(columns, args, keywords, required=required)


@DF.register("astype")
def df_astype(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    dtype = idx_or_key(args, keywords, idx=0, key="dtype")
    if not isinstance(dtype, dict):
        return _same_columns(columns, args, keywords)
    required = [k for k in dtype if is_label(k)]
    return _same_columns(columns, args, keywords, required=required)


_DEFAULT_SUFFIXES = ("_x", "_y")

# Positional parameters after `right` in DataFrame.merge / pd.merge
MERGE_PARAMS = (
    "how",
    "on",
    "left_on",
    "right_on",
    "left_index",
    "right_index",
    "sort",
    "suffixes",
    "copy",
    "indicator",
)


def bind_positional(
    args: list[Result], keywords: dict[str, Result], names: tuple[str, ...]
) -> dict[str, Result]:
    """Merge positional `args` into `keywords` using the parameter `names`."""
    bound = dict(zip(names, args, strict=False))
    bound.update(keywords)
    return bound


def merge_columns(
    left: set[Label],
    left_label: str | None,
    right: Result,
    keywords: dict[str, Result],
) -> tuple[set[Label] | None, IllegalAccess | None]:
    """
    Compute the columns of `left.merge(right, ...)` (and `pd.merge`).

    Join keys appear once; other columns present on both sides get the
    `suffixes` (default `_x`/`_y`, `None` = unchanged). Keys missing from
    either side raise KeyError, so they are returned as an error.

    Args:
        left: Columns of the left frame.
        left_label: Label of the left frame for diagnostics, or None when it
            is the frame the method is called on.
        right: The right frame argument.
        keywords: The remaining arguments by name (see `bind_positional`).

    Returns:
        The merged columns (None when they can't be determined statically)
        and an error for missing keys, if any.
    """
    if not isinstance(right, DF) or UNPACKED in keywords:
        return None, None
    right_columns = right.columns

    if any(
        keywords.get(key) is Unknown
        for key in ("how", "left_index", "right_index", "indicator")
    ):
        return None, None
    left_index = keywords.get("left_index") is True
    right_index = keywords.get("right_index") is True
    missing_left: set[Label] = set()
    missing_right: set[Label] = set()

    if left_index != right_index:
        # One-sided index merges have irregular output columns
        return None, None
    if keywords.get("how") == "cross" or left_index:
        shared: set[Label] = set()
    elif keywords.get("on") is not None:
        on = _column_labels(keywords["on"])
        if on is None:
            return None, None
        missing_left, missing_right = on - left, on - right_columns
        shared = on
    elif keywords.get("left_on") is not None or keywords.get("right_on") is not None:
        left_on, left_known = _label_list(keywords.get("left_on"))
        right_on, right_known = _label_list(keywords.get("right_on"))
        if not (left_known and right_known):
            # Arrays as keys may add columns ("key_0")
            return None, None
        missing_left = set(left_on) - left
        missing_right = set(right_on) - right_columns
        # Two keys are a single column only if they are matched to each other
        shared = {a for a, b in zip(left_on, right_on, strict=False) if a == b}
    else:
        # Default: join on the columns both frames have
        shared = left & right_columns
        if not shared:
            return None, None

    error = None
    if missing_left:
        error = IllegalAccess(
            missing=sorted_labels(missing_left),
            frame=left_label,
            available=sorted_labels(left) if left_label is not None else None,
        )
    elif missing_right:
        error = IllegalAccess(
            missing=sorted_labels(missing_right),
            frame=right.label,
            available=sorted_labels(right_columns),
        )

    suffixes = keywords.get("suffixes", list(_DEFAULT_SUFFIXES))
    if not (
        isinstance(suffixes, list)
        and len(suffixes) == 2
        and all(s is None or isinstance(s, str) for s in suffixes)
    ):
        return None, error
    left_suffix, right_suffix = suffixes

    overlap = (left & right_columns) - shared
    merged = (left - overlap) | (right_columns - overlap)
    for column in overlap:
        # pandas formats the label, so column 0 becomes "0_x"
        merged.add(f"{column}{left_suffix}" if left_suffix else column)
        merged.add(f"{column}{right_suffix}" if right_suffix else column)

    indicator = keywords.get("indicator")
    if indicator is True:
        merged.add("_merge")
    elif isinstance(indicator, str):
        merged.add(indicator)
    return merged, error


@DF.register("merge")
def df_merge(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    right = idx_or_key(args, keywords, idx=0, key="right")
    params = bind_positional(args[1:], keywords, MERGE_PARAMS)
    merged, error = merge_columns(columns, None, right, params)
    return columns, merged, error


@DF.register("combine_first")
def df_combine_first(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # The union of both frames' columns (and rows)
    other = idx_or_key(args, keywords, idx=0, key="other")
    if not isinstance(other, DF) or UNPACKED in keywords:
        return columns, None, None
    return columns, columns | other.columns, None


_JOIN_PARAMS = ("on", "how", "lsuffix", "rsuffix", "sort", "validate")


@DF.register("join")
def df_join(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    other = idx_or_key(args, keywords, idx=0, key="other")
    params = bind_positional(args[1:], keywords, _JOIN_PARAMS)
    if UNPACKED in params:
        return columns, None, None

    # `on` names a column of the calling frame; unknown labels raise KeyError
    error = None
    if params.get("on") is not None:
        on = _column_labels(params["on"])
        if on is None:
            return columns, None, None
        if missing := on - columns:
            error = IllegalAccess(missing=sorted_labels(missing))

    match other:
        case DF():
            others = [other.columns]
        case list() if other and all(isinstance(o, DF) for o in other):
            others = [o.columns for o in other if isinstance(o, DF)]
        case _:
            # Series or unresolved frames: columns unknown
            return columns, None, error

    lsuffix = params.get("lsuffix", "")
    rsuffix = params.get("rsuffix", "")
    if not (isinstance(lsuffix, str) and isinstance(rsuffix, str)):
        return columns, None, error

    if len(others) > 1:
        # Joining a list of frames: any overlapping columns raise ValueError
        seen = set(columns)
        for other_columns in others:
            if seen & other_columns:
                return columns, None, error
            seen |= other_columns
        return columns, seen, error

    right = others[0]
    overlap = columns & right
    if overlap and not (lsuffix or rsuffix):
        # "columns overlap but no suffix specified" (ValueError)
        return columns, None, error
    joined = (columns - overlap) | (right - overlap)
    for column in overlap:
        joined.add(f"{column}{lsuffix}")
        joined.add(f"{column}{rsuffix}")
    return columns, joined, error


_RESET_INDEX_PARAMS = (
    "level",
    "drop",
    "inplace",
    "col_level",
    "col_fill",
    "allow_duplicates",
    "names",
)

# The index names of a frame whose index isn't known to be named
UNNAMED_INDEX: tuple[Label | None, ...] = (None,)


def reset_index_columns(
    columns: set[Label],
    index: tuple[Label | None, ...],
    params: dict[str, Result],
) -> set[Label] | None:
    """
    The columns of `df.reset_index(...)`, given the names of its index levels.

    The levels become columns named after them (`names=` renames them); an
    unnamed level is called "index" (or "level_0" when taken) if it's the
    only one, else `level_<position>`. None when that can't be known: only
    some levels are moved (`level=`), unresolved names, or a name that is
    already a column (ValueError, unless allow_duplicates=True).
    """
    if params.get("drop") is True:
        return set(columns)
    if UNPACKED in params or params.get("level") is not None:
        return None
    names = params.get("names")
    new: list[Label]
    if names is None:
        if len(index) == 1:
            default = "level_0" if "index" in columns else "index"
            new = [default if index[0] is None else index[0]]
        else:
            new = [f"level_{i}" if n is None else n for i, n in enumerate(index)]
    elif is_label(names) and len(index) == 1:
        new = [names]
    elif (
        isinstance(names, list)
        and len(names) == len(index)
        and all(is_label(n) for n in names)
    ):
        new = [n for n in names if is_label(n)]
    else:
        return None
    if params.get("allow_duplicates") is not True and (
        len(set(new)) < len(new) or columns & set(new)
    ):
        # "cannot insert a, already exists" (ValueError)
        return None
    return columns | set(new)


def reset_index_result(
    columns: set[Label],
    index: tuple[Label | None, ...],
    args: list[Result],
    keywords: dict[str, Result],
) -> DFFuncResult:
    """`df.reset_index(...)` on a frame whose index levels are named `index`."""
    params = bind_positional(args, keywords, _RESET_INDEX_PARAMS)
    inplace = params.get("inplace") is True
    new_columns = reset_index_columns(columns, index, params)
    if new_columns is None:
        return (None, None, None) if inplace else (columns, None, None)
    if inplace:
        return new_columns, None, None
    return columns, new_columns, None


@DF.register("reset_index")
def df_reset_index(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # The index is assumed unnamed: a default index becomes "index" (or
    # "level_0" when taken). The checker recomputes the result when the
    # index names are known, and drops it when the index may be named.
    return reset_index_result(columns, UNNAMED_INDEX, args, keywords)


def set_index_keys(keys: Result) -> tuple[list[Label], bool]:
    """
    The column labels among the keys of `df.set_index(keys)`.

    Returns the labels and whether every key is one. Arrays, Series and
    Index objects (or values that can't be resolved) are keys too, but don't
    name columns.
    """
    if is_label(keys):
        return [keys], True
    if isinstance(keys, list):
        labels = [key for key in keys if is_label(key)]
        return labels, len(labels) == len(keys)
    return [], False


@DF.register("set_index")
def df_set_index(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    """
    Handle df.set_index(keys, *, drop=True, append=False, inplace=False).

    Label keys must be columns (KeyError, even for an index level name); they
    become index levels and are removed from the columns unless drop=False.
    Unresolved keys may name columns too, so keeping them is a superset.
    """
    if UNPACKED in keywords:
        return columns, None, None
    labels, _ = set_index_keys(idx_or_key(args, keywords, idx=0, key="keys"))
    error = None
    if missing := [label for label in labels if label not in columns]:
        error = IllegalAccess(missing=list(dict.fromkeys(missing)))
    new_columns = columns
    if keywords.get("drop", True) is True:
        new_columns = columns - set(labels)
    if keywords.get("inplace") is True:
        return new_columns, None, error
    return columns, new_columns, error


@DF.register("reindex")
def df_reindex(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # The labels define the columns exactly; unknown ones become NaN columns
    if "columns" in keywords:
        labels = keywords["columns"]
    else:
        axis = option(args, keywords, "axis", 0)
        if axis in _ROWS or axis is None:
            # Only the index is reindexed
            return columns, columns, None
        if axis not in (1, "columns"):
            return columns, None, None
        labels = idx_or_key(args, keywords, idx=0, key="labels")

    names = _column_labels(labels)
    if names is None or (isinstance(labels, list) and len(names) != len(labels)):
        return columns, None, None
    return columns, names, None


@DF.register("set_axis")
def df_set_axis(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    """Handle df.set_axis(labels, *, axis=0): axis=1 replaces the columns."""
    if "inplace" in keywords or UNPACKED in keywords:
        # pandas < 2 could set the axis in place
        return None, None, None
    axis = keywords.get("axis", 0)
    if axis in _ROWS:
        return columns, columns, None
    labels = idx_or_key(args, keywords, idx=0, key="labels")
    if (
        axis in (1, "columns")
        and isinstance(labels, list)
        and all(is_label(label) for label in labels)
    ):
        return columns, {label for label in labels if is_label(label)}, None
    # Unresolved labels, or tuples making MultiIndex columns
    return columns, None, None


@DF.register("filter")
def df_filter(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    params = bind_positional(args, keywords, ("items", "like", "regex", "axis"))
    axis = option([], params, "axis", None)
    if axis in _ROWS:
        # Filters row labels
        return columns, columns, None
    if axis not in (None, 1, "columns"):
        return columns, None, None

    # Unknown labels in items= are skipped silently; like/regex are computed
    # on the known columns (pandas uses `in` and re.search)
    if (items := params.get("items")) is not None:
        names = _column_labels(items)
        return columns, (columns & names if names is not None else None), None
    if isinstance(like := params.get("like"), str):
        return columns, {c for c in columns if like in str(c)}, None
    if isinstance(regex := params.get("regex"), str):
        try:
            pattern = re.compile(regex)
        except re.error:
            return columns, None, None
        return columns, {c for c in columns if pattern.search(str(c))}, None
    return columns, None, None


@DF.register("groupby")
def df_groupby(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    # Returns a GroupBy, not a frame. A single label key must be a column
    # (KeyError). A list isn't checked: one as long as the frame is used as
    # group labels, and the row count isn't known. Series, functions and
    # level= aren't checked either.
    by = idx_or_key(args, keywords, idx=0, key="by")
    error = None
    if (
        is_label(by)
        and option(args, keywords, "level", None) is None
        and option(args, keywords, "axis", 0) in _ROWS
        and by not in columns
    ):
        error = IllegalAccess(missing=[by])
    return columns, None, error


# Positional parameters of DataFrame.melt / pd.melt (after the frame)
MELT_PARAMS = (
    "id_vars",
    "value_vars",
    "var_name",
    "value_name",
    "col_level",
    "ignore_index",
)


def _label_list(value: Result) -> tuple[list[Label], bool]:
    """
    Resolve a label-list argument (`None`, `"A"`, `0` or `["A", "B"]`).

    Returns the labels and whether every label was resolved. A value that
    isn't a label (a variable we can't resolve, a float, a tuple key) makes
    the list incomplete.
    """
    match value:
        case None:
            return [], True
        case _ if is_label(value):
            return [value], True
        case list():
            labels = [v for v in value if is_label(v)]
            return labels, len(labels) == len(value)
        case _:
            return [], False


def melt_columns(
    columns: set[Label],
    label: str | None,
    keywords: dict[str, Result],
) -> tuple[set[Label] | None, IllegalAccess | None]:
    """
    Compute the columns of `df.melt(...)` (and `pd.melt`).

    The result is the `id_vars`, then the variable and value columns
    (`var_name` / `value_name`, default "variable" / "value"). Labels of
    `id_vars` and `value_vars` missing from the frame raise KeyError.

    Args:
        columns: Columns of the melted frame.
        label: Label of the frame for diagnostics, or None when it is the
            frame the method is called on.
        keywords: The arguments by name (see `bind_positional`).

    Returns:
        The melted columns (None when they can't be determined statically)
        and an error for missing labels, if any.
    """
    if UNPACKED in keywords:
        return None, None
    if keywords.get("col_level") is not None:
        # Melts one level of MultiIndex columns
        return None, None

    ids, ids_known = _label_list(keywords.get("id_vars"))
    values, _ = _label_list(keywords.get("value_vars"))

    missing = list(dict.fromkeys(c for c in (*ids, *values) if c not in columns))
    error = None
    if missing:
        error = IllegalAccess(
            missing=missing,
            frame=label,
            available=sorted_labels(columns) if label is not None else None,
        )

    # The default variable name is the name of the columns axis ("variable"
    # when unnamed). The checker drops the result when the axis may be named
    # or a MultiIndex (see Checker._columns_may_be_named).
    var_name = keywords.get("var_name", "variable")
    if var_name is None:
        var_name = "variable"
    value_name = keywords.get("value_name", "value")
    if not (ids_known and isinstance(var_name, str) and isinstance(value_name, str)):
        # A label list or a None value_name (NaN column) isn't a plain label
        return None, error
    if len({*ids, var_name, value_name}) < len(ids) + 2:
        # A repeated label: duplicate columns before pandas 3.1, ValueError since
        return None, error
    return {*ids, var_name, value_name}, error


@DF.register("melt")
def df_melt(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    params = bind_positional(args, keywords, MELT_PARAMS)
    melted, error = melt_columns(columns, None, params)
    return columns, melted, error


def reshape_error(
    columns: set[Label], label: str | None, labels: list[Label]
) -> IllegalAccess | None:
    """Report the `labels` missing from `columns` (a KeyError at runtime)."""
    missing = list(dict.fromkeys(c for c in labels if c not in columns))
    if not missing:
        return None
    return IllegalAccess(
        missing=missing,
        frame=label,
        available=sorted(columns) if label is not None else None,
    )


def pivot_error(
    columns: set[Label], label: str | None, keywords: dict[str, Result]
) -> IllegalAccess | None:
    """
    Validate the labels of `df.pivot(index=, columns=, values=)`.

    A label or a list of labels in any of them must be a column: unlike
    pivot_table, an index level name isn't accepted.
    """
    if UNPACKED in keywords:
        return None
    labels = [
        name
        for key in ("index", "columns", "values")
        for name in _label_list(keywords.get(key))[0]
    ]
    return reshape_error(columns, label, labels)


# Positional parameters of DataFrame.pivot_table / pd.pivot_table (after the frame)
PIVOT_TABLE_PARAMS = ("values", "index", "columns")


def pivot_table_error(
    columns: set[Label], label: str | None, keywords: dict[str, Result]
) -> IllegalAccess | None:
    """
    Validate the labels of `df.pivot_table(values=, index=, columns=)`.

    `values` and `index` take a label or a list of labels that must be
    columns, and so does a single label `columns`. An unknown label in a list
    `columns` raises a KeyError too, but the list is conservatively left
    unchecked. (pandas groups by `index + columns`, and when that key list
    is exactly as long as the frame and not all of its labels are columns,
    it is used as an array of group labels instead and nothing is raised.
    The row count isn't known statically; this degenerate case is accepted
    for `index`.) Callers must also drop the error when the frame may have
    a named index, since `index` and `columns` accept index level names.
    """
    if UNPACKED in keywords:
        return None
    labels = [
        *_label_list(keywords.get("index"))[0],
        *(c for c in [keywords.get("columns")] if is_label(c)),
        *_label_list(keywords.get("values"))[0],
    ]
    return reshape_error(columns, label, labels)


# The columns of these results come from the data (the values of the pivoted
# columns), so the result is unknown. Only the labels are validated.


@DF.register("pivot")
def df_pivot(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    return columns, None, pivot_error(columns, None, keywords)


@DF.register("pivot_table")
def df_pivot_table(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    params = bind_positional(args, keywords, PIVOT_TABLE_PARAMS)
    return columns, None, pivot_table_error(columns, None, params)


# The result is a Series, or a frame whose columns are the values of an index
# level (or the old index), so it is unknown.
@DF.register("stack")
@DF.register("unstack")
@DF.register("transpose")
def df_unknown_columns(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> DFFuncResult:
    return columns, None, None
