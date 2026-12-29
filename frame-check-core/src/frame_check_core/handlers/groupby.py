"""
Columns of groupby results.

A `GroupBy` (`df.groupby("k")`, `df.groupby("k")[["a"]]`) isn't a frame, but
its aggregations are. Their columns follow from the grouped columns and the
keys: `df.groupby("k").sum()` has every column but `k` (indexed by `k`), and
with `as_index=False` the keys are columns too.

Aggregations can also give Series whose name and index are known
(`df.groupby("k")["a"].sum()` is named `a`, indexed by `k`), which
`reset_index()` and `to_frame()` turn into frames. Both are `Indexed`
values.

Everything here is pure: the checker resolves the expressions and reports
the errors.
"""

from dataclasses import dataclass

from ..labels import Label, is_label
from .models import UNPACKED, ColumnLambda, Result


@dataclass(frozen=True, slots=True)
class GroupBy:
    """A grouped frame, possibly with a column selection."""

    # The grouped frame's columns
    columns: frozenset[Label]
    # The column keys, or None when the keys aren't known column labels
    # (Series, functions, `level=`, labels that may be index levels)
    keys: tuple[Label, ...] | None
    # Whether the keys make the index of aggregations (None: unknown)
    as_index: bool | None
    # The selected columns (`gb[["a", "b"]]`, or `gb["a"]` when `series`)
    selection: frozenset[Label] | None = None
    # Selected by a single label: a SeriesGroupBy
    series: bool = False

    @property
    def values(self) -> frozenset[Label] | None:
        """The aggregated columns, or None when the keys aren't known."""
        if self.selection is not None:
            return self.selection
        if self.keys is None:
            return None
        return self.columns - set(self.keys)


@dataclass(frozen=True, slots=True)
class Indexed:
    """A frame or Series whose index level names are known."""

    # The frame's columns, or None for a Series
    columns: frozenset[Label] | None
    # The index level names; empty for a default (unnamed) RangeIndex, None
    # when unknown (e.g. the grouped frame's own index)
    index: frozenset[Label] | None
    # The Series name (None: unnamed)
    name: Label | None = None


# Reductions keeping every aggregated column (or raising, e.g. mean() of a
# string column, since numeric_only defaults to False)
REDUCTIONS = frozenset(
    {
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "count",
        "first",
        "last",
        "std",
        "var",
        "nunique",
        "prod",
        "sem",
        "any",
        "all",
        "idxmax",
        "idxmin",
        "quantile",
        "skew",
        "kurt",
    }
)

# Per-row results with the aggregated columns, indexed like the frame
TRANSFORMS = frozenset(
    {
        "cumsum",
        "cumprod",
        "cummax",
        "cummin",
        "rank",
        "shift",
        "diff",
        "pct_change",
        "ffill",
        "bfill",
    }
)

# Row selections keeping the grouped frame's columns (keys included)
FILTERS = frozenset({"head", "tail", "nth", "sample", "filter"})

# Every method `aggregate` handles
METHODS = REDUCTIONS | TRANSFORMS | FILTERS | {"agg", "aggregate", "size"}
METHODS |= {"transform", "value_counts", "unique"}


def groupby_of(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> GroupBy:
    """
    The `GroupBy` of `df.groupby(by, level=None, *, as_index=True, ...)`.

    Only literal column keys (`"k"`, `["k", "j"]`) all present in the frame
    are known keys. A list with other labels may be group values (as long
    as the frame), and anything else isn't a column label.
    """
    grouped = frozenset(columns)
    if len(args) > 1 or "level" in keywords or UNPACKED in keywords:
        return GroupBy(grouped, keys=None, as_index=None)
    by = args[0] if args else keywords.get("by")
    keys: tuple[Label, ...] | None = None
    if is_label(by):
        keys = (by,)
    elif isinstance(by, list) and by and all(is_label(key) for key in by):
        keys = tuple(key for key in by if is_label(key))
    if keys is not None and (len(set(keys)) != len(keys) or not set(keys) <= columns):
        # Repeated keys make repeated index names
        keys = None
    as_index = keywords.get("as_index", True)
    return GroupBy(
        grouped, keys=keys, as_index=as_index if isinstance(as_index, bool) else None
    )


def select(gb: GroupBy, labels: list[Label], series: bool) -> GroupBy:
    """`gb["a"]` (`series`) or `gb[["a", "b"]]`."""
    return GroupBy(
        gb.columns,
        keys=gb.keys,
        as_index=gb.as_index,
        selection=frozenset(labels),
        series=series,
    )


def _frame(gb: GroupBy, values: set[Label] | frozenset[Label]) -> Indexed | None:
    """An aggregation with the columns `values`, indexed by the keys."""
    if gb.keys is None or gb.as_index is None:
        return None
    if gb.as_index:
        return Indexed(frozenset(values), index=frozenset(gb.keys))
    return Indexed(frozenset(values) | set(gb.keys), index=frozenset())


def _reduced(gb: GroupBy) -> Indexed | None:
    """The result of a reduction like `gb.sum()`."""
    values = gb.values
    if values is None:
        return None
    if gb.series:
        if gb.keys is None or gb.as_index is None:
            return None
        if gb.as_index:
            [name] = values
            return Indexed(None, index=frozenset(gb.keys), name=name)
    return _frame(gb, values)


def _size(gb: GroupBy) -> Indexed | None:
    """`gb.size()`: a Series named like the selection, or a `size` column."""
    if gb.keys is None or gb.as_index is None:
        return None
    if gb.as_index:
        name = next(iter(gb.selection)) if gb.series and gb.selection else None
        return Indexed(None, index=frozenset(gb.keys), name=name)
    if "size" in gb.keys:
        return None
    return Indexed(frozenset(gb.keys) | {"size"}, index=frozenset())


def _value_counts(gb: GroupBy, keywords: dict[str, Result]) -> Indexed | None:
    """`gb.value_counts()`: counts indexed by the keys and the values."""
    values = gb.values
    if gb.keys is None or gb.as_index is None or values is None:
        return None
    if set(gb.keys) & values:
        return None
    normalize = keywords.get("normalize", False)
    if not isinstance(normalize, bool) or "bins" in keywords:
        return None
    name = "proportion" if normalize else "count"
    index = frozenset(gb.keys) | values
    if name in index:
        return None
    if gb.as_index:
        return Indexed(None, index=index, name=name)
    return Indexed(index | {name}, index=frozenset())


def _named_aggregation(
    gb: GroupBy, keywords: dict[str, Result]
) -> tuple[Indexed | None, list[Label]]:
    """`gb.agg(total=("a", "sum"))`: one column per keyword."""
    missing: list[Label] = []
    if not gb.series:
        for value in keywords.values():
            # (column, aggfunc); pd.NamedAgg(...) isn't resolved
            match value:
                case [column, _] if is_label(column) and column not in (
                    gb.selection if gb.selection is not None else gb.columns
                ):
                    missing.append(column)
    if missing:
        return None, missing
    return _frame(gb, set(keywords)), missing


def _dict_aggregation(gb: GroupBy, spec: dict) -> tuple[Indexed | None, list[Label]]:
    """`gb.agg({"a": "sum"})`: the keys must be columns."""
    if gb.series or not spec or not all(is_label(key) for key in spec):
        # A SeriesGroupBy rejects dicts
        return None, []
    available = gb.selection if gb.selection is not None else gb.columns
    missing = [key for key in spec if key not in available]
    if missing:
        return None, missing
    if not all(isinstance(f, (str, ColumnLambda)) for f in spec.values()):
        # A list of functions makes MultiIndex columns; unresolved values may
        # be lists
        return None, []
    return _frame(gb, set(spec)), []


def _agg(
    gb: GroupBy, args: list[Result], keywords: dict[str, Result]
) -> tuple[Indexed | None, list[Label]]:
    """`gb.agg(func=None, *args, engine=None, engine_kwargs=None, **kwargs)`."""
    if UNPACKED in keywords:
        return None, []
    func = args[0] if args else keywords.get("func")
    if func is None:
        if args or "func" in keywords:
            return None, []
        named = {
            k: v for k, v in keywords.items() if k not in ("engine", "engine_kwargs")
        }
        if not named or len(named) != len(keywords):
            return None, []
        return _named_aggregation(gb, named)
    if len(args) > 1 or set(keywords) - {"func"}:
        return None, []
    if isinstance(func, dict):
        return _dict_aggregation(gb, func)
    if func == "size":
        return _size(gb), []
    if isinstance(func, str) and func in REDUCTIONS:
        return _reduced(gb), []
    # Lists of functions (MultiIndex columns), functions
    return None, []


def _transformed(gb: GroupBy) -> Indexed | None:
    """A transform's columns, indexed like the grouped frame."""
    values = gb.values
    if values is None or gb.series:
        return None
    return Indexed(values, index=None)


def aggregate(
    gb: GroupBy, method: str, args: list[Result], keywords: dict[str, Result]
) -> tuple[Indexed | None, list[Label]]:
    """
    The result of `gb.<method>(...)`, and the columns it misses (KeyError).

    The result is None when it isn't known: an unhandled method or
    argument, `numeric_only=True` (the numeric columns aren't known), or
    unknown keys.
    """
    if UNPACKED in keywords:
        return None, []
    if method in ("agg", "aggregate"):
        return _agg(gb, args, keywords)
    numeric_only = keywords.get("numeric_only", False)
    if numeric_only is not False:
        return None, []
    if method in REDUCTIONS or (method == "unique" and gb.series):
        # Positional arguments: numeric_only for most; quantile's q
        if args and not (method == "quantile" and len(args) == 1):
            return None, []
        if method == "quantile":
            q = args[0] if args else keywords.get("q", 0.5)
            if not isinstance(q, (int, float)):
                # A list adds an unnamed index level
                return None, []
        return _reduced(gb), []
    if method == "size":
        return (None if args or keywords else _size(gb)), []
    if method == "value_counts":
        return (None if args else _value_counts(gb, keywords)), []
    if method == "transform":
        func = args[0] if args else keywords.get("func")
        if isinstance(func, str) and func in REDUCTIONS | TRANSFORMS:
            return _transformed(gb), []
        return None, []
    if method in TRANSFORMS:
        periods = args[0] if args else keywords.get("periods")
        if isinstance(periods, list) or "suffix" in keywords:
            # shift([1, 2]) makes suffixed columns
            return None, []
        return _transformed(gb), []
    if method in FILTERS and not gb.series:
        columns = gb.selection if gb.selection is not None else gb.columns
        return Indexed(columns, index=None), []
    return None, []


def reset_index(
    value: Indexed, args: list[Result], keywords: dict[str, Result]
) -> Indexed | None:
    """
    `reset_index()` of a frame or Series whose index names are known.

    The index levels become columns (`index`, or `level_0` when taken, for
    a default index); a Series becomes a column named after it (`0` when
    unnamed) or `name=`. Names already taken raise ValueError.
    """
    allowed = {"drop", "inplace"} | ({"name"} if value.columns is None else set())
    if args or set(keywords) - allowed or keywords.get("inplace", False) is not False:
        return None
    drop = keywords.get("drop", False)
    if not isinstance(drop, bool) or value.index is None:
        return None
    if drop:
        return Indexed(value.columns, index=frozenset(), name=value.name)

    if value.columns is None:
        name = keywords.get("name", value.name)
        if name is None:
            name = 0
        if not is_label(name):
            return None
        columns: frozenset[Label] = frozenset({name})
    else:
        columns = value.columns
    if value.index:
        levels = value.index
    elif "index" not in columns:
        levels = frozenset({"index"})
    else:
        levels = frozenset({"level_0"})
    if levels & columns:
        return None
    return Indexed(columns | levels, index=frozenset())


def to_frame(
    series: Indexed, args: list[Result], keywords: dict[str, Result]
) -> Indexed | None:
    """`series.to_frame(name=...)`: a column named after the Series (`0` if unnamed)."""
    if series.columns is not None or len(args) > 1 or set(keywords) - {"name"}:
        return None
    if args or keywords:
        name = args[0] if args else keywords["name"]
    else:
        name = 0 if series.name is None else series.name
    if not is_label(name):
        return None
    return Indexed(frozenset({name}), index=series.index)


def series_value_counts(
    column: Label, args: list[Result], keywords: dict[str, Result]
) -> Indexed | None:
    """`df["a"].value_counts()`: counts indexed by `a`."""
    normalize = keywords.get("normalize", args[0] if args else False)
    if len(args) > 1 or not isinstance(normalize, bool) or "bins" in keywords:
        # bins= gives an unnamed interval index
        return None
    if UNPACKED in keywords:
        return None
    name = "proportion" if normalize else "count"
    return Indexed(None, index=frozenset({column}), name=name)


def frame_value_counts(
    columns: set[Label], args: list[Result], keywords: dict[str, Result]
) -> Indexed | None:
    """`df.value_counts(subset=None, normalize=False, ...)`."""
    if len(args) > 2 or UNPACKED in keywords:
        return None
    subset = args[0] if args else keywords.get("subset")
    normalize = args[1] if len(args) > 1 else keywords.get("normalize", False)
    if not isinstance(normalize, bool):
        return None
    if subset is None:
        index = frozenset(columns)
    elif is_label(subset):
        index = frozenset({subset})
    elif isinstance(subset, list) and subset and all(is_label(c) for c in subset):
        index = frozenset(c for c in subset if is_label(c))
    else:
        return None
    if not index <= columns:
        # Unknown labels are ignored (or name an index level)
        return None
    return Indexed(None, index=index, name="proportion" if normalize else "count")
