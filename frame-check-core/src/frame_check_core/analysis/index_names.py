"""Decide whether the index or the columns axis of a frame may be named."""

import ast
from collections.abc import Callable

from frame_check_core.analysis.axis_names import (
    _COLUMNS_AXIS_METHODS,
    _COMBINING_METHODS,
    _DATA_CONSTRUCTORS,
    _INDEX_CHANGING_METHODS,
    _INDEX_NAMING_METHODS,
    _INDEX_PRESERVING_METHODS,
    _INDEX_RESTORING_READERS,
    _index_attribute_root,
    _index_free,
    _known_data,
    _unnamed_index,
)
from frame_check_core.analysis.constant_labels import ConstantLabels
from frame_check_core.analysis.syntax import _keyword, _operands, _root_name
from frame_check_core.handlers.dataframe import UNNAMED_INDEX, set_index_keys
from frame_check_core.handlers.models import get_result
from frame_check_core.labels import Label


class IndexNames(ConstantLabels):
    """Decide whether the index or the columns axis of a frame may be named."""

    def _update_named_index(self, target: str, value: ast.expr) -> None:
        """
        Record whether the frame bound to `target` may have a named index,
        and the names of its index levels if they are known.
        """
        tracker = self.dfs.get(target)
        if tracker is not None:
            tracker.index = self._known_index(value)
        if self._index_may_be_named(value):
            self._named_index.add(target)
        else:
            self._named_index.discard(target)

    def _known_index(self, expr: ast.expr) -> tuple[Label | None, ...] | None:
        """
        The names of the index levels of the frame `expr` evaluates to, if
        known exactly (None for an unnamed level).

        `set_index` with label keys names them after the keys, `reset_index`
        restores an unnamed index, and `_INDEX_PRESERVING_METHODS` and row or
        column selections keep the receiver's. A frame that can't have a
        named index (see `_index_may_be_named`) has a single unnamed level.
        Like there, only the spine is walked.
        """
        match expr:
            case ast.Name(id=name):
                tracker = self.dfs.get(name)
                if tracker is not None and tracker.index is not None:
                    return tracker.index
                if tracker is None or name in self._named_index:
                    return None
                return UNNAMED_INDEX
            case ast.NamedExpr(value=value):
                return self._known_index(value)
            case ast.Call() if (summary := self._call_helper(expr)) is not None:
                return summary.index
            case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                # mk(...), a function defined in the module
                return self._functions[name].index
            case ast.Call(keywords=keywords) if any(kw.arg is None for kw in keywords):
                # **kwargs may hold anything
                return None
            case ast.Call(func=ast.Attribute(value=inner, attr="set_index")):
                keys = expr.args[0] if expr.args else _keyword(expr, "keys")
                if keys is None or len(expr.args) > 1:
                    return None
                labels, complete = set_index_keys(get_result(keys, self.definitions))
                if not complete:
                    # A Series or array key: its name isn't known
                    return None
                append = _keyword(expr, "append")
                if append is None or (
                    isinstance(append, ast.Constant) and append.value is False
                ):
                    return tuple(labels)
                if not (isinstance(append, ast.Constant) and append.value is True):
                    return None
                base = self._known_index(inner)
                return None if base is None else (*base, *labels)
            case ast.Call(func=ast.Attribute(attr="reset_index")):
                if expr.args or _keyword(expr, "level") is not None:
                    # Only some levels are moved
                    return None
                return UNNAMED_INDEX
            case ast.Call(func=ast.Attribute(value=inner, attr=method)) if (
                method in _INDEX_PRESERVING_METHODS
            ):
                if _keyword(expr, "ignore_index") is not None:
                    return None
                return self._known_index(inner)
            case (
                ast.Subscript(value=ast.Attribute(value=inner, attr="loc" | "iloc"))
                | ast.Subscript(value=inner)
            ) if not (isinstance(inner, ast.Attribute) and inner.attr in ("at", "iat")):
                return self._known_index(inner)
            case ast.Call(func=func) if (
                (function := self._pandas_function(func)) is not None
                and function[1] in ("read_csv", "read_table", "read_fwf")
                and _keyword(expr, "names") is not None
                and _keyword(expr, "index_col") is None
            ):
                # Fields without a name make the index, of any number of levels
                return None
        return None if self._index_may_be_named(expr) else UNNAMED_INDEX

    def _index_may_be_named(self, expr: ast.expr) -> bool:
        """
        Whether the frame `expr` evaluates to may have a named index.

        Its index levels can then be used as keys in groupby, merge, join or
        sort_values, and reset_index adds columns named after them. The
        index isn't tracked, so this is conservative: a constructor with a
        non-literal `index=` or data that may be a Series
        (`pd.DataFrame({"a": s})`), `read_*(index_col=...)`, readers of
        formats storing the index (parquet, pickle, ...), an index-changing
        method, or any frame derived from such a frame.

        Only the frame's spine is walked (the receiver chain down to its
        root, plus frame arguments of merges), not every subexpression.
        """
        while True:
            match expr:
                case ast.Call(func=func, args=args, keywords=keywords) if (
                    pandas_function := self._pandas_function(func)
                ) is not None:
                    return self._pandas_call_may_name_index(
                        pandas_function[1], args, keywords
                    )
                case ast.Call() if (summary := self._call_helper(expr)) is not None:
                    return summary.named_index
                case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                    return self._functions[name].named_index
                case ast.Call(
                    func=ast.Attribute(value=inner, attr=method),
                    args=args,
                    keywords=keywords,
                ):
                    if method in _INDEX_CHANGING_METHODS or method in (
                        "groupby",
                        "value_counts",
                    ):
                        # Aggregations are indexed by the group keys,
                        # counts by the counted columns
                        return True
                    if (
                        method == "reset_index"
                        and not args
                        and all(kw.arg not in ("level", None) for kw in keywords)
                    ):
                        # Every level is moved out: a default index
                        return False
                    if method in _COMBINING_METHODS and self._any_named_frame(
                        args, keywords
                    ):
                        return True
                    expr = inner
                case ast.Subscript(value=inner) | ast.Attribute(value=inner):
                    expr = inner
                case ast.Name(id=name):
                    return name in self._named_index
                case _ if (operands := _operands(expr)) is not None:
                    # Aligned on the union of the frames' indexes
                    return any(self._index_may_be_named(op) for op in operands)
                case _:
                    return False

    def _pandas_call_may_name_index(
        self, name: str, args: list[ast.expr], keywords: list[ast.keyword]
    ) -> bool:
        """`_index_may_be_named` for a pandas function call."""
        if name in _INDEX_RESTORING_READERS:
            return True
        if name == "concat" and (
            any(kw.arg in ("keys", "names") for kw in keywords)
            or isinstance(
                args[0]
                if args
                else next((kw.value for kw in keywords if kw.arg == "objs"), None),
                ast.Dict,
            )
        ):
            # The keys (a dict's keys) make an outer index level, and
            # reset_index names its columns level_0, level_1 or `names`
            return True
        if name == "read_json":
            # orient="table" restores the index with its names
            orient = next((kw.value for kw in keywords if kw.arg == "orient"), None)
            if orient is not None and not (
                isinstance(orient, ast.Constant) and orient.value != "table"
            ):
                return True
        if name in _DATA_CONSTRUCTORS:
            data = args[0] if args else None
            data = next((kw.value for kw in keywords if kw.arg == "data"), data)
            if data is not None and self._data_may_name_index(data):
                return True
        index_args = {kw.arg: kw.value for kw in keywords}
        if name == "DataFrame" and len(args) > 1:
            index_args["index"] = args[1]
        for key in ("index", "index_col"):
            value = index_args.get(key)
            if value is not None and not _unnamed_index(value):
                return True
        # Built from other frames: pd.DataFrame(df), pd.merge(a, b), pd.concat([a, b])
        return self._any_named_frame(args, keywords)

    @staticmethod
    def _inplace_index_naming(expr: ast.expr) -> str | None:
        """
        The frame whose index an in-place call may name, if it is one.

        `df.index.rename("k", inplace=True)`, `df.index.set_names(...,
        inplace=True)`, `df.rename_axis("k", inplace=True)`, ...
        """
        match expr:
            case ast.Call(func=ast.Attribute(value=receiver, attr=method)):
                pass
            case _:
                return None
        inplace = next((kw.value for kw in expr.keywords if kw.arg == "inplace"), None)
        if inplace is None or (
            isinstance(inplace, ast.Constant) and inplace.value is False
        ):
            return None
        if method in _INDEX_NAMING_METHODS:
            return _index_attribute_root(receiver)
        if method in _INDEX_CHANGING_METHODS and isinstance(receiver, ast.Name):
            return receiver.id
        return None

    def _data_may_name_index(self, data: ast.expr) -> bool:
        """
        Whether constructor `data` may give the frame a named index.

        Literals and plain sequences can't; values taken from tracked frames (`df`,
        `{"a": df["x"]}`) carry the frame's index; anything else may be a
        Series with a named index.
        """
        match data:
            case ast.Dict(keys=keys, values=values):
                # A dict of columns is indexed like its Series values
                return None in keys or any(self._data_may_name_index(v) for v in values)
            case ast.Name(id=name) if name not in self.dfs:
                return not (
                    name in self.definitions and _known_data(self._definition(name))
                )
        if _index_free(data):
            return False
        if _root_name(data) in self.dfs:
            return self._index_may_be_named(data)
        return True

    def _any_named_frame(
        self, args: list[ast.expr], keywords: list[ast.keyword]
    ) -> bool:
        """Whether a frame passed in `args`/`keywords` may have a named index."""
        return self._any_frame(args, keywords, self._index_may_be_named)

    def _update_named_columns(self, target: str, value: ast.expr) -> None:
        """Record whether the frame bound to `target` may have named columns."""
        if self._columns_may_be_named(value):
            self._named_columns.add(target)
        else:
            self._named_columns.discard(target)

    def _columns_may_be_named(self, expr: ast.expr) -> bool:
        """
        Whether the columns axis of the frame `expr` evaluates to may be
        named, or be a MultiIndex.

        `melt` then names its variable column(s) after the axis. Like
        `_index_may_be_named`, only the spine is walked. Frames built by
        DataFrame constructors from literals have an unnamed flat axis;
        frames read from files (a parquet or pickle file can store the
        name, `header=[0, 1]` reads a MultiIndex), `concat(keys=...)` and
        methods like rename_axis or set_axis may not.
        """
        while True:
            match expr:
                case ast.Call(func=func, args=args, keywords=keywords) if (
                    pandas_function := self._pandas_function(func)
                ) is not None:
                    name = pandas_function[1]
                    if name.startswith("read_") or (
                        name == "concat" and any(kw.arg == "keys" for kw in keywords)
                    ):
                        return True
                    return self._any_frame(args, keywords, self._columns_may_be_named)
                case ast.Call() if (summary := self._call_helper(expr)) is not None:
                    return summary.named_columns
                case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                    return self._functions[name].named_columns
                case ast.Call(
                    func=ast.Attribute(value=inner, attr=method),
                    args=args,
                    keywords=keywords,
                ):
                    if method in _COLUMNS_AXIS_METHODS:
                        return True
                    if method in _COMBINING_METHODS and self._any_frame(
                        args, keywords, self._columns_may_be_named
                    ):
                        return True
                    expr = inner
                case ast.Attribute(attr="T"):
                    return True
                case ast.Subscript(value=inner) | ast.Attribute(value=inner):
                    expr = inner
                case ast.Name(id=name):
                    return name in self._named_columns
                case _ if (operands := _operands(expr)) is not None:
                    return any(self._columns_may_be_named(op) for op in operands)
                case _:
                    return False

    def _any_frame(
        self,
        args: list[ast.expr],
        keywords: list[ast.keyword],
        predicate: Callable[[ast.expr], bool],
    ) -> bool:
        """Whether `predicate` holds for a frame passed in `args`/`keywords`."""
        for value in [*args, *(kw.value for kw in keywords)]:
            if isinstance(value, ast.Constant):
                continue
            elements = (
                [e for e in value.elts if not isinstance(e, ast.Constant)]
                if isinstance(value, (ast.List, ast.Tuple))
                else [value]
            )
            if any(predicate(e) for e in elements):
                return True
        return False

    def _may_have_named_index(self, call: ast.Call) -> bool:
        """Whether a frame used in `call` may have a named index."""
        # The receiver, untracked as a variable when inline:
        # pd.read_parquet(...).query(...), df.rename_axis("k").query(...)
        if isinstance(call.func, ast.Attribute) and self._index_may_be_named(
            call.func.value
        ):
            return True
        return any(
            isinstance(node, ast.Name) and node.id in self._named_index
            for node in ast.walk(call)
        )
