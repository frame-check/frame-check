"""Evaluate expressions to the columns of the frame they produce."""

import ast
from collections.abc import Iterable
from functools import partial

from frame_check_core import diagnostic
from frame_check_core.analysis.axis_names import (
    _INDEX_KEY_METHODS,
    _INDEX_PRESERVING_METHODS,
)
from frame_check_core.analysis.frame_values import FRAME_FUNCTIONS, returns_new_frame
from frame_check_core.analysis.index_names import IndexNames
from frame_check_core.analysis.name_uses import _constant_labels
from frame_check_core.analysis.selections import (
    _column_mask,
    _iloc_keeps_columns,
    _row_mask,
    _selects_rows,
    _window_aggregation,
)
from frame_check_core.analysis.syntax import _keyword, _operands, _root_name, _scalar
from frame_check_core.diagnostic.region import CodeRegion
from frame_check_core.handlers import groupby
from frame_check_core.handlers.dataframe import (
    UNNAMED_INDEX,
    df_drop,
    drop_labels,
    reset_index_result,
)
from frame_check_core.handlers.groupby import GroupBy, Indexed
from frame_check_core.handlers.models import (
    DF,
    PD,
    DFFuncResult,
    FrameValue,
    Result,
    call_with_inplace,
    get_result,
    parse_args,
)
from frame_check_core.labels import Label, is_label, literal_label
from frame_check_core.tracker import Tracker

# Methods whose result may lack some of the columns: those of other dtypes, or
# with missing values
_DROPPING_METHODS = frozenset(
    {
        *("agg", "aggregate", "corr", "cov", "describe", "ewm", "expanding"),
        *("rolling", "select_dtypes"),
    }
)

# Methods whose result has the same labels, less those dropped
_KEEPING_LABELS = _INDEX_PRESERVING_METHODS - {"add_prefix", "add_suffix", "rename"}


def _reset_named_index(
    index: tuple[Label | None, ...],
    columns: set[Label],
    args: list[Result],
    keywords: dict[str, Result],
) -> DFFuncResult:
    """The handler of `reset_index` for a frame with the index names `index`."""
    return reset_index_result(columns, index, args, keywords)


class Evaluation(IndexNames):
    """Evaluate expressions to the columns of the frame they produce."""

    def _try_create_dataframe(self, target: str, value: ast.expr) -> bool:
        """
        Attempt to detect and register a DataFrame creation, `target = value`.

        Handles patterns like:
        - `df = pd.read_csv("file.csv", usecols=["A", "B"])`
        - `df = pd.DataFrame({"col1": [1], "col2": [2]})`

        Returns:
            True if a DataFrame was created and registered, False otherwise.
        """
        if not self._is_pandas_call(value):
            return False

        frame = self._eval_frame(value)
        if frame is None:
            return False

        # Register the new DataFrame
        maybe = self._may_lack(value, frame[1])
        self.dfs[target] = Tracker.new_with_columns(target, columns=list(frame[1]))
        self.dfs[target].order = self._column_order(value, frame[1])
        self.dfs[target].maybe = set(maybe)
        self._update_named_index(target, value)
        self._update_named_columns(target, value)
        return True

    def _call_pandas(
        self, call: ast.Call, label: str, function_name: str
    ) -> set[Label] | None:
        """
        Run the registered handler for a pandas function call.

        Args:
            call: The call AST node, e.g. for `pd.read_csv(...)`.
            label: How the call is referred to in diagnostics (e.g. 'pd.merge').
            function_name: The pandas function being called.

        Returns:
            The created frame's columns, or None if they can't be determined.
        """
        function = PD.get_method(function_name)
        if function is None or function_name in self._patched:
            return None
        # Errors are reported once, however many times the call is run
        report = id(call) not in self._evaluated_calls
        self._evaluated_calls.add(id(call))
        created_df, error = function(
            call.args, call.keywords, self.definitions, self._frame_arg
        )
        if function_name in _INDEX_KEY_METHODS and self._may_have_named_index(call):
            # Keys may name index levels, which aren't tracked
            error = None
        if (
            function_name == "melt"
            and created_df is not None
            and self._melt_var_name_from_columns(call, offset=1)
        ):
            frame = call.args[0] if call.args else _keyword(call, "frame")
            if frame is None or self._columns_may_be_named(frame):
                created_df = None
        if report and error is not None and error.frame is not None:
            self._report(
                error.frame,
                diagnostic.missing_columns(
                    action=f"{label}()",
                    missing_cols=error.missing,
                    node=call,
                    df_name=error.frame,
                    available_cols=error.available or [],
                ),
            )
        if created_df is None:
            return None
        if function_name == "merge":
            left, right = (
                call.args[i] if len(call.args) > i else _keyword(call, key)
                for i, key in enumerate(("left", "right"))
            )
            created_df.columns |= self._uncertain_overlap(left, right)
        return created_df.columns

    def _call_method(
        self, label: str, columns: Iterable[Label], call: ast.Call, method_name: str
    ) -> tuple[DF, DF | None, DF | None] | None:
        """
        Run the registered handler for `method_name` on a frame's columns.

        Reports any error returned by the handler as a diagnostic.

        Args:
            label: How the frame is referred to in diagnostics (e.g. 'df').
            columns: The frame's columns before the call.
            call: The method call AST node.
            method_name: The DataFrame method being called.

        Returns:
            The (original, updated, returned) frames, or None if the method
            has no registered handler.
        """
        if method_name not in DF.func_registry or method_name in self._patched:
            return None
        method = DF(columns).get_method(method_name)
        if method is None:
            return None
        # Errors are reported once, however many times the call is run (by
        # visit_Call, then when its result is bound)
        report = id(call) not in self._evaluated_calls
        self._evaluated_calls.add(id(call))

        updated_df, returned_df, error = method(
            call.args, call.keywords, self.definitions, self._frame_arg
        )
        if method_name in _INDEX_KEY_METHODS and self._may_have_named_index(call):
            # Keys may name index levels, which aren't tracked
            error = None
        if (
            method_name == "melt"
            and returned_df is not None
            and isinstance(call.func, ast.Attribute)
            and self._melt_var_name_from_columns(call, offset=0)
            and self._columns_may_be_named(call.func.value)
        ):
            # The variable column is named after the columns axis
            returned_df = None
        if (
            method_name in ("merge", "join")
            and returned_df is not None
            and isinstance(call.func, ast.Attribute)
        ):
            other = "right" if method_name == "merge" else "other"
            returned_df.columns |= self._uncertain_overlap(
                call.func.value, call.args[0] if call.args else _keyword(call, other)
            )
        index = None
        if method_name == "reset_index" and isinstance(call.func, ast.Attribute):
            index = self._known_index(call.func.value)
        if index is not None and index != UNNAMED_INDEX:
            # The index level names it turns into columns are known (the
            # handler assumes an unnamed index)
            argsv, keywordsv = parse_args(
                call.args, call.keywords, self.definitions, self._frame_arg
            )
            updated, returned, _ = call_with_inplace(
                method_name,
                partial(_reset_named_index, index),
                method.df.columns,
                argsv,
                keywordsv,
            )
            updated_df = None if updated is None else DF(updated)
            returned_df = None if returned is None else DF(returned)
        elif (
            method_name == "reset_index"
            and index is None
            and self._may_have_named_index(call)
        ):
            # The index level names it turns into columns aren't known
            if returned_df is not None and returned_df.columns != method.df.columns:
                returned_df = None
            if updated_df is not None and updated_df.columns != method.df.columns:
                updated_df = None
        if report and error is not None:
            self._report(
                _root_name(call),
                diagnostic.missing_columns(
                    action=f"{label}.{method_name}()",
                    missing_cols=error.missing,
                    node=call,
                    region=CodeRegion.from_method_call(node=call),
                    df_name=error.frame or label,
                    available_cols=(
                        error.available
                        if error.available is not None
                        else list(method.df.columns)
                    ),
                ),
            )
        return method.df, updated_df, returned_df

    def _uncertain_overlap(
        self, left: ast.expr | None, right: ast.expr | None
    ) -> frozenset[Label]:
        """
        The columns that two joined frames may or may not both have.

        They keep their name in the result if only one has them, and get
        suffixes otherwise.
        """
        if left is None or right is None:
            return frozenset()
        frames = self._eval_frame(left), self._eval_frame(right)
        if frames[0] is None or frames[1] is None:
            return frozenset()
        both = frames[0][1] & frames[1][1]
        return self._may_lack(left, both) | self._may_lack(right, both)

    def _may_lack(self, expr: ast.expr, columns: Iterable[Label]) -> frozenset[Label]:
        """
        Those of `columns`, known for the frame `expr`, that it may not have.

        A superset of them: if a frame `expr` is made from may lack some,
        and its columns are renamed or combined on the way, any may. Only
        the spine is walked, like in `_index_may_be_named`.
        """
        renamed = False
        while True:
            match expr:
                case ast.Name(id=name):
                    tracker = self.dfs.get(name)
                    if tracker is None or not tracker.maybe:
                        return frozenset()
                    return frozenset(
                        columns if renamed else tracker.maybe.intersection(columns)
                    )
                case ast.NamedExpr(value=value):
                    expr = value
                case ast.Call(func=func, args=args, keywords=keywords) if (
                    self._pandas_function(func) is not None
                ):
                    if self._any_frame(args, keywords, self._lacks_some):
                        return frozenset(columns)
                    return frozenset()
                case ast.Call() if (summary := self._call_helper(expr)) is not None:
                    return (
                        frozenset(columns if renamed else summary.maybe)
                        & summary.columns
                    )
                case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                    return self._functions[name].maybe
                case ast.Call(
                    func=ast.Attribute(value=inner, attr=method),
                    args=args,
                    keywords=keywords,
                ):
                    if method in _DROPPING_METHODS or (
                        method == "dropna" and _keyword(expr, "axis") is not None
                    ):
                        return frozenset(columns)
                    if method not in _KEEPING_LABELS:
                        renamed = True
                        if self._any_frame(args, keywords, self._lacks_some):
                            return frozenset(columns)
                    expr = inner
                case (
                    ast.Subscript(slice=ast.List())
                    | ast.Subscript(slice=ast.Tuple(elts=[_, ast.List()]))
                ):
                    # A selection of columns: they must exist
                    return frozenset()
                case ast.Subscript(value=inner) | ast.Attribute(value=inner):
                    expr = inner
                case _ if (operands := _operands(expr)) is not None:
                    if any(self._lacks_some(operand) for operand in operands):
                        return frozenset(columns)
                    return frozenset()
                case _:
                    return frozenset()

    def _lacks_some(self, expr: ast.expr) -> bool:
        """Whether `expr` is a frame that may lack one of its known columns."""
        if isinstance(expr, ast.Constant):
            return False
        frame = self._eval_frame(expr)
        return frame is not None and bool(self._may_lack(expr, frame[1]))

    def _frame_arg(self, expr: ast.expr) -> DF | None:
        """Resolve a handler argument to a tracked frame, e.g. `other` in `df.merge(other)`."""
        frame = self._eval_frame(expr)
        return None if frame is None else DF(frame[1], label=frame[0])

    def _is_frame(self, expr: ast.expr) -> bool:
        """
        Whether `expr` can only be a DataFrame, even with unknown columns.

        Known are the results of pandas functions, of functions of the
        module annotated `-> pd.DataFrame`, and names holding such a frame
        (see `FrameValue`), also after methods and selections that always
        give a frame.
        """
        while True:
            match expr:
                case ast.Name(id=name):
                    return name in self.dfs or isinstance(
                        self.definitions.get(name), FrameValue
                    )
                case ast.NamedExpr(value=value):
                    expr = value
                case ast.Call(func=func) if (
                    pandas_function := self._pandas_function(func)
                ) is not None:
                    return pandas_function[1] in FRAME_FUNCTIONS
                case ast.Call(func=ast.Name(id=name)):
                    return self._returns_frame(name)
                case ast.Call(func=ast.Attribute(value=inner, attr=method)):
                    if not returns_new_frame(expr, method):
                        return False
                    expr = inner
                case ast.Subscript(value=inner, slice=ast.List()):
                    expr = inner
                case ast.Subscript(
                    value=ast.Attribute(value=inner, attr="loc" | "iloc") | inner,
                    slice=key,
                ) if _row_mask(key):
                    expr = inner
                case _:
                    return False

    def _returns_frame(self, name: str) -> bool:
        """Whether `name` is a function of the module annotated to return a frame."""
        module = self._module
        if module is None:
            return False
        if self._frame_functions is None:
            self._frame_functions = {
                stmt.name
                for stmt in module.body
                if isinstance(stmt, ast.FunctionDef)
                and not stmt.decorator_list
                and self._is_frame_annotation(stmt.returns)
            }
        return (
            name in self._frame_functions
            and self._scope_of(name) in (None, module)
            and name in self._module_names()[0]
        )

    def _eval_selected(
        self, expr: ast.expr, labels: list[Label] | None, suffix: str
    ) -> tuple[str, set[Label]] | None:
        """
        Select columns from `expr`, a frame with unknown columns.

        They may be missing, but the result has exactly these.
        """
        if not labels or not self._is_frame(expr):
            return None
        source = ast.unparse(expr)
        return f"{source if len(source) <= 40 else '(...)'}{suffix}", set(labels)

    def _eval_frame(self, expr: ast.expr) -> tuple[str, set[Label]] | None:
        """
        Evaluate the columns of a DataFrame-valued expression.

        Handles tracked names (`df`), pandas constructors (`pd.DataFrame(...)`),
        column subsets (`df[["A", "B"]]`) and method chains rooted at either
        (`df.assign(A=1).drop(columns="B")`).
        In-place effects on the intermediate frames of a chain are
        discarded, like at runtime. Results are cached per node.

        Args:
            expr: The expression to evaluate.

        Returns:
            A (label, columns) pair, where the label describes the expression
            for diagnostics, or None if it isn't a known DataFrame.
        """
        key = id(expr)
        if key in self._frames:
            return self._frames[key]
        frame = self._frames[key] = self._eval_frame_uncached(expr)
        return frame

    def _eval_frame_uncached(self, expr: ast.expr) -> tuple[str, set[Label]] | None:
        """Evaluate `expr` without the cache; see `_eval_frame`."""
        match expr:
            case ast.Name(id=name):
                tracker = self.dfs.get(name)
                if tracker is None:
                    return None
                return name, set(tracker.columns)
            case ast.NamedExpr(value=value):
                # (df := pd.read_csv(...)).drop(...)
                return self._eval_frame(value)
            case ast.Call(func=func) if (
                pandas_function := self._pandas_function(func)
            ) is not None:
                # pd.DataFrame({...}), pd.read_csv(...), DataFrame.from_dict(...)
                label, function_name = pandas_function
                columns = self._call_pandas(expr, label, function_name)
                if columns is None:
                    return None
                return f"{label}(...)", columns
            case ast.Call(func=ast.Attribute(attr=method_name)) if (
                window := _window_aggregation(expr)
            ) is not None:
                # df.rolling(3).mean(): non-numeric columns raise, or are
                # dropped (numeric_only=True), so the columns are a superset
                frame = self._eval_frame(window[0])
                if frame is None:
                    return None
                return f"{frame[0]}.{window[1]}(...).{method_name}(...)", frame[1]
            case ast.Call() if (summary := self._call_helper(expr)) is not None:
                return f"{_root_name(expr)}(...)", set(summary.columns)
            case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                # mk(...), a function defined in the module
                return f"{name}(...)", set(self._functions[name].columns)
            case ast.Call(func=ast.Attribute(value=inner, attr=method_name)):
                if (grouped := self._eval_grouped(expr)) is not None:
                    # df.groupby("k"), df.groupby("k").sum(), s.reset_index()
                    match grouped:
                        case (str(label), _, Indexed(columns=frozenset() as cols)):
                            return label, set(cols)
                    return None
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                label, columns = frame
                result = self._call_method(label, columns, expr, method_name)
                if result is None or result[2] is None:
                    return None
                return f"{label}.{method_name}(...)", result[2].columns
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="iloc"), slice=key
            ):
                # df.iloc[:5], df.iloc[rows, :]. Positional column selections
                # aren't mapped to names: column order isn't tracked.
                if not _iloc_keeps_columns(key):
                    return None
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                return f"{frame[0]}.iloc[...]", frame[1]
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="loc") | inner, slice=key
            ) if _row_mask(key) and not (
                isinstance(inner, ast.Attribute) and inner.attr in ("at", "iat")
            ):
                # Row selections: df[df["a"] > 0], df.loc[mask], df[:5]
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                return f"{frame[0]}[...]", frame[1]
            case ast.Subscript(value=inner, slice=ast.List(elts=elts)):
                # df[["A", "B"]]
                frame = self._eval_frame(inner)
                if frame is None:
                    return self._eval_selected(inner, _constant_labels(elts), "[[...]]")
                return self._select(frame, elts, expr, "[[...]]")
            case ast.Subscript(value=inner, slice=ast.Name() as key) if (
                names := self._named_list(key)
            ) is not None:
                # cols = ["A", "B"]; df[cols]
                frame = self._eval_frame(inner)
                if frame is None:
                    return self._eval_selected(inner, names, "[[...]]")
                return self._select_labels(frame, names, expr, "[[...]]")
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="loc"),
                slice=ast.Tuple(elts=[row_selector, col_selector]),
            ):
                # df.loc[rows, ["A", "B"]] / df.loc[rows, :]
                frame = self._eval_frame(inner)
                if frame is None:
                    if not _selects_rows(row_selector):
                        # One row: a Series
                        return None
                    match col_selector:
                        case ast.List(elts=elts):
                            selected = _constant_labels(elts)
                        case ast.Name():
                            selected = self._named_list(col_selector)
                        case _:
                            return None
                    return self._eval_selected(inner, selected, ".loc[...]")
                match col_selector:
                    case ast.List(elts=elts):
                        return self._select(frame, elts, expr, ".loc[...]")
                    case ast.Name() if (
                        names := self._named_list(col_selector)
                    ) is not None:
                        return self._select_labels(frame, names, expr, ".loc[...]")
                    case ast.Name() | ast.JoinedStr() if (
                        names := self._key_labels(col_selector)
                    ) is not None:
                        # df.loc[rows, c]: a Series; see the literal case below
                        if _selects_rows(row_selector):
                            self._select_labels(frame, names, expr, ".loc[...]")
                        return None
                    case ast.Slice(lower=None, upper=None, step=None):
                        return f"{frame[0]}.loc[...]", frame[1]
                    case ast.Constant() if literal_label(col_selector) is not None:
                        # df.loc[rows, "A"]: a Series, but "A" must exist.
                        # Unless `rows` may be a scalar: with a MultiIndex,
                        # df.loc["x", "A"] is the row ("x", "A")
                        if _selects_rows(row_selector):
                            self._select(frame, [col_selector], expr, ".loc[...]")
                        return None
                if isinstance(inner, ast.Name):
                    # A boolean mask over the frame's own columns:
                    # df.loc[:, ~df.columns.str.startswith("tmp")]
                    kept = _column_mask(col_selector, inner.id, frame[1])
                    if kept is not None:
                        return f"{frame[0]}.loc[...]", kept
                return None
            case _ if (operands := _operands(expr)) is not None:
                return self._eval_operation(expr, operands)
            case _:
                return None

    def _eval_operation(
        self, expr: ast.expr, operands: list[ast.expr]
    ) -> tuple[str, set[Label]] | None:
        """
        Evaluate an element-wise operation on frames and scalars (`df * 2`,
        `df + other`, `~mask`, `df > 0`).

        Scalars keep the columns, and frames align on the union of their
        columns. Any other operand (a Series aligning on the columns, an
        unknown value) gives unknown columns.
        """
        columns: set[Label] = set()
        frames = 0
        for operand in operands:
            if _scalar(operand):
                continue
            frame = self._eval_frame(operand)
            if frame is None:
                return None
            frames += 1
            columns |= frame[1]
        if not frames:
            return None
        label = ast.unparse(expr)
        return (label if len(label) <= 40 else "(...)"), columns

    def _eval_grouped(
        self, expr: ast.expr
    ) -> tuple[str, str, GroupBy | Indexed] | None:
        """
        Evaluate a GroupBy, or a groupby result whose index names are known.

        That is `df.groupby("k")` and its selections (`[["a"]]`, `["a"]`),
        their aggregations (`.sum()`, `.agg(...)`, `.size()`), counts
        (`df["a"].value_counts()`) and the frames made of such results with
        `reset_index()` and `to_frame()`. Unknown labels in selections and
        aggregations raise KeyError, so they are reported (once). Results
        are cached per node.

        Returns:
            A (label, frame label, value) triple, where the label describes
            the expression and the frame label the grouped frame, for
            diagnostics, or None if `expr` isn't such a value.
        """
        key = id(expr)
        if key in self._grouped:
            return self._grouped[key]
        result = self._grouped[key] = self._eval_grouped_uncached(expr)
        return result

    def _eval_grouped_uncached(
        self, expr: ast.expr
    ) -> tuple[str, str, GroupBy | Indexed] | None:
        """Evaluate `expr` without the cache; see `_eval_grouped`."""
        match expr:
            case ast.Call(func=ast.Attribute(value=inner, attr="groupby")):
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                label, columns = frame
                # Reports a missing key
                self._call_method(label, columns, expr, "groupby")
                args, keywords = parse_args(expr.args, expr.keywords, self.definitions)
                gb = groupby.groupby_of(columns, args, keywords)
                return f"{label}.groupby(...)", label, gb
            case ast.Subscript(value=inner, slice=key, ctx=ast.Load()):
                match self._eval_grouped(inner):
                    case (str(label), str(frame_label), GroupBy() as gb) if (
                        gb.selection is None
                    ):
                        pass
                    case _:
                        return None
                single = literal_label(key)
                series = True
                if single is not None:
                    labels = [single]
                elif isinstance(key, ast.List):
                    if (listed := _constant_labels(key.elts)) is None:
                        return None
                    labels, series = listed, False
                elif (named := self._named_list(key)) is not None:
                    # cols = ["a", "b"]; df.groupby("k")[cols]
                    labels, series = named, False
                elif (keyed := self._key_labels(key)) is not None:
                    # c = "a" or `for c in ["a", "b"]`: df.groupby("k")[c]
                    labels = keyed
                else:
                    return None
                missing = [col for col in labels if col not in gb.columns]
                if missing and id(expr) not in self._evaluated_calls:
                    self._evaluated_calls.add(id(expr))
                    self._report(
                        _root_name(expr),
                        diagnostic.missing_columns(
                            action=f"{label}[...]",
                            missing_cols=missing,
                            node=expr,
                            df_name=frame_label,
                            available_cols=list(gb.columns),
                        ),
                    )
                if missing or (series and len(labels) > 1):
                    # A loop variable selects a different column each time
                    return None
                return (
                    f"{label}[...]",
                    frame_label,
                    groupby.select(gb, labels, series=series),
                )
            case ast.Call(func=ast.Attribute(value=inner, attr=method)):
                return self._eval_grouped_call(expr, inner, method)
        return None

    def _eval_grouped_call(
        self, call: ast.Call, receiver: ast.expr, method: str
    ) -> tuple[str, str, GroupBy | Indexed] | None:
        """`_eval_grouped` for `receiver.method(...)`."""
        gb: GroupBy | None = None
        if method in groupby.METHODS:
            match self._eval_grouped(receiver):
                case (str(label), str(frame_label), GroupBy() as gb):
                    pass
            if gb is not None:
                args, keywords = parse_args(call.args, call.keywords, self.definitions)
                value, missing = groupby.aggregate(gb, method, args, keywords)
                if missing and id(call) not in self._evaluated_calls:
                    self._evaluated_calls.add(id(call))
                    available = gb.selection if gb.selection is not None else gb.columns
                    self._report(
                        _root_name(call),
                        diagnostic.missing_columns(
                            action=f"{label}.{method}()",
                            missing_cols=missing,
                            node=call,
                            region=CodeRegion.from_method_call(node=call),
                            df_name=frame_label,
                            available_cols=list(available),
                        ),
                    )
                if value is None:
                    return None
                return f"{label}.{method}(...)", frame_label, value

        if method in ("reset_index", "to_frame"):
            match self._eval_grouped(receiver):
                case (str(label), str(frame_label), Indexed() as indexed):
                    pass
                case _:
                    return None
            args, keywords = parse_args(call.args, call.keywords, self.definitions)
            if method == "reset_index":
                result = groupby.reset_index(indexed, args, keywords)
            else:
                result = groupby.to_frame(indexed, args, keywords)
            if result is None:
                return None
            return f"{label}.{method}(...)", frame_label, result

        if method == "value_counts":
            args, keywords = parse_args(call.args, call.keywords, self.definitions)
            match receiver:
                case ast.Subscript(value=frame_expr, slice=key) if (
                    column := literal_label(key)
                ) is not None:
                    # df["a"].value_counts()
                    frame = self._eval_frame(frame_expr)
                    if frame is None or column not in frame[1]:
                        return None
                    counts = groupby.series_value_counts(column, args, keywords)
                case _:
                    # df.value_counts(subset)
                    frame = self._eval_frame(receiver)
                    if frame is None:
                        return None
                    counts = groupby.frame_value_counts(frame[1], args, keywords)
            if counts is None:
                return None
            return f"{frame[0]}.value_counts(...)", frame[0], counts
        return None

    def _select(
        self,
        frame: tuple[str, set[Label]],
        elts: list[ast.expr],
        node: ast.expr,
        suffix: str,
    ) -> tuple[str, set[Label]] | None:
        """
        Select the columns listed in `elts` from `frame`.

        Selecting unknown labels raises KeyError, so they are reported.

        Returns:
            The selected frame, or None if the labels aren't all literal
            labels.
        """
        col_names = _constant_labels(elts)
        if col_names is None:
            return None
        return self._select_labels(frame, col_names, node, suffix)

    def _select_labels(
        self,
        frame: tuple[str, set[Label]],
        col_names: list[Label],
        node: ast.expr,
        suffix: str,
    ) -> tuple[str, set[Label]]:
        """`_select` with the labels already resolved."""
        label, columns = frame
        if missing := [col for col in col_names if col not in columns]:
            self._report(
                _root_name(node),
                diagnostic.missing_columns(
                    action=f"{label}{suffix}",
                    missing_cols=missing,
                    node=node,
                    df_name=label,
                    available_cols=list(columns),
                ),
            )
        return f"{label}{suffix}", set(col_names)

    def _bind_frame(
        self, target: str, value: ast.expr, columns: Iterable[Label]
    ) -> None:
        """
        Bind the columns of a DataFrame-valued expression to `target`.

        For `df = df...` (the value is derived from the target itself), the
        existing tracker is diffed instead of rebuilt, which also keeps
        column dependencies.
        """
        order = self._column_order(value, columns)
        maybe = self._may_lack(value, columns)
        tracker = self.dfs.get(target)
        if tracker is not None and _root_name(value) == target:
            self._unshare(target).set_columns(set(columns))
        else:
            self.dfs[target] = Tracker.new_with_columns(target, columns=list(columns))
        self._update_named_index(target, value)
        self._update_named_columns(target, value)
        self.dfs[target].order = order
        self.dfs[target].maybe = set(maybe)

    def _column_order(
        self, expr: ast.expr, columns: Iterable[Label]
    ) -> tuple[Label, ...] | None:
        """Only explicit, unique labels establish positional information."""
        match expr:
            case ast.Name(id=name) if name in self.dfs:
                return self.dfs[name].order
            case ast.Call() if (summary := self._calls.get(id(expr))) is not None:
                return summary.order
            case ast.Call(
                func=ast.Attribute(value=inner, attr="copy" | "head" | "tail")
            ):
                return self._column_order(inner, columns)
            case ast.Call(func=func, args=args) if (
                pd := self._pandas_function(func)
            ) and pd[1] == "DataFrame":
                explicit = _keyword(expr, "columns")
                data = args[0] if args else _keyword(expr, "data")
                if isinstance(explicit, ast.List):
                    keys = explicit.elts
                elif explicit is None and len(args) < 3 and isinstance(data, ast.Dict):
                    keys = [k for k in data.keys if k is not None]
                    if len(keys) != len(data.keys):
                        return None
                else:
                    return None
            case ast.Subscript(slice=ast.List(elts=keys)):
                pass
            case _:
                return None
        labels = _constant_labels(keys)
        if (
            labels is None
            or len(labels) != len(set(labels))
            or set(labels) != set(columns)
        ):
            return None
        return tuple(labels)

    def _apply_nested_inplace(self, call: ast.Call) -> None:
        """
        Apply an in-place method call inside an expression, or that may not
        run (`c and df.insert(0, "a", 1)`, `[df.insert(...) for ...]`).

        It may run any number of times: the frame keeps the columns it had.
        """
        func = call.func
        if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name):
            return
        name, method = func.value.id, func.attr
        if name not in self.dfs or id(call) in self._applied_inplace:
            return
        if method == "__setitem__":
            self._applied_inplace.add(id(call))
            label = get_result(call.args[0], self.definitions) if call.args else None
            self._add_columns(name, [label] if is_label(label) else None)
            return
        if method != "insert" and not any(
            kw.arg is None
            or (
                kw.arg == "inplace"
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
            )
            for kw in call.keywords
        ):
            return
        self._applied_inplace.add(id(call))
        tracker = self.dfs[name]
        result = self._call_method(name, tracker.columns, call, method)
        if result is None:
            return
        updated = result[1]
        self._add_columns(name, None if updated is None else updated.columns)
        self._mark_named(self._named_index, name)

    def _melt_var_name_from_columns(self, call: ast.Call, offset: int) -> bool:
        """
        Whether `melt` takes its variable column name from the columns axis.

        That is when `var_name` is omitted or None. `offset` is the number
        of positional arguments before `id_vars` (1 for `pd.melt(df, ...)`).
        """
        var_name = _keyword(call, "var_name")
        if var_name is None and len(call.args) > offset + 2:
            var_name = call.args[offset + 2]
        return var_name is None or get_result(var_name, self.definitions) is None

    def _try_dataframe_method(self, call: ast.expr, target: str | None) -> bool:
        """
        Attempt to detect and handle DataFrame method calls.

        Handles patterns like:
        - `df = df.assign(new_col=values)` (returns a new DataFrame)
        - `df.insert(1, "new_col", values)` (modifies `df` in place)
        - `s = df.pop("col")` (modifies `df` in place, returns a Series)
        - `df = df.assign(A=1).assign(B=2)` (method chains)

        In-place changes are applied to the source DataFrame's tracker, while
        a returned DataFrame is bound to `target`.

        Args:
            call: The expression that may be a DataFrame method call.
            target: Name the call result is assigned to, or None for a
                standalone expression statement.

        Returns:
            True if a DataFrame method was handled, False otherwise.
        """
        # Match: <frame>.method(...)
        match call:
            case ast.Call(func=ast.Attribute(value=source, attr=method_name)):
                pass
            case _:
                return False

        if method_name == "pipe" and self._helpers:
            return False
        if method_name in DF.func_registry:
            self._applied_inplace.add(id(call))
        if (grouped := self._eval_grouped(call)) is not None:
            # A GroupBy, or an aggregation (only frames are bound)
            if target is not None:
                match grouped:
                    case (_, _, Indexed(columns=frozenset() as cols)):
                        self._bind_frame(target, call, cols)
                    case _:
                        self.dfs.pop(target, None)
            return True

        tracker = None
        columns: Iterable[Label]
        if isinstance(source, ast.Name):
            tracker = self.dfs.get(source.id)
            if tracker is None:
                return False
            label, columns = source.id, tracker.columns.keys()
        else:
            # Method chain: the source is an intermediate frame
            frame = self._eval_frame(source)
            if frame is None:
                return False
            label, columns = frame

        # For df = df.drop(...), update only the removed keys. Materializing
        # and diffing two complete schemas per step is quadratic on wide frames.
        if (
            tracker is not None
            and target == label
            and DF.func_registry.get(method_name) is df_drop
            and all(
                kw.arg in ("columns", "labels", "axis", "errors")
                for kw in call.keywords
            )
        ):
            args, kwargs = parse_args(call.args, call.keywords, self.definitions)
            removed = drop_labels(args, kwargs)
            if removed and all(col in tracker.columns for col in removed):
                self._unshare(label).drop_known(removed)
                return True

        # The index names after an in-place call (e.g. set_index("a",
        # inplace=True)), computed from the frame before it
        inplace = _keyword(call, "inplace")
        index = (
            self._known_index(call)
            if tracker is not None and inplace is not None
            else None
        )
        result = self._call_method(label, columns, call, method_name)
        if result is None:
            return False
        original_df, updated_df, returned_df = result

        if tracker is not None:
            if updated_df is None:
                # Changed in place in a way we can't follow: stop tracking
                self._untrack(label)
            elif updated_df.columns != original_df.columns:
                added = updated_df.columns - original_df.columns
                tracker.set_columns(updated_df.columns)
                if inplace is not None and not isinstance(inplace, ast.Constant):
                    # It may not have been changed
                    tracker.maybe = set(updated_df.columns)
                elif tracker.maybe:
                    # E.g. the new name of a column it may not have
                    tracker.maybe |= added
            if updated_df is not None and not (
                inplace is None
                or (isinstance(inplace, ast.Constant) and inplace.value is False)
            ):
                # Unless it's certain that the call was in place
                certain = isinstance(inplace, ast.Constant)
                tracker.index = index if certain else None
                if not certain:
                    self._mark_named(self._named_index, label)

        if target is None:
            return True

        if returned_df is not None:
            self._bind_frame(target, call, returned_df.columns)
        else:
            # The target now holds a non-DataFrame result (e.g. a Series or
            # None); stop tracking it so it can't produce false positives.
            self.dfs.pop(target, None)
        return True
