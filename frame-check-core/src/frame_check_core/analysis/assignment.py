"""Apply assignments and deletions to the tracked frames."""

import ast
from functools import partial
from typing import Any

from frame_check_core import diagnostic
from frame_check_core.analysis.axis_names import (
    _columns_axis_root,
    _columns_target,
    _index_attribute_root,
    _indexer_target,
)
from frame_check_core.analysis.escapes import held_values
from frame_check_core.analysis.flow import Flow
from frame_check_core.analysis.selections import (
    _keeps_columns,
    _selects_existing,
    _window_aggregation,
)
from frame_check_core.analysis.syntax import (
    _collect_target_names,
    _may_be_itself,
    _not,
    _operands,
    _root_name,
)
from frame_check_core.extractors import extract, extract_single_column_ref
from frame_check_core.handlers.models import (
    DF,
    FRAME,
    FrameValue,
    Pending,
    Result,
    Truth,
    Unknown,
    get_result,
)
from frame_check_core.labels import is_label, literal_label
from frame_check_core.tracker import Tracker


def _with_value(target: ast.Subscript, value: ast.expr) -> ast.Subscript:
    """The target `value[key]`, for `target` with the key `key`."""
    return ast.copy_location(ast.Subscript(value, target.slice, target.ctx), target)


# Values that may hold code that runs later (see `_defer`)
_MAY_DEFER = (ast.Lambda, ast.GeneratorExp, ast.Dict, ast.List, ast.Tuple)


class Assignment(Flow):
    """Apply assignments and deletions to the tracked frames."""

    def _store(self, target: ast.expr) -> None:
        """
        Add the columns written by storing any value in `target`: `df["a"]`,
        `df.loc[:, "a"]`, `df["a"], (df["b"], x)`, `f(df)["a"]`, ...

        Names are bound by the caller.
        """
        match target:
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for element in elts:
                    self._store(element)
            case ast.Starred(value=value):
                self._store(value)
            case ast.Attribute(value=ast.Name(id=name), attr="columns" | "__class__"):
                self._untrack(name)
            case ast.Subscript(value=ast.NamedExpr(target=name)):
                # (df2 := df)["a"] = 1
                self._store(_with_value(target, name))
            case ast.Subscript(value=ast.Call() as call):
                # f(df)["a"] = 1, for a helper returning its argument
                if (source := self._call_alias.get(id(call))) is not None:
                    name = ast.Name(source, ast.Load())
                    self._store(_with_value(target, name))
            case ast.Subscript() if _indexer_target(target):
                self._apply_indexer_assignment(target)
            case ast.Subscript(value=ast.Name(id=name)) if name in self.dfs:
                if (ref := extract_single_column_ref(target)) is not None:
                    for column in ref.col_names:
                        self.dfs[name].try_add(column)
                else:
                    self._apply_dynamic_column_assignment(target)

    def _apply_dynamic_column_assignment(self, target: ast.expr) -> None:
        """
        Handle `df[key] = ...` where `key` isn't a literal label.

        A key that resolves to labels through definitions (`name = "x"`)
        adds them. One selecting rows or columns that the frame has adds
        none (see `_selects_existing`). Any other key (a loop variable, a
        call) may add any column, so the frame stops being tracked.
        """
        match target:
            case ast.Subscript(value=ast.Name(id=df_name), slice=key):
                pass
            case _:
                return
        tracker = self.dfs.get(df_name)
        if tracker is None:
            return

        if (loop := self._loop_labels_of(key)) is not None:
            # for c in ["a", "b"]: df[c] = ...: every label is added by some
            # iteration (or none, if the loop never runs); see _widen_for_loop
            if loop is not self._widened_labels:
                for column in loop.labels:
                    tracker.try_add(column)
            return

        labels = get_result(key, self.definitions)
        if is_label(labels):
            labels = [labels]
        if isinstance(labels, list) and labels and all(is_label(c) for c in labels):
            for column in labels:
                if is_label(column):
                    tracker.try_add(column)
        elif not _selects_existing(key, df_name):
            self._untrack(df_name)

    def _apply_indexer_assignment(self, target: ast.expr) -> None:
        """
        Add the columns created by `df.loc[rows, cols] = ...` or `df.at[i, col] = ...`.

        pandas enlarges the frame with new column labels. A slice (`:`)
        selects existing columns. A selector that can't be resolved may add
        unknown columns, so the frame stops being tracked, unless it is
        derived from the frame itself (e.g. a mask over `df.columns`).
        """
        match target:
            case ast.Subscript(
                value=ast.Attribute(value=ast.Name(id=df_name)),
                slice=ast.Tuple(elts=[_, col_selector]),
            ):
                pass
            case _:
                return
        tracker = self.dfs.get(df_name)
        if tracker is None or isinstance(col_selector, ast.Slice):
            return

        if (loop := self._loop_labels_of(col_selector)) is not None:
            # Like df[c] = ... (see _apply_dynamic_column_assignment)
            if loop is not self._widened_labels:
                for column in loop.labels:
                    tracker.try_add(column)
            return

        labels = get_result(col_selector, self.definitions)
        if is_label(labels):
            labels = [labels]
        if isinstance(labels, list) and all(is_label(c) for c in labels):
            for column in labels:
                if is_label(column):
                    tracker.try_add(column)
        elif not _selects_existing(col_selector, df_name):
            self._untrack(df_name)

    def _apply_columns_assignment(self, target: ast.expr, value: ast.expr) -> None:
        """
        Replace a frame's columns for `df.columns = [...]`.

        Names that can't be resolved statically (`df.columns.str.lower()`,
        a comprehension, ...) stop tracking the frame. A length mismatch
        raises at runtime, but isn't reported: the tracked columns can be a
        superset of the real ones, so the count isn't reliable.
        """
        if not isinstance(target, ast.Attribute) or not isinstance(
            target.value, ast.Name
        ):
            return
        df_name = target.value.id
        names = get_result(value, self.definitions)
        tracker = self.dfs.get(df_name)
        if tracker is None:
            if self.definitions.get(df_name) is not FRAME or not names:
                return
            # The columns of the frame weren't known, but now they are
            tracker = Tracker.new_with_columns(df_name, columns=[])
            self.dfs[df_name] = tracker

        if isinstance(names, list) and all(is_label(n) for n in names):
            tracker.set_columns({n for n in names if is_label(n)})
            # A new flat, unnamed columns axis
            self._named_columns.discard(df_name)
        else:
            self._untrack(df_name)

    def _bind_unpacked(self, target: ast.Tuple | ast.List, value: ast.expr) -> None:
        """
        Rebind the names of an unpacking target (`x, y = df, other`).

        Names unpacked from tracked frames in a literal tuple become their
        aliases; the right-hand side is evaluated before anything is bound
        (`df, df2 = df2, df` swaps). Other names hold unknown values now.
        """
        sources: list[ast.expr | None] = [None] * len(target.elts)
        if (
            isinstance(value, (ast.Tuple, ast.List))
            and len(value.elts) == len(target.elts)
            and not any(isinstance(e, ast.Starred) for e in value.elts)
        ):
            sources = list(value.elts)
        # (name, (tracker, may have a named index, named columns) or None)
        bound: list[tuple[str, tuple[Any, bool, bool] | None]] = []
        for element, source in zip(target.elts, sources, strict=True):
            if not isinstance(element, ast.Name):
                names: set[str] = set()
                _collect_target_names(element, names)
                bound.extend((name, None) for name in names)
                continue
            frame = None
            if isinstance(source, ast.Name) and source.id in self.dfs:
                frame = (
                    self.dfs[source.id],
                    source.id in self._named_index,
                    source.id in self._named_columns,
                )
            bound.append((element.id, frame))
        for name, frame in bound:
            self.definitions.pop(name, None)
            if frame is None:
                self.dfs.pop(name, None)
                continue
            self.dfs[name] = frame[0]
            for flags, named in (
                (self._named_index, frame[1]),
                (self._named_columns, frame[2]),
            ):
                if named:
                    flags.add(name)
                else:
                    flags.discard(name)

    def _apply_inplace_axis_rename(self, expr: ast.expr) -> None:
        """
        Record in-place renames of a frame's columns axis.

        `df.rename_axis(columns="n", inplace=True)` and
        `df.columns.set_names("n", inplace=True)` (or `.rename`).
        """
        match expr:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=name), attr="rename_axis")
            ):
                self._mark_named(self._named_columns, name)
            case ast.Call(
                func=ast.Attribute(
                    value=ast.Attribute(value=ast.Name(id=name), attr="columns"),
                    attr="set_names" | "rename",
                )
            ):
                self._mark_named(self._named_columns, name)

    def visit_Assign(self, node: ast.Assign) -> None:
        """
        Validate an assignment statement; see `_visit_assign`.

        Name targets (`df = (df := load()).assign(...)`, `a = b = value`)
        are bound after the value is visited (see `_assign_name`). Other
        targets (`x, df = (df := load()), 1`) may be visited first, so a
        walrus in the value rebinding them would overwrite them: such names
        become unknown.
        """
        mark = len(self._walrus_bound)
        if isinstance(node.value, _MAY_DEFER):
            self._defer(node.value)
        self._visit_assign(node)
        self._escape_assigned(node)
        if len(self._walrus_bound) > mark and not all(
            isinstance(target, ast.Name) for target in node.targets
        ):
            rebound = set(self._walrus_bound[mark:])
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in rebound:
                    self._forget(target.id)

    def _escape_assigned(self, node: ast.Assign) -> None:
        """
        The assigned objects may change through the targets: `o.df = df`,
        `frames = [df, df2]`, `best = df if c else df2`.

        Not `df2 = df`: they are aliases then.
        """
        value = node.value
        if isinstance(value, (ast.Compare, ast.BinOp, ast.Constant)):
            return  # A new object
        if isinstance(value, ast.Name):
            if all(
                isinstance(target, ast.Name) or _root_name(target) in self.dfs
                for target in node.targets
            ):
                return
        elif isinstance(value, (ast.Tuple, ast.List)) and all(
            isinstance(target, (ast.Tuple, ast.List)) for target in node.targets
        ):
            # x, y = df, df2: aliases (see _bind_unpacked)
            for element in value.elts:
                if not isinstance(element, ast.Name):
                    self._escape(element)
            return
        elif isinstance(value, ast.IfExp):
            # df = df if c else df2: df may be df2 now, but still has its name
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            for held in held_values(value):
                if not (isinstance(held, ast.Name) and held.id in targets):
                    self._escape(held)
            return
        self._escape(value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """
        Handle `target: annotation = value` like `target = value`.

        A name annotated as a DataFrame holds one, whatever the value.
        """
        self.visit(node.annotation)
        if node.value is None:
            # `x: int` alone doesn't bind anything
            return
        assign = ast.Assign(targets=[node.target], value=node.value)
        self.visit_Assign(ast.copy_location(assign, node))
        if (
            isinstance(node.target, ast.Name)
            and node.target.id not in self.dfs
            and not isinstance(self.definitions.get(node.target.id), FrameValue)
            and node.target.id not in self._declared
            and self._is_frame_annotation(node.annotation)
        ):
            self._mark_frame(node.target.id)

    def _visit_assign(self, node: ast.Assign) -> None:
        """
        Validate assignment statements.

        Handles three types of assignments:
        1. DataFrame creation: `df = pd.read_csv(...)`
        2. DataFrame method calls: `df = df.assign(...)`
        3. Column assignments: `df['col'] = expr` or `df[['a', 'b']] = expr`

        Also tracks simple variable assignments for later resolution.

        Args:
            node: The assignment AST node to validate.

        Note:
            Successfully processed subscript nodes are added to
            `_skip_subscripts` to prevent duplicate diagnostics
            in `visit_Subscript`.
        """
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self._assign_name(node.targets[0], node.value)
            return

        # Plain df[key] assignments cannot be axis replacements or
        # .loc/.at writes. Avoid rescanning their target for those cases.
        if len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                return self._assign_column(node)

        for target in node.targets:
            match target:
                case ast.Attribute(value=ast.Attribute(attr="DataFrame"), attr=name):
                    # pd.DataFrame.head = ...
                    self._patched.add(name)
                case ast.Attribute(value=ast.Name(id=module), attr=name) if (
                    module in self.pandas_aliases
                ):
                    self._patched.add(name)
                case ast.Attribute(value=ast.Name(id=frame), attr="__class__"):
                    self._untrack(frame)

        # df.index = ..., df.index.name = ...: the index may now be named
        for target in node.targets:
            if (root := _index_attribute_root(target)) is not None:
                self._mark_named(self._named_index, root)
                if not (isinstance(target, ast.Attribute) and target.attr == "index"):
                    self._name_shared_index()
            elif (
                isinstance(target, ast.Attribute)
                and target.attr in ("name", "names")
                and isinstance(target.value, ast.Name)
                and target.value.id in self._index_objects
            ):
                # idx = df.index; idx.name = ...
                self._name_shared_index()
            # df.columns.name = ...: melt names its variable column after it
            if (root := _columns_axis_root(target)) is not None:
                self._mark_named(self._named_columns, root)

        if len(node.targets) > 1:
            self._assign_targets(node)
            return

        # Label-based indexer assignment: df.loc[rows, "col"] = v, df.at[i, "col"] = v
        if indexer_targets := [t for t in node.targets if _indexer_target(t)]:
            # The right-hand side is evaluated before the column exists
            self.generic_visit(node)
            for target in indexer_targets:
                self._apply_indexer_assignment(target)
            return

        # Replacing the schema: df.columns = ["a", "b"]
        if columns_targets := [t for t in node.targets if _columns_target(t)]:
            self.generic_visit(node)
            for target in columns_targets:
                self._apply_columns_assignment(target, node.value)
            return

        # Unpacking into columns or names: df["a"], df2 = 1, df
        if isinstance(node.targets[0], (ast.Tuple, ast.List)):
            self.visit(node.value)
            self._assign_unpacked(node.targets[0], node.value)
            return

        self._assign_column(node)

    def _assign_unpacked(self, target: ast.Tuple | ast.List, value: ast.expr) -> None:
        """Assign `value`, already visited, to an unpacking target."""
        self._bind_unpacked(target, value)
        self.visit(target)
        self._store(target)

    def _assign_targets(self, node: ast.Assign) -> None:
        """
        `a = b = value`, `df["x"] = df["y"] = 0`: every target gets the same
        object, evaluated once.
        """
        names = [target for target in node.targets if isinstance(target, ast.Name)]
        if names:
            # Bind the first name, then make the others the same object
            single = ast.Assign(targets=[names[0]], value=node.value)
            self._visit_assign(ast.copy_location(single, node))
            for name in names[1:]:
                self.visit(name)
                self._bind_alias(name.id, names[0].id)
        else:
            self.visit(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                continue
            if isinstance(target, (ast.Tuple, ast.List)):
                self._assign_unpacked(target, node.value)
                continue
            self.visit(target)
            if _columns_target(target):
                self._apply_columns_assignment(target, node.value)
            else:
                self._store(target)

    def _assign_column(self, node: ast.Assign) -> None:
        """Track a single column target or fall back to ordinary traversal."""
        target = node.targets[0]
        read_refs = extract(node.value)
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and (key := literal_label(target.slice)) is not None
            and (dest := self.dfs.get(target.value.id)) is not None
            and read_refs is None
        ):
            # No dependency expression. A literal target contains no reads.
            dest.try_add(key)
            self._forget_mutated(target.value)
            self.visit(node.value)
            return
        target_ref = extract_single_column_ref(target)
        if target_ref is None:
            self.generic_visit(node)
            self._store(target)
            return

        if target_ref.df_name not in self.dfs:
            # A known variable without a tracked schema (e.g. a dict, or
            # pd.read_csv() without usecols) has nothing to check
            if not self._is_known(target_ref.df_name):
                self._report(None, diagnostic.df_is_not_declared(target_ref.node))
            return self.generic_visit(node)

        tracker = self.dfs[target_ref.df_name]

        if read_refs is not None and not all(
            isinstance(ref.node, ast.Subscript)
            or (ref.df_name in self.dfs and self._may_read_column(ref.node))
            for ref in read_refs
        ):
            # An attribute that may not be a column read (np.pi, obj.value)
            read_refs = None
        if read_refs is None:
            # Unknown RHS pattern - just add the column(s) without dependencies
            for col_name in target_ref.col_names:
                tracker.try_add(col_name)
            self._skip_subscripts.add(id(target_ref.node))
            return self.generic_visit(node)

        # Validate all referenced DataFrames exist; known variables without a
        # tracked schema are skipped
        tracked_refs = []
        for ref in read_refs:
            if ref.df_name in self.dfs:
                tracked_refs.append(ref)
            elif not self._is_known(ref.df_name):
                self._report(None, diagnostic.df_is_not_declared(ref.node))
                return self.generic_visit(node)
        # Reads on the target frame are checked here and become dependencies;
        # reads on other frames (df["c"] = other["c"]) are checked against
        # their own frame by visit_Subscript
        read_refs = [r for r in tracked_refs if r.df_name == target_ref.df_name]

        # Every column read on the right-hand side, e.g. both in df[["A", "B"]]
        read_cols = [col for ref in read_refs for col in ref.col_names]

        # Try to add the first column with dependencies, report error if missing
        if missing := tracker.try_add(target_ref.col_names[0], depends_on=read_cols):
            write_cols = target_ref.col_names
            self._report(
                target_ref.df_name,
                diagnostic.wrong_assignment(
                    write_col=(
                        write_cols[0]
                        if len(write_cols) == 1
                        else ", ".join(map(str, write_cols))
                    ),
                    missing_cols=missing,
                    write_node=target_ref.node,
                    df_name=target_ref.df_name,
                    available_cols=list(tracker.columns.keys()),
                    read_nodes=[ref.node for ref in read_refs],
                ),
            )
        else:
            # First column added successfully, add the rest
            for col_name in target_ref.col_names[1:]:
                tracker.try_add(col_name, depends_on=read_cols)

        # Mark subscripts as handled to avoid duplicate diagnostics
        self._skip_subscripts.add(id(target_ref.node))
        self._skip_subscripts.update(id(r.node) for r in read_refs)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        """
        Handle `(name := value)` like the assignment `name = value`.

        (In a comprehension, the target is then forgotten; see
        `_visit_comprehension`.)
        """
        assign = ast.Assign(targets=[node.target], value=node.value)
        self.visit_Assign(ast.copy_location(assign, node))
        self._walrus_bound.append(node.target.id)

    def _assign_name(self, target: ast.Name, value: ast.expr) -> None:
        """Handle `name = value`, and note whether the value is a frame."""
        name = target.id
        if isinstance(value, ast.Attribute) and value.attr == "index":
            self._index_objects.add(name)
        is_frame = self._is_frame(value)
        if isinstance(value, ast.Constant) and value.value is None:
            # try: import pandas as pd / except ImportError: pd = None
            aliases, names = set(self.pandas_aliases), dict(self.pandas_names)
            self._bind_value(target, value)
            self.pandas_aliases, self.pandas_names = aliases, names
        else:
            self._bind_value(target, value)
        if name in self.dfs:
            if self._unnoted:
                self._note_earlier_writes({name})
            if name in self._declared and len(self._scopes) == 1:
                # A function declares it global, and may rebind it
                self._untrack(name)
            elif name in self._function_writes:
                self._add_columns(name, self._function_writes[name])
        if isinstance(value, ast.Name):
            # See _bind_alias
            return
        if is_frame and name not in self._declared:
            self.definitions[name] = FRAME
            if name not in self.dfs:
                self._update_named_index(name, value)
                self._update_named_columns(name, value)
        elif isinstance(self.definitions.get(name), FrameValue):
            del self.definitions[name]

    def _bind_value(self, target: ast.Name, value: ast.expr) -> None:
        """
        Bind the name `target` to `value`.

        The value is visited first, so reads in it are checked against the
        frames as they were before the assignment: in `df =
        df.drop(columns="a").fillna(df["a"].mean())`, `df["a"]` exists.
        """
        var_name = target.id
        # _try_dataframe_method below binds this result and applies the
        # method's effects. Visiting the outer call normally would run the
        # handler twice. Still visit nested expressions in evaluation order.
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id in self.dfs
            and value.func.attr in DF.func_registry
            and value.func.attr != "groupby"
        ):
            definition: Result = Unknown
            self.generic_visit(value)
        else:
            definition = get_result(value, self.definitions)
            self.visit(value)
            if definition is Unknown and (truth := self._decide(value)) is not None:
                # has_a = "a" in df.columns
                definition = Truth(truth)
            if (
                isinstance(value, ast.Subscript)
                and isinstance(self.definitions.get(_root_name(value) or ""), list)
                and self._indirect_writes().any
            ):
                # row = rows[0]; row["a"] = 1
                self._forget_mutated(value)
        self.visit(target)

        # An alias: df2 = df is the same object as df
        if isinstance(value, ast.Name) and (
            value.id in self.dfs
            or isinstance(self.definitions.get(value.id), FrameValue)
        ):
            self._bind_alias(var_name, value.id)
            return

        if (summary := self._calls.get(id(value))) is not None:
            if (source := self._call_alias.get(id(value))) is not None:
                self._bind_alias(var_name, source)
            else:
                self._bind_frame(var_name, value, summary.columns)
            return

        # DataFrame creation: df = pd.read_csv(...)
        if self._try_create_dataframe(var_name, value):
            return

        # DataFrame method calls: df = df.assign(...)
        if self._try_dataframe_method(value, target=var_name):
            return

        # Column subsets: df2 = df[["A", "B"]], row selections: df[mask],
        # operations: df2 = df * 2, windows: df2 = df.rolling(3).mean()
        if (
            isinstance(value, ast.Subscript)
            or _operands(value) is not None
            or _window_aggregation(value) is not None
        ) and (frame := self._eval_frame(value)) is not None:
            self._bind_frame(var_name, value, frame[1])
            return

        # Frames returned by functions defined in the module: df = mk()
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in self._functions
            and (frame := self._eval_frame(value)) is not None
        ):
            self._bind_frame(var_name, value, frame[1])
            return

        # Track simple variable assignments for definition resolution. A
        # name declared global or nonlocal may be rebound by any call: its
        # value is unknown. A list of labels may be changed in place, even
        # later or through another reference, unless its name only ever
        # appears in reads (see _scan_names), which is checked when the
        # value is first used (see Pending). (Tuples are resolved as
        # TupleValue lists, but can't change. Other lists, like rows of
        # dicts, are forgotten when changed through their name; see
        # _forget_mutated.)
        if var_name in self._declared:
            definition = Unknown
        elif type(definition) is list and all(is_label(v) for v in definition):
            scope = self._scope_of(var_name)
            definition = Pending(
                definition,
                ("escaped", var_name, id(scope)),
                partial(_not, partial(self._escaped, var_name, scope)),
            )
        self.definitions[var_name] = definition
        # The value couldn't be evaluated. Rebinding a tracked frame to an
        # unrelated value (df = load(), df = pd.get_dummies(df), df =
        # clean(df)) or through a step that may change the columns (df =
        # df.T, df = df[mask].rename(columns=str.upper), df = df.pipe(f))
        # makes its schema stale. Values keeping a subset of the columns
        # (df = df[mask].dropna(), df = df.fillna(0) * 2) keep being
        # tracked; see _keeps_columns.
        if var_name in self.dfs and not _keeps_columns(value, var_name):
            del self.dfs[var_name]
        elif var_name in self.dfs:
            # A new object (df = df[mask]): its aliases keep the old one.
            # Unless it may be the same object (df = df if c else
            # df.dropna()): sharing changes keeps every name's columns a
            # superset of the real ones
            if not _may_be_itself(value, var_name):
                self._unshare(var_name)
            # Its index names aren't known (e.g. df = df.groupby("k").first())
            self.dfs[var_name].index = None
            if self._index_may_be_named(value):
                self._named_index.add(var_name)
            if self._columns_may_be_named(value):
                self._named_columns.add(var_name)

    def visit_Delete(self, node: ast.Delete) -> None:
        """
        Handle column removal via the `del` statement.

        Handles `del df['col']` and `del df['a'], df['b']`, removing the
        columns from the tracked DataFrame.

        Args:
            node: The delete statement AST node.
        """
        for target in node.targets:
            ref = extract_single_column_ref(target)
            if ref is None:
                continue
            tracker = self.dfs.get(ref.df_name)
            if tracker is None:
                continue
            if missing := [c for c in ref.col_names if c not in tracker.columns]:
                self._report(
                    ref.df_name,
                    diagnostic.missing_columns(
                        action="del",
                        missing_cols=missing,
                        node=ref.node,
                        df_name=ref.df_name,
                        available_cols=list(tracker.columns),
                    ),
                )
            tracker.set_columns(tracker.columns.keys() - ref.col_names)
            # Not a read: don't validate the deleted column afterwards
            self._skip_subscripts.add(id(ref.node))
        self.generic_visit(node)
