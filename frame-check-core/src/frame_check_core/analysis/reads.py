"""Check the columns that are read."""

import ast

from frame_check_core import diagnostic
from frame_check_core.analysis.assignment import Assignment
from frame_check_core.analysis.axis_names import _columns_target
from frame_check_core.analysis.selections import _row_mask
from frame_check_core.analysis.syntax import _operands, _root_name
from frame_check_core.attributes import may_be_column
from frame_check_core.extractors import extract_single_column_ref
from frame_check_core.labels import literal_label


class Reads(Assignment):
    """Check the columns that are read."""

    def visit_Name(self, node: ast.Name) -> None:
        """Record bound names; don't descend into the `ctx` child."""
        if type(node.ctx) is ast.Store:
            self._bound.add(node.id)
            self._assigned.add(node.id)
            self._functions.pop(node.id, None)
            if node.id in self.pandas_aliases or node.id in self.pandas_names:
                self.pandas_aliases.discard(node.id)
                self.pandas_names.pop(node.id, None)
        elif type(node.ctx) is ast.Del:
            self._rebind(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """
        Validate attribute-style column reads (`df.price`).

        Also, a method or attribute of a list or dict (`rows.append`) may
        change it.
        """
        self._forget_mutated(node.value)
        self._skip_accessor(node)
        if type(node.ctx) is ast.Load and id(node) not in self._skip_subscripts:
            self._check_attribute_read(node)
        self.generic_visit(node)

    def _check_attribute_read(self, node: ast.Attribute) -> None:
        """
        Report `df.X` when `X` is neither a column nor a DataFrame attribute.

        `DataFrame.__getattr__` returns the column `X`, if any, and raises
        AttributeError otherwise. Called methods (`df.X()`) aren't checked:
        libraries may add methods to DataFrames.
        """
        if not may_be_column(node.attr):
            return
        value = node.value
        if isinstance(value, ast.Name):
            tracker = self.dfs.get(value.id)
            if tracker is None or tracker.try_get(node.attr) is None:
                return
            label, columns = value.id, list(tracker.columns)
        else:
            # Chains: df.assign(A=1).A, df[mask].A
            if not isinstance(
                value, (ast.Call, ast.Subscript, ast.NamedExpr)
            ) or not self._is_frame_root(_root_name(value)):
                return
            frame = self._eval_frame(value)
            if frame is None or node.attr in frame[1]:
                return
            label, columns = frame[0], list(frame[1])
        if node.attr in self._dynamic_attributes():
            return
        self._report(
            _root_name(value),
            diagnostic.wrong_read(
                col_name=node.attr,
                node=node,
                df_name=label,
                available_cols=columns,
            ),
            attribute=True,
        )

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        """
        `x += ...` changes `x`, in place for a list (`rows += [...]`).

        It reads `x` first: `df["a"] += 1` raises KeyError without a column
        `a`, so subscripts are validated like reads.
        """
        target = node.target
        if isinstance(target, ast.Name):
            self.definitions.pop(target.id, None)
            if target.id in self.dfs:
                # df += other: aligned on the columns of both
                result = ast.BinOp(
                    left=ast.Name(target.id, ast.Load()), op=node.op, right=node.value
                )
                frame = self._eval_frame(ast.copy_location(result, node))
                # The node, and so its id, won't exist anymore
                self._frames.pop(id(result), None)
                self._frames.pop(id(result.left), None)
                if frame is not None:
                    self._add_columns(target.id, frame[1])
            return self.generic_visit(node)
        self._forget_mutated(target)
        if isinstance(target, ast.Subscript):
            self.visit(self._as_read(target))
            self.visit(node.value)
            return
        self.generic_visit(node)
        if _columns_target(target):
            # df.columns += "_x": the new names aren't known
            result = ast.BinOp(left=target, op=node.op, right=node.value)
            self._apply_columns_assignment(target, ast.copy_location(result, node))

    def _as_read(self, target: ast.Subscript) -> ast.Subscript:
        """
        The read that `target += ...` does: `target` in a `Load` context.

        Kept as long as the checker, which recognizes visited nodes by `id`.
        """
        read = self._augmented_reads.get(id(target))
        if read is None:
            read = ast.Subscript(target.value, target.slice, ast.Load())
            self._augmented_reads[id(target)] = ast.copy_location(read, target)
        return read

    def _check_key_read(self, node: ast.Subscript) -> None:
        """Validate `df[key]`, with a key that resolves (see `_key_labels`)."""
        match node:
            case ast.Subscript(value=ast.Name(id=name), slice=key, ctx=ast.Load()):
                pass
            case _:
                return
        tracker = self.dfs.get(name)
        if tracker is None or (labels := self._key_labels(key)) is None:
            return
        for label in labels:
            if (missing := tracker.try_get(label)) is not None:
                self._report(
                    name,
                    diagnostic.wrong_read(
                        col_name=missing,
                        node=node,
                        df_name=name,
                        available_cols=list(tracker.columns.keys()),
                    ),
                )

    def _check_chained_read(self, node: ast.Subscript) -> None:
        """
        Validate a single-column read on a method chain, e.g. `df.assign(A=1)["A"]`.

        Args:
            node: The subscript AST node whose value is a call.
        """
        col_name = literal_label(node.slice)
        col_names = [col_name] if col_name is not None else None
        if col_names is None:
            col_names = self._key_labels(node.slice)
        if col_names is None:
            return

        frame = self._eval_frame(node.value)
        if frame is None:
            return
        label, columns = frame
        root = _root_name(node.value)
        if root is None and (operands := _operands(node.value)) is not None:
            # (df + other)["a"]: quiet if any frame is
            roots = [_root_name(op) for op in operands]
            root = next((r for r in roots if r in self._quiet), roots[0])
        for col_name in col_names:
            if col_name in columns:
                continue
            self._report(
                root,
                diagnostic.wrong_read(
                    col_name=col_name,
                    node=node,
                    df_name=label,
                    available_cols=list(columns),
                ),
            )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        """
        Validate a column read operation.

        Handles read access of the form `df['col']` in any context
        (function calls, expressions, etc.). Validates that:

        1. The DataFrame is declared
        2. The column exists on the DataFrame

        Skips processing for:
        - Subscripts already handled in `visit_Assign`
        - Non-column subscripts (e.g., `list[0]`)

        Args:
            node: The subscript AST node to validate.
        """
        # A literal key on a plain name has no nested expressions to
        # analyze. Validate directly without allocating a ColumnRef.
        if type(node.value) is ast.Name and type(node.slice) is ast.Constant:
            name = node.value.id
            if type(node.ctx) is not ast.Load:
                self._forget_mutated(node.value)
            elif id(node) not in self._skip_subscripts and name in self.dfs:
                label = literal_label(node.slice)
                tracker = self.dfs[name]
                if label is not None and tracker.try_get(label) is not None:
                    self._report(
                        name,
                        diagnostic.wrong_read(
                            col_name=label,
                            node=node,
                            df_name=name,
                            available_cols=list(tracker.columns),
                        ),
                    )
            return

        if type(node.ctx) is not ast.Load:
            # rows["x"] = 1, del rows[0]: the container changes in place
            self._forget_mutated(node.value)

        # Skip if already handled in visit_Assign
        if id(node) in self._skip_subscripts:
            return self.generic_visit(node)

        # A scalar read: df.at[row, "A"] raises KeyError unless "A" is a
        # column (whatever the index, even a MultiIndex)
        match node:
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="at"),
                slice=ast.Tuple(elts=[_, column]),
                ctx=ast.Load(),
            ) if (
                labels := (
                    [label]
                    if (label := literal_label(column)) is not None
                    else self._key_labels(column)
                )
            ) is not None:
                # Also a name or loop variable holding labels (see _key_labels)
                if (frame := self._eval_frame(inner)) is not None:
                    self._select_labels(frame, labels, node, ".at[...]")
                return self.generic_visit(node)

        # Selections on a GroupBy: df.groupby("k")[["a", "b"]]
        if isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Call):
            self._eval_grouped(node)

        # Column subsets: df[["A", "B"]], df.loc[:, ["A"]] (validated while
        # evaluating). Only reads: assigning to df.loc[:, [...]] may add columns.
        if isinstance(node.ctx, ast.Load) and (
            isinstance(node.slice, ast.List)
            or (
                type(node.slice) is ast.Name
                and self._named_list(node.slice) is not None
            )
            or (
                isinstance(node.slice, ast.Tuple)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "loc"
            )
        ):
            self._eval_frame(node)
            return self.generic_visit(node)

        # Chained read: df.assign(A=1)["A"], (df := load(...))["A"],
        # df[df["A"] > 0]["B"] (not df[mask]["B"] = 1, which sets a column on
        # a copy)
        if isinstance(node.ctx, ast.Load) and (
            isinstance(node.value, (ast.Call, ast.NamedExpr))
            or (isinstance(node.value, ast.Subscript) and _row_mask(node.value.slice))
            or _operands(node.value) is not None
        ):
            self._check_chained_read(node)
            return self.generic_visit(node)

        ref = extract_single_column_ref(node)
        if ref is None:
            if type(node.slice) in (ast.Name, ast.JoinedStr):
                self._check_key_read(node)
            return self.generic_visit(node)

        if ref.df_name not in self.dfs:
            # DataFrame not declared - might be a non-DataFrame subscript, skip silently
            return self.generic_visit(node)

        tracker = self.dfs[ref.df_name]

        # Only validate single-column reads for now
        if len(ref.col_names) != 1:
            return self.generic_visit(node)

        # Not a truthiness test: column 0 is a valid missing label
        if (missing := tracker.try_get(ref.col_names[0])) is not None:
            self._report(
                ref.df_name,
                diagnostic.wrong_read(
                    col_name=missing,
                    node=ref.node,
                    df_name=ref.df_name,
                    available_cols=list(tracker.columns.keys()),
                ),
            )

        self.generic_visit(node)
