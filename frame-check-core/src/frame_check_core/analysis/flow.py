"""Follow branches, loops and try blocks, and merge the states they end in."""

import ast

from frame_check_core.analysis.functions import Functions
from frame_check_core.analysis.name_uses import _reads_every_label
from frame_check_core.analysis.state import _MISSING, _State
from frame_check_core.analysis.syntax import _collect_target_names, _walrus_targets
from frame_check_core.handlers.models import LoopLabels
from frame_check_core.labels import Label
from frame_check_core.tracker import Relaxed, Strict, Tracker

# Most quiet passes over the outermost loop body (see _visit_loop_body)
_LOOP_PASSES = 3


def _irrefutable(pattern: ast.pattern) -> bool:
    """Whether `pattern` matches any subject (`_`, `name`, `_ as x`, `a | _`)."""
    match pattern:
        case ast.MatchAs(pattern=None):
            return True
        case ast.MatchAs(pattern=inner) if inner is not None:
            return _irrefutable(inner)
        case ast.MatchOr(patterns=alternatives):
            return any(_irrefutable(p) for p in alternatives)
    return False


def _state_signature(state: _State) -> tuple[object, ...]:
    """
    A summary of `state` that changes whenever a merge widens it.

    Merging only adds columns and drops trackers, definitions and known
    index names.
    """
    trackers, values, named, named_columns = state
    return (
        {
            name: (len(t.columns), t.index is None, t.order is None)
            for name, t in trackers.items()
            if t is not None
        },
        {name for name, value in values.items() if value is not _MISSING},
        named,
        named_columns,
    )


class Flow(Functions):
    """Follow branches, loops and try blocks, and merge the states they end in."""

    def visit_If(self, node: ast.If) -> None:
        """
        Visit each branch from the same incoming state, then merge the results.

        A frame's columns after the `if` are the union of its columns in every
        branch that can fall through (a missing `else` is an empty branch). A
        frame that isn't tracked in all of them is not tracked afterwards, as
        its schema is unknown. Branches that certainly don't reach the code
        after the `if` (a `return`, or a `raise` outside any try/with) are
        left out of the merge; see `_branch_exits`. Diagnostics inside a
        branch are reported against that branch's own state.

        Only names mentioned in the branches (and their aliases, which
        in-place changes affect) can change, so only those are saved,
        restored and merged.

        Args:
            node: The if statement AST node.
        """
        self.visit(node.test)
        branches = (node.body, node.orelse)
        names = self._with_aliases(
            {
                child.id
                for branch in branches
                for stmt in branch
                for child in ast.walk(stmt)
                if type(child) is ast.Name
            }
        )
        before = self._save_state(names)
        outcomes = []
        for branch in branches:
            self._load_state(names, before)
            for stmt in branch:
                self.visit(stmt)
            outcomes.append((self._branch_exits(branch), self._save_state(names)))

        # Branches that exit don't flow on; if none flows on, the code after
        # the `if` is unreachable and any merge will do
        live = [state for exits, state in outcomes if not exits] or [
            state for _, state in outcomes
        ]
        self._merge_states(names, before, live)

    def _load_state(self, names: set[str], state: _State) -> None:
        """
        Make `state` current for `names`, with copies of its trackers.

        Aliases (names sharing a tracker) share the copy.
        """
        dfs, definitions, named = self.dfs, self.definitions, self._named_index
        trackers, values, named_names, named_columns_names = state
        copies: dict[int, Tracker[Strict] | Tracker[Relaxed]] = {}
        for name, tracker in trackers.items():
            if tracker is None:
                dfs.pop(name, None)
            elif (copy := copies.get(id(tracker))) is not None:
                dfs[name] = copy
            else:
                dfs[name] = copies[id(tracker)] = tracker.copy()
        for name, value in values.items():
            if value is _MISSING:
                definitions.pop(name, None)
            else:
                definitions[name] = value
        named -= names
        named |= named_names
        self._named_columns -= names
        self._named_columns |= named_columns_names

    def _merge_states(
        self, names: set[str], before: _State, states: list[_State]
    ) -> None:
        """
        Make the merge of the alternative `states` of `names` current.

        A frame keeps the union of its columns, if it's tracked in every
        state; `before`'s tracker (the one held before the alternatives
        diverged) is reused. Names stay aliases if they are in every state.
        A definition is kept if it's the same in every state, and an index
        or columns axis may be named if it may be in any.
        """
        dfs, definitions, named = self.dfs, self.definitions, self._named_index
        named_columns = self._named_columns
        named -= names
        named_columns -= names
        # Names by the trackers they have in each state: aliases throughout
        groups: dict[tuple[int, ...], list[str]] = {}
        # (state index, tracker id) of names untracked in some state only
        dropped: set[tuple[int, int]] = set()
        for name in names:
            trackers = [state[0][name] for state in states]
            dfs.pop(name, None)
            if None not in trackers:
                groups.setdefault(tuple(map(id, trackers)), []).append(name)
            else:
                dropped.update(
                    (index, id(t)) for index, t in enumerate(trackers) if t is not None
                )

            values = [state[1][name] for state in states]
            definitions.pop(name, None)
            first = values[0]
            if first is not _MISSING and all(
                value is first or (value is not _MISSING and value == first)
                for value in values
            ):
                definitions[name] = first
        for state in states:
            named |= state[2]
            named_columns |= state[3]

        # Names that are aliases in some states only may or may not see each
        # other's in-place changes afterwards: they stop being tracked. So do
        # aliases, in some state, of a name that isn't tracked afterwards
        owners: dict[tuple[int, int], tuple[int, ...]] = {}
        partial: set[tuple[int, ...]] = set()
        for key in groups:
            for index, tracker_id in enumerate(key):
                owner = owners.setdefault((index, tracker_id), key)
                if owner != key:
                    partial.update((owner, key))
                if (index, tracker_id) in dropped:
                    partial.add(key)
        reused: set[int] = set()
        for key, group in sorted(groups.items(), key=lambda item: min(item[1])):
            if key in partial:
                continue
            # Tracked in every state (see `groups`)
            outcomes = [t for state in states if (t := state[0][group[0]]) is not None]
            columns = self._merge_trackers(outcomes)
            # `before`'s tracker is reused, so the enclosing function scope
            # can still recognise it (see `_visit_scope`), unless aliases
            # split up and another group got it
            base = before[0][group[0]]
            if base is None or id(base) in reused:
                base = outcomes[0]
            if columns is None or base.mode != outcomes[0].mode:
                # Outcomes of different modes can't be combined
                continue
            reused.add(id(base))
            orders = {t.order for t in outcomes}
            base.order = orders.pop() if len(orders) == 1 else None
            base.columns = columns
            indexes = {t.index for t in outcomes}
            base.index = indexes.pop() if len(indexes) == 1 else None
            for name in group:
                dfs[name] = base

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        """
        Visit a for loop; see `_visit_loop_body`.

        A target taking each label of a known collection (`for c in ["a",
        "b"]`, see `_loop_target`) is a `LoopLabels` in the body: `df[c] =
        ...` adds every label (each is added by some iteration), and reads
        `df[c]` check every label, unless the body may skip them for some
        (see `_reads_every_label`). The body is visited once, from the
        widened state any iteration may start in, so a column added by an
        earlier iteration (`df[c] = 1; df[c]`) isn't reported, and the state
        after the loop has every added label. A loop over an empty literal
        doesn't run: the state after it is the state before.
        """
        loop = self._loop_target(node.iter, node.target)
        # The body may change the items (`for row in rows: row["x"] = 1`),
        # unless they are labels
        if loop is None or not isinstance(node.iter, ast.Name):
            self._forget_mutated(node.iter)
        self.visit(node.iter)
        self.visit(node.target)
        # The target takes each item in turn: whatever it was before, its
        # value is unknown in the body (`for name in cols: df[name] = 1`),
        # and a frame it held is no longer its frame (`for df2 in frames:`
        # rebinds an alias of df, without changing df)
        targets: set[str] = set()
        _collect_target_names(node.target, targets)
        for name in targets:
            self._forget(name)
        if loop is None:
            self._visit_loop_body(node.body)
        else:
            name, labels = loop
            checked = _reads_every_label(node.body, {name}, self.dfs)
            loop_labels = LoopLabels(tuple(labels), checked=checked)
            self.definitions[name] = loop_labels
            if labels:
                self._visit_loop_body(node.body, loop_labels)
            else:
                # Never runs: visited like an `if` branch that isn't taken
                names = self._with_aliases(
                    {
                        c.id
                        for s in node.body
                        for c in ast.walk(s)
                        if type(c) is ast.Name
                    }
                    | {name}
                )
                before = self._save_state(names)
                self._load_state(names, before)
                self._visit_loop_body(node.body)
                self._merge_states(names, before, [before])
            if isinstance(self.definitions.get(name), LoopLabels):
                # The last label, or its value before an empty loop
                del self.definitions[name]
        for stmt in node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        """
        Visit a while loop; see `_visit_loop_body`.

        Walrus targets in the test (`while (chunk := read()) is not None`)
        are rebound before every iteration and after the last one, from
        states that aren't followed, so they are unknown after the body.
        """
        self.visit(node.test)
        self._visit_loop_body(node.body)
        for name in _walrus_targets(node.test):
            self._forget(name)
        for stmt in node.orelse:
            self.visit(stmt)

    def _visit_loop_body(
        self, body: list[ast.stmt], labels: LoopLabels | None = None
    ) -> None:
        """
        Visit a loop body, starting from the state any iteration may start in.

        A later iteration sees what earlier ones did, e.g. a column the
        first iteration adds in an `if` branch that a later one reads in
        the `else`. So the body is first visited quietly, and what it does
        is merged into the state before the loop, like the branches of an
        `if` (an iteration may or may not have run). The body is then
        visited for real from that widened state, reporting each problem
        once.

        A quiet pass from which a write failed (a missing dependency) is
        repeated from the widened state, up to `_LOOP_PASSES` times, since
        the column may exist on a later iteration. Only the outermost loop
        does quiet passes, which already cover the loops nested in it, so
        nesting doesn't multiply the cost.

        `labels` are those of the loop's target, if known (see visit_For).
        """
        if self._loop_depth == 0:
            self._widen_for_loop(body, labels)
        self._loop_depth += 1
        try:
            for stmt in body:
                self.visit(stmt)
        finally:
            self._loop_depth -= 1

    def _widen_for_loop(
        self, body: list[ast.stmt], labels: LoopLabels | None = None
    ) -> None:
        """
        Widen the current state with the effects of `body`; see `_visit_loop_body`.

        Columns the loop adds with its target's `labels` (`for c in ["a",
        "b"]: df[c] = df[c] * 2`) aren't part of the widening when every
        iteration runs the whole body (`labels.checked`): an iteration only
        adds its own label, so a read of `df[c]` before the assignment fails
        for a label missing before the loop. Reads of the other labels
        (`df["a"]`) fail in the first iteration then.
        """
        nodes = [child for stmt in body for child in ast.walk(stmt)]
        names = {child.id for child in nodes if type(child) is ast.Name}
        if names.isdisjoint(self.dfs):
            # Loops that don't mention a tracked frame can't widen one
            return
        names = self._with_aliases(names)
        node_ids = {id(child) for child in nodes}
        current = self._save_state(names)
        self._loop_depth += 1
        saved_labels = self._widened_labels
        self._widened_labels = labels if labels is not None and labels.checked else None
        try:
            for _ in range(_LOOP_PASSES):
                mark = len(self.diagnostics)
                self._load_state(names, current)
                for stmt in body:
                    self.visit(stmt)
                after = self._save_state(names)

                # Forget the quiet pass: its diagnostics, and the per-node
                # caches that would stop the real pass from reporting them
                failed = len(self.diagnostics) > mark
                del self.diagnostics[mark:]
                for key in node_ids:
                    self._frames.pop(key, None)
                    self._calls.pop(key, None)
                    self._call_alias.pop(key, None)
                    self._grouped.pop(key, None)
                    self._evaluated_calls.discard(key)
                    self._skip_subscripts.discard(key)

                signature = _state_signature(current)
                self._merge_states(names, current, [current, after])
                current = self._save_state(names)
                if not failed or _state_signature(current) == signature:
                    break
        finally:
            self._loop_depth -= 1
            self._widened_labels = saved_labels

    def _branch_exits(self, branch: list[ast.stmt]) -> bool:
        """
        Whether control certainly doesn't reach the code after the `if`.

        Only `return`, and `raise` outside any try/with block. A `raise` that
        may be caught, `break` (continues after the loop) and `continue`
        (next iteration) can still reach code that reads the frame, so those
        branches stay in the merge; merging more outcomes only widens it.
        """
        if not branch:
            return False
        match branch[-1]:
            case ast.Return():
                return True
            case ast.Raise():
                return self._may_be_caught == 0
        return False

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        """
        Visit a try statement, merging the states it may end in.

        The body may be interrupted after any statement, so each handler
        starts from the merge of the states at every point of the body
        (before it, and after each statement, nested ones included). The
        `else` block continues from the end of the body. After the
        statement, the state is the merge of the body-and-else outcome and
        each handler's, leaving out those that certainly don't fall through
        (see `_branch_exits`; a `raise` in a handler or `else` isn't caught
        by the same try).

        `finally` may run from any state reached in the statement, so it's
        checked from the merge of all of them. The state after it is that of
        a quiet visit of `finally` from the outcomes that fall through.

        Args:
            node: The try statement AST node.
        """
        names = {child.id for child in ast.walk(node) if type(child) is ast.Name}
        names.update(h.name for h in node.handlers if h.name is not None)
        before = self._save_state(names)
        self._load_state(names, before)
        reached: list[_State] = []
        self._add_try_state(names, reached)
        self._try_states.append((names, reached))
        try:
            self._may_be_caught += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._may_be_caught -= 1
            in_body = list(reached)

            for stmt in node.orelse:
                self.visit(stmt)
            exits = self._branch_exits(node.body) or self._branch_exits(node.orelse)
            outcomes = [(exits, self._save_state(names))]

            if node.handlers:
                self._merge_states(names, before, in_body)
                caught = self._save_state(names)
            for handler in node.handlers:
                self._load_state(names, caught)
                if handler.name is not None:
                    # `except E as e` rebinds e
                    self.dfs.pop(handler.name, None)
                    self.definitions.pop(handler.name, None)
                    self._functions.pop(handler.name, None)
                self.visit(handler)
                outcomes.append(
                    (self._branch_exits(handler.body), self._save_state(names))
                )
        finally:
            self._try_states.pop()

        live = [state for exits, state in outcomes if not exits] or [
            state for _, state in outcomes
        ]
        self._merge_states(names, before, live)
        if node.finalbody:
            self._visit_finally(node.finalbody, names, before, reached)

    visit_TryStar = visit_Try

    def _visit_finally(
        self,
        finalbody: list[ast.stmt],
        names: set[str],
        before: _State,
        reached: list[_State],
    ) -> None:
        """
        Visit a `finally` block; see `visit_Try`.

        The current state is that after the rest of the try statement. The
        block is first visited quietly from it to find the state afterwards,
        then for real from the merge of every state in `reached`.
        """
        mark = len(self.diagnostics)
        for stmt in finalbody:
            self.visit(stmt)
        after: list[_State] = []
        self._add_try_state(names, after)

        # Forget the quiet pass, as in _widen_for_loop
        del self.diagnostics[mark:]
        for stmt in finalbody:
            for child in ast.walk(stmt):
                key = id(child)
                self._frames.pop(key, None)
                self._calls.pop(key, None)
                self._call_alias.pop(key, None)
                self._grouped.pop(key, None)
                self._evaluated_calls.discard(key)
                self._skip_subscripts.discard(key)

        self._merge_states(names, before, reached)
        for stmt in finalbody:
            self.visit(stmt)
        self._merge_states(names, before, after)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        """Visit a with statement, where a `raise` may be caught."""
        self._may_be_caught += 1
        try:
            self.generic_visit(node)
        finally:
            self._may_be_caught -= 1

    visit_AsyncWith = visit_With

    def visit_Match(self, node: ast.Match) -> None:
        """
        Visit each case from the state after the subject, then merge them.

        Outcomes merge like the branches of an `if` (see `visit_If`). Unless
        a case always matches (`case _:` or a bare capture, without guard),
        no case may match, and the state before the cases is merged too.

        A failing guard or a later sub-pattern may leave names bound by an
        earlier pattern, so every name any pattern captures is forgotten
        before the cases.

        Args:
            node: The match statement AST node.
        """
        self.visit(node.subject)
        captured = {
            child.name
            for case in node.cases
            for child in ast.walk(case.pattern)
            if isinstance(child, (ast.MatchAs, ast.MatchStar)) and child.name
        } | {
            child.rest
            for case in node.cases
            for child in ast.walk(case.pattern)
            if isinstance(child, ast.MatchMapping) and child.rest
        }
        for name in captured:
            self._bound.add(name)
            self._functions.pop(name, None)
            self.dfs.pop(name, None)
            self.definitions.pop(name, None)

        names = captured | {
            child.id
            for case in node.cases
            for child in ast.walk(case)
            if type(child) is ast.Name
        }
        before = self._save_state(names)
        outcomes = []
        for case in node.cases:
            self._load_state(names, before)
            self.visit(case.pattern)
            if case.guard is not None:
                self.visit(case.guard)
            for stmt in case.body:
                self.visit(stmt)
            outcomes.append((self._branch_exits(case.body), self._save_state(names)))

        live = [state for exits, state in outcomes if not exits]
        if not any(
            case.guard is None and _irrefutable(case.pattern) for case in node.cases
        ):
            live.append(before)
        self._merge_states(names, before, live or [state for _, state in outcomes])

    @staticmethod
    def _merge_trackers(
        trackers: "list[Tracker[Strict] | Tracker[Relaxed]]",
    ) -> dict[Label, set[Label]] | None:
        """
        The union of the columns of a frame's branch outcomes `trackers`.

        Outcomes of different modes can't be combined (None): the frame is
        dropped.
        """
        if any(tracker.mode != trackers[0].mode for tracker in trackers):
            return None
        merged: dict[Label, set[Label]] = {}
        for tracker in trackers:
            for column, dependencies in tracker.columns.items():
                merged.setdefault(column, set()).update(dependencies)
        return merged
