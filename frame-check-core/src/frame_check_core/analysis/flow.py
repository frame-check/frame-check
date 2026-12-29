"""Follow branches, loops and try blocks, and merge the states they end in."""

import ast
from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

from frame_check_core.analysis.dynamic_attributes import KEY_ERRORS, catches
from frame_check_core.analysis.functions import Functions
from frame_check_core.analysis.name_uses import _reads_every_label
from frame_check_core.analysis.state import _MISSING, _Exits, _State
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


def _matches(pattern: ast.pattern, subject: tuple[Any] | None) -> bool | None:
    """Whether `pattern` matches a known scalar, in a tuple, or None if unknown."""
    if _irrefutable(pattern):
        return True
    match pattern:
        case ast.MatchValue(value=ast.Constant(value=value)) if subject is not None:
            return bool(subject[0] == value)
        case ast.MatchSingleton(value=value) if subject is not None:
            return subject[0] is value
        case ast.MatchOr(patterns=alternatives):
            results = [_matches(p, subject) for p in alternatives]
            if True in results:
                return True
            return None if None in results else False
    return None


def _names_in(nodes: Iterable[ast.AST]) -> set[str]:
    """The names used anywhere in `nodes`."""
    names: set[str] = set()
    # Like ast.walk, but quicker, as this runs for every branch
    pending: list[Any] = list(nodes)
    while pending:
        node = pending.pop()
        cls = type(node)
        if cls is ast.Name:
            names.add(node.id)
        elif cls is ast.Attribute:
            pending.append(node.value)
        elif cls is ast.Call:
            pending.append(node.func)
            pending += node.args
            pending += node.keywords
        elif cls is not ast.Constant:
            for field in node._fields:
                value = getattr(node, field, None)
                if type(value) is list:
                    pending += [item for item in value if isinstance(item, ast.AST)]
                elif isinstance(value, ast.AST):
                    pending.append(value)
    return names


def _raises(body: list[ast.stmt]) -> bool:
    """Whether a block ends by raising an exception."""
    return bool(body) and isinstance(body[-1], ast.Raise)


def _ends(body: list[ast.stmt]) -> bool:
    """Whether the last statement of a block leaves it."""
    return bool(body) and isinstance(
        body[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue)
    )


def _not_empty(iterable: ast.expr) -> bool:
    """Whether a loop over `iterable` certainly runs: `[a, b]`, `range(3)`."""
    match iterable:
        case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
            return any(not isinstance(elt, ast.Starred) for elt in elts)
        case ast.Call(func=ast.Name(id="range"), args=[ast.Constant(value=int(stop))]):
            return stop > 0
        case ast.Call(func=ast.Name(id="enumerate"), args=[inner, *_]):
            return _not_empty(inner)
    return False


# Context managers that may catch exceptions, by the words in their name
_CATCHING_NAMES = ("suppress", "raises", "ignore", "catch")


def _catches_exceptions(context: ast.expr) -> bool:
    """Whether a context manager may catch exceptions: `suppress(KeyError)`."""
    if isinstance(context, ast.Call):
        context = context.func
    match context:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            name = name.lower()
            return "warning" not in name and any(w in name for w in _CATCHING_NAMES)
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
        its schema is unknown. Branches that don't reach the code after the
        `if` (they end in a `return`, a `raise`, ...) are left out of the
        merge. Diagnostics inside a branch are reported against that branch's
        own state, unless the condition is known and it never runs.

        Only names mentioned in the branches (and their aliases, which
        in-place changes affect) can change, so only those are saved,
        restored and merged.

        Args:
            node: The if statement AST node.
        """
        self.visit(node.test)
        test = self._decide(node.test)
        self._visit_branches(
            [
                (partial(self._visit_block, node.body), None if test is None else test),
                (
                    partial(self._visit_block, node.orelse),
                    None if test is None else not test,
                ),
            ],
            self._with_aliases(_names_in([*node.body, *node.orelse])),
            [node.body, node.orelse],
        )

    def _store(self, target: ast.expr) -> None:
        """Defined in `Assignment`."""
        raise NotImplementedError

    def _decide(self, test: ast.expr) -> bool | None:
        """
        Whether a condition is certainly true or false (see `Conditions`).

        Not in the quiet passes over a loop, which look for what any
        iteration may do.
        """
        return None if self._widening else self._truth(test)

    def _visit_block(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            self.visit(stmt)

    def _visit_branches(
        self,
        branches: list[tuple[Callable[[], None], bool | None]],
        names: set[str],
        bodies: list[list[ast.stmt]],
        unmatched: bool = False,
    ) -> None:
        """
        Visit alternative branches from the current state, and merge them.

        Each comes with whether it's certainly taken (True) or not (False),
        and its statements. `unmatched` is whether none may be taken.
        """
        before = self._save_state(names)
        entry, conditional = self._unreachable, self._conditional
        outcomes: list[tuple[bool, _State]] = []
        reachable = unmatched
        returns = False
        for (visit, taken), body in zip(branches, bodies, strict=True):
            self._load_state(names, before)
            self._unreachable = entry or taken is False
            self._conditional = conditional or (
                bool(self._active) and taken is None and not entry
            )
            visit()
            if taken is not False:
                reachable = reachable or not self._unreachable
                if taken is None and self._unreachable and not _raises(body):
                    returns = True
            # What a branch that isn't taken does is merged too: that can
            # only add columns
            ended = self._unreachable and taken is not False
            outcomes.append((ended or _ends(body), self._save_state(names)))
        if unmatched:
            outcomes.append((False, before))

        # Branches that exit don't flow on; if none flows on, the code after
        # them is unreachable and any merge will do
        live = [state for exits, state in outcomes if not exits] or [
            state for _, state in outcomes
        ]
        self._merge_states(names, before, live)
        self._unreachable = entry or not reachable
        self._conditional = conditional or (bool(self._active) and returns)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        """Visit a conditional expression, of which only one side runs."""
        self.visit(node.test)
        test = self._decide(node.test)
        self._visit_optional(node.body, test)
        self._visit_optional(node.orelse, None if test is None else not test)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        """Visit `a and b`, where `b` only runs if `a` is true (or false: `or`)."""
        runs: bool | None = True
        for value in node.values:
            self._visit_optional(value, runs)
            if runs is False:
                continue
            truth = self._decide(value)
            if truth is None:
                runs = None
            elif truth is isinstance(node.op, ast.Or):
                runs = False

    def _visit_optional(self, expr: ast.expr, runs: bool | None) -> None:
        """Visit an expression that certainly runs, certainly doesn't, or may."""
        unreachable, conditional = self._unreachable, self._conditional
        self._unreachable = unreachable or runs is False
        self._conditional = conditional or (bool(self._active) and runs is None)
        self.visit(expr)
        self._unreachable, self._conditional = unreachable, conditional

    def visit_Assert(self, node: ast.Assert) -> None:
        """An assertion that certainly fails ends the block, like a `raise`."""
        self.generic_visit(node)
        if self._decide(node.test) is False:
            self._leave("raises")

    def _leave(self, how: str) -> None:
        """
        Leave the block being visited: what follows in it never runs.

        The state is kept for the code that runs next: after the loop
        (`how` is "breaks"), in its next iteration ("continues"), or after a
        `with` block that may catch the exception ("raises"). (See
        `visit_Try` for what `except` blocks start from.)
        """
        if not self._unreachable:
            blocks = self._withs if how == "raises" else self._loops[-1:]
            for block in blocks:
                self._add_try_state(block.names, getattr(block, how))
        self._unreachable = True

    def visit_Raise(self, node: ast.Raise) -> None:
        self.generic_visit(node)
        self._leave("raises")

    def visit_Break(self, node: ast.Break) -> None:
        self._leave("breaks")

    def visit_Continue(self, node: ast.Continue) -> None:
        self._leave("continues")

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
            base.maybe = {
                column
                for column in columns
                if any(column in t.maybe or column not in t.columns for t in outcomes)
            }
            base.columns = columns
            indexes = {t.index for t in outcomes}
            base.index = indexes.pop() if len(indexes) == 1 else None
            for name in group:
                dfs[name] = base

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        """
        Visit a for loop; see `_visit_loop`.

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
        self._escape(node.iter)
        names = self._with_aliases(_names_in([node]))
        unbound = self._unbound(names)
        before = self._copy_state(names)
        self.visit(node.target)
        # The target takes each item in turn: whatever it was before, its
        # value is unknown in the body (`for name in cols: df[name] = 1`),
        # and a frame it held is no longer its frame (`for df2 in frames:`
        # rebinds an alias of df, without changing df)
        targets: set[str] = set()
        _collect_target_names(node.target, targets)
        for name in targets:
            self._forget(name)
        self._store(node.target)
        loop_labels = None
        if loop is not None:
            name, labels = loop
            checked = _reads_every_label(node.body, {name}, self.dfs)
            loop_labels = LoopLabels(tuple(labels), checked=checked)
            self.definitions[name] = loop_labels
        never = loop is not None and not loop[1]
        always = bool(loop[1]) if loop is not None else _not_empty(node.iter)
        self._visit_loop(
            node,
            names,
            before=before,
            unbound=unbound,
            runs=False if never else True if always else None,
            labels=loop_labels,
        )
        if loop is not None and isinstance(self.definitions.get(loop[0]), LoopLabels):
            # The last label, or its value before an empty loop
            del self.definitions[loop[0]]

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        """
        Visit a while loop; see `_visit_loop`.

        Walrus targets in the test (`while (chunk := read()) is not None`)
        are rebound before every iteration and after the last one, from
        states that aren't followed, so they are unknown after the body.
        """
        names = self._with_aliases(_names_in([node]))
        unbound = self._unbound(names)
        self.visit(node.test)
        self._visit_loop(
            node,
            names,
            before=self._copy_state(names),
            unbound=unbound,
            runs=self._decide(node.test),
            endless=isinstance(node.test, ast.Constant) and bool(node.test.value),
        )

    def _unbound(self, names: set[str]) -> set[str]:
        """Those of `names` local to the scope that nothing was assigned to yet."""
        local_names = self._scopes[-1][1] if self._scopes else None
        return {
            name
            for name in names - self._assigned
            if local_names is None or name in local_names
        }

    def _visit_loop(
        self,
        node: ast.For | ast.AsyncFor | ast.While,
        names: set[str],
        *,
        before: _State,
        unbound: set[str],
        runs: bool | None,
        endless: bool = False,
        labels: LoopLabels | None = None,
    ) -> None:
        """
        Visit a loop, merging the states it may end in.

        The `else` block runs when the loop isn't left by a `break`: after
        the last iteration, or without any (from `before`, the state of
        `names` before the loop). A name that was `unbound` before the loop
        has its value from an iteration, if any: reading it raises NameError
        otherwise. `runs` is whether the body certainly runs at least once,
        or never does.
        """
        entry, conditional = self._unreachable, self._conditional
        saved = self._save_state(names)
        self._loops.append(exits := _Exits(names))
        self._unreachable = entry or runs is False
        if self._active and isinstance(node, ast.While) and runs is None:
            self._conditional = True
        try:
            self._visit_loop_body(node.body, labels)
        finally:
            self._loops.pop()
        if isinstance(node, ast.While):
            for name in _walrus_targets(node.test):
                self._forget(name)
        ends = list(exits.continues)
        if not self._unreachable or runs is False:
            self._add_try_state(names, ends)
        if runs is False and isinstance(node, (ast.For, ast.AsyncFor)):
            ends = [before]
        elif not endless and runs is not True:
            ends.append(self._with_bound(before, unbound, ends))
        finished = not endless and (bool(ends) or runs is not True)

        self._unreachable = entry or not finished
        self._conditional = conditional or (
            self._conditional
            and any(isinstance(child, ast.Return) for child in ast.walk(node))
        )
        self._merge_states(names, saved, ends or exits.breaks or [before])
        if node.orelse:
            self._visit_block(node.orelse)
        if exits.breaks:
            states = list(exits.breaks)
            if not self._unreachable:
                self._add_try_state(names, states)
            self._merge_states(names, saved, states)
            self._unreachable = entry

    @staticmethod
    def _with_bound(before: _State, unbound: set[str], ends: list[_State]) -> _State:
        """`before`, with the `unbound` names as they are in the first of `ends`."""
        if not ends or not unbound:
            return before
        end = ends[0]
        trackers, values = dict(before[0]), dict(before[1])
        # A name bound to a frame known before the loop is its alias there too
        same = {
            id(tracker): trackers[name]
            for name, tracker in end[0].items()
            if tracker is not None and name not in unbound
        }
        for name in unbound:
            tracker = end[0][name]
            trackers[name] = (
                tracker if tracker is None else same.get(id(tracker), tracker)
            )
            values[name] = end[1][name]
        return (
            trackers,
            values,
            (before[2] - unbound) | (end[2] & unbound),
            (before[3] - unbound) | (end[3] & unbound),
        )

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
        the column may exist on a later iteration. Quiet passes aren't
        nested: those of a loop cover the loops in it, and the cost only
        grows with the depth.

        `labels` are those of the loop's target, if known (see visit_For).
        """
        if not self._widening:
            self._widen_for_loop(body, labels)
        self._visit_block(body)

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
            # Loops that don't mention a tracked frame can't widen one, but
            # their variables change (`first = False`)
            for child in nodes:
                if type(child) is ast.Name and type(child.ctx) is not ast.Load:
                    self.definitions.pop(child.id, None)
            return
        names = self._with_aliases(names)
        node_ids = {id(child) for child in nodes}
        current = self._save_state(names)
        saved_labels = self._widened_labels
        self._widened_labels = labels if labels is not None and labels.checked else None
        unreachable, conditional = self._unreachable, self._conditional
        saved_assigned = set(self._assigned)
        self._widening = True
        try:
            for _ in range(_LOOP_PASSES):
                mark = len(self.diagnostics)
                self._load_state(names, current)
                self._unreachable = False
                self._loops.append(exits := _Exits(names))
                self._visit_block(body)
                self._loops.pop()
                after = [current, *exits.continues]
                if not self._unreachable:
                    after.append(self._save_state(names))

                failed = len(self.diagnostics) > mark
                self._forget_pass(mark, node_ids)
                signature = _state_signature(current)
                self._merge_states(names, current, after)
                current = self._save_state(names)
                if not failed or _state_signature(current) == signature:
                    break
            else:
                # Later iterations may add more columns
                for name in names:
                    self.dfs.pop(name, None)
        finally:
            self._widening = False
            self._widened_labels = saved_labels
            self._unreachable, self._conditional = unreachable, conditional
            self._assigned = saved_assigned

    def _forget_pass(self, mark: int, node_ids: set[int]) -> None:
        """
        Forget a quiet pass over nodes: its diagnostics (those after `mark`),
        and the per-node caches that would stop the real pass from reporting
        them.
        """
        del self.diagnostics[mark:]
        for key in node_ids:
            self._frames.pop(key, None)
            self._calls.pop(key, None)
            self._call_alias.pop(key, None)
            self._grouped.pop(key, None)
            self._evaluated_calls.discard(key)
            self._skip_subscripts.discard(key)
            self._applied_inplace.discard(key)
            self._applied_calls.discard(key)

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        """
        Visit a try statement, merging the states it may end in.

        The body may be interrupted after any statement, so each handler
        starts from the merge of the states at every point of the body
        (before it, and after each statement, nested ones included). The
        `else` block continues from the end of the body. After the
        statement, the state is the merge of the body-and-else outcome and
        each handler's, leaving out those that don't fall through.

        Missing columns aren't reported in the body if a handler catches
        the KeyError (without raising it again).

        `finally` may run from any state reached in the statement, so it's
        checked from the merge of all of them. The state after it is that of
        a quiet visit of `finally` from the outcomes that fall through.

        Args:
            node: The try statement AST node.
        """
        names = _names_in([node])
        names.update(h.name for h in node.handlers if h.name is not None)
        names = self._with_aliases(names)
        entry, conditional = self._unreachable, self._conditional
        caught = any(
            catches(handler.type, KEY_ERRORS) and not _raises(handler.body)
            for handler in node.handlers
        )
        before = self._save_state(names)
        self._load_state(names, before)
        reached: list[_State] = []
        self._add_try_state(names, reached)
        self._try_states.append((names, reached))
        try:
            self._caught += caught
            try:
                self._visit_block(node.body)
            finally:
                self._caught -= caught
            in_body = list(reached)

            self._visit_block(node.orelse)
            returns = self._unreachable and not entry
            outcomes = [(self._unreachable, self._save_state(names))]

            if node.handlers:
                self._merge_states(names, before, in_body)
                interrupted = self._save_state(names)
            for handler in node.handlers:
                self._load_state(names, interrupted)
                self._unreachable = entry
                self._conditional = conditional or bool(self._active)
                if handler.name is not None:
                    # `except E as e` rebinds e
                    self.dfs.pop(handler.name, None)
                    self.definitions.pop(handler.name, None)
                    self._functions.pop(handler.name, None)
                self.visit(handler)
                returns = returns or (
                    self._unreachable and not entry and not _raises(handler.body)
                )
                outcomes.append((self._unreachable, self._save_state(names)))
        finally:
            self._try_states.pop()

        live = [state for exits, state in outcomes if not exits] or [
            state for _, state in outcomes
        ]
        self._merge_states(names, before, live)
        self._unreachable = entry
        self._conditional = conditional or (bool(self._active) and returns)
        if node.finalbody:
            self._visit_finally(node.finalbody, names, before, reached)
        self._unreachable = self._unreachable or all(exits for exits, _ in outcomes)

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
        unreachable = self._unreachable
        self._visit_block(finalbody)
        after: list[_State] = []
        self._add_try_state(names, after)
        self._forget_pass(
            mark, {id(child) for stmt in finalbody for child in ast.walk(stmt)}
        )
        self._unreachable = unreachable

        self._merge_states(names, before, reached)
        self._visit_block(finalbody)
        self._merge_states(names, before, after)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        """
        Visit a with statement, which may catch an exception.

        The code after it may run from the state at a `raise` in the block.
        `contextlib.suppress` and the like catch those of any statement, so
        it may run from the state at any point of the block.
        """
        exits = _Exits(names := self._with_aliases(_names_in([node])))
        before = self._save_state(names)
        entry = self._unreachable
        contexts = [item.context_expr for item in node.items]
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
                targets: set[str] = set()
                _collect_target_names(item.optional_vars, targets)
                for name in targets:
                    self._forget(name)
                self._store(item.optional_vars)
        catching = any(_catches_exceptions(context) for context in contexts)
        caught = any(
            _catches_exceptions(context)
            and isinstance(context, ast.Call)
            and any(catches(arg, KEY_ERRORS) for arg in context.args)
            for context in contexts
        )
        if catching:
            self._add_try_state(names, exits.raises)
            self._try_states.append((names, exits.raises))
        self._withs.append(exits)
        self._caught += caught
        try:
            self._visit_block(node.body)
        finally:
            self._caught -= caught
            self._withs.pop()
            if catching:
                self._try_states.pop()
        if exits.raises:
            states = list(exits.raises)
            if not self._unreachable:
                self._add_try_state(names, states)
            self._merge_states(names, before, states)
            self._unreachable = entry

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
        subject = None if self._widening else self._known_scalar(node.subject)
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

        names = self._with_aliases(captured | _names_in(node.cases))
        branches: list[tuple[Callable[[], None], bool | None]] = []
        matched = False
        exhaustive = False
        for case in node.cases:
            taken = _matches(case.pattern, subject)
            if case.guard is not None and taken is True:
                taken = None
            if matched:
                taken = False
            matched = matched or taken is True
            exhaustive = exhaustive or (
                case.guard is None and _irrefutable(case.pattern)
            )
            branches.append((partial(self._visit_case, case), taken))
        self._visit_branches(
            branches,
            names,
            [case.body for case in node.cases],
            unmatched=not (matched or exhaustive),
        )

    def _visit_case(self, case: ast.match_case) -> None:
        self.visit(case.pattern)
        if case.guard is not None:
            self.visit(case.guard)
        self._visit_block(case.body)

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
