"""Analyse functions, comprehensions and calls of the module's own helpers."""

import ast
import builtins
from collections.abc import Iterator
from functools import partial
from typing import Self

from frame_check_core.analysis.axis_names import _INDEX_PRESERVING_METHODS
from frame_check_core.analysis.conditions import Conditions
from frame_check_core.analysis.escapes import (
    READING_MODULES,
    STORING_METHODS,
    column_writes,
    held_values,
    scan_module,
)
from frame_check_core.analysis.state import _FrameSchema
from frame_check_core.analysis.syntax import (
    _collect_bound_names,
    _keyword,
    _names_in,
    _root_name,
    _walrus_targets,
)
from frame_check_core.call_binding import bind_arguments
from frame_check_core.handlers.models import (
    FrameValue,
    LoopLabels,
    Pending,
    Result,
    get_result,
)
from frame_check_core.labels import is_label
from frame_check_core.tracker import Relaxed, Strict, Tracker


def _parameter_names(args: ast.arguments) -> set[str]:
    """Return the names of all parameters in a function signature."""
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _function_locals(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    """
    Return the names local to a function (excluding global/nonlocal ones).

    Only statements can bind names in a function body (walrus targets
    aside), so walking statement blocks is enough and much cheaper than
    visiting every expression node. A walrus rebinding an enclosing frame
    is then seen as a change to it, which stops tracking it afterwards.
    """
    local_names = _parameter_names(node.args)
    declared: set[str] = set()
    _collect_bound_names(node.body, local_names, declared)
    return local_names - declared


def _scope_nodes(body: list[ast.stmt]) -> Iterator[ast.AST]:
    """The nodes of a function body, not descending into nested scopes."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            stack.extend(ast.iter_child_nodes(node))


def _always_exits(stmts: list[ast.stmt]) -> bool:
    """
    Whether running `stmts` certainly ends in a `return` or a `raise`.

    That is, a function body ending with them never falls off its end
    (returning None). `with` blocks aren't followed: their context manager
    may suppress an exception (`contextlib.suppress`) and fall through.
    """
    if not stmts:
        return False
    match stmts[-1]:
        case ast.Return() | ast.Raise():
            return True
        case ast.If(body=body, orelse=orelse):
            return _always_exits(body) and _always_exits(orelse)
        case ast.Try(body=body, handlers=handlers):
            return _always_exits(body) and all(_always_exits(h.body) for h in handlers)
    return False


def _merge_returns(returns: list[_FrameSchema | None]) -> _FrameSchema | None:
    """
    The frame a function returns, from the frames of its `return`s.

    Like the branches of an `if` (see `Checker._merge_states`), the frame
    has the union of the columns, and its axes may be named if they may be
    in any. Any unknown value makes the result unknown.
    """
    if not returns or None in returns:
        return None
    known = [r for r in returns if r is not None]
    indexes = {r.index for r in known}
    orders = {r.order for r in known}
    return _FrameSchema(
        frozenset().union(*(r.columns for r in known)),
        any(r.named_index for r in known),
        any(r.named_columns for r in known),
        indexes.pop() if len(indexes) == 1 else None,
        orders.pop() if len(orders) == 1 else None,
        frozenset().union(*(r.maybe for r in known))
        | (
            frozenset().union(*(r.columns for r in known))
            - frozenset.intersection(*(r.columns for r in known))
        ),
    )


def _label_like(value: Result) -> bool:
    """Whether a definition may be used as labels (a label, list or dict)."""
    return is_label(value) or isinstance(value, (list, dict, Pending))


_BUILTINS = frozenset(dir(builtins))

# Functions that don't change a frame passed to them
_READ_ONLY_FUNCTIONS = _BUILTINS | {"display", "pprint", "show"}


# How the names of functions start that don't change a frame either
_READING_PREFIXES = (
    *("assert", "check", "describe", "display", "draw", "dump", "export", "info"),
    *("log", "plot", "print", "render", "save", "send", "show", "store", "test"),
    *("to_", "upload", "validate", "verify", "view", "write"),
)


class Functions(Conditions):
    """Analyse functions, comprehensions and calls of the module's own helpers."""

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        """
        A name declared global or nonlocal may be rebound by any call to the
        function: its value is unknown from now on, in every scope (see
        `_visit_scope`, `_assign_name`). Before the function is defined, it
        can't have been called.
        """
        self._declared.update(node.names)
        for name in node.names:
            self.definitions.pop(name, None)

    visit_Nonlocal = visit_Global

    def _call_helper(self, call: ast.Call) -> _FrameSchema | None:
        """Analyze a local helper once per expression in this invocation."""
        key = id(call)
        if key in self._calls:
            return self._calls[key]
        receiver: ast.expr | None = None
        match call:
            case ast.Call(func=ast.Name(id=name)):
                pass
            case ast.Call(
                func=ast.Attribute(value=receiver, attr="pipe"),
                args=[ast.Name(id=name), *_],
            ):
                pass
            case _:
                return None
        fn = self._helpers.get(name)
        if fn is None or name not in self._module_names()[0]:
            return None
        if fn not in self._eligible:
            self._eligible[fn] = not any(
                isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal))
                or isinstance(n, (ast.Try, ast.TryStar))
                and n.finalbody
                for n in _scope_nodes(fn.body)
            )
        if not self._eligible[fn]:
            return None
        self._calls[key] = None
        args = bind_arguments(fn, call, receiver)
        if args is None:
            return None
        frames = {}
        sources = {}
        for param, arg in args.items():
            if not self._is_frame_root(_root_name(arg)):
                continue
            if (frame := self._eval_frame(arg)) is None:
                continue
            source = (
                arg.id if isinstance(arg, ast.Name) else self._call_alias.get(id(arg))
            )
            if _root_name(arg) in self._quiet or source in self._quiet:
                return None
            if source is not None and source in self.dfs:
                sources[param] = source
            frames[param] = _FrameSchema(
                frozenset(frame[1]),
                self._index_may_be_named(arg),
                self._columns_may_be_named(arg),
                self._known_index(arg),
                self._column_order(arg, frame[1]),
                self._may_lack(arg, frame[1]),
            )
        if (
            not frames
            or any(source not in self.dfs for source in sources.values())
            or (receiver is not None and next(iter(args)) not in frames)
        ):
            return None
        cache_key = None
        if len(args) == 1 and len(fn.body) == 1 and isinstance(fn.body[0], ast.Return):
            cache_key = (fn, next(iter(frames.values())))
            if cache_key in self._summaries:
                self._calls[key] = self._summaries[cache_key]
                return self._calls[key]
        if fn in self._active or len(self._active) >= 12 or self._budget.remaining <= 0:
            # Unknown effects: don't keep stale columns on escaping arguments.
            for source in sources.values():
                self._untrack(source)
            return None

        self._budget.remaining -= 1
        child = self._helper_scope(fn, args, frames, sources)
        for stmt in fn.body:
            child.visit(stmt)
            if child._unreachable:
                break
        if self._widening or not (self._unreachable or self._conditional):
            for diag in child.diagnostics:
                if diag not in self.diagnostics:
                    self.diagnostics.append(diag)
        exits = child._unreachable
        if not exits:
            child._record_exit(None)
        # pandas 3 passes a shallow copy to the function of `df.pipe(f)`,
        # older versions `df` itself
        piped = next(iter(args)) if receiver is not None else None
        self._apply_effects(child, sources, piped)
        self._applied_calls.add(key)
        result = _merge_returns(child._returns) if exits and child._returns else None
        if result is not None and child._returned_aliases:
            aliases = set(child._returned_aliases)
            if len(aliases) == 1:
                anchor_name = aliases.pop()
                if anchor_name is not None and anchor_name[1:] != piped:
                    self._call_alias[key] = sources[anchor_name[1:]]
            elif len(aliases) > 1:
                # A subsequent write through the result may change any of
                # these inputs, and the other way around. Do not retain
                # potentially stale aliases.
                for anchor in aliases:
                    if anchor is not None:
                        self._untrack(sources[anchor[1:]])
                result = None
        # Cache only receiver-method chains with no external references.
        # Calls into other helpers may mutate inputs or depend on scope.
        if (
            cache_key is not None
            and result is not None
            and not child.diagnostics
            and key not in self._call_alias
            and isinstance(fn.body[0], ast.Return)
            and not isinstance(fn.body[0].value, ast.Name)
            and all(
                (not isinstance(n, ast.Name) or n.id in frames)
                and (
                    not isinstance(n, ast.Call)
                    or isinstance(n.func, ast.Attribute)
                    and n.func.attr in _INDEX_PRESERVING_METHODS
                )
                for n in ast.walk(fn.body[0])
            )
        ):
            self._summaries[cache_key] = result
        self._calls[key] = result
        return result

    def _forget_changed(self, call: ast.Call) -> None:
        """
        Stop tracking the frames that the statement `f(df)` may change.

        A function called without using its result may well be called to add
        columns to its argument. Only the calls likely to do so count:
        `f(df)` and `self.f(df)`, but not `print(df)` or `model.fit(df)`.
        """
        if id(call) in self._applied_calls:
            return
        match call.func:
            case ast.Name(id=name):
                if name in _READ_ONLY_FUNCTIONS or name.startswith("assert"):
                    return
            case ast.Attribute(value=ast.Name(id="self" | "cls")):
                pass
            case ast.Attribute(value=ast.Name(id=module), attr=name) if (
                self._imported.get(module, "").partition(".")[0]
                not in {"", *READING_MODULES}
                and not name.lower().startswith(_READING_PREFIXES)
            ):
                # utils.add_columns(df), operator.setitem(df, "a", 1)
                pass
            case _:
                return
        for arg in (*call.args, *(kw.value for kw in call.keywords)):
            if isinstance(arg, ast.Name) and arg.id in self.dfs:
                self._untrack(arg.id)

    def _escape_arguments(self, call: ast.Call) -> None:
        """
        Let the arguments of a call be changed indirectly (see `_escape`), if
        it's to a function of the module that wasn't analysed, or stores them.
        """
        func = call.func
        if isinstance(func, ast.Name) and func.id in ("exec", "globals"):
            # They may do anything to any name
            self.dfs.clear()
            self.definitions.clear()
            return
        arguments = call.args
        if call.keywords:
            arguments = [*arguments, *[kw.value for kw in call.keywords]]
        for argument in arguments:
            if not isinstance(argument, ast.Constant):
                break
        else:
            return
        match func:
            case ast.Name(id="setattr") if arguments and isinstance(
                arguments[0], ast.Name
            ):
                match arguments:
                    case [ast.Name(id=name), ast.Constant(value="columns"), _]:
                        self._untrack(name)
                return
            case ast.Name(id=name):
                if not any(map(self._may_escape, arguments)):
                    return
                if name != "map" and (
                    name in self._imported
                    or (name in _BUILTINS and name not in self._bound)
                    or name not in self._module_scan().functions
                ):
                    return
            case ast.Attribute(attr=name):
                if name == "eval":
                    match _keyword(call, "target"):
                        case ast.Name(id=target):
                            # pd.eval("b = a * 2", target=df)
                            self._untrack(target)
                    return
                if not any(map(self._may_escape, arguments)):
                    return
                if name not in STORING_METHODS and (
                    # Of pandas or another module: df["a"].map(names),
                    # pd.merge(df, df2), np.where(df, 1, 0)
                    self._is_frame_root(root := _root_name(call))
                    or root in self._imported
                    or name not in self._module_scan().functions
                ):
                    return
            case _:
                return
        if id(call) in self._applied_calls:
            return
        for argument in arguments:
            self._escape(argument)

    def _defer(self, expr: ast.expr | None) -> None:
        """Note the lambdas and generators in a value, which run later."""
        if isinstance(expr, (ast.Lambda, ast.GeneratorExp)):
            self._deferred.add(id(expr))
        elif isinstance(expr, (ast.Dict, ast.List, ast.Tuple)):
            for value in held_values(expr):
                if value is not expr:
                    self._defer(value)

    def _helper_scope(
        self,
        fn: ast.FunctionDef,
        args: dict[str, ast.expr],
        frames: dict[str, _FrameSchema],
        sources: dict[str, str],
    ) -> Self:
        """Isolate expression caches and local bindings for a single call."""
        child = type(self)()
        child._budget = self._budget
        child._eligible = self._eligible
        child._active = (*self._active, fn)
        child._caught = self._caught
        child._widening = self._widening
        child._module = self._module
        child._module_name_sets = self._module_name_sets
        child._frame_functions = self._frame_functions
        child._dynamic_attributes = self._dynamic_attributes
        child._indirect_writes = self._indirect_writes
        child._module_scan = self._module_scan
        child._module_bound = self._module_bound
        child._patched = self._patched
        local = _function_locals(fn)
        child._imported = {n: m for n, m in self._imported.items() if n not in local}
        child._scopes = [(fn, local)]
        child._bound = self._bound | local
        child._helpers = {n: f for n, f in self._helpers.items() if n not in local}
        child._functions = {n: r for n, r in self._functions.items() if n not in local}
        child.pandas_aliases = self.pandas_aliases - local
        child.pandas_names = {
            n: v for n, v in self.pandas_names.items() if n not in local
        }
        child._returns = []
        # Hidden aliases retain the original arguments even when the body
        # rebinds its parameters. Equal objects passed twice share a tracker.
        owners: dict[int, str] = {}
        for param, arg in args.items():
            if param not in frames:
                if self._is_frame(arg):
                    child._mark_frame(param)
                else:
                    child.definitions[param] = get_result(arg, self.definitions)
                continue
            schema = frames[param]
            if param in sources:
                owner = owners.setdefault(id(self.dfs[sources[param]]), param)
                if owner != param:
                    child._bind_alias(param, owner)
                    continue
            tracker = Tracker.new_with_columns(param, list(schema.columns))
            tracker.index = schema.index
            tracker.order = schema.order
            tracker.maybe = set(schema.maybe)
            child.dfs[param] = tracker
            if schema.named_index:
                child._named_index.add(param)
            if schema.named_columns:
                child._named_columns.add(param)
            if param in sources:
                child._bind_alias("@" + param, param)
                child._inputs.add("@" + param)

        return child

    def _apply_effects(
        self, child: Self, sources: dict[str, str], piped: str | None = None
    ) -> None:
        """
        Merge all normal exits for each caller-owned input object.

        That of the parameter `piped` may be a copy: it keeps its columns.
        """
        for anchor in child._inputs:
            source = sources[anchor[1:]]
            effect = _merge_returns([state[anchor] for state in child._effects])
            if effect is None:
                self._untrack(source)
            elif source in self.dfs:
                original = self.dfs[source]
                if anchor[1:] == piped:
                    self._add_columns(source, effect.columns)
                    if original.index != effect.index:
                        self._mark_named(self._named_index, source)
                    continue
                original.set_columns(set(effect.columns))
                original.index = effect.index
                original.order = effect.order
                original.maybe = set(effect.maybe)
                for alias in [source, *self._aliases(source)]:
                    for flags, named in (
                        (self._named_index, effect.named_index),
                        (self._named_columns, effect.named_columns),
                    ):
                        if named:
                            flags.add(alias)
                        else:
                            flags.discard(alias)

    def _record_exit(self, value: ast.expr | None) -> None:
        """Snapshot in-place effects before the visitor moves to another path."""
        if not self._inputs:
            return
        state: dict[str, _FrameSchema | None] = {}
        alias = None
        for name in self._inputs:
            tracker = self.dfs.get(name)
            state[name] = None
            if tracker is not None:
                state[name] = _FrameSchema(
                    frozenset(tracker.columns),
                    name in self._named_index,
                    name in self._named_columns,
                    tracker.index,
                    tracker.order,
                    frozenset(tracker.maybe),
                )
                returned_name = (
                    value.id
                    if isinstance(value, ast.Name)
                    else self._call_alias.get(id(value))
                )
                if returned_name is not None and self.dfs.get(returned_name) is tracker:
                    alias = name
        self._effects.append(state)
        self._returned_aliases.append(alias)

    def visit_Return(self, node: ast.Return) -> None:
        """Record the frame returned, for the function's result; it ends the body."""
        self._defer(node.value)
        self.generic_visit(node)
        if not self._unreachable:
            self._record_return(node)
        self._unreachable = True

    def _record_return(self, node: ast.Return) -> None:
        if self._returns is None:
            return
        value = node.value
        returned = None
        if isinstance(value, ast.Name):
            if (tracker := self.dfs.get(value.id)) is not None:
                returned = _FrameSchema(
                    frozenset(tracker.columns),
                    value.id in self._named_index,
                    value.id in self._named_columns,
                    self._known_index(value),
                    tracker.order,
                    frozenset(tracker.maybe),
                )
        elif value is not None and (frame := self._eval_frame(value)) is not None:
            returned = _FrameSchema(
                frozenset(frame[1]),
                self._index_may_be_named(value),
                self._columns_may_be_named(value),
                self._known_index(value),
                self._column_order(value, frame[1]),
                self._may_lack(value, frame[1]),
            )
        self._returns.append(returned)
        if self._active and self._scopes[-1][0] is self._active[-1]:
            self._record_exit(value)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """
        Analyze a function body in its own scope.

        Parameters and names assigned in the body are local and shadow
        frames of the enclosing scope. Enclosing frames stay visible but
        quiet, since the function may run after they changed, and columns
        the body may add to them are merged back afterwards.

        Args:
            node: The function definition AST node.
        """
        self._rebind(node.name)
        inferable = self._may_infer_return(node)
        local_names = _function_locals(node)
        # The enclosing frames, before the merge of the body's changes into
        # them may untrack some (see _visit_scope)
        outer_frames = set(self.dfs)
        saved_returns, saved_direct = self._returns, self._direct
        self._returns = [] if inferable else None
        self._direct = {id(stmt) for stmt in node.body}
        parameters = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        frames = {
            arg.arg
            for arg in parameters
            if arg.annotation is not None and self._is_frame_annotation(arg.annotation)
        }
        try:
            self._visit_scope(node, local_names, deferred=True, frames=frames)
            returns = self._returns
        finally:
            self._returns, self._direct = saved_returns, saved_direct

        if (
            isinstance(node, ast.FunctionDef)
            and not node.decorator_list
            and id(node) in self._direct
            and len(self._scopes) == 1
            and (node.args.args or node.args.posonlyargs or node.args.kwonlyargs)
        ):
            self._helpers[node.name] = node
        result = None if returns is None else _merge_returns(returns)
        if (
            result is not None
            and isinstance(node, ast.FunctionDef)
            and node.name not in self._module_names()[1]
            and self._independent_body(node, local_names, outer_frames)
        ):
            self._functions[node.name] = result
        else:
            self._functions.pop(node.name, None)
        self._unnoted.append((node, local_names, None))
        if changeable := {
            name
            for name, value in self.definitions.items()
            if isinstance(value, (list, dict))
        }:
            self._note_earlier_writes(changeable)

    def _note_writes(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, local_names: set[str]
    ) -> None:
        """Note what a function changes in the enclosing scopes when called."""
        scan = self._module_scan()
        if (within := scan.within.get(id(node))) is None:
            scan = scan_module(node)
            within = scan.within[id(node)]
        if within.start == within.stop:
            return
        for base, labels in column_writes(scan.writes[within]):
            if not isinstance(base, ast.Name) or base.id in local_names:
                continue
            known = self._function_writes.setdefault(base.id, set())
            if labels is None:
                self._function_writes[base.id] = None
            elif known is not None:
                known.update(labels)
            self._forget_mutated(base)

    def _note_earlier_writes(self, names: set[str]) -> None:
        """
        Note the changes of the functions of this scope that use `names`.

        Done when a frame is bound in it, or a list or dict may change.
        """
        unnoted, self._unnoted = self._unnoted, []
        for node, local_names, used in unnoted:
            if used is None:
                used = _names_in([node]) - local_names
            if used.isdisjoint(names):
                self._unnoted.append((node, local_names, used))
            else:
                self._note_writes(node, local_names)

    visit_AsyncFunctionDef = visit_FunctionDef

    def _may_infer_return(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """
        Whether the frame a function returns may be inferred from its body.

        As a fallback when call-site analysis is unavailable, calls get the frame
        it returns, when that is known whatever the call. The body is
        analysed once, at the definition, with the parameters unknown, so a
        result built from them requires a separate call-site analysis.

        Only plain functions defined unconditionally, directly in a module
        or function body, qualify: not decorated (the decorator may replace
        the function), async, methods, nor conditional definitions (`if c:
        def mk(): ...`). Their body must always end in a `return` or
        `raise`. Recursive calls are unknown, since the function isn't
        known yet while its body is analysed. See also `_independent_body`,
        checked after the body is visited (a cheap check first rules out
        most functions: those returning an unknown value).
        """
        return (
            isinstance(node, ast.FunctionDef)
            and not node.decorator_list
            and id(node) in self._direct
            and _always_exits(node.body)
        )

    def _independent_body(
        self, node: ast.FunctionDef, local_names: set[str], outer_frames: set[str]
    ) -> bool:
        """
        Whether a function's result can't depend on when it is called.

        Not a generator, without `global`/`nonlocal` declarations, and
        without `finally` blocks, which may change a frame after it is
        returned.

        The body runs when the function is called, not when it is defined,
        and the fallback summary is shared across calls. So a result
        must not depend on anything of the enclosing scope that may change
        in between: frames (`return base.copy()` or a frame merged with
        one: `base` may gain or lose columns before the call), and values
        known at the definition (`COLS = ["a"]` may be extended before the
        call). The body must not even mention them, so results are built
        only from literals, readers and constructors in the body, and other
        such functions (see `_visit_scope`).
        """
        for child in _scope_nodes(node.body):
            if isinstance(
                child, (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal)
            ) or (isinstance(child, (ast.Try, ast.TryStar)) and child.finalbody):
                return False
        return not any(
            isinstance(child, ast.Name)
            and child.id not in local_names
            and (child.id in outer_frames or self.definitions.get(child.id) is not None)
            for stmt in node.body
            for child in ast.walk(stmt)
        )

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """
        Analyze a lambda with its parameters shadowing enclosing frames.

        Walrus targets in a lambda are local to it, too.
        """
        local_names = _parameter_names(node.args) | _walrus_targets(node.body)
        self._visit_scope(node, local_names, deferred=id(node) in self._deferred)

    def _visit_comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        """
        Analyze a comprehension with its targets shadowing enclosing frames.

        A walrus inside it (`[y for x in xs if (y := f(x))]`) binds in the
        enclosing scope, once per item (or never). Its targets are unknown
        inside the comprehension until bound, and afterwards in the
        enclosing scope.
        """
        local_names = {
            child.id
            for generator in node.generators
            for child in ast.walk(generator.target)
            if isinstance(child, ast.Name)
        }
        walrus_names = _walrus_targets(node)
        self._visit_scope(
            node,
            local_names | walrus_names,
            deferred=id(node) in self._deferred,
            loop_labels=self._comprehension_labels(node, local_names),
        )
        for name in walrus_names:
            self._forget(name)

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    def _visit_scope(
        self,
        node: ast.AST,
        local_names: set[str],
        *,
        deferred: bool,
        loop_labels: dict[str, LoopLabels] | None = None,
        frames: set[str] | None = None,
    ) -> None:
        """
        Visit `node` in a nested scope where `local_names` shadow outer frames.

        Args:
            node: The scope's AST node.
            local_names: Names local to the scope.
            deferred: Whether the scope's code may run later (functions). If
                so, enclosing frames are visible as quiet copies, and columns
                the scope may add are merged into them afterwards. Otherwise
                (lambdas, comprehensions) they are checked as usual.
                Definitions of enclosing names are only visible in deferred
                scopes for names bound once: others may be rebound before
                the code runs.
            loop_labels: Definitions of comprehension targets taking known
                labels (see `_visit_comprehension`).
            frames: Parameters holding frames with unknown columns.
        """
        saved_dfs, saved_definitions, saved_quiet = (
            self.dfs,
            self.definitions,
            self._quiet,
        )
        visible = {n: t for n, t in saved_dfs.items() if n not in local_names}
        copies = {}
        if deferred:
            # Aliases share their copy
            copied: dict[int, Tracker[Strict] | Tracker[Relaxed]] = {}
            for n, t in visible.items():
                if id(t) not in copied:
                    copied[id(t)] = t.copy()
                copies[n] = copied[id(t)]
            visible = dict(copies)
            self._quiet = (saved_quiet - local_names) | copies.keys()
        else:
            self._quiet = saved_quiet - local_names
        self.dfs = visible
        self.definitions = {
            k: v
            for k, v in saved_definitions.items()
            # A frame may be rebound to something else before the code runs
            if k not in local_names and not (deferred and isinstance(v, FrameValue))
        }
        saved_blocks = (
            self._try_states,
            self._loops,
            self._withs,
            self._caught,
            self._unreachable,
            self._conditional,
            self._assigned,
            self._function_writes,
            self._unnoted,
            self._imported,
            self.pandas_aliases,
            self.pandas_names,
        )
        # Functions of the enclosing scopes don't change the names of this one
        self._unnoted = []
        self._function_writes = {
            k: None if v is None else set(v)
            for k, v in self._function_writes.items()
            if k not in local_names
        }
        self._imported = {
            k: v for k, v in self._imported.items() if k not in local_names
        }
        self.pandas_aliases = self.pandas_aliases - local_names
        self.pandas_names = {
            k: v for k, v in self.pandas_names.items() if k not in local_names
        }
        if deferred:
            # The code runs later, outside of the enclosing blocks
            self._try_states, self._loops, self._withs = [], [], []
            self._caught = 0
            self._assigned = set()
        saved_functions = self._functions
        # A function body may run after enclosing functions are rebound, so
        # only those bound once in the whole module (by their definition)
        # are known in it
        if deferred and saved_functions:
            bound_once = self._module_names()[0]
            self._functions = {
                k: v
                for k, v in saved_functions.items()
                if k not in local_names and k in bound_once
            }
        else:
            self._functions = {
                k: v for k, v in saved_functions.items() if k not in local_names
            }
        if deferred:
            # Checked when used, as it scans the scope (see _name_uses)
            for k, v in self.definitions.items():
                if _label_like(v):
                    scope = self._scope_of(k)
                    self.definitions[k] = Pending(
                        v,
                        ("bound once", k, id(scope)),
                        partial(self._bound_once, k, scope),
                    )
            self._scopes.append((node, local_names))
        if loop_labels:
            self.definitions.update(loop_labels)
        for name in frames or ():
            self._mark_frame(name)
        try:
            self.generic_visit(node)
        finally:
            if deferred:
                self._scopes.pop()
            # Names declared global or nonlocal inside (see visit_Global)
            for name in self._declared:
                saved_definitions.pop(name, None)
            inner_dfs = self.dfs
            self.dfs, self.definitions, self._quiet, self._functions = (
                saved_dfs,
                saved_definitions,
                saved_quiet,
                saved_functions,
            )
            (
                self._try_states,
                self._loops,
                self._withs,
                self._caught,
                self._unreachable,
                self._conditional,
                self._assigned,
                self._function_writes,
                self._unnoted,
                self._imported,
                self.pandas_aliases,
                self.pandas_names,
            ) = saved_blocks

        if not deferred:
            # The code ran: a frame changed in it in an unknown way
            for name in saved_dfs.keys() - inner_dfs.keys() - local_names:
                del saved_dfs[name]

        # Columns the function may add are kept, and removals ignored, so
        # the enclosing frame is a superset of what it may be after a call.
        for name, copy in copies.items():
            if inner_dfs.get(name) is not copy:
                # Rebound through `global`, or changed in place in a way we
                # can't follow (e.g. df.columns = load()): unknown now
                saved_dfs.pop(name, None)
                continue
            outer = saved_dfs[name]
            for column in copy.columns.keys() - outer.columns.keys():
                outer.try_add(column)
                outer.maybe.add(column)
            if copy.index != outer.index:
                # The function may change the index
                outer.index = None
