"""What the checker knows while it walks the code, and the walk itself."""

import ast
from collections.abc import Callable, Container, Iterable
from dataclasses import dataclass, field
from typing import Any

from frame_check_core import diagnostic
from frame_check_core.analysis.escapes import (
    IndirectWrites,
    ModuleScan,
    held_names,
)
from frame_check_core.analysis.name_uses import _NameUses, _scan_names
from frame_check_core.analysis.syntax import _binding_counts
from frame_check_core.attributes import may_be_column
from frame_check_core.handlers.groupby import GroupBy, Indexed
from frame_check_core.handlers.models import (
    FRAME,
    SHARED_FRAME,
    FrameValue,
    LoopLabels,
    Pending,
    Result,
)
from frame_check_core.labels import Label
from frame_check_core.tracker import Relaxed, Strict, Tracker

# Marks a name that has no definition (None is a valid definition)
_MISSING: Any = object()


# The trackers, definitions and named-index flags of some names
type _State = tuple[
    dict[str, Tracker[Strict] | Tracker[Relaxed] | None],
    dict[str, Any],
    set[str],
    set[str],
]


def _same_state(a: _State, b: _State) -> bool:
    """Whether merging `b` into `a` can't change it (a cheap, partial check)."""
    if a[2] != b[2] or a[3] != b[3]:
        return False
    # Tracker ids of `a` by those of `b`: the same aliases in both
    pairs: dict[int, int] = {}
    for name, x in a[0].items():
        y = b[0][name]
        if x is None or y is None:
            if x is not y:
                return False
        elif (
            x.mode != y.mode
            or x.columns != y.columns
            or x.maybe != y.maybe
            or x.index != y.index
            or x.order != y.order
            or pairs.setdefault(id(y), id(x)) != id(x)
        ):
            return False
    if len(set(pairs.values())) != len(pairs):
        return False
    return all(value is b[1][name] for name, value in a[1].items())


@dataclass(slots=True)
class _Exits:
    """States of `names` where a block is left early, e.g. by a `break`."""

    names: set[str]
    breaks: list[_State] = field(default_factory=list)
    continues: list[_State] = field(default_factory=list)
    raises: list[_State] = field(default_factory=list)


@dataclass(slots=True)
class _CallBudget:
    """Shared across the call tree to bound branching recursion."""

    remaining: int = 1024


@dataclass(frozen=True, slots=True)
class _FrameSchema:
    """Immutable call boundary. Columns include every possible label.

    None in place of a schema means unknown. A union of alternative
    schemas is a partial result: only labels outside the union are errors.
    Order and index names survive only when the paths agree.
    """

    columns: frozenset[Label]
    named_index: bool
    named_columns: bool
    # The names of its index levels, if known exactly (see `_known_index`)
    index: tuple[Label | None, ...] | None = None
    order: tuple[Label, ...] | None = None
    # The columns it may not have (see `Tracker.maybe`)
    maybe: frozenset[Label] = frozenset()


class State(ast.NodeVisitor):
    """What the checker knows while it walks the code, and the walk itself."""

    def __init__(self) -> None:
        """
        Initialize the checker with empty state.

        Creates empty diagnostics list, DataFrame trackers, and import
        tracking. DataFrames are discovered dynamically by analyzing
        pandas function calls like `pd.read_csv()` or `pd.DataFrame()`.
        """
        self._dispatch: dict[type[ast.AST], Callable[[Any, ast.AST], None]] = {}
        # Subscript and attribute nodes not to check as column reads (already
        # checked in an assignment, deleted columns, called methods)
        self._skip_subscripts: set[int] = set()
        # The reads done by `df["a"] += 1`, by the id of their target
        self._augmented_reads: dict[int, ast.Subscript] = {}
        # Names `df.<name>` may read without being a column (see
        # _dynamic_attributes). Share the lazy scan with helper scopes.
        self._dynamic_attributes: Callable[[], set[str]] = set
        # _eval_frame results by node id, so each expression's diagnostics
        # are reported once however many code paths evaluate it
        self._frames: dict[int, tuple[str, set[Label]] | None] = {}
        # _eval_grouped results by node id
        self._grouped: dict[int, tuple[str, str, GroupBy | Indexed] | None] = {}
        # Method calls already run through a handler (see visit_Call)
        self._evaluated_calls: set[int] = set()
        self.diagnostics: list[diagnostic.Diagnostic] = []
        self.dfs: dict[str, Tracker[Strict] | Tracker[Relaxed]] = {}
        self.pandas_aliases: set[str] = set()
        # Frames whose index may carry names (see _index_may_be_named)
        self._named_index: set[str] = set()
        # Names that held the index of a frame (`idx = df.index`)
        self._index_objects: set[str] = set()
        # Frames whose columns axis may be named or a MultiIndex
        # (see _columns_may_be_named)
        self._named_columns: set[str] = set()
        # Names imported from pandas: local name -> pandas name
        # (`from pandas import DataFrame, read_csv as rc`)
        self.pandas_names: dict[str, str] = {}
        self.definitions: dict[str, Result] = {}
        # Every name bound anywhere (loop targets, parameters, imports, ...)
        self._bound: set[str] = set()
        # Enclosing-scope frames whose diagnostics are suppressed (see _report)
        self._quiet: set[str] = set()
        # Whether the code being visited certainly never runs: it follows a
        # `return`, or a condition is certainly false (see Conditions)
        self._unreachable = False
        # Whether it may not run in a helper called with these arguments.
        # Its problems aren't reported: the condition may depend on them.
        self._conditional = False
        # Depth of enclosing blocks where a KeyError is caught
        self._caught = 0
        # Whether this is a quiet pass over a loop body (see _widen_for_loop)
        self._widening = False
        # The enclosing loops and `with` blocks of the current function
        self._loops: list[_Exits] = []
        self._withs: list[_Exits] = []
        # Names assigned so far in the current scope
        self._assigned: set[str] = set()
        # What the module does to objects reached indirectly, what it defines
        # and changes, and all the names bound in it. Shared with helper
        # scopes, and computed when first needed.
        self._indirect_writes: Callable[[], IndirectWrites] = lambda: IndirectWrites(
            None, True
        )
        self._module_scan: Callable[[], ModuleScan] = ModuleScan
        self._module_bound: Callable[[], Container[str]] = set
        # Columns that the functions defined so far may add to a frame of an
        # enclosing scope, by its name there (None for unknown columns)
        self._function_writes: dict[str, set[Label] | None] = {}
        # Functions defined in the current scope whose changes aren't in
        # _function_writes yet, with their local names, and the other names
        # they use (None until needed)
        self._unnoted: list[
            tuple[ast.FunctionDef | ast.AsyncFunctionDef, set[str], set[str] | None]
        ] = []
        # The modules that imported names come from
        self._imported: dict[str, str] = {}
        # Methods of DataFrame, and pandas functions, replaced by the code
        self._patched: set[str] = set()
        # Lambdas and generators whose code runs later, by node id
        self._deferred: set[int] = set()
        # In-place calls whose effects on the frame were applied
        self._applied_inplace: set[int] = set()
        # For each enclosing try body: the names it mentions, and the states
        # they reached so far, which its handlers may start from (see
        # visit_Try)
        self._try_states: list[tuple[set[str], list[_State]]] = []
        # Targets of the walrus operators visited so far, in order
        self._walrus_bound: list[str] = []
        # Functions defined in this module whose returned frame is known, by
        # the name they are bound to in the current scope (see
        # _visit_function)
        self._functions: dict[str, _FrameSchema] = {}
        self._helpers: dict[str, ast.FunctionDef] = {}
        # Pure, single-frame transformations can reuse a summary across
        # expressions. The per-expression cache also covers impure calls.
        self._summaries: dict[tuple[ast.FunctionDef, _FrameSchema], _FrameSchema] = {}
        self._eligible: dict[ast.FunctionDef, bool] = {}
        self._active: tuple[ast.FunctionDef, ...] = ()
        self._budget = _CallBudget()
        self._calls: dict[int, _FrameSchema | None] = {}
        self._call_alias: dict[int, str] = {}
        # Calls of helpers whose effects on their arguments were applied
        self._applied_calls: set[int] = set()
        self._inputs: set[str] = set()
        self._effects: list[dict[str, _FrameSchema | None]] = []
        self._returned_aliases: list[str | None] = []
        # The frames returned so far by the function being visited (None
        # for an unknown value), or None outside a function whose result
        # is inferred
        self._returns: list[_FrameSchema | None] | None = None
        # Ids of the statements directly in the current module or function
        # body (not in a nested block), whose definitions always run
        self._direct: set[int] = set()
        # The module visited, and the names bound once in it and declared
        # global or nonlocal in it (see _module_names)
        self._module: ast.Module | None = None
        self._module_name_sets: tuple[set[str], set[str]] | None = None
        # Its functions annotated as returning a frame (see _returns_frame)
        self._frame_functions: set[str] | None = None
        # The enclosing module and function scopes, innermost last, with
        # their local names (None for the module: every name)
        self._scopes: list[tuple[ast.AST, set[str] | None]] = []
        # How the names of a scope are used, by scope node id (see
        # _name_uses)
        self._uses: dict[int, _NameUses] = {}
        # Names declared global or nonlocal so far (see visit_Global)
        self._declared: set[str] = set()
        # The labels of the outermost loop during its quiet passes, if its
        # reads are checked (see _widen_for_loop)
        self._widened_labels: LoopLabels | None = None

    def visit(self, node: ast.AST) -> None:
        """
        Dispatch to the `visit_<NodeType>` method, caching the lookup per class.

        `ast.NodeVisitor.visit` builds the method name and resolves it with
        `getattr` for every node; caching by node class avoids that work.
        """
        cls = node.__class__
        try:
            visitor = self._dispatch[cls]
        except KeyError:
            visitor = getattr(
                type(self), "visit_" + cls.__name__, type(self).generic_visit
            )
            self._dispatch[cls] = visitor
        if self._try_states:
            self._visit_in_try(visitor, node)
        else:
            visitor(self, node)

    def _visit_in_try(
        self, visitor: Callable[[Any, ast.AST], None], node: ast.AST
    ) -> None:
        """
        Visit `node` inside a try block, recording the state after statements.

        An exception may interrupt the block after any statement, so a
        handler may see the state at any of these points (see `visit_Try`).
        A function body runs later, in its own scope, so its statements
        aren't points of the block.
        """
        visitor(self, node)
        if isinstance(node, ast.stmt):
            for names, states in self._try_states:
                self._add_try_state(names, states)

    def _add_try_state(self, names: set[str], states: list[_State]) -> None:
        """
        Append a copy of the current state of `names`, unless unchanged.
        """
        state = self._copy_state(names)
        if not states or not _same_state(states[-1], state):
            states.append(state)

    def _copy_state(self, names: set[str]) -> _State:
        """
        A copy of the current state of `names`, which later changes don't
        affect. Aliases (names sharing a tracker) share the copy.
        """
        trackers, values, named, named_columns = self._save_state(names)
        copies: dict[int, Tracker[Strict] | Tracker[Relaxed]] = {}
        for name, tracker in trackers.items():
            if tracker is not None:
                if (copy := copies.get(id(tracker))) is None:
                    copy = copies[id(tracker)] = tracker.copy()
                trackers[name] = copy
        return trackers, values, named, named_columns

    def generic_visit(self, node: ast.AST) -> None:
        """
        Visit all child nodes.

        Same as `ast.NodeVisitor.generic_visit`, without its `iter_fields`
        generator, which is the single largest cost of a check.
        """
        visit = self.visit
        # These common nodes have fixed children. Avoid visiting context
        # and operator tokens, which cannot contain column reads.
        if isinstance(node, ast.Attribute):
            visit(node.value)
            return
        if isinstance(node, ast.Call):
            # A method name is never a column read. Walk its receiver
            # directly, preserving the mutation check in visit_Attribute.
            if isinstance(node.func, ast.Attribute):
                self._forget_mutated(node.func.value)
                if isinstance(node.func.value, ast.Attribute):
                    self._skip_accessor(node.func)
                visit(node.func.value)
            else:
                visit(node.func)
            for arg in node.args:
                visit(arg)
            for keyword in node.keywords:
                visit(keyword.value)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                visit(target)
            visit(node.value)
            return
        if isinstance(node, ast.BinOp):
            visit(node.left)
            visit(node.right)
            return
        if isinstance(node, ast.Subscript):
            visit(node.value)
            visit(node.slice)
            return
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        visit(item)
            elif isinstance(value, ast.AST):
                visit(value)

    def _skip_accessor(self, node: ast.Attribute) -> None:
        """
        Don't check `df.geo` in `df.geo.area` as a column: a Series has no
        attribute `area`, so `geo` is an accessor registered elsewhere.
        """
        if isinstance(node.value, ast.Attribute) and may_be_column(node.attr):
            self._skip_subscripts.add(id(node.value))

    def _skip_leaf(self, node: ast.AST) -> None:
        """Leaf nodes can't contain column references, so don't descend."""

    # `ast.NodeVisitor.visit_Constant` runs deprecation shims on every
    # constant.
    visit_Constant = _skip_leaf

    def _scope_of(self, name: str) -> ast.AST | None:
        """The innermost enclosing module or function scope `name` is local to."""
        for node, local_names in reversed(self._scopes):
            if local_names is None or name in local_names:
                return node
        return None

    def _name_uses(self, scope: ast.AST | None) -> _NameUses | None:
        """
        How the names of `scope` (see `_scope_of`) are bound and used (see
        `_scan_names`), or None outside a module.

        A local name of a function can only be used in it, so only the
        function is scanned. Scans are done when first needed, since they
        walk the whole scope: only for names holding labels or collections
        of them, when they are used (see `Pending`).
        """
        if scope is None:
            return None
        uses = self._uses.get(id(scope))
        if uses is None:
            uses = self._uses[id(scope)] = _scan_names(scope)
        return uses

    def _module_names(self) -> tuple[set[str], set[str]]:
        """
        The names bound exactly once in the module, and those declared
        `global` or `nonlocal` anywhere in it.

        Computed on first use, as only modules with inferred functions
        need them.
        """
        if self._module_name_sets is None:
            counts: dict[str, int] = {}
            declared: set[str] = set()
            if self._module is not None:
                counts, declared = _binding_counts(self._module)
            once = {name for name, count in counts.items() if count == 1}
            self._module_name_sets = (once, declared)
        return self._module_name_sets

    def _definition(self, name: str) -> Result:
        """The definition of `name` (None if it has none), resolved (see `Pending`)."""
        value = self.definitions.get(name)
        if isinstance(value, Pending):
            value = value.resolve()
        return value

    def _bound_once(self, name: str, scope: ast.AST | None) -> bool:
        """Whether `name` is bound at most once in `scope` (and isn't global)."""
        uses = self._name_uses(scope)
        return (
            uses is not None and uses.bindings[name] <= 1 and name not in self._declared
        )

    def _escaped(self, name: str, scope: ast.AST | None) -> bool:
        """Whether a list held by `name` may change in place; see `_scan_names`."""
        uses = self._name_uses(scope)
        return uses is None or name in uses.escaped or name in self._declared

    def _forget_mutated(self, expr: ast.expr) -> None:
        """
        Forget the value of a list or dict that `expr` may change in place.

        `expr` is the container part of a mutation, e.g. `rows` in
        `rows.append(...)` or `rows[0]["x"] = 1`. Its definition would
        otherwise keep describing the container before the change, and
        frames built from it (`pd.DataFrame(rows)`) would get stale columns.
        """
        while isinstance(expr, (ast.Attribute, ast.Subscript)):
            expr = expr.value
        if isinstance(expr, ast.Name) and isinstance(
            changed := self.definitions.get(expr.id), (list, dict, Pending)
        ):
            del self.definitions[expr.id]
            if isinstance(changed, Pending):
                return
            # Other names of the same object (`other = rows`), and lists
            # holding it (`rows = [row]`)
            for name, value in list(self.definitions.items()):
                if value is changed or (
                    isinstance(value, list) and any(v is changed for v in value)
                ):
                    del self.definitions[name]

    def _may_read_column(self, node: ast.Attribute) -> bool:
        """Whether `<frame>.<name>` may only be the column `name`."""
        return may_be_column(node.attr) and node.attr not in self._dynamic_attributes()

    def _forget(self, name: str) -> None:
        """Make `name` hold an unknown value (no schema, no definition)."""
        self.dfs.pop(name, None)
        self.definitions.pop(name, None)
        self._functions.pop(name, None)
        # Its index and columns axis may be named
        self._named_index.add(name)
        self._named_columns.add(name)

    def _rebind(self, name: str) -> None:
        """
        Make `name` hold something else: a function, a module, nothing.

        It no longer refers to what it did, like a frame or pandas.
        """
        self._bound.add(name)
        self._assigned.add(name)
        self.dfs.pop(name, None)
        self.definitions.pop(name, None)
        self._functions.pop(name, None)
        self._imported.pop(name, None)
        self.pandas_aliases.discard(name)
        self.pandas_names.pop(name, None)

    def _escape(self, expr: ast.expr) -> None:
        """
        Let the objects `expr` evaluates to or holds be changed indirectly.

        `frames = [a, b]`, `self.df = a`, `f(a)`: the code may then reach
        the frame `a` without its name. It keeps being tracked, with the
        columns that the module may add to any such frame.
        """
        for name in held_names(expr):
            if name in self.dfs:
                self._add_columns(name, self._indirect_writes().labels)
            elif (
                isinstance(self.definitions.get(name), (list, dict))
                and self._indirect_writes().any
            ):
                self._forget_mutated(ast.Name(name))

    def _may_escape(self, expr: ast.expr) -> bool:
        """Whether `_escape` may do anything for `expr`."""
        for name in held_names(expr):
            if name in self.dfs or isinstance(self.definitions.get(name), (list, dict)):
                return True
        return False

    def _add_columns(self, name: str, labels: Iterable[Label] | None) -> None:
        """Add columns that the frame `name` may have, or any (None)."""
        if labels is None:
            self._untrack(name)
            return
        tracker = self.dfs[name]
        for label in labels:
            if label not in tracker.columns:
                tracker.try_add(label)
                tracker.maybe.add(label)

    def _is_frame_root(self, name: str | None) -> bool:
        """Whether a chain starting at `name` can evaluate to a frame."""
        return name is not None and (
            name in self.dfs
            or name in self.pandas_aliases
            or name in self.pandas_names
            or name in self._helpers
            or name in self._functions
            or isinstance(self.definitions.get(name), FrameValue)
        )

    def _mark_frame(self, name: str) -> None:
        """Make `name` hold a frame with unknown columns (see `FrameValue`)."""
        self.definitions[name] = FRAME
        self._named_index.add(name)
        self._named_columns.add(name)

    def _is_frame_annotation(self, annotation: ast.expr | None) -> bool:
        """Whether `annotation` is `pd.DataFrame`, possibly optional."""
        match annotation:
            case ast.Attribute(value=ast.Name(id=module), attr="DataFrame"):
                return module in self.pandas_aliases
            case ast.Name(id=name):
                return self.pandas_names.get(name) == "DataFrame"
            case ast.Constant(value=str(source)):
                try:
                    return self._is_frame_annotation(
                        ast.parse(source, mode="eval").body
                    )
                except SyntaxError:
                    return False
            case ast.BinOp(left=left, op=ast.BitOr(), right=ast.Constant(value=None)):
                return self._is_frame_annotation(left)
            case ast.Subscript(
                value=ast.Name(id="Optional") | ast.Attribute(attr="Optional"),
                slice=inner,
            ):
                return self._is_frame_annotation(inner)
        return False

    def _report(
        self,
        frame_name: str | None,
        diag: diagnostic.Diagnostic,
        *,
        attribute: bool = False,
    ) -> None:
        """
        Record a diagnostic about the frame named `frame_name`.

        Frames from an enclosing scope seen inside a function body are quiet:
        the function may run after the frame changed, so their state there
        is uncertain. So is code that never runs, or where the KeyError is
        caught (`attribute` reads raise AttributeError instead).
        """
        if self._widening:
            # Only counted (see _widen_for_loop)
            self.diagnostics.append(diag)
            return
        if (
            frame_name in self._quiet
            or self._unreachable
            or self._conditional
            or (self._caught and not attribute)
        ):
            return
        self.diagnostics.append(diag)

    def _is_known(self, name: str) -> bool:
        """Whether `name` refers to a variable the code binds somewhere."""
        return (
            name in self.definitions
            or name in self._bound
            # `__builtins__`, `__file__`
            or name.startswith("__")
            # A function may run after a name below it is bound
            or (len(self._scopes) > 1 and name in self._module_bound())
        )

    def _is_pandas_call(self, expr: ast.expr) -> bool:
        """Whether `expr` is a call like `pd.read_csv(...)`."""
        return (
            isinstance(expr, ast.Call) and self._pandas_function(expr.func) is not None
        )

    def _pandas_function(self, func: ast.expr) -> tuple[str, str] | None:
        """
        Resolve the function of a call to a pandas function, if it is one.

        Handles `pd.read_csv`, `pd.DataFrame.from_dict`, and names imported
        from pandas (`read_csv`, `DataFrame.from_dict`).

        Returns:
            (label for diagnostics, registry name) or None.
        """
        match func:
            case ast.Attribute(value=ast.Name(id=module), attr=name) if (
                module in self.pandas_aliases
            ):
                return f"{module}.{name}", name
            case ast.Attribute(
                value=ast.Attribute(value=ast.Name(id=module), attr="DataFrame"),
                attr=constructor,
            ) if module in self.pandas_aliases:
                return f"{module}.DataFrame.{constructor}", f"DataFrame.{constructor}"
            case ast.Name(id=local) if local in self.pandas_names:
                return local, self.pandas_names[local]
            case ast.Attribute(value=ast.Name(id=local), attr=constructor) if (
                self.pandas_names.get(local) == "DataFrame"
            ):
                return f"{local}.{constructor}", f"DataFrame.{constructor}"
        return None

    def _aliases(self, name: str) -> list[str]:
        """
        The other names bound to the same frame as `name` (`df2 = df`).

        Aliases share one tracker, so in-place changes through any of them
        (`df2["b"] = 1`, `del df2["a"]`) apply to all.
        """
        tracker = self.dfs.get(name)
        if tracker is None:
            return []
        return [n for n, t in self.dfs.items() if t is tracker and n != name]

    def _with_aliases(self, names: set[str]) -> set[str]:
        """`names` and the aliases of the frames among them."""
        trackers = {id(t) for n in names if (t := self.dfs.get(n)) is not None}
        if not trackers:
            return names
        return names | {n for n, t in self.dfs.items() if id(t) in trackers}

    def _untrack(self, name: str) -> None:
        """Stop tracking a frame changed in place in an unknown way, under every name."""
        for alias in self._aliases(name):
            del self.dfs[alias]
        self.dfs.pop(name, None)

    def _unshare(self, name: str) -> "Tracker[Strict] | Tracker[Relaxed]":
        """
        The tracker of `name`, made its own when `name` is rebound to a new
        frame derived from the old one (`df = df[mask]`), so the aliases
        keep the old frame.
        """
        tracker = self.dfs[name]
        if self._aliases(name):
            tracker = self.dfs[name] = tracker.copy()
        return tracker

    def _mark_named(self, flags: set[str], name: str) -> None:
        """Flag the axis of a frame named in place, under every name."""
        flags.add(name)
        flags.update(self._aliases(name))
        if flags is self._named_index and (tracker := self.dfs.get(name)):
            # Its index names aren't known anymore
            tracker.index = None

    def _name_shared_index(self) -> None:
        """
        Note that an index object gets a name (`df.index.name = "a"`).

        Frames made from each other may share it: `df2 = df * 2`.
        """
        for tracker in self.dfs.values():
            tracker.index = None
        self._named_index.update(self.dfs)

    def _bind_alias(self, target: str, source: str) -> None:
        """Make `target` refer to the same object as `source` (`df2 = df`)."""
        tracker = self.dfs.get(source)
        if tracker is None:
            self.dfs.pop(target, None)
        else:
            self.dfs[target] = tracker
        value = self.definitions.get(source, _MISSING)
        if isinstance(value, FrameValue):
            value = self.definitions[source] = SHARED_FRAME
        if value is _MISSING:
            self.definitions.pop(target, None)
        else:
            self.definitions[target] = value
        for flags in (self._named_index, self._named_columns):
            if source in flags:
                flags.add(target)
            else:
                flags.discard(target)

    def _save_state(self, names: set[str]) -> _State:
        """The trackers, definitions and named-axis flags of `names`."""
        return (
            {name: self.dfs.get(name) for name in names},
            {name: self.definitions.get(name, _MISSING) for name in names},
            names & self._named_index,
            names & self._named_columns,
        )

    def _call_helper(self, call: ast.Call) -> _FrameSchema | None:
        """Defined in `Functions`, which evaluates the helper's body."""
        raise NotImplementedError
