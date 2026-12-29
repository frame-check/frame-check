"""Decide conditions from the tracked columns and known values."""

import ast
import operator
from collections.abc import Callable
from typing import Any

from frame_check_core.analysis.evaluation import Evaluation
from frame_check_core.analysis.syntax import _root_name
from frame_check_core.attributes import may_be_column
from frame_check_core.handlers.models import (
    LoopLabels,
    Pending,
    Truth,
    Unknown,
    get_result,
)
from frame_check_core.labels import Label, is_label

# Calls giving the columns passed to them or they are called on
_COLUMN_COPIES = frozenset({"list", "set", "tuple", "sorted", "frozenset"})
_COLUMN_METHODS = frozenset({"tolist", "to_list", "keys", "copy"})

_COMPARISONS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

# Types a DataFrame isn't an instance of, for `isinstance(x, dict)`
_OTHER_TYPES = frozenset(
    {
        *("dict", "list", "tuple", "set", "frozenset", "str", "bytes", "int"),
        *("float", "bool", "Series", "Index", "ndarray", "Path"),
    }
)

# Types of the values a name may be known to hold
_SCALARS = (str, int, float, bool, type(None))


class Conditions(Evaluation):
    """
    Decide conditions from the tracked columns and known values.

    The tracked columns include every column a frame may have, so a label
    outside them certainly isn't a column: `"b" in df.columns` is false, and
    code that only runs if it's true never runs. The opposite is never
    certain, as a tracked column may be missing.
    """

    def _truth(self, expr: ast.expr) -> bool | None:
        """Whether `expr` is certainly true or false, or None if unknown."""
        match expr:
            case ast.Constant(value=value):
                return bool(value)
            case ast.Name(id=name):
                return self._name_truth(name)
            case ast.NamedExpr(value=value):
                return self._truth(value)
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                value = self._truth(operand)
                return None if value is None else not value
            case ast.BoolOp(op=op, values=values):
                # The value that decides the result on its own
                decisive = isinstance(op, ast.Or)
                results = [self._truth(value) for value in values]
                if decisive in results:
                    return decisive
                return None if None in results else not decisive
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                return self._comparison_truth(left, op, right)
            case ast.Attribute(value=inner, attr="empty"):
                # Without columns there is no data
                columns = self._certain_columns(inner)
                return True if columns is not None and not columns else None
            case ast.Call(func=ast.Name(id="bool"), args=[value], keywords=[]):
                return self._truth(value)
            case ast.Call(func=ast.Name(id="isinstance"), args=[value, types]):
                return self._isinstance_truth(value, types)
            case ast.Call(func=ast.Name(id="hasattr"), args=[value, attribute]):
                columns = self._certain_columns(value)
                label = get_result(attribute, self.definitions)
                if columns is None or not isinstance(label, str):
                    return None
                if may_be_column(label) and label not in columns:
                    return False
                return None
            case ast.Call(
                func=ast.Name(id="all" | "any" as function),
                args=[
                    ast.GeneratorExp(
                        elt=ast.Compare(ops=[ast.In() | ast.NotIn()]) as test,
                        generators=[generator],
                    )
                ],
            ) if not generator.ifs:
                each = self._each_truth(test, generator)
                if each is None:
                    return None
                decisive = function == "any"
                if decisive in each:
                    return decisive
                return None if None in each else not decisive
            case ast.Call(
                func=ast.Attribute(value=labels, attr="issubset"), args=[container]
            ):
                return self._subset_truth(labels, container)
            case ast.Call(
                func=ast.Attribute(value=container, attr="issuperset"), args=[labels]
            ):
                return self._subset_truth(labels, container)
            case (
                ast.ListComp(generators=[generator])
                | ast.SetComp(generators=[generator])
            ) if len(generator.ifs) == 1:
                # [c for c in REQUIRED if c not in df.columns]: not empty if
                # any is certainly missing
                each = self._each_truth(generator.ifs[0], generator)
                if each is None:
                    return None
                if True in each:
                    return True
                return None if None in each else False
            case ast.BinOp(left=left, op=ast.Sub(), right=right):
                # set(REQUIRED) - set(df.columns)
                subset = self._subset_truth(left, right)
                return True if subset is False else None
            case ast.Call(
                func=ast.Attribute(value=left, attr="difference"), args=[right]
            ):
                subset = self._subset_truth(left, right)
                return True if subset is False else None
            case ast.Call(func=ast.Name(id=name), args=[value], keywords=[]) if (
                name in _COLUMN_COPIES or name == "len"
            ):
                return self._truth(value)
        return None

    def _name_truth(self, name: str) -> bool | None:
        value = self.definitions.get(name, Unknown)
        if isinstance(value, Pending):
            value = value.resolve()
        if isinstance(value, Truth):
            return value.value
        if isinstance(value, _SCALARS):
            return bool(value)
        return None

    def _known_scalar(self, expr: ast.expr) -> tuple[Any] | None:
        """The value of `expr`, in a tuple, if it's a known scalar."""
        value = get_result(expr, self.definitions)
        if isinstance(value, _SCALARS):
            return (value,)
        return None

    def _certain_columns(self, expr: ast.expr) -> set[Label] | None:
        """
        Every column the frame `expr` may have, or None if they aren't known.

        Not for a frame of an enclosing scope, which may get other columns
        before the function runs.
        """
        if not isinstance(expr, (ast.Name, ast.Call, ast.Subscript, ast.NamedExpr)):
            return None
        if isinstance(expr, ast.Name):
            tracker = self.dfs.get(expr.id)
            if tracker is None or expr.id in self._quiet:
                return None
            return set(tracker.columns)
        if not self._is_frame_root(_root_name(expr)) or any(
            isinstance(child, ast.Name) and child.id in self._quiet
            for child in ast.walk(expr)
        ):
            return None
        frame = self._eval_frame(expr)
        return None if frame is None else frame[1]

    def _container_columns(self, expr: ast.expr) -> set[Label] | None:
        """The columns in `df`, `df.columns`, `list(df)`, `set(df.columns)`, ..."""
        while True:
            match expr:
                case ast.Attribute(value=inner, attr="columns"):
                    return self._certain_columns(inner)
                case ast.Attribute(value=inner, attr="values"):
                    expr = inner
                    if not isinstance(expr, ast.Attribute):
                        return None
                case ast.Call(func=ast.Name(id=name), args=[inner], keywords=[]) if (
                    name in _COLUMN_COPIES
                ):
                    expr = inner
                case ast.Call(
                    func=ast.Attribute(value=inner, attr=method), args=[], keywords=[]
                ) if method in _COLUMN_METHODS:
                    expr = inner
                case _:
                    return self._certain_columns(expr)

    def _labels_of(self, expr: ast.expr) -> list[Label] | None:
        """The labels a key may take: one, or those of a loop variable."""
        if (loop := self._loop_labels_of(expr)) is not None:
            return list(loop.labels)
        value = get_result(expr, self.definitions)
        return [value] if is_label(value) else None

    def _comparison_truth(
        self, left: ast.expr, op: ast.cmpop, right: ast.expr
    ) -> bool | None:
        match op:
            case ast.In() | ast.NotIn():
                found = self._membership_truth(left, right)
                if found is None:
                    return None
                return found is isinstance(op, ast.In)
            case ast.Is() | ast.IsNot():
                same = self._identity_truth(left, right)
                if same is None:
                    return None
                return same is isinstance(op, ast.Is)
        match left, right:
            case (
                ast.Call(func=ast.Name(id="len"), args=[value]),
                ast.Constant(value=0),
            ) if isinstance(op, (ast.Eq, ast.NotEq, ast.Gt)):
                truth = self._truth(value)
                if truth is None:
                    return None
                return truth is not isinstance(op, ast.Eq)
        lhs, rhs = self._known_scalar(left), self._known_scalar(right)
        if lhs is None or rhs is None or type(op) not in _COMPARISONS:
            return None
        try:
            return bool(_COMPARISONS[type(op)](lhs[0], rhs[0]))
        except TypeError:
            return None

    def _membership_truth(self, item: ast.expr, container: ast.expr) -> bool | None:
        columns = self._container_columns(container)
        if columns is not None:
            labels = self._labels_of(item)
            if labels is None or not columns.isdisjoint(labels):
                return None
            return False
        # kind in ("a", "b")
        value = self._known_scalar(item)
        if value is None or not isinstance(container, (ast.List, ast.Tuple, ast.Set)):
            return None
        elements = [self._known_scalar(element) for element in container.elts]
        if value in elements:
            return True
        return None if None in elements else False

    def _identity_truth(self, left: ast.expr, right: ast.expr) -> bool | None:
        if not (isinstance(right, ast.Constant) and right.value is None):
            return None
        if isinstance(left, ast.Name) and left.id in self.dfs:
            return False if left.id not in self._quiet else None
        value = self._known_scalar(left)
        return None if value is None else value[0] is None

    def _isinstance_truth(self, value: ast.expr, types: ast.expr) -> bool | None:
        if self._certain_columns(value) is None:
            return None
        names = [
            element.attr
            if isinstance(element, ast.Attribute)
            else getattr(element, "id", None)
            for element in (types.elts if isinstance(types, ast.Tuple) else [types])
        ]
        if "DataFrame" in names:
            return True
        return False if all(name in _OTHER_TYPES for name in names) else None

    def _each_truth(
        self, test: ast.expr, generator: ast.comprehension
    ) -> list[bool | None] | None:
        """The results of `test`, a membership test, for each item of a loop."""
        loop = self._loop_target(generator.iter, generator.target)
        if loop is None:
            return None
        name, labels = loop
        saved = self.definitions
        try:
            results = []
            for label in labels:
                self.definitions = {**saved, name: label}
                results.append(self._truth(test))
            return results
        finally:
            self.definitions = saved

    def _subset_truth(self, labels: ast.expr, container: ast.expr) -> bool | None:
        """Whether every one of `labels` is in the columns of `container`."""
        columns = self._container_columns(container)
        if columns is None:
            return None
        while (
            isinstance(labels, ast.Call)
            and isinstance(labels.func, ast.Name)
            and labels.func.id in _COLUMN_COPIES
            and len(labels.args) == 1
        ):
            labels = labels.args[0]
        required = self._collection_labels(labels, mapping=False)
        if required is None or columns.issuperset(required):
            return None
        return False
