"""Resolve names and expressions to the column labels they hold."""

import ast

from frame_check_core.analysis.name_uses import (
    _mentions,
    _reads_every_label,
    _references_any,
)
from frame_check_core.analysis.state import State
from frame_check_core.handlers.models import LoopLabels, get_result
from frame_check_core.labels import Label, is_label


class ConstantLabels(State):
    """Resolve names and expressions to the column labels they hold."""

    def _comprehension_labels(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        local_names: set[str],
    ) -> dict[str, LoopLabels]:
        """
        The comprehension targets taking known labels, whose reads are checked
        for each (`[df[c] for c in ["a", "b"]]`).

        Only when every element is computed (not in a generator expression,
        which may be consumed partly, as in `any(...)`), and conditions and
        nested iterables don't depend on the targets (see
        `_reads_every_label`). Comprehensions can't assign columns, so
        unchecked targets are left unknown.
        """
        if isinstance(node, ast.GeneratorExp):
            return {}
        labels: dict[str, LoopLabels] = {}
        for generator in node.generators:
            if _references_any(generator.iter, local_names):
                continue
            loop = self._loop_target(generator.iter, generator.target)
            if loop is not None:
                labels[loop[0]] = LoopLabels(tuple(loop[1]), checked=True)
        if not labels:
            return {}
        parts: list[ast.expr] = (
            [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        )
        conditions = [
            expr
            for generator in node.generators
            for expr in (*generator.ifs, generator.iter)
        ]
        if not _reads_every_label(parts, set(labels), self.dfs) or any(
            _mentions(expr, set(labels), self.dfs) for expr in conditions
        ):
            return {}
        return labels

    def _element_labels(self, elts: list[ast.expr]) -> list[Label] | None:
        """The labels of literal (or named) elements, e.g. `["a", B]`."""
        labels = []
        for elt in elts:
            value = get_result(elt, self.definitions)
            if not is_label(value):
                return None
            labels.append(value)
        return labels

    def _collection_labels(
        self, expr: ast.expr, *, mapping: bool
    ) -> list[Label] | None:
        """
        The labels held by a literal or named collection of labels (a dict's
        keys), e.g. `["a", "b"]`, `{"a", "b"}`, `cols`, or a dict only if
        `mapping`.

        Lists that may change in place have no definition (see
        `_assign_name`); neither must dicts, whose definitions are kept.
        """
        match expr:
            case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
                if mapping:
                    return None
                return self._element_labels(elts)
            case ast.Dict(keys=keys):
                if any(key is None for key in keys):
                    # {**other}
                    return None
                return self._element_labels([key for key in keys if key is not None])
            case ast.Name(id=name):
                value = self._definition(name)
                if isinstance(value, list) and not mapping:
                    elements = value
                elif isinstance(value, dict) and not self._escaped(
                    name, self._scope_of(name)
                ):
                    elements = list(value)
                else:
                    return None
                if all(is_label(e) for e in elements):
                    return elements
        return None

    def _loop_target(
        self, iterable: ast.expr, target: ast.expr
    ) -> tuple[str, list[Label]] | None:
        """
        The name a loop binds to each label of a known collection, and the labels.

        `for c in ["a", "b"]`, `for c in cols`, `for c in {"a": 1}` (and
        `.keys()`), `for c, v in mapping.items()`, `for i, c in
        enumerate(cols)`.
        """
        match iterable, target:
            case (
                ast.Call(
                    func=ast.Attribute(value=source, attr="items"), args=[], keywords=[]
                ),
                ast.Tuple(elts=[ast.Name(id=name), _]),
            ):
                labels = self._collection_labels(source, mapping=True)
            case (
                ast.Call(
                    func=ast.Attribute(value=source, attr="keys"), args=[], keywords=[]
                ),
                ast.Name(id=name),
            ):
                labels = self._collection_labels(source, mapping=True)
            case (
                ast.Call(func=ast.Name(id="enumerate"), args=[source], keywords=[]),
                ast.Tuple(elts=[_, ast.Name(id=name)]),
            ):
                labels = self._collection_labels(source, mapping=False)
                if labels is None:
                    labels = self._collection_labels(source, mapping=True)
                if labels is not None and (
                    (uses := self._name_uses(self._scope_of("enumerate"))) is None
                    or uses.bindings["enumerate"] != 0
                ):
                    # Not the builtin
                    return None
            case source, ast.Name(id=name):
                labels = self._collection_labels(source, mapping=False)
                if labels is None:
                    labels = self._collection_labels(source, mapping=True)
            case _:
                return None
        if labels is None:
            return None
        return name, labels

    def _loop_labels_of(self, key: ast.expr) -> LoopLabels | None:
        """The labels of a loop variable taking known labels (see visit_For)."""
        if isinstance(key, ast.Name):
            value = self._definition(key.id)
            if isinstance(value, LoopLabels):
                return value
        return None

    def _key_labels(self, key: ast.expr) -> list[Label] | None:
        """
        The labels a non-literal single-column key stands for.

        That is an f-string whose parts are known (`f"c_{i}"`), a name
        holding a label (`c = "a"`), or a loop variable taking known labels
        (`for c in ["a", "b"]`), each of which is read by some iteration,
        unless the loop may skip the read for some (see `LoopLabels`).
        """
        match key:
            case ast.JoinedStr():
                value = get_result(key, self.definitions)
            case ast.Name(id=name):
                value = self._definition(name)
            case _:
                return None
        if is_label(value):
            return [value]
        if isinstance(value, LoopLabels) and value.checked:
            return list(value.labels)
        return None

    def _named_list(self, key: ast.expr) -> list[Label] | None:
        """
        The labels of a name holding a list of labels (`cols = ["a", "b"]`),
        used as a key selecting columns (`df[cols]`).

        Not tuples (resolved as `TupleValue`): a tuple is a single key
        (`df[("a", "b")]` is the column `("a", "b")`). A list that may be
        changed in place has no definition (see `_assign_name`).
        """
        if not isinstance(key, ast.Name):
            return None
        value = self._definition(key.id)
        if type(value) is list and all(is_label(v) for v in value):
            return value
        return None
