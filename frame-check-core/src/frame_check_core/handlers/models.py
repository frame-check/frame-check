import ast
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Union

from ..diagnostic import IllegalAccess
from ..labels import Label, literal_label


class _Unknown:
    pass


Unknown = _Unknown()  # A value that is either not supported or not provided.


@dataclass(frozen=True, slots=True)
class ColumnLambda:
    """A single-argument lambda, e.g. `lambda x: x["A"] + x["B"]`.

    `columns` are the labels the lambda reads from its argument, in order.
    """

    columns: tuple[Label, ...]


@dataclass(frozen=True, slots=True)
class LoopLabels:
    """The labels a loop variable takes, one per iteration (`for c in ["a", "b"]`).

    It isn't a value: `get_value` resolves the variable to Unknown, so
    handlers never take every label at once for what is one label per
    iteration. The checker uses it for column keys (`df[c]`) only.

    `checked` is whether a read with it must succeed for every label: it is
    False when the loop body may skip or guard the read for some labels
    (`if c in df: ...`, `break`, `try`, ...).
    """

    labels: tuple[Label, ...]
    checked: bool


@dataclass(frozen=True, slots=True, eq=False)
class FrameValue:
    """
    A DataFrame whose columns may not be known, e.g. `pd.read_csv(path)`.

    Like `LoopLabels`, it isn't a value for handlers: `get_value` resolves
    the variable to Unknown. The checker uses it to know that selecting
    columns (`df[["a", "b"]]`) gives a frame with exactly these.

    `shared` is whether another name may hold the same object, which can
    then change through it. There is one instance of each, so that states
    holding both don't merge.
    """

    shared: bool


FRAME = FrameValue(shared=False)
SHARED_FRAME = FrameValue(shared=True)


@dataclass(frozen=True, slots=True)
class Truth:
    """
    A value only known to be true or false, e.g. `"b" in df.columns`.

    Like `LoopLabels`, it isn't a value for handlers: `get_value` resolves
    the variable to Unknown.
    """

    value: bool


class TupleValue(list):
    """
    A tuple, resolved as a list like lists are (handlers take either), but
    told apart where they differ: `df[("a", "b")]` is a single column.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return type(other) is TupleValue and list.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    __hash__ = None  # type: ignore[assignment]


class Pending:
    """
    A definition that holds only if a condition, checked on first use, does.

    The checker wraps values whose validity depends on how the name is used
    in the whole module (e.g. a list that may be changed in place), so the
    module is only scanned when such a value is actually used. `resolve`
    gives the value, or Unknown if the condition doesn't hold.

    `key` identifies the condition: pending values are equal if they have
    the same value and key (e.g. the same list bound to the same name in
    two branches).
    """

    __slots__ = ("_condition", "_resolved", "key", "value")

    def __init__(
        self, value: "Result", key: object, condition: Callable[[], bool]
    ) -> None:
        self.value = value
        self.key = key
        self._condition = condition
        self._resolved: Result | None = None

    def resolve(self) -> "Result":
        if self._resolved is None:
            value = self.value if self._condition() else Unknown
            if isinstance(value, Pending):
                value = value.resolve()
            self._resolved = value
        return self._resolved

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Pending)
            and self.key == other.key
            and self.value == other.value
        )

    __hash__ = None  # type: ignore[assignment]


Result = Union[
    str,
    bool,
    int,
    float,
    dict,
    list,
    ColumnLambda,
    LoopLabels,
    FrameValue,
    Truth,
    Pending,
    "PD",
    "PDMethod",
    "DF",
    "DFMethod",
    _Unknown,
    None,
]

_ASSIGNING_ATTR = "_frame_checker_assigning"

# Keyword set when a call unpacks a mapping we can't resolve (`f(**opts)`)
UNPACKED = "**"

# Resolves an argument expression to a tracked frame, if it is one
FrameResolver = Callable[[ast.expr], "DF | None"]


def is_assigning(node: ast.Subscript) -> bool:
    return getattr(node, _ASSIGNING_ATTR, False)


def set_assigning(node: ast.Subscript) -> None:
    setattr(node, _ASSIGNING_ATTR, True)


def get_value(
    node: ast.AST,
    definitions: dict[str, Result],
    frames: FrameResolver | None = None,
) -> Result:
    # Tracked frames passed as arguments: df.merge(other), pd.DataFrame(df)
    if (
        frames is not None
        and isinstance(node, (ast.Name, ast.Call, ast.Subscript))
        and (frame := frames(node)) is not None
    ):
        return frame

    match node:
        case ast.Constant(value=str(result)):
            return result

        case ast.Constant(value=None):
            return None

        # bool must precede int — bool is a subclass of int
        case ast.Constant(value=bool(result)):
            return result

        case ast.Constant(value=int(result)):
            return result

        case ast.Constant(value=float(result)):
            return result

        # Signed numbers: df.shift(-1)
        case ast.UnaryOp(
            op=ast.USub() | ast.UAdd() as op,
            operand=ast.Constant(value=int() | float() as number),
        ) if not isinstance(number, bool):
            return -number if isinstance(op, ast.USub) else number

        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            if any(isinstance(elt, ast.Starred) for elt in elts):
                # [*names, "A"]: the elements can't be known
                return Unknown
            elements = []
            for elt in elts:
                parsed_elt = get_value(elt, definitions, frames)
                elements.append(parsed_elt)
            if isinstance(node, ast.Tuple):
                return TupleValue(elements)
            return elements

        case ast.Name(id=name):
            # Look up variable value in definitions
            value = definitions.get(name, Unknown)
            if isinstance(value, Pending):
                value = value.resolve()
            if isinstance(value, (LoopLabels, FrameValue, Truth)):
                return Unknown
            return value

        case ast.JoinedStr(values=values):
            return _format_fstring(values, definitions)

        case ast.Dict(keys=keys, values=values):
            result_dict: dict[Any, Result] = {}
            for key_node, value_node in zip(keys, values):
                if key_node is None:
                    # {**other, "A": 1}: it may have any other key
                    result_dict[Unknown] = Unknown
                    continue
                key = get_value(key_node, definitions, frames)
                if isinstance(key, (list, dict)) or isinstance(key_node, ast.UnaryOp):
                    # e.g. a tuple key ("A", "x"): unhashable as resolved, and
                    # not a plain column label anyway. Negative keys aren't
                    # supported labels (reads like df[-1] aren't checked).
                    key = Unknown
                value = get_value(value_node, definitions, frames)
                result_dict[key] = value
            return result_dict

        case ast.ListComp(elt=ast.Dict(keys=keys)) if all(
            isinstance(key, ast.Constant) for key in keys
        ):
            # [{"A": x, "B": 0} for x in xs]: rows, all with the same keys
            return [
                dict.fromkeys((get_value(k, definitions) for k in keys if k), Unknown)
            ]

        case ast.Lambda(args=ast.arguments(args=[ast.arg(arg=param)]), body=body) if (
            not node.args.posonlyargs
            and not node.args.kwonlyargs
            and node.args.vararg is None
            and node.args.kwarg is None
        ):
            return ColumnLambda(columns=_lambda_columns(body, param))

        case _:
            return Unknown


# f-string conversions: !s, !r, !a
_CONVERSIONS: dict[int, Callable[[object], str]] = {
    ord("s"): str,
    ord("r"): repr,
    ord("a"): ascii,
}


def _format_fstring(values: list[ast.expr], definitions: dict[str, Result]) -> Result:
    """
    The value of an f-string whose parts all resolve, e.g. `f"c_{i}"` with
    `i = 1` gives "c_1".

    Only strings and integers are formatted (as `format()` would), with an
    optional conversion and a format spec that resolves too. Anything else
    (an unresolved name, a call, an expression) gives Unknown.
    """
    parts = []
    for part in values:
        match part:
            case ast.Constant(value=str(text)):
                parts.append(text)
            case ast.FormattedValue(
                value=expr, conversion=conversion, format_spec=spec
            ):
                value = get_value(expr, definitions)
                if type(value) is not str and type(value) is not int:
                    return Unknown
                if conversion != -1:
                    if conversion not in _CONVERSIONS:
                        return Unknown
                    value = _CONVERSIONS[conversion](value)
                format_spec = "" if spec is None else get_value(spec, definitions)
                if not isinstance(format_spec, str):
                    return Unknown
                try:
                    parts.append(format(value, format_spec))
                except ValueError:
                    return Unknown
            case _:
                return Unknown
    return "".join(parts)


def _lambda_columns(body: ast.expr, param: str) -> tuple[Label, ...]:
    """
    Collect the column labels read as `param["col"]` inside a lambda body.

    Not those that may not be read, like `d["b"]` in `d["b"] if "b" in d
    else 0`, nor in nested scopes, where `param` may be another variable.
    """
    columns: list[Label] = []
    pending: list[ast.AST] = [body]
    while pending:
        child = pending.pop()
        match child:
            case ast.IfExp(test=test):
                pending.append(test)
                continue
            case ast.BoolOp(values=[first, *_]):
                pending.append(first)
                continue
            case (
                ast.Lambda()
                | ast.ListComp()
                | ast.SetComp()
                | ast.DictComp()
                | ast.GeneratorExp()
            ):
                continue
            case ast.Subscript(value=ast.Name(id=name), slice=key) if (
                name == param
                and (column := literal_label(key)) is not None
                and column not in columns
            ):
                columns.append(column)
        pending.extend(reversed(list(ast.iter_child_nodes(child))))
    return tuple(columns)


def get_result(
    node: ast.AST,
    definitions: dict[str, Result],
    frames: FrameResolver | None = None,
) -> Result:
    return get_value(node, definitions, frames)


def parse_args(
    args: list[ast.expr],
    keywords: list[ast.keyword],
    definitions: dict[str, Result],
    frames: FrameResolver | None = None,
) -> tuple[list[Result], dict[str, Result]]:
    argsv: list[Result] = []
    keywordsv: dict[str, Result] = {}
    for arg in args:
        if isinstance(arg, ast.Starred):
            # f(*args): what follows isn't at a known position
            keywordsv[UNPACKED] = Unknown
            break
        argsv.append(get_result(arg, definitions, frames))
    for kw in keywords:
        value = get_result(kw.value, definitions, frames)
        if kw.arg is not None:
            keywordsv[kw.arg] = value
        elif isinstance(value, dict) and all(isinstance(k, str) for k in value):
            # f(**{"a": 1}): a literal mapping unpacks to keywords
            keywordsv.update(value)
        else:
            keywordsv[UNPACKED] = Unknown
    return argsv, keywordsv


def idx_or_key(
    args: list[Result],
    keywords: dict[str, Result],
    idx: int | None = None,
    key: str | None = None,
) -> Result:
    if idx is not None and len(args) > idx:
        return args[idx]
    if key is not None and key in keywords:
        return keywords[key]
    return Unknown


def option(
    args: list[Result],
    keywords: dict[str, Result],
    key: str,
    default: Result,
    idx: int | None = None,
) -> Result:
    """
    The value of an optional argument: `default` if it isn't given, Unknown
    if it can't be resolved or may be in a `**mapping`.
    """
    if idx is not None and len(args) > idx:
        return args[idx]
    if key in keywords:
        return keywords[key]
    return Unknown if UNPACKED in keywords else default


PDFuncResult = tuple[set[Label] | None, IllegalAccess | None]
PDFunc = Callable[[list[Result], dict[str, Result]], PDFuncResult]
PDMethodResult = tuple["DF | None", IllegalAccess | None]


class PD:
    func_registry: ClassVar[dict[str, PDFunc]] = {}

    @classmethod
    def get_method(cls, method_name: str) -> "PDMethod | None":
        if method_name in cls.func_registry:
            return PDMethod(cls.func_registry[method_name])
        return None

    @classmethod
    def register(cls, name: str):
        def decorator(func: PDFunc):
            cls.func_registry[name] = func
            return func

        return decorator


class PDMethod:
    def __init__(self, func: PDFunc):
        self.func = func

    def __call__(
        self,
        args: list[ast.expr],
        keywords: list[ast.keyword],
        definitions: dict[str, Result] | None = None,
        frames: FrameResolver | None = None,
    ) -> PDMethodResult:
        """
        Returns a tuple with two elements:
        - The first element is the created dataframe, if any.
        - The second element is an `IllegalAccess` instance representing an error if the method call is illegal, or `None` if there is no error.
        """
        # If definitions is not provided, fall back to empty dict (for backward compatibility)
        if definitions is None:
            definitions = {}
        argsv, keywordsv = parse_args(args, keywords, definitions, frames)
        returned, error = self.func(argsv, keywordsv)
        return DF(returned) if returned is not None else None, error


# (updated, returned, error); updated is None when the call changes the frame
# in place in a way that can't be determined statically
DFFuncResult = tuple[set[Label] | None, set[Label] | None, IllegalAccess | None]
DFFunc = Callable[[set[Label], list[Result], dict[str, Result]], DFFuncResult]
DFMethodResult = tuple["DF | None", "DF | None", IllegalAccess | None]


# The methods with an `inplace` argument
_INPLACE_METHODS = frozenset(
    {
        *("bfill", "clip", "drop", "drop_duplicates", "dropna", "eval", "ffill"),
        *("fillna", "interpolate", "mask", "query", "rename", "replace"),
        *("reset_index", "set_index", "sort_index", "sort_values", "where"),
    }
)


def call_with_inplace(
    name: str,
    func: DFFunc,
    columns: set[Label],
    args: list[Result],
    keywords: dict[str, Result],
) -> DFFuncResult:
    """
    Run the handler `func` of the method `name`.

    Handlers only know `inplace` as true or false. If it isn't known, the
    frame may have the columns it had or the new ones, and the result is
    that of a call returning a frame.
    """
    if (
        name not in _INPLACE_METHODS
        or option(args, keywords, "inplace", False) is not Unknown
    ):
        return func(set(columns), args, keywords)
    _, returned, error = func(set(columns), args, {**keywords, "inplace": False})
    updated, _, _ = func(set(columns), args, {**keywords, "inplace": True})
    return None if updated is None else updated | columns, returned, error


class DF:
    """This represents a state of a DataFrame. It should be considered immutable."""

    func_registry: ClassVar[dict[str, DFFunc]] = {}

    def __init__(self, columns: Iterable[Label], label: str | None = None):
        self.columns: set[Label] = set(columns)
        # How the frame is referred to in diagnostics, e.g. 'df'
        self.label = label

    def get_method(self, method_name: str) -> "DFMethod | None":
        if method_name in self.func_registry:
            return DFMethod(self, self.func_registry[method_name], method_name)
        return None

    @classmethod
    def register(cls, name: str):
        def decorator(func: DFFunc):
            cls.func_registry[name] = func
            return func

        return decorator


class DFMethod:
    def __init__(self, df: DF, func: DFFunc, name: str):
        self.df = df
        self.func = func
        self.name = name

    def __call__(
        self,
        args: list[ast.expr],
        keywords: list[ast.keyword],
        definitions: dict[str, Result] | None = None,
        frames: FrameResolver | None = None,
    ) -> DFMethodResult:
        """
        Returns a tuple with three elements:
        - The first element is the updated dataframe.
        - The second element is the returned dataframe, if any.
        - The third element is an `IllegalAccess` instance representing an error if the method call is illegal, or `None` if there is no error.
        """
        if definitions is None:
            definitions = {}
        argsv, keywordsv = parse_args(args, keywords, definitions, frames)
        updated, returned, error = call_with_inplace(
            self.name, self.func, self.df.columns, argsv, keywordsv
        )
        return (
            DF(updated) if updated is not None else None,
            DF(returned) if returned is not None else None,
            error,
        )
