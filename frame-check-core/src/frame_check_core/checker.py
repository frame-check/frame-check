"""
AST-based checker for validating DataFrame column operations.

This module provides the core `Checker` class that walks Python AST nodes
and validates DataFrame column accesses and assignments. It detects:

- DataFrame creation via pandas functions (e.g., `pd.read_csv()`, `pd.DataFrame()`)
- References to non-existent columns in read operations (e.g., `print(df['X'])`)
- References to non-existent columns in assignments (e.g., `df['C'] = df['X']`)
- References to undeclared DataFrames

The checker uses a `Tracker` to maintain the known state of each DataFrame's
columns and validates operations against this state.

Example:
    >>> import ast
    >>> from frame_check_core.checker import Checker, format_diagnostic
    >>>
    >>> code = '''
    ... import pandas as pd
    ... df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    ... df['C'] = df['A'] + df['B']
    ... '''
    >>>
    >>> checker = Checker()
    >>> checker.visit(ast.parse(code))
    >>> for diag in checker.diagnostics:
    ...     print(format_diagnostic(diag, "example.py"))
"""

import ast
from functools import cache, partial
from pathlib import Path
from typing import Self

from frame_check_core import diagnostic
from frame_check_core.analysis.dynamic_attributes import _dynamic_attributes
from frame_check_core.analysis.escapes import indirect_writes, scan_module
from frame_check_core.analysis.reads import Reads
from frame_check_core.analysis.syntax import (
    _binding_counts,
    _collect_bound_names,
    _root_name,
)

# Ensure pandas and dataframe handlers are registered
from frame_check_core.handlers import pandas as _pandas  # noqa: F401
from frame_check_core.source import read_source
from frame_check_core.suppression import remove_ignored
from frame_check_core.util.deep_stack import with_deep_stack


def format_diagnostic(
    diag: diagnostic.Diagnostic,
    file_path: Path | str = "<unknown>",
) -> str:
    """
    Format a diagnostic with file location prefix.

    Produces output in the standard compiler diagnostic format:
    `file:line:col: message`

    Args:
        diag: The diagnostic to format.
        file_path: Path to the source file (for display purposes).

    Returns:
        A formatted string with location prefix and diagnostic message.

    Example:
        >>> diag = ...  # Diagnostic at line 10, column 4
        >>> format_diagnostic(diag, "my_script.py")
        "my_script.py:10:4: Column 'X' does not exist..."
    """
    loc = diag.region.start
    return f"{file_path}:{loc.row}:{loc.col}: {diag.message}"


class Checker(Reads):
    """
    AST visitor that validates DataFrame column operations.

    Walks the AST and checks that all column references point to columns
    that exist (or will exist) on their respective DataFrames. Collects
    diagnostics for any invalid operations found.

    Attributes:
        diagnostics: List of diagnostics collected during AST traversal.
        dfs: Mapping of DataFrame variable names to their column trackers.
        pandas_aliases: Set of aliases used for pandas (e.g., {'pd', 'pandas'}).
        definitions: Mapping of variable names to their resolved values.

    Example:
        >>> import ast
        >>> checker = Checker()
        >>> checker.visit(ast.parse("import pandas as pd\\ndf = pd.DataFrame({'A': [1]})"))
        >>> 'df' in checker.dfs
        True
    """

    @classmethod
    def check(cls, code: str | Path | ast.Module) -> Self:
        """
        Check the given code for DataFrame column access issues.

        This is the main entry point for the Checker. Parses the provided
        code, analyzes it for potential column access errors in pandas
        DataFrames, and generates diagnostics.

        Diagnostics on lines with a `# frame-check: ignore` comment are left
        out, except for a module object, which has no comments.

        Args:
            code: The code to check. Can be a string of Python code,
                a file path to a Python file or a AST module object.

        Returns:
            An instance of Checker with the analysis completed and
            diagnostics generated.

        Example:
            >>> checker = Checker.check("import pandas as pd\\ndf = pd.DataFrame({'A': [1]})")
            >>> len(checker.dfs)
            1
        """
        try:
            return cls._check(code)
        except RecursionError:
            # Rare enough not to pay for a thread every time
            return with_deep_stack(partial(cls._check, code))

    @classmethod
    def _check(cls, code: str | Path | ast.Module) -> Self:
        checker = cls()
        if isinstance(code, ast.Module):
            checker.visit(code)
            return checker
        if isinstance(code, Path):
            source = read_source(code)
            tree = ast.parse(source, filename=str(code))
        else:
            source = code
            tree = ast.parse(source)
        checker.visit(tree)
        checker.diagnostics = remove_ignored(checker.diagnostics, source)
        return checker

    def visit_Module(self, node: ast.Module) -> None:
        """
        Visit a module, whose top-level definitions always run. Defer the
        attribute scan until an ambiguous attribute needs checking. Its scope is the outermost
        (see `_name_uses`).
        """
        self._direct = {id(stmt) for stmt in node.body}
        self._module = node
        self._module_name_sets = None
        self._dynamic_attributes = cache(partial(_dynamic_attributes, node))
        scan = self._module_scan = cache(partial(scan_module, node))
        self._indirect_writes = cache(lambda: indirect_writes(scan()))
        self._module_bound = cache(lambda: _binding_counts(node)[0].keys())
        self._scopes, self._uses = [(node, None)], {}
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """
        A class rebinds its name; its methods aren't inferred.

        Names assigned in its body are its attributes: outside, they keep
        what they held.
        """
        self._rebind(node.name)
        attributes: set[str] = set()
        declared: set[str] = set()
        _collect_bound_names(node.body, attributes, declared)
        names = self._with_aliases(attributes - declared)
        before = self._save_state(names)
        self.generic_visit(node)
        self._load_state(names, before)

    def visit_arg(self, node: ast.arg) -> None:
        """Record function and lambda parameters as bound names."""
        self._bound.add(node.arg)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        """
        Track pandas imports.

        Detects `import pandas` or `import pandas as pd` style imports
        and records the alias used to reference pandas.

        Args:
            node: The import AST node.
        """
        for alias in node.names:
            name = alias.asname or alias.name.partition(".")[0]
            is_pandas = alias.name == "pandas" or (
                alias.asname is None and alias.name.startswith("pandas.")
            )
            if not (is_pandas and name in self.pandas_aliases):
                self._rebind(name)
            if is_pandas:
                # import pandas or import pandas as pd
                self.pandas_aliases.add(name)
            self._imported[name] = alias.name
        self._note_earlier_writes()
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """
        Track pandas imports from 'from' statements.

        Records names imported with `from pandas import DataFrame, read_csv`
        so calls like `DataFrame(...)` are handled like `pd.DataFrame(...)`.

        Args:
            node: The import-from AST node.
        """
        for alias in node.names:
            local_name = alias.asname or alias.name
            self._rebind(local_name)
            self._imported[local_name] = node.module or "."
            if node.module == "pandas" and alias.name != "*":
                self.pandas_names[local_name] = alias.name
        self._note_earlier_writes()
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        """
        Check DataFrame method calls in any expression position.

        Calls not already handled as a statement or assignment, such as
        `return df.drop(columns="X")` or `print(df.sort_values("X"))`, are
        evaluated so errors in their arguments are reported. Columns they
        may add in place are added.

        Args:
            node: The call AST node.
        """
        self._visit_call(node)
        self._apply_nested_inplace(node)
        self._escape_arguments(node)

    def _visit_call(self, node: ast.Call) -> None:
        """Check a call and its arguments; see `visit_Call`."""
        if self._helpers and (
            isinstance(node.func, ast.Name)
            and node.func.id in self._helpers
            or isinstance(node.func, ast.Attribute)
            and node.func.attr == "pipe"
        ):
            # Python evaluates the receiver and arguments before the body
            # can mutate any frame referenced by those expressions.
            self.generic_visit(node)
            self._call_helper(node)
            return
        # A scalar selection on a named frame produces a Series. Visiting
        # its children checks the label. An enclosing chain can still ask
        # _eval_grouped for the result of e.g. value_counts().
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Name)
            and isinstance(node.func.value.slice, ast.Constant)
        ):
            self.generic_visit(node)
            return
        if (
            isinstance(node.func, ast.Attribute)
            and id(node) not in self._evaluated_calls
            and self._is_frame_root(_root_name(node))
        ):
            # Only chains rooted at a tracked frame or pandas can produce a
            # frame; skipping the rest is cheap (np.where(...), s.str.lower())
            self._eval_frame(node)
        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        """
        Handle standalone expression statements.

        Applies in-place DataFrame method calls such as
        `df.insert(0, "A", values)` or `df.rename(columns=..., inplace=True)`.

        Args:
            node: The expression statement AST node.
        """
        if (name := self._inplace_index_naming(node.value)) is not None:
            self._mark_named(self._named_index, name)
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Attribute)
            ):
                # df.index.set_names("a", inplace=True)
                self._name_shared_index()
        self._try_dataframe_method(node.value, target=None)
        self._apply_inplace_axis_rename(node.value)
        self.generic_visit(node)
        if isinstance(node.value, ast.Call):
            self._forget_changed(node.value)


if __name__ == "__main__":
    file_path = "example.py"
    py = """
import pandas as pd

df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
df['C'] = df['A'] + df['B']
df['D'] = df['X']  # Error: X doesn't exist
df['E'] = df['A']
print(df['Y'])  # Error: Y doesn't exist
    """

    checker = Checker.check(py)
    for diag in checker.diagnostics:
        print(format_diagnostic(diag, file_path))
