from typing import Literal, overload

from .labels import Label

Strict = Literal["strict"]
Relaxed = Literal["relaxed"]


class Tracker[M: Strict | Relaxed]:
    """
    Tracks column dependencies in a DataFrame-like structure.

    In 'strict' mode: All column dependencies must exist, returns Diagnostic on errors.
    In 'relaxed' mode: Missing dependencies are auto-created, never returns errors.
    """

    __slots__ = ("_is_strict", "_order", "columns", "id_", "index", "maybe", "mode")

    def __init__(self, id_: str, mode: M = "strict") -> None:  # type: ignore[assignment]
        self.id_ = id_
        self.columns: dict[Label, set[Label]] = {}
        # Those of `columns` that the frame may not have, e.g. added in one
        # branch of an `if`
        self.maybe: set[Label] = set()
        # The names of the index levels (None for an unnamed level), when
        # known exactly, e.g. ("a",) after set_index("a"); None if not known
        self.index: tuple[Label | None, ...] | None = None
        # Dict iteration order is incidental: handlers often supply sets.
        self._order: tuple[Label, ...] | None = None
        self.mode = mode
        self._is_strict = mode == "strict"

    @property
    def order(self) -> tuple[Label, ...] | None:
        """Materialize surviving labels only when order is requested.

        Removing keys preserves relative order. Additions and arbitrary
        replacements invalidate the snapshot, so only deletions can have
        changed its length while it remains known.
        """
        if self._order is not None and len(self.columns) != len(self._order):
            self._order = tuple(key for key in self._order if key in self.columns)
        return self._order

    @order.setter
    def order(self, value: tuple[Label, ...] | None) -> None:
        self._order = value

    def drop_known(self, labels: set[Label]) -> None:
        """Remove validated labels without rebuilding unaffected columns."""
        for label in labels:
            del self.columns[label]
        self.maybe -= labels

    @overload
    def try_get(
        self: "Tracker[Relaxed]",
        column: Label,
    ) -> None: ...

    @overload
    def try_get(
        self: "Tracker[Strict]",
        column: Label,
    ) -> Label | None: ...

    def try_get(self, column: Label) -> Label | None:
        """
        Access a column (read operation).

        Args:
            column: The column name to access

        Returns:
            None on success (or in relaxed mode)
            Name of the column if it doesn't exist in strict mode
        """
        columns = self.columns

        if column in columns:
            return None

        if self._is_strict:
            return column

        # Relaxed mode: auto-create the column
        self.order = None
        columns[column] = set()
        return None

    @overload
    def try_add(
        self: "Tracker[Relaxed]",
        column: Label,
        *,
        depends_on: Label | list[Label] | None = None,
    ) -> None: ...

    @overload
    def try_add(
        self: "Tracker[Strict]",
        column: Label,
        *,
        depends_on: None = None,
    ) -> None: ...

    @overload
    def try_add(
        self: "Tracker[Strict]",
        column: Label,
        *,
        depends_on: Label | list[Label],
    ) -> list[Label] | None: ...

    def try_add(
        self, column: Label, *, depends_on: Label | list[Label] | None = None
    ) -> list[Label] | None:
        """
        Add a column to the tracker (write operation), optionally with dependencies.

        In 'strict' mode:
            - If any dependency does not exist, returns a Diagnostic describing the missing dependency.
            - Otherwise, adds the column and its dependencies.

        In 'relaxed' mode:
            - Any missing dependencies are automatically created as independent columns.
            - Always returns None.

        Args:
            column: The column name to add or write.
            depends_on: Optional dependency column label(s). Can be a single label, a list of labels, or None.

        Returns:
            None on success (or always in relaxed mode).
            Name of the columns that are required to exist in strict mode
        """
        columns = self.columns  # Local reference for faster lookups

        # Case 1: Adding a column without dependencies (e.g., df['X'] = 1)
        if column not in columns:
            self.order = None
        elif self.maybe:
            self.maybe.discard(column)
        if depends_on is None:
            if column not in columns:
                columns[column] = set()
            return None

        # Normalize depends_on to a list for uniform processing
        dependencies = depends_on if isinstance(depends_on, list) else [depends_on]

        # Case 2: Adding a column with dependencies (e.g., df['F'] = df['A'] + df['B'])
        # In strict mode, collect all missing dependencies first
        if self._is_strict:
            missing = [dep for dep in dependencies if dep not in columns]
            if missing:
                return missing
            # All dependencies exist, add the column
            if column not in columns:
                columns[column] = set()
            columns[column].update(dependencies)
            return None

        # Relaxed mode: auto-create any missing dependencies
        for dep in dependencies:
            if dep not in columns:
                self.order = None
                columns[dep] = set()

        # All dependencies are valid (or were created), add them
        if column not in columns:
            columns[column] = set()
        columns[column].update(dependencies)
        return None

    def set_columns(self, columns: set[Label]) -> None:
        """
        Replace the tracked columns in place (e.g. after `df.drop(..., inplace=True)`).

        Columns that remain keep their recorded dependencies; removed columns
        are dropped and new columns are added without dependencies.

        Args:
            columns: The complete set of columns the DataFrame now has.
        """
        self.order = None
        current = self.columns
        for column in current.keys() - columns:
            del current[column]
        for column in columns - current.keys():
            current[column] = set()
        self.maybe &= columns

    def copy(self) -> "Tracker[M]":
        """Return an independent copy of this tracker."""
        tracker: Tracker[M] = Tracker(self.id_, mode=self.mode)
        tracker.columns = {col: set(deps) for col, deps in self.columns.items()}
        tracker._order = self._order
        tracker.index = self.index
        tracker.maybe = set(self.maybe)
        return tracker

    @classmethod
    def new_with_columns(cls, id_: str, columns: list[Label]) -> "Tracker[Strict]":
        """
        Create a new strict-mode tracker with a predefined schema.

        Args:
            id_: Tracker identifier
            columns: List of column names to initialize

        Returns:
            A new FrameTracker in strict mode with columns initialized
        """
        tracker = Tracker(id_, mode="strict")
        for column in columns:
            tracker.columns[column] = set()
        return tracker

    def get_core(self) -> list[Label]:
        """
        Get all independent columns (columns with no dependencies).

        Returns:
            List of column names that don't depend on other columns
        """
        columns = self.columns
        return [col for col in columns if not columns[col]]
