import sys
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from . import paths


@dataclass
class Config:
    recursive: bool = field(default=True)
    """Default is to find files recursively."""
    _exclude: set[str] = field(
        default_factory=lambda: {paths.normalize_pattern(".venv/")}
    )

    @property
    def exclude(self) -> list[str]:
        """Get a list of the exclusion patterns."""
        return list(self._exclude)

    @classmethod
    def load_from(cls, file: Path) -> Self:
        """
        Load configuration from a TOML file.

        Raises OSError if it can't be read, and ValueError if it isn't valid.
        """
        with open(file, "rb") as f:
            settings: Any = tomllib.load(f)
        if file.name == "pyproject.toml":
            settings = settings.get("tool", {})
            settings = settings.get("frame-check", {})
            if not isinstance(settings, dict):
                raise ValueError("`tool.frame-check` must be a table")

        exclude = settings.pop("exclude", None)
        if exclude is not None and not (
            isinstance(exclude, list) and all(isinstance(e, str) for e in exclude)
        ):
            raise ValueError(f"`exclude` must be a list of strings, not {exclude!r}")
        recursive = settings.pop("recursive", None)
        if recursive is not None and not isinstance(recursive, bool):
            raise ValueError(f"`recursive` must be true or false, not {recursive!r}")
        for key in settings:
            # Not an error: a later version may know it
            print(f"Warning: unknown setting `{key}` in {file}", file=sys.stderr)

        config = cls()
        config.update(exclude=exclude, recursive=recursive)
        return config

    def update_exclude(self, exclusion_patterns: Iterable[str]) -> None:
        """Processes new exclusion patterns."""
        self._exclude.update(map(paths.normalize_pattern, exclusion_patterns))

    def update(
        self, exclude: Iterable[str] | None = None, recursive: bool | None = None
    ) -> None:
        """Update configuration settings."""
        if exclude is not None:
            self.update_exclude(exclude)
        if recursive is not None:
            self.recursive = recursive
