import glob
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from fnmatch import fnmatch
from itertools import combinations
from pathlib import Path


def normalize_pattern(pattern: str, recursive: bool = True) -> str:
    """
    Normalize a pattern string for consistent matching:
    - Converts the pattern to an absolute path.
    - Escapes the special characters of directories and files that exist, such
      as "data[1]/".
    - Appends '/**' ('/*' if not recursive) if the pattern is a directory.
    """
    parts = Path(pattern).parts
    literal = Path()
    count = 0
    for part in parts:
        if re.search(r"[*?[]", part) and not (literal / part).exists():
            break
        literal /= part
        count += 1
    base = glob.escape(absolute_path(literal).as_posix()).rstrip("/")
    normalized = "/".join([base, *parts[count:]])
    if pattern.endswith("/") or Path(pattern).is_dir():
        normalized += "/**" if recursive else "/*"
    return normalized


def inner_doublestar(pattern: str) -> list[str]:
    """
    Converts patterns with inner '**' so that "**" only appears as directory,
    - "foo**" becomes "foo*/**"
    - "**foo" becomes "**/*foo"
    - "foo**bar" becomes two patterns "foo*/**/*bar" and "foo*bar".
    """
    right_side_replaced = re.sub(r"\*\*([^/]+)", r"**/*\1", pattern)
    fully_replaced = re.sub(r"([^/]+)\*\*", r"\1*/**", right_side_replaced)
    new_patterns = [fully_replaced]
    if "*/**/*" in fully_replaced:
        subparts = fully_replaced.split("*/**/*")
        for set_size in range(1, len(subparts)):
            for combination in combinations(range(1, len(subparts)), set_size):
                new_pattern = ""
                for i, element in enumerate(subparts):
                    new_pattern += "*" if i in combination else "*/**/*" if i else ""
                    new_pattern += element
                new_patterns.append(new_pattern)
    return new_patterns


def absolute_path(path: Path | str) -> Path:
    """Get the absolute path from the current working directory."""
    return Path(path).resolve()


def path_parts_match(path_parts: Sequence[str], pattern_parts: Sequence[str]) -> bool:
    """
    Check if path parts match pattern parts. '**' stands for any number of
    parts, and at the end of the pattern for at least one.
    """
    if not (path_parts and pattern_parts):
        # Match only if both are exhausted; otherwise one ended before the other
        return not (path_parts or pattern_parts)
    first, *rest = pattern_parts
    if first == "**":
        return not rest or any(
            path_parts_match(path_parts[skipped:], rest)
            for skipped in range(len(path_parts))
        )
    if "**" in first:
        return any(
            path_parts_match(path_parts, p.split("/") + rest)
            for p in inner_doublestar(first)
        )
    # Use fnmatch to handle non-recursive wildcards
    return fnmatch(path_parts[0], first) and path_parts_match(path_parts[1:], rest)


def any_match(absolute_path: Path, patterns: Iterable[str]) -> bool:
    """
    Check if a file should be excluded based on patterns.

    The function supports various pattern types:
    - Simple paths: 'dir/file.py' (matches exact path)
    - Single wildcards:
        - '*' (matches any characters in a filename or directory name, except path separators)
        - '?' (matches a single character, except path separators)
        - '[]' (matches any character in the specified set)
    - Recursive wildcard:
        - 'dir/**' (matches all files in dir and its subdirectories)
        - 'dir/**/file.py' (matches file.py dir and in any subdirectory of dir)
    - Recursive directories:
        - 'dir/**' (equivalent to 'dir/**', matches all files in dir and its subdirectories)

    This function handles both Unix-style and Windows-style paths, normalizing them to use
    forward slashes for consistent cross-platform pattern matching.
    """
    # In Python 3.13+, this can be done with method on Path class
    # return any(absolute_path.full_match(pattern) for pattern in patterns)
    return any(
        path_parts_match(absolute_path.parts, Path(pattern).parts)
        for pattern in patterns
    )


def parse_filepath(file_str: str, recursive: bool) -> Iterator[Path]:
    """
    Parse a filepath or glob string into an iterator of absolute path objects.
    Directories (indicated by ending in '/' or being an actual directory)
    and glob patterns will be expanded to yield all matching files.
    """
    path = absolute_path(file_str)
    if file_str.endswith("/") or path.is_dir() or not path.is_file():
        return (
            Path(file)
            for file in glob.glob(
                normalize_pattern(file_str, recursive),
                recursive=recursive,
                include_hidden=True,
            )
        )
    else:
        return iter((path,))


def missing_paths(filepaths: Iterable[str], recursive: bool) -> list[str]:
    """The paths that don't exist, and the glob patterns that match nothing."""
    return [
        file_pattern
        for file_pattern in filepaths
        if not (path := file_pattern.strip())
        or not Path(path).exists()
        and next(parse_filepath(path, recursive), None) is None
    ]


def collect_python_files(
    filepaths: Iterable[str], exclusion_patterns: Iterable[str], recursive: bool
) -> list[Path]:
    """Collect all Python files from the given paths.

    Args:
        filepaths: List of file paths, directory paths, or glob patterns.
        exclusion_patterns: Normalized patterns of the files to leave out.
        recursive: Whether to search the subdirectories of directories.

    Returns:
        List of Path objects for Python files to check. A file that is found
        more than once, also through symbolic links, is only listed once.
    """
    patterns = list(exclusion_patterns)
    found = {
        file
        for file_pattern in filepaths
        for file in parse_filepath(file_pattern.strip(), recursive)
        if file.suffix.lower() == ".py"
        and file.is_file()
        and not any_match(file, patterns)
    }
    unique: dict[str, Path] = {}
    # Prefer the shortest path, which a loop of links doesn't make longer
    for file in sorted(found, key=lambda file: (len(file.parts), file)):
        unique.setdefault(os.path.realpath(file), file)
    return sorted(unique.values())
