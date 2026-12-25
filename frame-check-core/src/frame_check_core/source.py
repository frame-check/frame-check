"""Read source code, and find positions in it."""

import re
import tokenize
from pathlib import Path


def read_source(path: Path) -> str:
    """
    Read a Python file like Python does: with the encoding of its byte order
    mark or coding comment, or else UTF-8, whatever the locale.

    Raises SyntaxError if it can't be decoded, like Python does.
    """
    try:
        with tokenize.open(path) as file:
            return file.read()
    except UnicodeDecodeError as error:
        raise SyntaxError(str(error)) from error


def split_lines(source: str) -> list[str]:
    """
    Split `source` where Python (and LSP) end a line.

    (`str.splitlines` also splits on form feeds and Unicode separators.)
    """
    return re.split(r"\r\n|\r|\n", source)


def text_before(line: str, col: int) -> str:
    """The part of `line` before `col`, a UTF-8 byte offset as in `ast`."""
    return line.encode()[:col].decode(errors="ignore")
