"""
Comments that hide diagnostics.

    df["added_by_a_trigger"]  # frame-check: ignore

The comment hides the diagnostics of the code on its line. For code that spans
several lines, it can be on any of them.
"""

import io
import re
import tokenize
from bisect import bisect_left

from frame_check_core.diagnostic import Diagnostic

# Not `ignore-file` or `ignore[...]`: they would do less, or more, than they say
_IGNORE = re.compile(r"#\s*frame-check:\s*ignore(?![\w\[-])")


def remove_ignored(diagnostics: list[Diagnostic], source: str) -> list[Diagnostic]:
    """The diagnostics that no comment in `source` hides."""
    if not diagnostics or not _IGNORE.search(source):
        return diagnostics

    ignored: list[int] = []
    # Rows that can end in a comment: not those that end inside a string or
    # in a backslash
    commentable: list[int] = []
    try:
        for token in tokenize.generate_tokens(
            io.StringIO(source, newline=None).readline
        ):
            if token.type == tokenize.COMMENT and _IGNORE.search(token.string):
                ignored.append(token.start[0])
            elif token.type in (tokenize.NEWLINE, tokenize.NL):
                commentable.append(token.start[0])
    except (tokenize.TokenError, SyntaxError):
        return diagnostics

    def is_ignored(diagnostic: Diagnostic) -> bool:
        first, last = diagnostic.region.start.row, diagnostic.region.last_row
        # If its last row can't have a comment, the next one that can counts
        index = bisect_left(commentable, last)
        if index < len(commentable):
            last = commentable[index]
        return any(first <= row <= last for row in ignored)

    return [d for d in diagnostics if not is_ignored(d)]
