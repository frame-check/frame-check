import ast
import contextlib
import re
import sys

from frame_check_core import Checker
from frame_check_core.diagnostic import Diagnostic
from frame_check_core.diagnostic.region import CodeRegion
from frame_check_core.labels import sorted_labels
from lsprotocol import types
from pygls.cli import start_server
from pygls.lsp.server import LanguageServer
from pygls.workspace import PositionCodec

server = LanguageServer("frame-check-lsp", "v0.1")
fc = Checker()

# Published diagnostics with the edit that fixes them, for code actions
_quick_fixes: dict[str, list[tuple[types.Diagnostic, str, types.TextEdit]]] = {}


def _split_lines(source: str) -> list[str]:
    """
    Split `source` where both Python and LSP do.

    (`str.splitlines` also splits on form feeds and Unicode separators.)
    """
    return re.split(r"\r\n|\r|\n", source)


def _to_range(
    region: CodeRegion, lines: list[str], codec: PositionCodec
) -> types.Range:
    """
    Convert a region to an LSP range.

    Regions count rows from 1 and columns in UTF-8 bytes; LSP counts lines
    from 0 and characters in the units negotiated with the client.
    """

    def position(row: int, col: int) -> types.Position:
        line = lines[row - 1] if row <= len(lines) else ""
        before = line.encode()[:col].decode(errors="ignore")
        return types.Position(row - 1, codec.client_num_units(before))

    return types.Range(
        start=position(region.start.row, region.start.col),
        end=position(region.last_row, region.end.col),
    )


def _string_literal(value: str, original: str) -> str:
    """Write `value` as a string literal, with the quotes `original` uses."""
    quote = original[:1]
    if quote not in ("'", '"') or not value.isprintable():
        return repr(value)
    escaped = value.replace("\\", "\\\\").replace(quote, f"\\{quote}")
    return f"{quote}{escaped}{quote}"


def _quick_fix(
    diagnostic: Diagnostic, lines: list[str], codec: PositionCodec
) -> types.TextEdit | None:
    """The edit replacing a misspelled label, if there is a safe one."""
    region = diagnostic.suggestion_region
    if diagnostic.name_suggestion is None or region is None:
        return None
    first_line = lines[region.start.row - 1].encode()
    return types.TextEdit(
        range=_to_range(region, lines, codec),
        new_text=_string_literal(
            diagnostic.name_suggestion,
            original=first_line[region.start.col :].decode(errors="ignore"),
        ),
    )


@server.feature(types.TEXT_DOCUMENT_DID_CHANGE)
@server.feature(types.TEXT_DOCUMENT_DID_OPEN)
@server.feature(types.TEXT_DOCUMENT_DID_SAVE)
async def frame_diagnostics(
    ls: LanguageServer, params: types.DidOpenTextDocumentParams
):
    global fc
    text_doc = ls.workspace.get_text_document(params.text_document.uri)
    contents = text_doc.source
    lines = _split_lines(contents)
    codec = ls.workspace.position_codec
    ls_diagnostics: list[types.Diagnostic] = []
    uri = text_doc.uri

    # Clear previous quick fixes for this document
    _quick_fixes[uri] = []

    with contextlib.suppress(SyntaxError):
        tree = ast.parse(contents)
        fc = fc.check(tree)
        for diagnostic in fc.diagnostics:
            ls_diagnostic = types.Diagnostic(
                range=_to_range(diagnostic.region, lines, codec),
                message=diagnostic.message,
                source="Frame Checker",
                severity=types.DiagnosticSeverity.Error,
            )

            ls_diagnostics.append(ls_diagnostic)

            edit = _quick_fix(diagnostic, lines, codec)
            if edit is not None:
                title = f"frame-check: Rename column to '{diagnostic.name_suggestion}'"
                _quick_fixes[uri].append((ls_diagnostic, title, edit))

            if diagnostic.hint is not None and diagnostic.definition_region is not None:
                # Hint at DataFrame creation site
                creation_hint_msg = "\n".join(diagnostic.hint)
                ls_diagnostics.append(
                    types.Diagnostic(
                        range=_to_range(diagnostic.definition_region, lines, codec),
                        message=creation_hint_msg,
                        source="Frame Checker",
                        severity=types.DiagnosticSeverity.Hint,
                    )
                )

        # Send diagnostics (moved outside the loop to always run, even with empty diagnostics)
        ls.text_document_publish_diagnostics(
            types.PublishDiagnosticsParams(uri=text_doc.uri, diagnostics=ls_diagnostics)
        )


@server.feature(
    types.TEXT_DOCUMENT_CODE_ACTION,
    types.CodeActionOptions(code_action_kinds=[types.CodeActionKind.QuickFix]),
)
def code_actions(
    ls: LanguageServer, params: types.CodeActionParams
) -> list[types.CodeAction]:
    """Provide code actions for column rename suggestions."""
    uri = params.text_document.uri
    return [
        types.CodeAction(
            title=title,
            kind=types.CodeActionKind.QuickFix,
            diagnostics=[ls_diagnostic],
            edit=types.WorkspaceEdit(changes={uri: [edit]}),
        )
        for ls_diagnostic, title, edit in _quick_fixes.get(uri, [])
        # Offer it on every line of the diagnostic
        if ls_diagnostic.range.start.line <= params.range.end.line
        and ls_diagnostic.range.end.line >= params.range.start.line
    ]


@server.feature(types.TEXT_DOCUMENT_HOVER)
def hover(ls: LanguageServer, params: types.HoverParams) -> types.Hover | None:
    """Show DataFrame columns on hover."""
    text_doc = ls.workspace.get_text_document(params.text_document.uri)
    contents = text_doc.source
    lines = contents.splitlines()

    line_num = params.position.line
    char_pos = params.position.character

    if line_num >= len(lines):
        return None

    line = lines[line_num]

    # Find the word at the cursor position
    # Match Python identifiers
    word_start = char_pos
    word_end = char_pos

    # Expand left to find start of word
    while word_start > 0 and (
        line[word_start - 1].isalnum() or line[word_start - 1] == "_"
    ):
        word_start -= 1

    # Expand right to find end of word
    while word_end < len(line) and (line[word_end].isalnum() or line[word_end] == "_"):
        word_end += 1

    if word_start == word_end:
        return None

    word = line[word_start:word_end]

    # Check if this word is a known DataFrame
    if word not in fc.dfs:
        return None

    tracker = fc.dfs[word]
    columns = list(tracker.columns.keys())

    if not columns:
        hover_text = f"**DataFrame `{word}`**\n\nNo columns detected."
    else:
        sorted_cols = sorted_labels(columns)
        cols_formatted = ", ".join(f"`{c}`" for c in sorted_cols)
        hover_text = (
            f"**DataFrame `{word}`**\n\n**Columns ({len(columns)}):** {cols_formatted}"
        )

    return types.Hover(
        contents=types.MarkupContent(
            kind=types.MarkupKind.Markdown,
            value=hover_text,
        ),
        range=types.Range(
            start=types.Position(line=line_num, character=word_start),
            end=types.Position(line=line_num, character=word_end),
        ),
    )


def main():
    # Remove --stdio argument if present, as pygls handles stdio by default
    args = [arg for arg in sys.argv[1:] if arg != "--stdio"]

    # Temporarily replace sys.argv to remove --stdio
    original_argv = sys.argv
    sys.argv = [sys.argv[0]] + args

    try:
        start_server(server)
    finally:
        # Restore original argv
        sys.argv = original_argv


if __name__ == "__main__":
    main()
