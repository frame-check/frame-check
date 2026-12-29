"""Drives the real server over stdio, like an editor does."""

import asyncio
import re
import sys

import pytest
from lsprotocol import types
from pygls.lsp.client import LanguageClient

URI = "file:///project/script.py"
FRAME = 'import pandas as pd\ndf = pd.DataFrame({"Price": [1], "Amount": [2]})\n'


class Editor:
    """An open document, with the last diagnostics the server sent for it."""

    def __init__(self, client: LanguageClient) -> None:
        self.client = client
        self.version = 0
        self.published: asyncio.Queue[list[types.Diagnostic]] = asyncio.Queue()

        @client.feature(types.TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS)
        def _(params: types.PublishDiagnosticsParams) -> None:
            self.published.put_nowait(list(params.diagnostics))

    async def open(self, source: str, uri: str = URI) -> list[types.Diagnostic]:
        self.client.text_document_did_open(
            types.DidOpenTextDocumentParams(
                types.TextDocumentItem(uri, "python", self.version, source)
            )
        )
        return await asyncio.wait_for(self.published.get(), 20)

    async def hover_df(self, uri: str = URI) -> str | None:
        """Hover over the df assignment on the second line of FRAME."""
        result = await self.client.text_document_hover_async(
            types.HoverParams(types.TextDocumentIdentifier(uri), types.Position(1, 1))
        )
        if result is None:
            return None
        assert isinstance(result.contents, types.MarkupContent)
        return result.contents.value

    async def change(self, source: str) -> list[types.Diagnostic]:
        self.version += 1
        self.client.text_document_did_change(
            types.DidChangeTextDocumentParams(
                types.VersionedTextDocumentIdentifier(self.version, URI),
                [types.TextDocumentContentChangeWholeDocument(source)],
            )
        )
        return await asyncio.wait_for(self.published.get(), 20)

    async def quick_fixes(self, at: types.Range) -> list[types.CodeAction]:
        result = await self.client.text_document_code_action_async(
            types.CodeActionParams(
                types.TextDocumentIdentifier(URI), at, types.CodeActionContext([])
            )
        )
        return [a for a in result or [] if isinstance(a, types.CodeAction)]


def drive(scenario, encodings: list[types.PositionEncodingKind] | None = None):
    """Run `scenario(editor)` against a freshly started server."""

    async def main():
        client = LanguageClient("test-client", "1")
        editor = Editor(client)
        await client.start_io(
            sys.executable, "-c", "from frame_check_lsp import main; main()"
        )
        capabilities = types.ClientCapabilities(
            general=types.GeneralClientCapabilities(position_encodings=encodings)
        )
        await asyncio.wait_for(
            client.initialize_async(types.InitializeParams(capabilities)), 20
        )
        client.initialized(types.InitializedParams())
        try:
            return await scenario(editor)
        finally:
            await asyncio.wait_for(client.shutdown_async(None), 20)
            client.exit(None)
            await asyncio.wait_for(client.stop(), 20)

    return asyncio.run(main())


def offset(source: str, position: types.Position) -> int:
    """The index in `source` of a position in UTF-16 units."""
    lines = re.split(r"(?<=\n)|(?<=\r)(?!\n)", source)
    line = lines[position.line].encode("utf-16-le")
    before = line[: position.character * 2].decode("utf-16-le")
    return sum(map(len, lines[: position.line])) + len(before)


def text_at(source: str, at: types.Range) -> str:
    return source[offset(source, at.start) : offset(source, at.end)]


def fixes(source: str) -> list[str]:
    """`source` after each of the quick fixes offered for its diagnostics."""

    async def scenario(editor: Editor):
        found = []
        for diag in await editor.open(source):
            for action in await editor.quick_fixes(diag.range):
                assert action.edit is not None and action.edit.changes is not None
                (edit,) = action.edit.changes[URI]
                start = offset(source, edit.range.start)
                end = offset(source, edit.range.end)
                found.append(source[:start] + edit.new_text + source[end:])
        return found

    return drive(scenario)


def test_diagnostics_follow_the_document():
    async def scenario(editor: Editor):
        broken = await editor.open(FRAME + 'df["Amuont"]\n')
        fixed = await editor.change(FRAME + 'df["Amount"]\n')
        return broken, fixed

    broken, fixed = drive(scenario)
    assert [d.message.splitlines()[0] for d in broken] == [
        "Column 'Amuont' does not exist on DataFrame 'df'."
    ]
    assert fixed == []


def test_ignore_comments():
    source = FRAME + 'df["Amuont"]  # frame-check: ignore\n'
    assert drive(lambda editor: editor.open(source)) == []


def test_hover_uses_the_requested_document():
    async def scenario(editor: Editor):
        other = "file:///project/other.py"
        await editor.open(FRAME)
        await editor.open(FRAME.replace("Price", "Cost"), other)
        first = await editor.hover_df()
        await editor.change(FRAME.replace("Price", "Total"))
        return first, await editor.hover_df(other), await editor.hover_df()

    first, other, edited = drive(scenario)
    assert first is not None and "`Price`" in first
    assert other is not None and "`Cost`" in other
    assert edited is not None and "`Total`" in edited


def test_invalid_edit_clears_previous_results():
    async def scenario(editor: Editor):
        await editor.open(FRAME + 'df["Amuont"]\n')
        diagnostics = await editor.change(FRAME + "df[")
        return diagnostics, await editor.hover_df()

    assert drive(scenario) == ([], None)


def test_deeply_nested_code():
    source = FRAME + "x = " + " + ".join(["1"] * 2000) + '\ndf["Amuont"]\n'
    assert len(drive(lambda editor: editor.open(source))) == 1


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ('print(df["Amuont"])\nnext_line(1, 2, 3)\n', 'df["Amuont"]'),
        ('df[[\n    "Price",\n    "Amuont",\n]]\n', None),
        ('df.assign(x=1).drop(columns="Amuont")\n', 'drop(columns="Amuont")'),
        ('print("é", df["Amuont"])\n', 'df["Amuont"]'),
        ('print("😋", df["Amuont"])\n', 'df["Amuont"]'),
        ('x = "a\x0cb"\r\nprint(df["Amuont"])\r\n', 'df["Amuont"]'),
    ],
)
def test_diagnostic_range_covers_the_expression(code: str, expected: str | None):
    source = FRAME + code
    (diag,) = drive(lambda editor: editor.open(source))
    assert text_at(source, diag.range) == (expected or code.strip())


@pytest.mark.parametrize(
    ("encoding", "character"),
    [
        (types.PositionEncodingKind.Utf8, 14),
        (types.PositionEncodingKind.Utf16, 12),
        (types.PositionEncodingKind.Utf32, 11),
    ],
)
def test_positions_use_the_negotiated_encoding(
    encoding: types.PositionEncodingKind, character: int
):
    source = FRAME + 'print("😋", df["Amuont"])\n'
    (diag,) = drive(lambda editor: editor.open(source), encodings=[encoding])
    assert diag.range.start == types.Position(2, character)


@pytest.mark.parametrize(
    ("code", "fixed"),
    [
        # Nothing after the label changes
        (
            'print(df["Amuont"])\nimportant_call(1, 2, 3)\n',
            'print(df["Amount"])\nimportant_call(1, 2, 3)\n',
        ),
        # The missing label, not the first one
        ("df[['Price', 'Amuont']]\n", "df[['Price', 'Amount']]\n"),
        ('df[[\n    "Price",\n    "Amuont",\n]]\n', 'df[[\n    "Price",\n    "Amount",\n]]\n'),
        # The column that is read, not the one that is written
        ('df["Total"] = df["Amuont"]\n', 'df["Total"] = df["Amount"]\n'),
        ('df["Amuont"] += 1\n', 'df["Amount"] += 1\n'),
        ('df.drop(columns=["Amuont"])\n', 'df.drop(columns=["Amount"])\n'),
        ('del df["Amuont"]\n', 'del df["Amount"]\n'),
        ('df.groupby("Price")["Amuont"]\n', 'df.groupby("Price")["Amount"]\n'),
        ('print("😋 é", df["Amuont"])\n', 'print("😋 é", df["Amount"])\n'),
        ('df[r"Amuont"]\n', "df['Amount']\n"),
    ],
)  # fmt: skip
def test_quick_fix_replaces_only_the_missing_label(code: str, fixed: str):
    assert fixes(FRAME + code) == [FRAME + fixed]


def test_quick_fix_escapes_the_suggestion():
    frame = "import pandas as pd\ndf = pd.DataFrame({'the \"net\" price': [1]})\n"
    assert fixes(frame + 'df["the net price"]\n') == [
        frame + 'df["the \\"net\\" price"]\n'
    ]


@pytest.mark.parametrize(
    "code",
    [
        # The label is written elsewhere, or more than once
        'c = "Amuont"\ndf[c]\n',
        'df.drop(columns=["Amuont", "Amuont"])\n',
        # A string that only equals the missing label
        'c = "Amuont"\ndf.rename(columns={"Price": "Amuont"}).drop(columns=c)[c]\n',
        # Attribute access has no quotes
        "df.Amuont\n",
    ],
)
def test_no_quick_fix_without_a_single_label_to_replace(code: str):
    assert fixes(FRAME + code) == []
