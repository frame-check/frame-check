# Editor integrations

All of them need the language server:

```sh
uv tool install frame-check-lsp
```

The extensions are not in the marketplaces yet, so they are installed from a
clone of the repository.

## VS Code

The extension can only be run from its source for now:

- Make sure you have Node.js installed
- Run `npm install` and `npm run compile` in `frame-check-extensions/vscode`
- Open that directory in VS Code and press ++f5++, which opens a window with the extension

## Zed

- Make sure you have Rust installed
- Have the wasm32-wasip2 target installed (```rustup target add wasm32-wasip2```)
- Open the extensions view using the ```zed: extensions``` action in the command palette.
- Click on "Install Dev Extensions" and select the directory `frame-check-extensions/zed`.

## Other editors

Start `frame-check-lsp` as a language server for Python files. It uses standard
input and output.
