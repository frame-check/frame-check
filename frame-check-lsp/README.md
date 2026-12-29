# frame-check-lsp

The language server of [frame-check](https://pypi.org/project/frame-check/), which
finds pandas DataFrame columns that don't exist before your code runs.

- **Diagnostics** while you type, with the columns that are available
- **Quick fixes** for misspelled columns
- **Hover** over a DataFrame to see its columns

## Installation

```sh
uv tool install frame-check-lsp     # or: pip install frame-check-lsp
```

This installs the `frame-check-lsp` command, which talks to the editor over standard
input and output. See [the documentation](https://frame-check.github.io/frame-check/editor/)
for VS Code and Zed. Other editors can start it as the language server for Python
files, next to the one you already use.
