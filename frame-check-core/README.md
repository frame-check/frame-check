# frame-check

A static checker for pandas DataFrames: it finds columns that don't exist before
your code runs, like `mypy` does for types.

```python
import pandas as pd

df = pd.DataFrame({"Name": ["Alice", "Bob"], "Age": [25, 30]})
df["Nmae"]
```

```console
$ frame-check example.py
example.py:4:1: Column 'Nmae' does not exist on DataFrame 'df'. Did you mean 'Name'?
  |
4 | df["Nmae"]
  | ^^^^^^^^^^
  |
  = available: Age, Name
```

It reads the code without running it or importing pandas, and follows the columns
through assignments, selections, merges, group-bys, branches, loops and local
functions. When it can't tell which columns a DataFrame has, it reports nothing.

## Usage

```sh
uvx frame-check src/            # run it without installing it
uv tool install frame-check     # or: pip install frame-check
frame-check src/ --ignore src/generated/
```

If it is wrong about a line, add a `# frame-check: ignore` comment.

For editors, install the language server,
[frame-check-lsp](https://pypi.org/project/frame-check-lsp/).

See the [documentation](https://frame-check.github.io/frame-check/) for the options,
the configuration and the
[supported operations](https://frame-check.github.io/frame-check/features/).
