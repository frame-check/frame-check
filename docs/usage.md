# Command line

```sh
frame-check script.py          # a file
frame-check src/ tests/        # directories, with their subdirectories
frame-check "src/**/etl_*.py"  # a glob pattern
```

| Option | |
|---|---|
| `--ignore PATH` | Leave out a file, a directory or a glob pattern. Can be given more than once: `--ignore tests/ --ignore docs/`. |
| `-n`, `--non-recursive` | Don't look in subdirectories. |
| `-c FILE`, `--config FILE` | Read the configuration from this file. |
| `-v`, `--version` | Show the version. |

## Exit status

| Status | Meaning |
|---|---|
| 0 | No problems found. |
| 1 | Problems found, including files with syntax errors. |
| 2 | Wrong usage or configuration, a path that doesn't exist, or a file that could not be checked. |

## Ignoring a diagnostic

Add a `# frame-check: ignore` comment to the line, for instance if the column
is added somewhere frame-check can't see:

```python
df["total"]  # frame-check: ignore (added by the plugin)
```

If the code in the diagnostic spans several lines, the comment can be on any of
them. It hides every diagnostic of that code, in editors too. Other comments,
such as `# noqa` and `# type: ignore`, have no effect on frame-check.

## Configuration

Settings are read from `frame-check.toml` in the current directory, or else from
the `[tool.frame-check]` table of `pyproject.toml`:

=== "pyproject.toml"

    ```toml
    [tool.frame-check]
    exclude = ["tests/", "notebooks/**/*.py"]
    recursive = true
    ```

=== "frame-check.toml"

    ```toml
    exclude = ["tests/", "notebooks/**/*.py"]
    recursive = true
    ```

`exclude` takes files, directories and glob patterns, relative to the current
directory. `--ignore` adds to them. `.venv/` is always excluded.

## Colors

The output is colored in a terminal. Set `NO_COLOR=1` to turn that off, or
`FORCE_COLOR=1` to get colors elsewhere, such as in the logs of a CI job.
