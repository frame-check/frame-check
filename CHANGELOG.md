# Changelog

`frame-check` and `frame-check-lsp` are released together, with the same version.

## 0.1.0

The first release.

- **`frame-check`** finds columns that don't exist on a pandas DataFrame, without
  running the code. It follows the columns through constructors, assignments,
  selections, merges, group-bys, reshaping, branches, loops and local functions,
  and suggests the column that was probably meant. Conditions such as
  `if "b" in df.columns` are understood: code that can't run isn't reported.
- **`frame-check-lsp`** shows the same problems in editors, with a quick fix for
  misspelled columns and the known columns of a DataFrame on hover.
- `# frame-check: ignore` comments hide a diagnostic, and `frame-check.toml` or
  `pyproject.toml` configures which files are checked.

Known limitations:

- Only columns that are visible in the code are known. After
  `pd.read_csv("file.csv")` nothing is reported until the code says which columns
  there are, for example with `usecols=` or `df[["a", "b"]]`.
- Each file is checked on its own: a DataFrame that comes from another module has
  unknown columns.
- The rules are those of pandas 3. With pandas 2, a function that changes its
  argument inside `df.pipe(...)` also changes `df`, which can give a false positive.
- When the checker can't tell whether a DataFrame has a column, it reports nothing,
  so some mistakes are missed. `drop_duplicates(subset=...)` on an empty DataFrame is
  still reported, although pandas accepts it.
