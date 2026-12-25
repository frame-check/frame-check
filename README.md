> [!WARNING]
> This project is currently under active development and is not considered polished. You are welcome to fork it, contribute to making it more stable, or raise issues.
---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/frame-check-logo.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/frame-check-logo-light.svg">
  <img alt="Fallback image description" src="docs/assets/frame-check-logo.svg">
</picture>

A static checker for pandas DataFrames

## Why frame-check?

Working with pandas DataFrames can be error-prone when it comes to column access. How many times have you written code like this, unsure if the column actually exists?

```python
# Will this work? 🤔
result = df["customer_id"]
filtered = df[df["status"] == "active"]
```

**The current reality:**
- ✅ Code runs fine in development with your test data
- ❌ Crashes in production when a column is missing
- 😰 Hours spent debugging runtime `KeyError` exceptions

## The Problem

When accessing DataFrame columns, you typically have to choose between:

1. **Manual verification** - Tediously trace through your code to verify every column reference
2. **Runtime checks** - Add defensive programming with `if 'column' in df.columns:` everywhere
3. **Source check** - Verify columns existence in your file or database schema
4. **Cross your fingers** - Hope the columns exist and deal with crashes later

```python
# Defensive programming gets verbose quickly
if "customer_id" in df.columns and "status" in df.columns:
    result = df[df["status"] == "active"]["customer_id"]
else:
    raise ValueError("Missing required columns")
```

## The Solution

**frame-check** brings static analysis to pandas DataFrames - just like `mypy` does for Python types. It tracks DataFrame schemas through your code and catches column access errors *before* your code runs.

### See it in action

```python
import pandas as pd

# frame-check knows this DataFrame has columns: Name, Age, City, Salary
df = pd.DataFrame(
    {
        "Name": ["Alice", "Bob"],
        "Age": [25, 30],
        "City": ["NYC", "LA"],
        "Salary": [50000, 60000],
    }
)

# ❌ This will be caught by frame-check
result = df["customer_id"]  # Column doesn't exist!
```

**Error output:**

```plaintext
example.py:12:10: Column 'customer_id' does not exist on DataFrame 'df'.
   |
12 | result = df["customer_id"]
   |          ^^^^^^^^^^^^^^^^^
   |
   = available: Age, City, Name, Salary
```

If frame-check is wrong about a line, add a `# frame-check: ignore` comment to it. See [the documentation](https://frame-check.github.io/frame-check/usage/) for the options, the exit status and the configuration.

## Installation

```sh
uv tool install frame-check       # the command
uv tool install frame-check-lsp   # the language server, for editors
```

## Key Benefits

- 🚀 **Catch errors early** - Find column access issues during development, not production
- 🧠 **Smart tracking** - Understands DataFrame transformations like `groupby()`, `assign()`, and column assignments
- 🔧 **Editor integration** - Real-time error highlighting in your favorite editor via LSP
- 📝 **Clear diagnostics** - Helpful error messages that list the available columns and suggest the one you meant
- ⚡ **Zero runtime overhead** - Pure static analysis, no impact on your running code

**frame-check** - Because DataFrame bugs shouldn't be a surprise! 🐼✨

### Existing research/ solutions

- [pdchecker](https://github.com/ncu-psl/pdchecker)
- [Mypy issue](https://github.com/python/mypy/issues/17935)
- [StaticFrame](https://github.com/static-frame/static-frame)

### Components

- **frame-check-core**: The `frame-check` package. The heart of the type checker that parses Python AST and tracks DataFrame schemas
- **frame-check-lsp**: Language Server Protocol implementation for editor integration
- **frame-check-extensions**: Editor-specific extensions (VS Code and Zed)

## Contribute

We welcome contributions from the community! Here's how you can help:

- **Report bugs**: If you find a bug or issue, please open an issue on our [GitHub repository](https://github.com/frame-check/frame-check).
- **Submit pull requests**: If you have a fix or improvement, feel free to submit a pull request.
- **Discuss features**: Join our discussion forum to share ideas and feedback.
- **Spread the word**: Help us spread the word about **frame-check** by sharing it with your network.

### Clone the repository

```
git clone https://github.com/frame-check/frame-check.git
```

### Create an environment

```
cd frame-check
uv sync
uv run pre-commit install
```
Each component should then have a README.md file with instructions on how to run it.

## Supported Features

### dataframe_creation_methods

| id                          | title                | code                                                                      | description                                                                                                                                                                           | supported   |
|:----------------------------|:---------------------|:--------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------|
| <a id="DCMS-1"></a>DCMS-1   | Dictionary Of Lists  | pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})                            | Creates a DataFrame from a dictionary where keys become column names and list values become the data for each column. This is fully supported in frame-check as the primary use case. | ✅          |
| <a id="DCMS-2"></a>DCMS-2   | List Of Dictionaries | pd.DataFrame([{'col1': 1, 'col2': 3}, {'col1': 2, 'col2': 4}])            | Creates a DataFrame where each dictionary represents a row, with keys as column names.                                                                                                | ✅          |
| <a id="DCMS-3"></a>DCMS-3   | Dictionary Of Series | pd.DataFrame({'col1': pd.Series([1, 2]), 'col2': pd.Series([3, 4])})      | Similar to dictionary of lists, but uses pandas Series objects instead.                                                                                                               | ✅          |
| <a id="DCMS-4"></a>DCMS-4   | Numpy Array          | pd.DataFrame(np.array([[1, 2], [3, 4]]), columns=['col1', 'col2'])        | Creates a DataFrame from a NumPy array with explicitly defined column names.                                                                                                          | ✅          |
| <a id="DCMS-5"></a>DCMS-5   | List Of Lists        | pd.DataFrame([[1, 2], [3, 4]], columns=['col1', 'col2'])                  | Creates a DataFrame where each inner list represents a row, with column names provided separately.                                                                                    | ✅          |
| <a id="DCMS-6"></a>DCMS-6   | From Csv             | pd.read_csv('file.csv', usecols=["a","b"])                                | Loads data from a CSV file into a DataFrame.                                                                                                                                          | ✅          |
| <a id="DCMS-7"></a>DCMS-7   | From Json            | pd.read_json('file.json')                                                 | Loads data from a JSON file into a DataFrame.                                                                                                                                         | ✅          |
| <a id="DCMS-9"></a>DCMS-9   | From Excel           | pd.read_excel('file.xlsx')                                                | Loads data from an Excel file into a DataFrame.                                                                                                                                       | ✅          |
| <a id="DCMS-10"></a>DCMS-10 | From Parquet         | pd.read_parquet('file.parquet')                                           | Loads data from a Parquet file into a DataFrame.                                                                                                                                      | ✅          |
| <a id="DCMS-12"></a>DCMS-12 | From Index           | pd.DataFrame(index=['a', 'b'], columns=['col1', 'col2'])                  | Creates an empty DataFrame with specified index and columns.                                                                                                                          | ✅          |
| <a id="DCMS-13"></a>DCMS-13 | From Scalar          | pd.DataFrame({'col1': 1}, index=[0, 1, 2])                                | Creates a DataFrame by broadcasting scalar values across specified indices.                                                                                                           | ✅          |
| <a id="DCMS-14"></a>DCMS-14 | Copy Constructor     | pd.DataFrame(other_df)                                                    | Creates a DataFrame as a copy of another DataFrame.                                                                                                                                   | ✅          |
| <a id="DCMS-15"></a>DCMS-15 | From Records         | pd.DataFrame.from_records([('a', 1), ('b', 2)], columns=['col1', 'col2']) | Creates a DataFrame from a structured array, records, or sequence of tuples.                                                                                                          | ✅          |
| <a id="DCMS-16"></a>DCMS-16 | From Dict            | pd.DataFrame.from_dict({'col1': [1, 2], 'col2': [3, 4]})                  | Creates a DataFrame from a dictionary using the class method.                                                                                                                         | ✅          |
| <a id="DCMS-17"></a>DCMS-17 | From Csv With Names  | pd.read_csv('file.csv', names=['a', 'b'])                                 | The columns are exactly the given names (also for read_table and read_fwf), unless index_col= moves some into the index.                                                              | ✅          |

### column_assignment_methods

| id                        | title                    | code                                                  | description                                                                                                                         | supported   |
|:--------------------------|:-------------------------|:------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:------------|
| <a id="CAM-1"></a>CAM-1   | Direct Assignment        | df["c"] = [7, 8, 9]                                   | The most common method for assigning values to a column. If the column doesn't exist, it creates a new one.                         | ✅          |
| <a id="CAM-2"></a>CAM-2   | Attribute Assignment     | df.col = value                                        | Only updates an existing column. Assigning a new attribute name does not create a column (pandas warns and sets a plain attribute). | ✅          |
| <a id="CAM-3"></a>CAM-3   | Loc Indexer              | df.loc[:, 'col'] = value                              | Label-based column assignment that can assign to slices or selections of rows.                                                      | ✅          |
| <a id="CAM-4"></a>CAM-4   | Iloc Indexer             | df.iloc[:, index] = value                             | Position-based assignment that uses integer indices instead of column labels.                                                       | ✅          |
| <a id="CAM-5"></a>CAM-5   | At Indexer               | df.at[row, 'col'] = value                             | For single cell assignment based on labels. Faster than loc for single-cell operations.                                             | ✅          |
| <a id="CAM-6"></a>CAM-6   | Iat Indexer              | df.iat[row, col_idx] = value                          | Single cell assignment by position. Faster than iloc for single-cell operations.                                                    | ✅          |
| <a id="CAM-7"></a>CAM-7   | Assign Method            | df = df.assign(A=[1, 2, 3])                           | Returns a new DataFrame with the column added or modified. Great for method chaining.                                               | ✅          |
| <a id="CAM-8"></a>CAM-8   | Multiple Assign          | df = df.assign(B=1, C=2)                              | Creates multiple columns at once using keyword arguments.                                                                           | ✅          |
| <a id="CAM-9"></a>CAM-9   | Insert Method            | df.insert(0, "A", [1, 2, 3])                          | Inserts a column at a specific position in the DataFrame. Modifies in place.                                                        | ✅          |
| <a id="CAM-10"></a>CAM-10 | Setitem With List        | df[["c", "d"]] = [[7, 8, 9], [10, 11, 12]]            | Assigns multiple columns at once, either from other columns or external values.                                                     | ✅          |
| <a id="CAM-11"></a>CAM-11 | From Dictionary          | df = pd.DataFrame({'A': [1,2], 'B': [3,4]})           | Creates a DataFrame with the specified columns directly in the constructor.                                                         | ✅          |
| <a id="CAM-12"></a>CAM-12 | Concat                   | df = pd.concat([df, new_df], axis=1)                  | Combines columns from two DataFrames through horizontal concatenation.                                                              | ✅          |
| <a id="CAM-13"></a>CAM-13 | Join                     | df = df.join(other_df)                                | Adds columns from another DataFrame based on index alignment.                                                                       | ✅          |
| <a id="CAM-14"></a>CAM-14 | Merge                    | df = df.merge(df2, on='key')                          | Adds columns through merging DataFrames on common columns or indices.                                                               | ✅          |
| <a id="CAM-15"></a>CAM-15 | From Eval                | df.eval('C = A * 2', inplace=True)                    | Creates columns using string expressions evaluated against the DataFrame.                                                           | ✅          |
| <a id="CAM-16"></a>CAM-16 | From Query Results       | df['new'] = df.query('A > 0')['B']                    | Assigns values from a filtered subset of another column.                                                                            | ✅          |
| <a id="CAM-17"></a>CAM-17 | Conditional Assignment   | df.loc[df['A'] > 0, 'B'] = 1                          | Updates columns only for rows matching a condition.                                                                                 | ✅          |
| <a id="CAM-18"></a>CAM-18 | Copy From Another Column | df['B'] = df['A'].copy()                              | Creates an explicit copy of another column.                                                                                         | ✅          |
| <a id="CAM-19"></a>CAM-19 | Transform Operations     | df['B'] = df['A'].apply(lambda x: x*2)                | Creates columns from transformations applied to existing columns.                                                                   | ✅          |
| <a id="CAM-20"></a>CAM-20 | Expanding Columns        | df[['A','B']] = df['combined'].str.split(expand=True) | Creates multiple columns from string operations that expand data.                                                                   | ✅          |
| <a id="CAM-21"></a>CAM-21 | From Groupby             | df['new'] = df.groupby('A')['B'].transform('mean')    | Creates columns containing aggregated results broadcast back to the original DataFrame's shape.                                     | ✅          |
| <a id="CAM-22"></a>CAM-22 | From Pivot               | df.pivot(columns='A')                                 | Creates multiple columns through pivot operations that reshape the DataFrame.                                                       | ✅          |
| <a id="CAM-23"></a>CAM-23 | From Unstack             | df = df.unstack()                                     | Converts index levels to columns in a multi-index DataFrame.                                                                        | ✅          |
| <a id="CAM-24"></a>CAM-24 | From Pd.Get_Dummies      | df = pd.get_dummies(df, columns=['A'])                | Creates multiple binary indicator columns from categorical columns.                                                                 | ✅          |
| <a id="CAM-25"></a>CAM-25 | Update Method            | df.update(other_df[['A']])                            | Updates existing columns with values from another DataFrame.                                                                        | ✅          |
| <a id="CAM-26"></a>CAM-26 | Combine_First            | df = df.combine_first(other)                          | The result has the union of both frames' columns.                                                                                   | ✅          |
| <a id="CAM-27"></a>CAM-27 | From Groupby Aggregation | df.groupby('A').agg(total=('B', 'sum')).reset_index() | Creates a DataFrame whose columns are the aggregated (and, after reset_index or with as_index=False, the key) columns.              | ✅          |

### column_removal_methods

| id                        | title             | code                                               | description                                                                                                                                | supported   |
|:--------------------------|:------------------|:---------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------|:------------|
| <a id="CRM-1"></a>CRM-1   | Del Statement     | del df['A']                                        | In-place removal of a column using the Python del statement.                                                                               | ✅          |
| <a id="CRM-2"></a>CRM-2   | Drop Method       | df = df.drop('A', axis=1)                          | Returns a new DataFrame with the specified column removed.                                                                                 | ✅          |
| <a id="CRM-3"></a>CRM-3   | Drop With Columns | df = df.drop(columns=['A', 'B'])                   | More explicit way to drop columns using the columns parameter.                                                                             | ✅          |
| <a id="CRM-4"></a>CRM-4   | Drop Multiple     | df = df.drop(['A','B'], axis=1)                    | Removes multiple columns at once using a list of column names.                                                                             | ✅          |
| <a id="CRM-5"></a>CRM-5   | Pop Method        | removed = df.pop('A')                              | Removes a column from the DataFrame and returns it as a Series.                                                                            | ✅          |
| <a id="CRM-6"></a>CRM-6   | Assign None       | df = df.assign(col=None)                           | Does not remove the column: it keeps it with every value set to None.                                                                      | ✅          |
| <a id="CRM-7"></a>CRM-7   | Select Subset     | df = df[['A', 'B']]                                | Keeps only the specified columns, effectively removing all others.                                                                         | ✅          |
| <a id="CRM-8"></a>CRM-8   | Loc Selection     | df = df.loc[:, ['A', 'B']]                         | Label-based selection that keeps only the specified columns.                                                                               | ✅          |
| <a id="CRM-9"></a>CRM-9   | Iloc Selection    | df = df.iloc[:, [0, 1]]                            | Position-based selection that keeps only columns at specified indices.                                                                     | ✅          |
| <a id="CRM-10"></a>CRM-10 | Boolean Mask      | df = df.loc[:, ~df.columns.str.startswith('temp')] | Uses boolean masking to remove columns based on conditions.                                                                                | ✅          |
| <a id="CRM-11"></a>CRM-11 | Filter Method     | df = df.filter(regex='^[AB]')                      | Keeps columns that match certain patterns, removing all others.                                                                            | ✅          |
| <a id="CRM-12"></a>CRM-12 | Drop_Duplicates   | df = df.T.drop_duplicates().T                      | Can indirectly remove columns when applied after transposing.                                                                              | ✅          |
| <a id="CRM-13"></a>CRM-13 | Reindex           | df = df.reindex(columns=['A','B'])                 | Keeps only specified columns and reorders them, removing all others.                                                                       | ✅          |
| <a id="CRM-14"></a>CRM-14 | Set_Index         | df = df.set_index('A')                             | Moves the key columns into the index (unless drop=False); missing keys are reported, and reset_index() turns the levels back into columns. | ✅          |

### edge_cases

| id                      | title                                  | code                                                                               | description                                                                                                                          | supported   |
|:------------------------|:---------------------------------------|:-----------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:------------|
| <a id="EC-1"></a>EC-1   | Multiindex Columns                     | df.columns = pd.MultiIndex.from_tuples([('A', 'one'), ('A', 'two'), ('B', 'one')]) | Creates complex hierarchical column structures that require special handling.                                                        | ✅          |
| <a id="EC-2"></a>EC-2   | Rename Operations                      | df = df.rename(columns={'old': 'new'})                                             | Changes column names while preserving their data and position.                                                                       | ✅          |
| <a id="EC-3"></a>EC-3   | Set Operations                         | df.columns = ['A', 'B', 'C']                                                       | Completely replaces the column structure with a new set of names.                                                                    | ✅          |
| <a id="EC-4"></a>EC-4   | Arithmetic Operations                  | df['C'] = df['A'] + df['B']                                                        | Creates new columns through arithmetic operations on existing columns.                                                               | ✅          |
| <a id="EC-5"></a>EC-5   | String Accessor                        | df[['first', 'last']] = df['name'].str.split(expand=True)                          | Expands string content into multiple new columns.                                                                                    | ✅          |
| <a id="EC-6"></a>EC-6   | Json Normalization                     | pd.json_normalize(data)                                                            | Creates columns with nested names from hierarchical data.                                                                            | ✅          |
| <a id="EC-7"></a>EC-7   | Pivot Operations                       | df.pivot_table(index='date', columns='category', values='amount')                  | Dramatically reshapes the column structure based on unique values.                                                                   | ✅          |
| <a id="EC-8"></a>EC-8   | Stack/Unstack                          | df = df.stack().unstack(level=0)                                                   | Converts between index levels and columns, potentially changing column names.                                                        | ✅          |
| <a id="EC-9"></a>EC-9   | Transpose                              | df = df.T                                                                          | Swaps rows and columns, turning row indices into column names.                                                                       | ✅          |
| <a id="EC-10"></a>EC-10 | Column Assignment In Chain             | df.assign(B=1).assign(C=lambda x: x['B']*2)                                        | Creates columns that depend on columns created earlier in the same chain.                                                            | ✅          |
| <a id="EC-11"></a>EC-11 | Non-String Column Labels               | df = pd.DataFrame({0: [1], 1: [2]})                                                | Integer labels from int keys, positional data or header=None; 0 != '0'.                                                              | ✅          |
| <a id="EC-12"></a>EC-12 | Shape-Preserving Methods And Operators | d = df.shift(); d = df * 2; d = df.rolling(3).mean()                               | Element-wise, cumulative and window results keep the columns (corr/describe/agg a subset).                                           | ✅          |
| <a id="EC-13"></a>EC-13 | Column Arguments                       | df.explode('A')                                                                    | Labels passed to explode, duplicated(subset=), value_counts(subset=), to_csv(columns=) or read with df.at[row, 'A'] must be columns. | ✅          |
| <a id="EC-14"></a>EC-14 | Attribute-Style Column Access          | df.col.sum()                                                                       | df.col reads column 'col' unless it's a DataFrame attribute; unknown names raise AttributeError.                                     | ✅          |
| <a id="EC-15"></a>EC-15 | Frames Returned By Local Functions     | def load(path): return pd.read_csv(path, usecols=['A'])                            | Local helpers check known DataFrame arguments, propagate mutations and track returned columns through direct calls and .pipe().      | ✅          |
| <a id="EC-16"></a>EC-16 | Labels From Constants And Loops        | cols = ['A', 'B']; df[cols]; for c in cols: df[c]                                  | Labels held by named lists or strings, or taken by a loop over a literal collection; lists that may change are unknown.              | ✅          |

Note: the full list of supported features can be found [here](https://frame-check.github.io/frame-check/features/).

---

 Born at [PyconHK 2025](https://pycon.hk/)
 ![](https://pycon.hk/_next/image?url=%2F_next%2Fstatic%2Fmedia%2Flogo.ebd84d16.png&w=256&q=75)
