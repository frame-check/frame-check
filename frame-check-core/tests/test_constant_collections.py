"""Column labels from named constants and from loops over literal collections."""

import pytest
from frame_check_core.checker import Checker

HEADER = 'import pandas as pd\ndf = pd.DataFrame({"a": [1], "b": [2], "k": ["x"]})\n'


def check(body: str) -> Checker:
    return Checker.check(HEADER + body)


def missing(fc: Checker) -> list[str]:
    """The quoted labels reported, one per diagnostic."""
    labels = []
    for diag in fc.diagnostics:
        first = diag.message.split("'")
        labels.append(first[1] if len(first) > 1 else diag.message)
    return labels


# --- Named collections ---


@pytest.mark.parametrize(
    "use",
    [
        "df[cols]",
        "df.loc[:, cols]",
        "df.drop(columns=cols)",
        "df.sort_values(cols)",
        "df.sort_values(by=cols)",
        "df.assign(q=1)[cols]",
    ],
)
def test_named_list_is_checked(use: str):
    fc = check(f'cols = ["a", "zz"]\n{use}\n')
    assert missing(fc) == ["zz"]


def test_named_list_selection_is_tracked():
    fc = check('cols = ["a", "b"]\ndf2 = df[cols]\ndf2["k"]\n')
    assert set(fc.dfs["df2"].columns) == {"a", "b"}
    assert missing(fc) == ["k"]


def test_named_list_assignment_adds_the_columns():
    fc = check('cols = ["x", "y"]\ndf[cols] = 1\ndf["x"]\ndf["zz"]\n')
    assert missing(fc) == ["zz"]


@pytest.mark.parametrize(
    "use", ["df[c]", "df.loc[:, c]", "df.assign(q=1)[c]", 'df[c] + df["a"]']
)
def test_named_label_is_checked(use: str):
    fc = check(f'c = "zz"\n{use}\n')
    assert missing(fc) == ["zz"]


def test_named_integer_label():
    fc = Checker.check(
        "import pandas as pd\ndf = pd.DataFrame([[1, 2]])\ni = 5\ndf[i]\n"
    )
    assert [d.message.splitlines()[0] for d in fc.diagnostics] == [
        "Column 5 does not exist on DataFrame 'df'."
    ]


def test_tuple_is_a_single_key():
    # df[("a", "b")] looks up the column ("a", "b"), not two columns
    fc = check('cols = ("a", "zz")\ndf[cols]\ndf.loc[:, cols]\n')
    assert fc.diagnostics == []


def test_tuple_in_label_arguments():
    fc = check('cols = ("a", "zz")\ndf.sort_values(by=cols)\n')
    assert missing(fc) == ["zz"]


def test_reads_dont_make_the_list_unknown():
    fc = check(
        'cols = ["a", "zz"]\n'
        "print(len(cols), cols[0], 'a' in cols, sorted(cols), f'{cols}')\n"
        "for c in cols:\n    pass\n"
        "if cols:\n    pass\n"
        "df[cols + ['b']]\n"
        "df[cols]\n"
    )
    assert missing(fc) == ["zz"]


@pytest.mark.parametrize(
    "change",
    [
        'cols.append("x")',
        'cols.remove("zz")',
        "cols.sort()",
        'cols[1] = "b"',
        "del cols[1]",
        'cols += ["b"]',
        "fix(cols)",
        "other = cols",
        "other = [cols]",
        "d = {'k': cols}",
        "obj.cols = cols",
        "x = cols or []",
        "(cols2 := cols)",
        "df.apply(f, args=(cols,))",
    ],
)
def test_possibly_changed_lists_are_unknown(change: str):
    """Any use but a read may change the list in place, even later."""
    for code in (
        f'cols = ["a", "zz"]\n{change}\ndf[cols]\ndf.drop(columns=cols)\n',
        f'cols = ["a", "zz"]\ndf[cols]\ndf.drop(columns=cols)\n{change}\n',
    ):
        fc = check(code)
        assert fc.diagnostics == [], code


def test_change_in_a_later_function_makes_the_list_unknown():
    fc = check(
        'COLS = ["a", "zz"]\n'
        "def main():\n"
        '    d = pd.DataFrame({"a": [1]})\n'
        "    return d[COLS]\n"
        "def fix():\n"
        '    COLS.remove("zz")\n'
    )
    assert fc.diagnostics == []


def test_module_constant_in_a_function():
    fc = check(
        'COLS = ["a", "zz"]\n'
        "def main():\n"
        '    d = pd.DataFrame({"a": [1]})\n'
        "    return d[COLS]\n"
    )
    assert missing(fc) == ["zz"]


def test_name_rebound_later_is_unknown_in_functions():
    """The function may run after the name is rebound."""
    fc = check(
        'C = "zz"\n'
        "def main():\n"
        '    d = pd.DataFrame({"a": [1]})\n'
        "    return d[C]\n"
        'C = "a"\n'
    )
    assert fc.diagnostics == []


def test_local_list_returned_is_unknown():
    fc = check(
        "def g():\n"
        '    cols = ["a", "zz"]\n'
        '    d = pd.DataFrame({"a": [1]})\n'
        "    d[cols]\n"
        "    return cols\n"
    )
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "code",
    [
        'C = "zz"\ndef f():\n    global C\n    C = "a"\nf()\ndf[C]\n',
        'def f():\n    global C\n    C = "a"\nC = "zz"\nf()\ndf[C]\n',
        (
            "def outer():\n"
            '    c = "zz"\n'
            "    def inner():\n"
            "        nonlocal c\n"
            '        c = "a"\n'
            "    inner()\n"
            '    d = pd.DataFrame({"a": [1]})\n'
            "    d[c]\n"
        ),
    ],
)
def test_global_and_nonlocal_names_are_unknown(code: str):
    assert check(code).diagnostics == []


@pytest.mark.parametrize(
    "code",
    [
        'if x:\n    cols = ["a"]\ndf[cols]\n',
        'cols = ["a", "zz"]\nif x:\n    cols = ["a"]\ndf[cols]\n',
        'cols = ["a"]\nfor i in items:\n    df[cols]\n    cols = ["zz"]\n',
        'cols = ["a", "zz"]\nfor cols in groups:\n    df[cols]\n',
    ],
)
def test_rebound_names_are_unknown(code: str):
    assert check(code).diagnostics == []


def test_same_list_in_both_branches_is_kept():
    fc = check(
        'if x:\n    cols = ["a", "zz"]\nelse:\n    cols = ["a", "zz"]\ndf[cols]\n'
    )
    assert missing(fc) == ["zz"]


# --- Loops over literal collections ---


@pytest.mark.parametrize(
    "loop",
    [
        'for c in ["a", "zz"]:',
        'for c in ("a", "zz"):',
        'for c in {"a", "zz"}:',
        'for c in {"a": 1, "zz": 2}:',
        'for c in {"a": 1, "zz": 2}.keys():',
        'for c, v in {"a": 1, "zz": 2}.items():',
        'for i, c in enumerate(["a", "zz"]):',
        'cols = ["a", "zz"]\nfor c in cols:',
        'cols = ("a", "zz")\nfor c in cols:',
        'mapping = {"a": "x", "zz": "y"}\nfor c, new in mapping.items():',
    ],
)
def test_loop_reads_every_label(loop: str):
    fc = check(f"{loop}\n    print(df[c].sum())\n")
    assert missing(fc) == ["zz"]


@pytest.mark.parametrize(
    "read",
    ["df[c]", "df.loc[:, c]", "df.assign(q=1)[c]", 'df["a"] + df[c]'],
)
def test_loop_read_positions(read: str):
    fc = check(f'for c in ["a", "zz"]:\n    x = {read}\n')
    assert missing(fc) == ["zz"]


@pytest.mark.parametrize(
    "comprehension",
    [
        '[df[c] for c in ["a", "zz"]]',
        '{df[c].sum() for c in ["a", "zz"]}',
        '{c: df[c] for c in ["a", "zz"]}',
        '[df[c] for c in ["a", "zz"] for i in range(3)]',
    ],
)
def test_comprehension_reads_every_label(comprehension: str):
    fc = check(f"x = {comprehension}\n")
    assert missing(fc) == ["zz"]


def test_every_missing_label_is_reported():
    fc = check('for c in ["a", "yy", "zz"]:\n    df[c]\n')
    assert sorted(missing(fc)) == ["yy", "zz"]


def test_loop_assignment_adds_every_label():
    fc = check(
        'for c in ["x", "y"]:\n    df[c] = 1\n    df[c]\ndf["x"]\ndf["y"]\ndf["zz"]\n'
    )
    assert set(fc.dfs["df"].columns) == {"a", "b", "k", "x", "y"}
    assert missing(fc) == ["zz"]


def test_loop_indexer_assignment_adds_every_label():
    fc = check('for c in ["x", "y"]:\n    df.loc[:, c] = 0\ndf["y"]\n')
    assert fc.diagnostics == []
    assert {"x", "y"} <= set(fc.dfs["df"].columns)


def test_loop_column_from_earlier_iteration():
    # The second iteration reads the column the first one added
    fc = check('for c in ["a", "zz"]:\n    df[c]\n    df["zz"] = 1\n')
    assert fc.diagnostics == []


def test_loop_rewrites_existing_columns():
    fc = check('for c in ["a", "b"]:\n    df[c] = df[c] * 2\n')
    assert fc.diagnostics == []
    assert set(fc.dfs["df"].columns) == {"a", "b", "k"}


def test_loop_rewriting_a_missing_column():
    """An iteration only adds its own label: reading it first fails."""
    fc = check('for c in ["a", "zz"]:\n    df[c] = df[c].astype(str)\ndf["zz"]\n')
    assert missing(fc) == ["zz"]
    assert fc.diagnostics[0].region.start.row == 4


def test_loop_reads_other_labels_before_they_are_added():
    # The first iteration reads "x" before any iteration added it
    fc = check('for c in ["x", "y"]:\n    df["x"]\n    df[c] = 1\n')
    assert missing(fc) == ["x"]


@pytest.mark.parametrize(
    "code",
    [
        # Skipped for some labels: every label may be added before a read
        'for c in ["x", "y"]:\n    if c == "y":\n        df["x"]\n    df[c] = 1\n',
        'for c in ["x", "y"]:\n    if c in df:\n        df[c]\n    df[c] = 1\n',
        # An enclosing loop may run the assignments before the reads
        (
            "for i in items:\n"
            "    if i:\n"
            '        for c in ["x", "y"]:\n'
            "            df[c]\n"
            "    else:\n"
            '        for c in ["x", "y"]:\n'
            "            df[c] = 1\n"
        ),
    ],
)
def test_loop_assignments_widen_unchecked_loops(code: str):
    assert check(code).diagnostics == []


def test_empty_literal_loop_never_runs():
    fc = check('for c in []:\n    df[c] = 1\n    del df["a"]\ndf["a"]\n')
    assert fc.diagnostics == []
    assert set(fc.dfs["df"].columns) == {"a", "b", "k"}


def test_loop_variable_is_unknown_after_the_loop():
    fc = check('for c in ["a", "zz"]:\n    pass\ndf[c]\n')
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "body",
    [
        "    if c in df:\n        df[c]\n",
        "    if c in df.columns:\n        df[c] = df[c].fillna(0)\n",
        "    if c not in df:\n        continue\n    df[c]\n",
        "    ok = c in df.columns\n    if ok:\n        df[c]\n",
        "    s = flags[c]\n    if s:\n        df[c]\n",
        "    x = df[c] if c != 'zz' else None\n",
        "    x = c in df and df[c]\n",
        "    df[c]\n    break\n",
        "    try:\n        df[c]\n    except KeyError:\n        pass\n",
        "    with suppress(KeyError):\n        df[c]\n",
        "    for v in groups.get(c, []):\n        df[c]\n",
        "    match c:\n        case 'a':\n            df[c]\n",
        "    def f():\n        return df[c]\n",
        "    fs.append(lambda: df[c])\n",
        "    df.get(c)\n",
        "    c = c.upper()\n    df[c]\n",
    ],
)
def test_loop_reads_that_may_be_skipped_are_not_checked(body: str):
    fc = check(f'for c in ["a", "zz"]:\n{body}')
    assert fc.diagnostics == []


@pytest.mark.parametrize(
    "comprehension",
    [
        '[df[c] for c in ["a", "zz"] if c in df]',
        '[df[c] if c in df else None for c in ["a", "zz"]]',
        'any(df[c].isna().any() for c in ["a", "zz"])',
        'next(df[c] for c in ["a", "zz"])',
        '[lambda: df[c] for c in ["a", "zz"]]',
        '[df[c] for c in ["a", "zz"] for v in groups[c]]',
    ],
)
def test_comprehension_reads_that_may_be_skipped(comprehension: str):
    assert check(f"x = {comprehension}\n").diagnostics == []


def test_frame_reads_in_conditions_dont_skip():
    """`df[c]` in a condition raises for a missing `c` anyway."""
    fc = check('for c in ["a", "zz"]:\n    if df[c].sum() > 0:\n        print(c)\n')
    assert missing(fc) == ["zz"]


@pytest.mark.parametrize(
    "loop",
    [
        "for c in df.columns:",
        "for c in cols:",
        "for c in list(df):",
        'for c in "ab":',
        'for c in ["a", other]:',
        'for c in [*names, "zz"]:',
        'for c in {**m, "zz": 1}:',
        "for c, v in df.items():",
    ],
)
def test_unknown_iterables_stay_silent(loop: str):
    fc = check(f"{loop}\n    df[c]\n")
    assert fc.diagnostics == []


def test_mutated_mapping_is_unknown():
    fc = check('m = {"a": 1}\nm["zz"] = 2\nfor k in m:\n    df[k]\n')
    assert fc.diagnostics == []


def test_loop_over_dict_values_is_unknown():
    fc = check('for c in {"x": "zz"}.values():\n    df[c]\n')
    assert fc.diagnostics == []


def test_loop_methods_dont_take_every_label():
    """Handlers see the loop variable as unknown, not as all its labels."""
    fc = check(
        'for c in ["a", "b"]:\n'
        "    x = df.drop(columns=c)\n"
        '    if c == "a":\n'
        '        x["b"]\n'
    )
    assert fc.diagnostics == []


def test_shadowed_enumerate():
    fc = check(
        "def enumerate(x):\n    return x\n"
        'for i, c in enumerate(["a", "zz"]):\n    df[c]\n'
    )
    assert fc.diagnostics == []


def test_nested_loops():
    fc = check(
        'for c in ["a", "b"]:\n    for d in ["k", "zz"]:\n        x = df[c] + df[d]\n'
    )
    assert missing(fc) == ["zz"]
