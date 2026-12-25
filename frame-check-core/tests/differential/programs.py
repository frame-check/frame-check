"""Random pandas programs, for finding differences nobody thought of."""

import random
from pathlib import Path
from string import Template

from harness import PRELUDE, Outcome, difference, execute

# In the templates below, $v and $w are frames, $c and $e column names, and
# $flag is a condition the checker can't resolve.
FRAMES = ["df", "d2", "d3"]
COLUMNS = ["a", "b", "c", "d", "k", "e", "h", "t", "v", "index"]
FLAGS = ["T", "F"]

SETUP = """\
T, F = bool(1), bool(0)
class CM:
    def __enter__(self): return 1
    def __exit__(self, *a): return False
def h_add(x):
    x["h"] = 1
    return x
def h_drop(x):
    return x.drop(columns=["a"])
def h_copy(x):
    x = x.copy()
    x["h2"] = x["a"]
    return x
def h_select(x):
    y = x[["k", "a"]]
    return y
def h_two(x, y):
    x["t"] = 1
    return y
def h_rename(x):
    x.rename(columns={"b": "bb"}, inplace=True)
def h_maybe(x, f):
    if f:
        return x
    return x.assign(w=1)
def h_new():
    q = pd.DataFrame({"a": [1, 2], "m": [1, 2]})
    return q
df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "k": [1, 1]})
d2 = pd.DataFrame({"k": [1, 2], "c": [5, 6]})
d3 = pd.DataFrame({"a": [1, 2], "d": [7, 8]})
"""

# With the feature "unknown": the same frames, but the checker can't know
# their columns
UNKNOWN_SETUP = """\
def h_load(x: pd.DataFrame) -> pd.DataFrame:
    return x.copy()
df = pd.DataFrame(df.to_dict("list"))
d2 = h_load(d2)
d3: pd.DataFrame = eval("d3")
"""
UNKNOWN_EXPRESSIONS = [
    '$v[["$c", "$e"]]',
    '$v[["$c", "$e"]].copy()',
    '$v.loc[:, ["$c", "$e"]]',
    '$v.loc[$v["$c"] > 0, ["$c", "$e"]]',
    '$v.sort_values("$c")[["$c"]]',
    'h_load($v)',
    'pd.DataFrame($v.to_dict("list"))',
]  # fmt: skip
UNKNOWN_STATEMENTS = [
    '$v = $v[["$c", "$e"]]',
    '$v.columns = list("abcdefgh")[:$v.shape[1]]',
    '$v.columns = ["$c", "$e"]',
    '$v.columns = ["$c", "$e", "z"]',
    "$v = $v.T.T",
]

EXPRESSIONS = [
    '$v',
    '$v.copy()',
    # Constructors
    'pd.DataFrame({"$c": [1, 2], "$e": [3, 4]})',
    'pd.DataFrame($v)',
    'pd.DataFrame($v, columns=["$c", "$e"])',
    'pd.DataFrame({"$c": $v["$e"]})',
    # Selecting columns
    '$v[["$c"]]',
    '$v[["$c", "$e"]]',
    '$v.loc[:, ["$c"]]',
    '$v.loc[$v["$c"] > 0, ["$c", "$e"]]',
    '$v.loc[:, $v.columns != "$c"]',
    '$v.loc[:, ~$v.columns.isin(["$c"])]',
    '$v.filter(like="$c")',
    '$v.filter(["$c", "$e"])',
    '$v.reindex(columns=["$c", "$e"])',
    '$v.reindex(["$c", "$e"], axis=1)',
    # Selecting rows
    '$v[$v["$c"] > 0]',
    '$v.query("$c > 0")',
    '$v.head(1)',
    '$v.iloc[:1]',
    '$v.nlargest(1, "$c")',
    '$v.sort_values("$c")',
    '$v.sort_values(["$c", "$e"])',
    '$v.drop_duplicates(subset=["$c"])',
    '$v.dropna(subset=["$c"])',
    # Adding, removing and renaming columns
    '$v.assign($c=1)',
    '$v.assign($c=lambda z: z["$e"])',
    '$v.eval("$c = $e + 1")',
    '$v.drop(columns=["$c"])',
    '$v.drop("$c", axis=1)',
    '$v.rename(columns={"$c": "$e"})',
    '$v.rename(columns=str.upper)',
    '$v.add_prefix("p")',
    '$v.add_suffix("_s")',
    '$v.set_axis(list("xy"), axis=1)',
    # The index
    '$v.reset_index()',
    '$v.reset_index(drop=True)',
    '$v.reset_index(names="$c")',
    '$v.set_index("$c")',
    '$v.set_index(["$c", "$e"])',
    '$v.set_index("$c").reset_index()',
    '$v.rename_axis("ix")',
    # Combining frames
    '$v.merge($w)',
    '$v.merge($w, on="$c")',
    '$v.merge($w, on="$c", suffixes=("", "_r"))',
    '$v.merge($w, left_on="$c", right_on="$e")',
    '$v.merge($w, how="cross")',
    'pd.merge($v, $w, on="$c", how="left", indicator=True)',
    '$v.join($w, rsuffix="_j")',
    '$v.join($w, lsuffix="_l", rsuffix="_j")',
    '$v.join($w.set_index("$c"), on="$c", rsuffix="_j")',
    'pd.concat([$v, $w])',
    'pd.concat([$v, $w], ignore_index=True)',
    'pd.concat([$v, $w], join="inner")',
    'pd.concat([$v, $w], axis=1)',
    '$v.combine_first($w)',
    # Grouping
    '$v.groupby("$c").sum()',
    '$v.groupby("$c").first()',
    '$v.groupby("$c").nunique()',
    '$v.groupby("$c").head(1)',
    '$v.groupby("$c").cumsum()',
    '$v.groupby("$c").sum().reset_index()',
    '$v.groupby("$c", as_index=False).sum()',
    '$v.groupby("$c", as_index=False).size()',
    '$v.groupby("$c", as_index=False)["$e"].sum()',
    '$v.groupby("$c")["$e"].sum().reset_index()',
    '$v.groupby("$c")["$e"].value_counts().reset_index()',
    '$v.groupby("$c")[["$e"]].mean()',
    '$v.groupby("$c")[["$e"]].transform("sum")',
    '$v.groupby("$c").agg({"$e": "sum"})',
    '$v.groupby("$c").agg(n=("$e", "count")).reset_index()',
    '$v.groupby("$c").size().reset_index()',
    '$v.groupby("$c").size().reset_index(name="n")',
    '$v.groupby(["$c", "$e"]).size().to_frame("n")',
    # Reshaping
    '$v.T',
    '$v.explode("$c")',
    '$v.melt(id_vars=["$c"])',
    '$v.melt(id_vars="$c", value_vars=["$e"], value_name="v")',
    '$v.pivot_table(index="$c")',
    '$v.stack().reset_index()',
    '$v["$c"].to_frame()',
    '$v["$c"].value_counts().reset_index()',
    '$v.value_counts(["$c"]).reset_index()',
    '$v.mean().reset_index()',
    # Computing
    '$v * 2',
    '$v + $w',
    '-$v',
    '$v.fillna(0)',
    '$v.astype(float)',
    '$v.describe()',
    '$v.corr()',
    '$v.rank()',
    '$v.shift(1)',
    '$v.rolling(2).sum()',
    '$v.agg(["sum", "mean"])',
]  # fmt: skip

# Methods chained to an expression
CHAINED = [
    '.copy()',
    '.head()',
    '.drop(columns="$c")',
    '.assign($c=1)',
    '.rename(columns={"$c": "$e"})',
    '.reset_index()',
    '.set_index("$c")',
    '.groupby("$c").sum()',
    '[["$c"]]',
]  # fmt: skip

STATEMENTS = [
    '$v = $w',
    '$v, $w = $w, $v',
    'print($v["$c"])',
    # Changing columns
    '$v["$c"] = 1',
    '$v["$c"] += 1',
    '$v["$c"] = $v["$e"]',
    '$v[["$c", "$e"]] = 0',
    '$v["$c"], $v["$e"] = 1, 2',
    '$v.loc[:, "$c"] = 3',
    '$v.columns = ["$c", "$e"]',
    'del $v["$c"]',
    '$v.pop("$c")',
    's = $v.pop("$c")',
    # In place
    '$v.insert(0, "$c", 5)',
    '$v.drop(columns="$c", inplace=True)',
    '$v.rename(columns={"$c": "$e"}, inplace=True)',
    '$v.reset_index(inplace=True)',
    '$v.set_index("$c", inplace=True)',
    '$v.sort_values("$c", inplace=True)',
    '$v.eval("$c = $e", inplace=True)',
    # Rebinding
    '$v = $v.drop(columns="$c")',
    '$v = $v.rename(columns={"$c": "$e"})',
    '$v = $v.assign($c=$v["$e"])',
]  # fmt: skip

# With the feature "helpers"
HELPER_EXPRESSIONS = [
    "h_new()",
    "h_add($v)",
    "h_add($v.copy())",
    "h_drop($v)",
    "h_drop($v.assign($c=1))",
    "h_copy($v)",
    "h_copy(h_add($v))",
    "h_select($v)",
    "h_two($v, $w)",
    "h_two($v, $v)",
]
HELPER_STATEMENTS = ["h_add($v)", "h_rename($v)", "h_two($v, $w)"]

# With other features, which are off by default because the checker is known
# to be wrong about them
CONDITIONAL_EXPRESSIONS = ["($v if $flag else $w)"]
MAYBE_EXPRESSIONS = ["h_maybe($v, $flag)"]
INDEX_NAME_STATEMENTS = ['$v.index.name = "$c"']

FEATURES = {
    "flow": "if, for, while, try, with and match blocks",
    "helpers": "calls of functions that use or change their arguments",
    "exits": "break, continue, and loops that don't run",
    "conditional": "conditional expressions",
    "maybe": "functions returning their argument on one path",
    "index-names": "naming the index",
    "unknown": "frames with columns the checker doesn't know at first",
}


def indent(lines: list[str]) -> list[str]:
    return [f"    {line}" for line in lines]


class Generator:
    """Writes random statements, which may well fail."""

    def __init__(self, seed: int, features: frozenset[str]) -> None:
        self.random = random.Random(seed)
        self.features = features
        self.loops = 0
        self.expressions = list(EXPRESSIONS)
        self.statements = list(STATEMENTS)
        if "helpers" in features:
            self.expressions += HELPER_EXPRESSIONS * 2
            self.statements += HELPER_STATEMENTS * 2
        if "maybe" in features:
            self.expressions += MAYBE_EXPRESSIONS * 4
        if "conditional" in features:
            self.expressions += CONDITIONAL_EXPRESSIONS * 4
        if "unknown" in features:
            self.expressions += UNKNOWN_EXPRESSIONS * 4
            self.statements += UNKNOWN_STATEMENTS * 2
        if "index-names" in features:
            self.statements += INDEX_NAME_STATEMENTS

    def fill(self, template: str) -> str:
        choice = self.random.choice
        return Template(template).substitute(
            v=choice(FRAMES),
            w=choice(FRAMES),
            c=choice(COLUMNS),
            e=choice(COLUMNS),
            flag=choice(FLAGS),
        )

    def expression(self) -> str:
        expression = self.fill(self.random.choice(self.expressions))
        if self.random.random() < 0.25:
            chained = self.fill(self.random.choice(CHAINED))
            return f"({expression}){chained}"
        return expression

    def simple_statement(self) -> str:
        if self.random.random() < 0.3:
            targets = self.fill(self.random.choice(["$v"] * 7 + ["$v = $w"]))
            return f"{targets} = {self.expression()}"
        return self.fill(self.random.choice(self.statements))

    def block(self, depth: int, in_loop: bool) -> list[str]:
        lines: list[str] = []
        for _ in range(self.random.randint(1, 3)):
            lines += self.statement(depth + 1, in_loop)
        if in_loop and "exits" in self.features and self.random.random() < 0.2:
            lines.append(
                self.fill("if $flag: ") + self.random.choice(["break", "continue"])
            )
        return indent(lines)

    def statement(self, depth: int = 0, in_loop: bool = False) -> list[str]:
        if depth == 2 or "flow" not in self.features or self.random.random() > 0.3:
            return [self.simple_statement()]

        def block(in_loop: bool = in_loop) -> list[str]:
            return self.block(depth, in_loop)

        match self.random.choice(
            [
                "if",
                "if-else",
                "for",
                "for-column",
                "while",
                "try",
                "try-else",
                "with",
                "match",
            ]
        ):
            case "if":
                return [self.fill("if $flag:"), *block()]
            case "if-else":
                return [self.fill("if $flag:"), *block(), "else:", *block()]
            case "for":
                counts = [0, 1, 2] if "exits" in self.features else [1, 2, 3]
                count = self.random.choice(counts)
                return [f"for i in range({count}):", *block(in_loop=True)]
            case "for-column":
                body = self.random.choice(
                    [
                        "$v[c] = 1",
                        "print($v[c])",
                        '$v[c + "_z"] = 1',
                        "$v = $w.drop(columns=c)",
                    ]
                )
                return [self.fill('for c in ["$c", "$e"]:'), self.fill(f"    {body}")]
            case "while":
                self.loops += 1
                n = f"n{self.loops}"
                # Not a counter: without its increment, which minimize() may
                # remove, the loop would never end
                return [
                    f"{n} = iter([1, 1, 0])",
                    f"while next({n}):",
                    *block(in_loop=True),
                ]
            case "try":
                raising = self.random.choice([[], ["    raise ValueError"]])
                return ["try:", *block(), *raising, "except ValueError:", *block()]
            case "try-else":
                return [
                    "try:",
                    *block(),
                    "except ValueError:",
                    *block(),
                    "else:",
                    *block(),
                    "finally:",
                    *block(),
                ]
            case "with":
                return ["with CM():", *block()]
            case _:
                subject, second = (
                    self.random.randint(0, 2),
                    self.random.choice(["1", "_"]),
                )
                return [f"match {subject}:", "    case 0:", *indent(block()),
                        f"    case {second}:", *indent(block())]  # fmt: skip


Statements = list[list[str]]


def assemble(statements: Statements, features: frozenset[str] = frozenset()) -> str:
    lines = [line for statement in statements for line in statement]
    setup = SETUP + UNKNOWN_SETUP if "unknown" in features else SETUP
    return PRELUDE + setup + "\n".join(lines) + "\n"


def problem(
    statements: Statements, features: frozenset[str], directory: Path
) -> str | None:
    """The difference on a program, or None if it's fine or doesn't run."""
    code = assemble(statements, features)
    outcome = execute(code, directory, trace=True)
    return None if outcome.error is not None else difference(code, outcome)


def find_problem(
    seed: int, features: frozenset[str], directory: Path, size: int = 9
) -> tuple[Statements, str] | None:
    """
    Grow a program that runs, until the checker is wrong about it.

    Statements that fail are left out, so most programs reach a state that
    takes several operations to get to.
    """
    generator = Generator(seed, features)
    statements: Statements = []
    for _ in range(size):
        candidate = [*statements, generator.statement()]
        code = assemble(candidate, features)
        outcome: Outcome = execute(code, directory, trace=True)
        if outcome.error is not None:
            continue
        statements = candidate
        if (found := difference(code, outcome)) is not None:
            return statements, found
    return None


def _smaller(statements: Statements) -> list[Statements]:
    """Programs with one statement, or one line of a block, less."""
    smaller = []
    for i, statement in enumerate(statements):
        before, after = statements[:i], statements[i + 1 :]
        smaller.append(before + after)
        if len(statement) > 1:
            smaller += [
                [*before, statement[:j] + statement[j + 1 :], *after]
                for j in range(len(statement))
            ]
            body = [line[4:] for line in statement if line.startswith("    ")]
            smaller.append([*before, body, *after])
    return smaller


def minimize(
    statements: Statements, found: str, features: frozenset[str], directory: Path
) -> Statements:
    """Remove what isn't needed for the same kind of difference."""
    kind = found.partition(":")[0]
    while True:
        for candidate in _smaller(statements):
            other = problem(candidate, features, directory)
            if other is not None and other.startswith(kind):
                statements = candidate
                break
        else:
            return statements
