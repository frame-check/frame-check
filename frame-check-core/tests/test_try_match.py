"""Tests for merging DataFrame schemas across try statements and match cases."""

from frame_check_core.checker import Checker

HEADER = "import pandas as pd\n"


def check(body: str) -> Checker:
    return Checker.check(HEADER + body)


def missing(checker: Checker) -> list[str]:
    return [d.message.split("\n")[0] for d in checker.diagnostics]


# try / except / else / finally


def test_column_dropped_in_try_may_still_exist_after_except():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    df = df.drop(columns="b")
except KeyError:
    pass
print(df["b"])
""")
    assert checker.diagnostics == []


def test_handler_starts_from_any_point_of_the_body():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    df["x"] = 1
    risky()
    df = df.drop(columns="x")
except ValueError:
    print(df["x"])
""")
    assert checker.diagnostics == []


def test_handler_sees_a_column_dropped_in_a_nested_block_of_the_body():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    if c:
        df["x"] = 1
        risky()
        df = df.drop(columns="x")
except ValueError:
    print(df["x"])
""")
    assert checker.diagnostics == []


def test_column_added_in_try_may_exist_after_it():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    df["b"] = load()
except ValueError:
    pass
print(df["b"])
""")
    assert checker.diagnostics == []


def test_column_added_in_handler_may_exist_after_it():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    risky()
except ValueError:
    df["b"] = 0
print(df["b"])
""")
    assert checker.diagnostics == []


def test_missing_column_after_try_is_reported_once():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    risky()
except ValueError:
    pass
else:
    print(df["z"])
finally:
    cleanup()
print(df["z"])
""")
    assert missing(checker) == [
        "Column 'z' does not exist on DataFrame 'df'.",
        "Column 'z' does not exist on DataFrame 'df'.",
    ]
    assert [d.region.start.row for d in checker.diagnostics] == [9, 12]


def test_missing_column_in_handler_is_reported():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    risky()
except ValueError:
    print(df["z"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_else_runs_after_the_whole_body():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    df = df.drop(columns="b")
except KeyError:
    pass
else:
    print(df["b"])
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_handler_ending_in_return_does_not_reach_the_code_after():
    checker = check("""
def f():
    df = pd.DataFrame({"a": [1], "b": [2]})
    try:
        df = df.drop(columns="b")
    except KeyError:
        return None
    return df["b"]
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_handler_ending_in_raise_does_not_reach_the_code_after():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    df = df.drop(columns="b")
except KeyError:
    log()
    raise
print(df["b"])
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_raise_in_handler_of_a_nested_try_may_be_caught():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    try:
        df = df.drop(columns="b")
    except KeyError:
        raise ValueError()
except ValueError:
    pass
print(df["b"])
""")
    assert checker.diagnostics == []


def test_body_ending_in_return_leaves_the_handlers():
    checker = check("""
def f():
    df = pd.DataFrame({"a": [1]})
    try:
        df["b"] = 1
        return df
    except KeyError:
        pass
    return df["b"]
""")
    # The handler may run after `b` was added
    assert checker.diagnostics == []


def test_finally_may_run_from_any_point():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    df = df.drop(columns="b")
finally:
    print(df["b"])
""")
    assert checker.diagnostics == []


def test_after_try_finally_without_handlers_the_body_completed():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    df = df.drop(columns="b")
finally:
    cleanup()
print(df["b"])
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_finally_effects_apply_after_the_statement():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    risky()
except ValueError:
    pass
finally:
    df["b"] = 1
    print(df["z"])
print(df["b"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_try_inside_if():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
if c:
    try:
        df = df.drop(columns="b")
    except KeyError:
        pass
    print(df["b"])
print(df["b"], df["z"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_try_inside_loop():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
for name in names:
    try:
        print(df["b"])
        df = df.drop(columns="b")
    except KeyError:
        continue
    print(df["z"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_nested_try_inside_loop():
    checker = check("""
df = pd.DataFrame({"a": [1]})
while cond():
    try:
        try:
            df["b"] = load()
        finally:
            print(df["z"])
    except ValueError:
        break
print(df["b"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_function_body_in_try_is_not_a_point_of_the_try():
    checker = check("""
df = pd.DataFrame({"a": [1]})
try:
    def f():
        df = pd.DataFrame({"x": [1]})
        return df
    risky()
except ValueError:
    print(df["x"])
""")
    assert missing(checker) == ["Column 'x' does not exist on DataFrame 'df'."]


def test_except_as_name_rebinds_it():
    checker = check("""
err = pd.DataFrame({"a": [1]})
try:
    risky()
except ValueError as err:
    print(err["z"])
""")
    assert checker.diagnostics == []


def test_try_star():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
try:
    df = df.drop(columns="b")
except* KeyError:
    pass
print(df["b"], df["z"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


# match


def test_each_case_starts_from_the_state_before_the_match():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
match x:
    case 1:
        df = df.drop(columns="b")
    case _:
        print(df["b"])
""")
    assert checker.diagnostics == []


def test_columns_after_match_are_the_union_of_cases():
    checker = check("""
df = pd.DataFrame({"a": [1]})
match x:
    case 1:
        df["b"] = 1
    case 2:
        df["c"] = 1
    case _:
        pass
print(df["b"], df["c"], df["z"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_column_dropped_in_every_case_is_reported_once():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
match x:
    case 1:
        df = df.drop(columns="b")
    case _:
        df = df.drop(columns=["b"])
print(df["b"])
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_without_irrefutable_case_no_case_may_match():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
match x:
    case 1:
        df = df.drop(columns="b")
    case 2:
        df = df.drop(columns="b")
print(df["b"])
""")
    assert checker.diagnostics == []


def test_bare_capture_is_irrefutable():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
match x:
    case 1:
        df = df.drop(columns="b")
    case other:
        df = df.drop(columns="b")
print(df["b"])
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_guarded_wildcard_is_not_irrefutable():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
match x:
    case 1:
        df = df.drop(columns="b")
    case _ if cond:
        df = df.drop(columns="b")
print(df["b"])
""")
    assert checker.diagnostics == []


def test_missing_column_in_guard_is_reported():
    checker = check("""
df = pd.DataFrame({"a": [1]})
match x:
    case 1 if df["z"].any():
        pass
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]


def test_cases_that_return_do_not_reach_the_code_after():
    checker = check("""
def f(x):
    df = pd.DataFrame({"a": [1], "b": [2]})
    match x:
        case 1:
            return df["b"]
        case _:
            df = df.drop(columns="b")
    return df["b"]
""")
    assert missing(checker) == ["Column 'b' does not exist on DataFrame 'df'."]


def test_captured_name_is_no_longer_a_tracked_frame():
    checker = check("""
df = pd.DataFrame({"a": [1]})
match load():
    case {"frame": df}:
        print(df["z"])
    case [*df]:
        pass
    case {**df}:
        pass
print(df["z"])
""")
    assert checker.diagnostics == []
    assert "df" not in checker.dfs


def test_match_inside_try_inside_loop():
    checker = check("""
df = pd.DataFrame({"a": [1], "b": [2]})
for x in xs:
    try:
        match x:
            case 1:
                df = df.drop(columns="b")
            case _:
                print(df["b"])
    except KeyError:
        pass
    print(df["z"])
""")
    assert missing(checker) == ["Column 'z' does not exist on DataFrame 'df'."]
