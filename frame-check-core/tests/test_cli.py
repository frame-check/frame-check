"""The `frame-check` command, run on files in a temporary directory."""

import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
from frame_check_core import main

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'
GOOD = FRAME + 'df["a"]\n'
BAD = FRAME + 'df["zz"]\n'


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    return tmp_path


def write(path: str, content: str | bytes) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content if isinstance(content, bytes) else content.encode())


def reported(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The files that have diagnostics, relative to the current directory."""
    return [
        Path(match).relative_to(Path.cwd().resolve()).as_posix()
        for match in re.findall(
            r"^(.+?):\d+:\d+: ", capsys.readouterr().out, flags=re.MULTILINE
        )
    ]


def test_exit_status(capsys):
    write("good.py", GOOD)
    write("bad.py", BAD)
    assert main(["good.py"]) == 0
    assert capsys.readouterr() == ("", "")
    assert main(["bad.py", "good.py"]) == 1
    assert reported(capsys) == ["bad.py"]


@pytest.mark.parametrize("argv", [[], ["--ignore", "tests/"], ["-n"]])
def test_no_paths_is_an_error(argv, capsys):
    assert main(argv) == 2
    assert "usage: frame-check" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["typo/", "typo", "typo.py", "typo/**/*.py", "", " "])
def test_missing_path_is_an_error(path, capsys):
    write("bad.py", BAD)
    assert main(["bad.py", path]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == f"Error: no such file or directory: {path!r}\n"


def test_directory_without_python_files(capsys):
    write("data/a.csv", "a\n1\n")
    assert main(["data"]) == 0
    assert capsys.readouterr().err == "No Python files found to check.\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["--ignore", "tests/", "."],
        [".", "--ignore", "tests/"],
        ["--ignore=tests", "."],
        ["--ignore", "tests/a.py", "--ignore", "tests/b.py", "."],
        ["-n", "--ignore", "tests/", "src/", "tests/"],
    ],
)
def test_ignore_takes_one_path(argv, capsys):
    write("src/a.py", BAD)
    write("tests/a.py", BAD)
    write("tests/b.py", BAD)
    assert main(argv) == 1
    assert reported(capsys) == ["src/a.py"]


def test_ignore_with_two_paths_is_an_error(capsys):
    """Until 0.1.0 it took any number of paths."""
    write("src/a.py", BAD)
    with pytest.raises(SystemExit) as exit_info:
        main(["src", "--ignore", "tests/", "docs/"])
    assert exit_info.value.code == 2
    assert "unrecognized arguments: docs/" in capsys.readouterr().err


def test_recursive_setting(capsys):
    write("src/a.py", BAD)
    write("src/sub/b.py", BAD)
    assert main(["src"]) == 1
    assert reported(capsys) == ["src/a.py", "src/sub/b.py"]
    main(["-n", "src"])
    assert reported(capsys) == ["src/a.py"]
    write("frame-check.toml", "recursive = false")
    main(["src"])
    assert reported(capsys) == ["src/a.py"]


def test_excluded_directory_is_excluded_when_not_recursive(capsys):
    write("frame-check.toml", 'recursive = false\nexclude = ["src/"]')
    write("src/sub/a.py", BAD)
    assert main(["src/sub"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("frame-check.toml", "exclude = [", "Invalid value"),
        ("frame-check.toml", b"\xff", "can't decode"),
        ("frame-check.toml", 'exclude = "tests/"', "must be a list of strings"),
        ("frame-check.toml", "exclude = [1]", "must be a list of strings"),
        ("frame-check.toml", "recursive = 0", "must be true or false"),
        ("pyproject.toml", "[tool", "Expected"),
        ("pyproject.toml", "[tool]\nframe-check = 1", "must be a table"),
    ],
)
def test_invalid_configuration_is_an_error(name, content, message, capsys):
    write("bad.py", BAD)
    write(name, content)
    assert main(["bad.py"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("Error loading configuration from ")
    assert name in err and message in err


def test_missing_configuration_is_an_error(capsys):
    write("bad.py", BAD)
    assert main(["-c", "typo.toml", "bad.py"]) == 2
    assert "typo.toml" in capsys.readouterr().err


def test_unknown_setting_is_a_warning(capsys):
    write("bad.py", BAD)
    write("pyproject.toml", "[tool.frame-check]\nexcludes = []")
    assert main(["bad.py"]) == 1
    assert "Warning: unknown setting `excludes`" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        b"\xef\xbb\xbf" + BAD.encode(),
        b"# coding: latin-1\n# \xe9\n" + BAD.encode(),
        ("# é\n" + BAD).encode(),
        BAD.replace("\n", "\r\n").encode(),
    ],
    ids=["byte order mark", "coding comment", "utf-8", "crlf"],
)
def test_encodings(content, capsys):
    write("bad.py", content)
    assert main(["bad.py"]) == 1
    out, err = capsys.readouterr()
    assert "Column 'zz' does not exist" in out and '| df["zz"]\n' in out
    assert err == ""


@pytest.mark.parametrize(
    "content",
    [b"x = (\n", b"x = '\xff'\n", b"\n\n\nx = '\xff'\n", b"# coding: typo\n", b"\0"],
)
def test_syntax_errors(content, capsys):
    write("bad.py", BAD)
    write("syntax.py", content)
    assert main(["."]) == 1
    out, err = capsys.readouterr()
    assert "Column 'zz' does not exist" in out
    assert "Syntax error in" in err and "syntax.py" in err


def test_directory_named_like_a_file(capsys):
    write("src/package.py/a.py", BAD)
    assert main(["src"]) == 1
    out, err = capsys.readouterr()
    assert "a.py:3:1" in out and err == ""


def test_overlapping_paths_are_checked_once(capsys):
    write("src/a.py", BAD)
    main([".", "src", "src/a.py", "src/*.py"])
    assert reported(capsys) == ["src/a.py"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
def test_links_are_checked_once(capsys):
    write("src/a.py", BAD)
    Path("src/loop").symlink_to(".")
    Path("src/link.py").symlink_to("a.py")
    main(["src"])
    assert reported(capsys) == ["src/a.py"]


def test_brackets_in_directory_names(capsys):
    write("data[1]/src/a.py", BAD)
    write("data1/a.py", BAD)
    main(["data[1]"])
    assert reported(capsys) == ["data[1]/src/a.py"]
    main(["data[1]/*/a.py"])
    assert reported(capsys) == ["data[1]/src/a.py"]
    main([".", "--ignore", "data[1]/"])
    assert reported(capsys) == ["data1/a.py"]
    # Still a pattern if there is no such directory
    main(["data[0-9]/a.py"])
    assert reported(capsys) == ["data1/a.py"]


def test_brackets_in_the_current_directory(capsys, monkeypatch):
    write("data[1]/src/a.py", BAD)
    write("data[1]/tests/a.py", BAD)
    monkeypatch.chdir("data[1]")
    main(["*/*.py", "--ignore", "tests/*.py"])
    assert reported(capsys) == ["src/a.py"]


def test_colors(capsys, monkeypatch):
    write("bad.py", BAD)

    def is_colored() -> bool:
        main(["bad.py"])
        return "\033[" in capsys.readouterr().out

    assert not is_colored()  # Not a terminal
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert is_colored()
    monkeypatch.setenv("NO_COLOR", "1")
    assert not is_colored()
    monkeypatch.delenv("FORCE_COLOR")
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(type(sys.stdout), "isatty", lambda _: True, raising=False)
    assert is_colored()
    monkeypatch.setenv("NO_COLOR", "1")
    assert not is_colored()


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    version = metadata.version("frame-check-core")
    assert capsys.readouterr().out == f"frame-check {version}\n"


def test_output_encoding():
    """Code is shown on terminals that don't have all of its characters."""
    write("bad.py", FRAME + 'df["zz"]  # 😋\n')
    result = subprocess.run(
        [sys.executable, "-c", "import frame_check_core as f; exit(f.main())", "."],
        env=os.environ | {"PYTHONIOENCODING": "ascii"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    assert "\\U0001f60b" in result.stdout


def test_ignore_comments(capsys):
    write("bad.py", FRAME + 'df["zz"]  # frame-check: ignore\n')
    assert main(["bad.py"]) == 0
    assert capsys.readouterr().out == ""


def test_deeply_nested_code(capsys):
    write("deep.py", FRAME + "x = " + " + ".join(["1"] * 2000) + '\ndf["zz"]\n')
    assert main(["deep.py"]) == 1
    out, err = capsys.readouterr()
    assert "Column 'zz' does not exist" in out and err == ""


def test_too_deeply_nested_code(capsys):
    write("bad.py", BAD)
    write("deep.py", "x = q" + "[0]" * 100_000 + "\n")
    assert main(["."]) == 2
    out, err = capsys.readouterr()
    assert "Column 'zz' does not exist" in out
    assert "Error checking" in err and "deep.py" in err
