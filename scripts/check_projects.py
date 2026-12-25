"""
Run the checker on real projects that use pandas.

    uv run scripts/check_projects.py                    # print the diagnostics
    uv run scripts/check_projects.py --against main     # only what changed
    uv run scripts/check_projects.py qlib lifelines     # only some projects
    uv run scripts/check_projects.py --misspell         # with wrong columns

These projects work, so most diagnostics are false positives: look at each
new one before merging a change. The projects are pinned to a commit, so that
two runs only differ because of the checker.

With --misspell, every `x["column"]` and `x[["column", ...]]` that is read gets
a column that doesn't exist, in files that import pandas. The number of
diagnostics then shows how much the checker knows about real code. Many of
the reads are of dicts and other objects, so it can't reach all of them.

They are downloaded once, to a cache outside this repository, and never
imported or run, only parsed.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("frame-check-core/src")
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")

PROJECTS = {
    "akfamily/akshare": "f3045e7a5368ed534376cf9274222e76e0d3586f",
    "alteryx/featuretools": "40e3bfdb2bd3ce59d982446647eba7554c653c0a",
    "awslabs/gluonts": "28fc169753f3f61c6a6d2e7d4cc45181362128e8",
    "bukosabino/ta": "a890410710a6e483c9ba08da7f3dd5089e4b9dff",
    "CamDavidsonPilon/lifelines": "7a8fc34a013ecd79fa405017b89e1697c1cc6e17",
    "catalyst-cooperative/pudl": "1d230592c5cc87c82530222dd3a0d331663cd7eb",
    "freqtrade/freqtrade": "0de5aca47ab0cd82eac77863e27679c64e9d280a",
    "geopandas/geopandas": "aa3d02f15ffa7b06da21f0e58fb577a800a3d682",
    "jealous/stockstats": "30f0a9080d1b06be658069828ab2e5b8d3335d95",
    "jldbc/pybaseball": "e588989359059ba04a510cc12aefa972f0a715d6",
    "kernc/backtesting.py": "ca2e2611621e472542ba90f7243a1fa06a7d7108",
    "microsoft/qlib": "8a165037314818e6d6b93dc165841e5582063a74",
    "nflverse/nfl_data_py": "79600f3b29d524ec718abd2d545d89cbc3176c2c",
    "Nixtla/statsforecast": "16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d",
    "owid/etl": "e72d27221f619d6a50c08eddf23b279c90d9b590",
    "pyjanitor-devs/pyjanitor": "96ebfb1b9512466d50afa62b9b3380045687eafb",
    "PyPSA/pypsa-eur": "d2824381b76b30d3a2ad8049d51a3c46089752fb",
    "ranaroussi/quantstats": "d1a214fb906e76f974f45cdccf923b601c67a756",
    "ranaroussi/yfinance": "76a51077463d0d493fd11c6dfb5790d26c01f5c3",
    "stefan-jansen/machine-learning-for-trading": (
        "a6b773efc8fd20573393764d477b74537fb3b35d"
    ),
    "unit8co/darts": "1988fe2b9ef05009c2d0dc54b81283cedaf28cce",
    "waditu/tushare": "093856995af0811d3ebbe8c179b8febf4ae706f0",
}

# Seconds and bytes for each file
MAX_TIME = 30
MAX_MEMORY = 2 * 1024**3

MISSPELLED = "_misspelled"

# file, row, column, message (row 0: the checker itself failed)
Finding = tuple[str, int, int, str]


def download(name: str, commit: str, cache: Path) -> Path:
    """The Python files of a project at `commit`."""
    target = cache / f"{name.replace('/', '--')}-{commit[:12]}"
    if target.exists():
        return target
    print(f"Downloading {name}", file=sys.stderr)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        git = ["git", "-C", directory]
        subprocess.run([*git, "init", "--quiet", "--bare"], check=True)
        url = f"https://github.com/{name}"
        fetch = [*git, "fetch", "--quiet", "--depth=1", url, commit]
        subprocess.run(fetch, check=True)
        archive = subprocess.run(
            [*git, "archive", commit], check=True, stdout=subprocess.PIPE
        ).stdout
        files = Path(directory) / "files"
        files.mkdir()
        with tarfile.open(fileobj=BytesIO(archive)) as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".py"):
                    tar.extract(member, files, filter="data")
        files.rename(target)
    return target


class Misspell(ast.NodeVisitor):
    """Rename the columns that are read."""

    def __init__(self) -> None:
        self.count = 0

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.generic_visit(node)
        label = node.slice
        if isinstance(label, ast.List) and label.elts:
            label = label.elts[0]
        if (
            isinstance(node.ctx, ast.Load)
            and isinstance(label, ast.Constant)
            and isinstance(label.value, str)
        ):
            label.value += MISSPELLED
            self.count += 1


def imports_pandas(tree: ast.Module) -> bool:
    return any(
        (isinstance(node, ast.Import) and any(a.name == "pandas" for a in node.names))
        or (isinstance(node, ast.ImportFrom) and node.module == "pandas")
        for node in ast.walk(tree)
    )


def check_file(path: Path, misspell: bool) -> list[tuple[int, int, str]]:
    """Runs in a worker, with the version of the checker to use."""
    from frame_check_core import Checker

    if sys.platform != "win32":
        import signal

        def stop(*_: object) -> None:
            raise TimeoutError(f"took more than {MAX_TIME}s")

        signal.signal(signal.SIGALRM, stop)
        signal.alarm(MAX_TIME)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, ValueError):
        return []  # templates, or Python 2
    if misspell:
        if not imports_pandas(tree):
            return []
        Misspell().visit(tree)
    try:
        return [
            (d.region.start.row, d.region.start.col, d.message.splitlines()[0])
            for d in Checker.check(tree).diagnostics
        ]
    except Exception as error:  # noqa: BLE001 - a crash is a finding
        return [(0, 0, f"CRASH {type(error).__name__}: {error}")]
    finally:
        if sys.platform != "win32":
            signal.alarm(0)


def limit_memory() -> None:
    if sys.platform == "linux":
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        resource.setrlimit(resource.RLIMIT_DATA, (MAX_MEMORY, hard))


def worker(source: str, jobs: int, misspell: bool) -> None:
    """Check the files named on stdin with the checker in `source`."""
    import warnings

    import frame_check_core

    if not Path(frame_check_core.__file__).is_relative_to(source):
        sys.exit(f"Expected the checker in {source}, got {frame_check_core.__file__}")
    warnings.simplefilter("ignore")
    paths = sys.stdin.read().splitlines()
    with ProcessPoolExecutor(jobs, initializer=limit_memory) as pool:
        check = partial(check_file, misspell=misspell)
        results = pool.map(check, map(Path, paths), chunksize=8)
        found = [
            (path, *finding)
            for path, findings in zip(paths, results, strict=True)
            for finding in findings
        ]
    json.dump(found, sys.stdout)


def run_checker(
    source: Path, files: list[Path], cache: Path, options: list[str]
) -> set[Finding]:
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-P", "-W", "ignore", __file__]
        + ["--worker", str(source), *options],
        input="\n".join(map(str, files)),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(source)},
    )
    print(
        f"Checked {len(files)} files in {time.monotonic() - start:.0f}s",
        file=sys.stderr,
    )
    return {
        (Path(path).relative_to(cache).as_posix(), row, col, message)
        for path, row, col, message in json.loads(result.stdout)
    }


def show(findings: set[Finding], cache: Path, sign: str = "") -> None:
    for path, row, col, message in sorted(findings):
        print(f"{sign}{path}:{row}:{col + 1}: {message}")
        if row:
            line = (cache / path).read_text(encoding="utf-8").split("\n")[row - 1]
            print(f"    {line.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("projects", nargs="*", help="parts of names (default: all)")
    parser.add_argument("--against", metavar="REF", help="compare with a git ref")
    parser.add_argument("--cache", type=Path, default=CACHE / "frame-check/projects")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--misspell", action="store_true", help="see above")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.jobs, args.misspell)
        return 0

    cache = args.cache.resolve()
    selected = {
        name: commit
        for name, commit in PROJECTS.items()
        if not args.projects or any(p in name for p in args.projects)
    }
    if not selected:
        parser.error("no such project")
    files = [
        path
        for name, commit in selected.items()
        for path in sorted(download(name, commit, cache).rglob("*.py"))
    ]
    options = ["--jobs", str(args.jobs), *(["--misspell"] if args.misspell else [])]
    findings = run_checker(ROOT / SOURCE, files, cache, options)
    if args.against is None:
        show(findings, cache)
        print(f"{len(findings)} diagnostics in {len(selected)} projects")
        return 0

    with tempfile.TemporaryDirectory() as directory:
        archive = subprocess.run(
            ["git", "-C", str(ROOT), "archive", args.against, SOURCE.as_posix()],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        with tarfile.open(fileobj=BytesIO(archive)) as tar:
            tar.extractall(directory, filter="data")
        source = Path(directory).resolve() / SOURCE
        before = run_checker(source, files, cache, options)
    show(before - findings, cache, "- ")
    show(findings - before, cache, "+ ")
    print(
        f"{len(before)} diagnostics with {args.against}, {len(findings)} now: "
        f"{len(findings - before)} new, {len(before - findings)} gone"
    )
    return 1 if findings != before else 0


if __name__ == "__main__":
    sys.exit(main())
