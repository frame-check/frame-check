"""
Search many random programs for differences between the checker and pandas.

    uv run frame-check-core/tests/differential/explore.py --count 20000
    uv run frame-check-core/tests/differential/explore.py --features flow,exits

Prints the reduced programs, one per kind of difference. A few remain with
every feature: errors in code that didn't run, or hidden by another exception.
"""

import argparse
import os
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from programs import FEATURES, find_problem, minimize

# For each process. The programs are tiny; one that needs more fails with a
# MemoryError and is skipped, instead of taking the machine down.
MAX_MEMORY = 1024**3


def limit_memory() -> None:
    if sys.platform == "linux":
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        resource.setrlimit(resource.RLIMIT_DATA, (MAX_MEMORY, hard))


def search(
    seed: int, features: frozenset[str], directory: Path
) -> tuple[int, str, str] | None:
    result = find_problem(seed, features, directory)
    if result is None:
        return None
    statements, found = result
    reduced = minimize(statements, found, features, directory)
    return seed, found, "\n".join(line for lines in reduced for line in lines)


def shape(program: str) -> str:
    """The program without its names, to group similar ones."""
    return re.sub(r"\b(df|d2|d3)\b", "D", re.sub(r'"\w+"', "X", program))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument(
        "--features",
        default="flow,helpers",
        help=f"any of {', '.join(FEATURES)} (default: flow,helpers)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="number of processes, using up to 1 GB each (default: %(default)s)",
    )
    args = parser.parse_args()
    features = frozenset(filter(None, args.features.split(",")))
    if unknown := features - set(FEATURES):
        parser.error(f"unknown features: {', '.join(sorted(unknown))}")

    seeds = range(args.first_seed, args.first_seed + args.count)
    examples: dict[str, tuple[int, str, str]] = {}
    counts: Counter[str] = Counter()
    with (
        tempfile.TemporaryDirectory() as directory,
        ProcessPoolExecutor(args.jobs, initializer=limit_memory) as pool,
    ):
        run = partial(search, features=features, directory=Path(directory))
        for result in pool.map(run, seeds, chunksize=16):
            if result is not None:
                key = shape(result[2])
                counts[key] += 1
                examples.setdefault(key, result)
    for key, count in counts.most_common():
        seed, found, program = examples[key]
        print(f"--- {count}x, seed {seed}: {found}\n{program}\n")
    print(f"{counts.total()} of {args.count} programs differ, in {len(counts)} ways")


if __name__ == "__main__":
    main()
