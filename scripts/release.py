"""
Check that everything that has the version agrees before a release.

    python scripts/release.py                # the packages and the changelog
    python scripts/release.py --tag v0.1.0   # and the tag
    python scripts/release.py --notes        # print the changelog of the version

Only needs the standard library.
"""

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def project(directory: str) -> dict:
    path = ROOT / directory / "pyproject.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]


def release_notes(version: str) -> str | None:
    """The section of `version` in the changelog, without its heading."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    section = re.search(
        rf"^## {re.escape(version)}\n(.*?)(?=^## |\Z)",
        changelog,
        re.DOTALL | re.MULTILINE,
    )
    return section[1].strip() if section else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the version of a release.")
    parser.add_argument("--tag")
    parser.add_argument("--notes", action="store_true")
    args = parser.parse_args()

    version = project("frame-check-core")["version"]
    lsp = project("frame-check-lsp")
    notes = release_notes(version)
    problems = []
    if lsp["version"] != version:
        problems.append(f"frame-check-lsp has version {lsp['version']}")
    if f"frame-check=={version}" not in lsp["dependencies"]:
        problems.append(f"frame-check-lsp doesn't depend on frame-check=={version}")
    if not notes:
        problems.append(f"CHANGELOG.md has no section `## {version}`")
    if args.tag is not None and args.tag != f"v{version}":
        problems.append(f"the tag is {args.tag}")
    if problems:
        print(f"frame-check has version {version}, but:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1
    print(notes if args.notes else f"Version {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
