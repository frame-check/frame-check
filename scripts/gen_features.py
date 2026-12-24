"""
Generate the feature pages of the documentation from features.toml.

Run it before building the docs: `python scripts/gen_features.py`.
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
FEATURES_FILE = ROOT / "scripts" / "features.toml"
OUTPUT_DIR = ROOT / "docs" / "features"


def section_title(name: str) -> str:
    """`edge_cases` -> `Edge Cases`."""
    return " ".join(word.capitalize() for word in name.split("_"))


def feature_order(key: str) -> tuple[str, int]:
    """Sort `cam_10` after `cam_9`."""
    prefix, _, number = key.partition("_")
    return prefix, int(number)


def feature_status(feature: dict) -> str:
    if not feature["tested"]:
        return "**Not Supported :material-close:**"
    if feature["supported"]:
        return "**Supported :material-check-all:**"
    return "**Tested but not supported :material-check:**"


def section_page(name: str, features: dict[str, dict]) -> str:
    parts = [f"# {section_title(name)}"]
    for key in sorted(features, key=feature_order):
        feature = features[key]
        parts += [
            f"## {key.replace('_', '-').upper()}: {feature['title']}",
            f"```python\n{feature['code']}\n```",
            feature["description"],
            feature_status(feature),
        ]
    return "\n\n".join(parts) + "\n"


def index_page(sections: list[str]) -> str:
    links = "\n".join(f"- [{section_title(name)}]({name}.md)" for name in sections)
    return (
        "# Pandas Features\n\n"
        "Frame-check supports various pandas features and usage patterns:\n\n"
        f"{links}\n"
    )


def main() -> None:
    sections = tomllib.loads(FEATURES_FILE.read_text(encoding="utf-8"))
    OUTPUT_DIR.mkdir(exist_ok=True)
    pages = {name: section_page(name, features) for name, features in sections.items()}
    pages["index"] = index_page(list(sections))
    for name, content in pages.items():
        (OUTPUT_DIR / f"{name}.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
