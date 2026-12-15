import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("outbreak", "outbreak_pathogen")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="empty or new directory outside this repository")
    args = parser.parse_args(argv)
    target = Path(args.target).resolve()
    if ROOT == target or ROOT in target.parents:
        print("the target must be outside this repository, so its .gitignore does not apply", file=sys.stderr)
        return 1
    if target.exists() and any(target.iterdir()):
        print(f"{target} is not empty; remove it or choose another directory", file=sys.stderr)
        return 1
    readme = ROOT / "README.md"
    if not readme.exists():
        print("README.md is missing at the repository root", file=sys.stderr)
        return 1
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "hub" / "pyproject.toml", target / "pyproject.toml")
    shutil.copy(readme, target / "README.md")
    shutil.copy(ROOT / "LICENSE", target / "LICENSE")
    for module in MODULES:
        shutil.copytree(
            ROOT / "src" / module,
            target / module,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
