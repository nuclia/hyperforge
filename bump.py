from __future__ import annotations

import argparse
import re
import tomllib
from pathlib import Path

_BASE_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:[.-]?post\d+)?$")

parser = argparse.ArgumentParser(
    description="Bump or stamp package version in pyproject.toml"
)
parser.add_argument("--build", type=int, help="CI build number for .postN suffix")
parser.add_argument(
    "--package",
    type=str,
    default=".",
    help="Package directory containing pyproject.toml (e.g. 'hyperforge' or 'toolkits/http')",
)
parser.add_argument(
    "--sem",
    type=str,
    choices=["major", "minor", "bug", "patch"],
    help="Semantic version part to increment",
)
parser.add_argument("--minor", type=bool, help="Increment minor version")
parser.add_argument("--bug", type=bool, help="Increment patch/bug version")


def read_pyproject_version(pyproject_path: Path) -> tuple[str, str]:
    """Return `(package_name, version)` from `[project]` in `pyproject.toml`."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    name = str(project.get("name") or pyproject_path.parent.name)
    return name, project["version"].strip()


def parse_base_semver(version: str) -> tuple[int, int, int]:
    """Parse `(major, minor, bug)` from `X.Y.Z` or `X.Y.Z.postN`."""
    match = _BASE_VERSION_RE.match(version)
    if match is None:
        raise ValueError(
            f"Unsupported version format {version!r}; expected 'X.Y.Z' or 'X.Y.Z.postN'"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def compute_next_version(current_version: str, args: argparse.Namespace) -> str:
    major, minor, bug = parse_base_semver(current_version)
    version_post = ""

    if args.build is not None:
        version_post = f"-post{args.build}"
    elif args.sem == "major":
        major += 1
        minor = 0
        bug = 0
    elif args.sem == "minor" or args.minor:
        minor += 1
        bug = 0
    elif args.sem in {"bug", "patch"} or args.bug:
        bug += 1

    raw_version = f"{major}.{minor}.{bug}{version_post}"
    # PEP 440 requires `.postN` rather than `-postN`.
    return raw_version.replace("-", ".")


def update_pyproject_version(pyproject_path: Path, new_version: str) -> None:
    """Update `version = "..."` inside the `[project]` table of `pyproject.toml`."""
    lines = pyproject_path.read_text(encoding="utf-8").splitlines()
    updated_lines: list[str] = []
    in_project_section = False
    replaced = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project_section = stripped == "[project]"
        elif (
            in_project_section and not replaced and re.match(r"^version\s*=", stripped)
        ):
            line = f'version = "{new_version}"'
            replaced = True
        updated_lines.append(line)

    if not replaced:
        raise ValueError(
            f"Could not locate `version = ...` under [project] in {pyproject_path}"
        )

    pyproject_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> str:
    pyproject_path = Path(args.package) / "pyproject.toml"
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"pyproject.toml not found at {pyproject_path}")

    _package_name, current_version = read_pyproject_version(pyproject_path)
    python_version = compute_next_version(current_version, args)
    update_pyproject_version(pyproject_path, python_version)
    return python_version


if __name__ == "__main__":
    run(parser.parse_args())
