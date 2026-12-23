from __future__ import annotations

import argparse
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PreReleaseTag = Literal["a", "b", "rc"]

_PRE_ORDER: dict[PreReleaseTag, int] = {"a": 0, "b": 1, "rc": 2}

_VERSION_RE = re.compile(
    r"^(?P<major>\d+)\.(?P<minor>\d+)\.(?P<bug>\d+)"
    r"(?:[._-]?(?P<pre_tag>alpha|a|beta|b|rc|c|pre|preview)[._-]?(?P<pre_num>\d+)?)?"
    r"(?:[._-]?post(?P<post_num>\d+))?$",
    re.IGNORECASE,
)


def _str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def _normalize_pre_tag(raw_tag: str) -> PreReleaseTag:
    lowered = raw_tag.strip().lower()
    if lowered in {"a", "alpha"}:
        return "a"
    if lowered in {"b", "beta"}:
        return "b"
    if lowered in {"rc", "c", "pre", "preview"}:
        return "rc"
    raise ValueError(f"Unsupported pre-release tag: {raw_tag!r}")


@dataclass(frozen=True)
class ParsedVersion:
    major: int
    minor: int
    bug: int
    pre_tag: PreReleaseTag | None = None
    pre_num: int | None = None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bump or stamp package version in pyproject.toml (supports PEP 440 alpha, beta, and rc)"
    )
    p.add_argument("--build", type=int, help="CI build number for .postN suffix")
    p.add_argument(
        "--package",
        type=str,
        default=".",
        help="Package directory containing pyproject.toml (e.g. 'hyperforge' or 'toolkits/http')",
    )
    p.add_argument(
        "--sem",
        type=str,
        choices=[
            "major",
            "minor",
            "bug",
            "patch",
            "alpha",
            "a",
            "beta",
            "b",
            "rc",
            "release",
        ],
        help="Semantic version or pre-release part to increment (or 'release' to strip pre-release)",
    )
    p.add_argument(
        "--pre",
        type=str,
        choices=["alpha", "a", "beta", "b", "rc"],
        help="Pre-release stage to start or increment (can be combined with --sem major|minor|patch)",
    )
    p.add_argument(
        "--minor",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="Increment minor version",
    )
    p.add_argument(
        "--bug",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="Increment patch/bug version",
    )
    p.add_argument(
        "--alpha",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="Start or increment alpha pre-release (aN)",
    )
    p.add_argument(
        "--beta",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="Start or increment beta pre-release (bN)",
    )
    p.add_argument(
        "--rc",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="Start or increment release candidate (rcN)",
    )
    return p


parser = build_parser()


def read_pyproject_version(pyproject_path: Path) -> tuple[str, str]:
    """Return `(package_name, version)` from `[project]` in `pyproject.toml`."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    name = str(project.get("name") or pyproject_path.parent.name)
    return name, project["version"].strip()


def parse_version(version: str) -> ParsedVersion:
    """Parse `X.Y.Z`, `X.Y.Z(a|b|rc)N`, and `.postN` variants into `ParsedVersion`."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"Unsupported version format {version!r}; expected 'X.Y.Z', "
            "'X.Y.Z(a|b|rc)N', or '.postN' variants"
        )
    raw_pre_tag = match.group("pre_tag")
    raw_pre_num = match.group("pre_num")
    pre_tag = _normalize_pre_tag(raw_pre_tag) if raw_pre_tag is not None else None
    pre_num = (
        int(raw_pre_num)
        if raw_pre_num is not None
        else (0 if pre_tag is not None else None)
    )
    return ParsedVersion(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        bug=int(match.group("bug")),
        pre_tag=pre_tag,
        pre_num=pre_num,
    )


def parse_base_semver(version: str) -> tuple[int, int, int]:
    """Parse `(major, minor, bug)` from a PEP 440 / SemVer version string."""
    parsed = parse_version(version)
    return parsed.major, parsed.minor, parsed.bug


def _resolve_target_pre(args: argparse.Namespace) -> PreReleaseTag | None:
    if getattr(args, "pre", None):
        return _normalize_pre_tag(args.pre)
    sem = getattr(args, "sem", None)
    if sem in {"alpha", "a", "beta", "b", "rc"}:
        return _normalize_pre_tag(sem)
    if getattr(args, "alpha", False):
        return "a"
    if getattr(args, "beta", False):
        return "b"
    if getattr(args, "rc", False):
        return "rc"
    return None


def compute_next_version(current_version: str, args: argparse.Namespace) -> str:
    parsed = parse_version(current_version)
    major, minor, bug = parsed.major, parsed.minor, parsed.bug
    pre_tag, pre_num = parsed.pre_tag, parsed.pre_num

    sem = getattr(args, "sem", None)
    minor_flag = bool(getattr(args, "minor", False))
    bug_flag = bool(getattr(args, "bug", False))
    build_num = getattr(args, "build", None)
    target_pre = _resolve_target_pre(args)

    if sem == "major":
        major += 1
        minor = 0
        bug = 0
        pre_tag, pre_num = (target_pre, 1) if target_pre is not None else (None, None)
    elif sem == "minor" or minor_flag:
        minor += 1
        bug = 0
        pre_tag, pre_num = (target_pre, 1) if target_pre is not None else (None, None)
    elif sem in {"bug", "patch"} or bug_flag:
        bug += 1
        pre_tag, pre_num = (target_pre, 1) if target_pre is not None else (None, None)
    elif sem == "release":
        pre_tag, pre_num = None, None
    elif target_pre is not None:
        if pre_tag is None:
            bug += 1
            pre_tag = target_pre
            pre_num = 1
        elif pre_tag == target_pre:
            pre_num = (pre_num or 0) + 1
        elif _PRE_ORDER[target_pre] > _PRE_ORDER[pre_tag]:
            pre_tag = target_pre
            pre_num = 1
        else:
            bug += 1
            pre_tag = target_pre
            pre_num = 1

    pre_suffix = f"{pre_tag}{pre_num}" if pre_tag is not None else ""
    post_suffix = f".post{build_num}" if build_num is not None else ""
    return f"{major}.{minor}.{bug}{pre_suffix}{post_suffix}"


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
