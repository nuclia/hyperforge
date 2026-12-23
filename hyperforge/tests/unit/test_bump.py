from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from packaging.version import Version

_BUMP_PATH = Path(__file__).resolve().parents[3] / "bump.py"
_SPEC = importlib.util.spec_from_file_location("hyperforge_bump_script", _BUMP_PATH)
assert _SPEC is not None and _SPEC.loader is not None
bump = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bump
_SPEC.loader.exec_module(bump)


@pytest.mark.parametrize(
    ("current", "cli_args", "expected"),
    [
        # CI --build stamping on final, alpha, beta, and rc versions
        ("2.0.0", ["--build", "42"], "2.0.0.post42"),
        ("2.0.0a1", ["--build", "42"], "2.0.0a1.post42"),
        ("2.0.0a1.post10", ["--build", "42"], "2.0.0a1.post42"),
        ("2.0.0b2", ["--build", "7"], "2.0.0b2.post7"),
        ("2.0.0rc3", ["--build", "99"], "2.0.0rc3.post99"),
        ("2.0.0-alpha.1", ["--build", "5"], "2.0.0a1.post5"),
        ("2.0.0-beta.2", ["--build", "5"], "2.0.0b2.post5"),
        ("2.0.0-rc.3", ["--build", "5"], "2.0.0rc3.post5"),
        # Pre-release lifecycle progression: a1 -> a2 -> b1 -> b2 -> rc1 -> rc2 -> final
        ("2.0.0a1", ["--sem", "alpha"], "2.0.0a2"),
        ("2.0.0a1", ["--alpha"], "2.0.0a2"),
        ("2.0.0a2", ["--sem", "beta"], "2.0.0b1"),
        ("2.0.0a2", ["--beta"], "2.0.0b1"),
        ("2.0.0b1", ["--sem", "beta"], "2.0.0b2"),
        ("2.0.0b2", ["--sem", "rc"], "2.0.0rc1"),
        ("2.0.0b2", ["--rc"], "2.0.0rc1"),
        ("2.0.0rc1", ["--sem", "rc"], "2.0.0rc2"),
        ("2.0.0rc2", ["--sem", "release"], "2.0.0"),
        # Starting pre-releases from a final release or combining --sem with --pre
        ("2.0.0", ["--alpha"], "2.0.1a1"),
        ("2.0.0", ["--sem", "minor", "--pre", "alpha"], "2.1.0a1"),
        ("2.0.0", ["--sem", "minor", "--beta"], "2.1.0b1"),
        ("2.0.0", ["--sem", "major", "--rc"], "3.0.0rc1"),
        # Standard semver increments clear pre-release when no pre flag is given
        ("2.0.0a3", ["--sem", "minor"], "2.1.0"),
        ("2.0.0b1", ["--sem", "major"], "3.0.0"),
        ("2.0.0", ["--sem", "patch"], "2.0.1"),
        ("2.0.0", ["--minor", "true"], "2.1.0"),
        ("2.0.0", ["--bug", "true"], "2.0.1"),
    ],
)
def test_compute_next_version_supports_alpha_beta_rc_and_pep440(
    current: str, cli_args: list[str], expected: str
) -> None:
    parsed_args = bump.parser.parse_args(cli_args)
    result = bump.compute_next_version(current, parsed_args)
    assert result == expected
    # Every emitted version must be canonical PEP 440
    assert str(Version(result)) == expected


def test_pre_release_progression_is_strictly_increasing() -> None:
    sequence = ["2.0.0a1"]
    for flags in (
        ["--alpha"],
        ["--build", "12"],
        ["--beta"],
        ["--beta"],
        ["--rc"],
        ["--rc"],
        ["--sem", "release"],
        ["--build", "20"],
        ["--alpha"],
    ):
        # Compute against the latest version in the sequence
        nxt = bump.compute_next_version(sequence[-1], bump.parser.parse_args(flags))
        assert Version(nxt) > Version(sequence[-1]), f"{nxt} is not > {sequence[-1]}"
        sequence.append(nxt)


def test_run_updates_pyproject_with_alpha_version(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    pyproject = pkg_dir / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\nversion = "2.0.0a1"\n', encoding="utf-8"
    )

    stamped = bump.run(
        bump.parser.parse_args(["--package", str(pkg_dir), "--build", "108"])
    )
    assert stamped == "2.0.0a1.post108"
    assert bump.read_pyproject_version(pyproject) == ("demo", "2.0.0a1.post108")
