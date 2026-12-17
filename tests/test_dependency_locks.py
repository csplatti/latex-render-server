"""Checks that lock files satisfy direct project dependency constraints."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]
LOCK_LINE = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", re.MULTILINE)


def _project_dependencies(*, include_dev: bool) -> list[str]:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    dependencies = list(project["dependencies"])
    if include_dev:
        dependencies.extend(project["optional-dependencies"]["dev"])
    return dependencies


def _direct_requirements(*, include_dev: bool) -> dict[str, Requirement]:
    requirements: dict[str, Requirement] = {}
    for dependency in _project_dependencies(include_dev=include_dev):
        requirement = Requirement(dependency)
        specifiers = list(requirement.specifier)
        assert len(specifiers) == 1 and specifiers[0].operator == ">=", (
            f"Direct dependency must declare one minimum version: {dependency}"
        )
        requirements[canonicalize_name(requirement.name)] = requirement
    return requirements


def _locked_versions(filename: str) -> dict[str, str]:
    versions: dict[str, str] = {}
    for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        if match := LOCK_LINE.match(line):
            versions[canonicalize_name(match.group(1))] = match.group(2)
    return versions


def _assert_locked_versions_satisfy_constraints(
    filename: str, *, include_dev: bool
) -> None:
    requirements = _direct_requirements(include_dev=include_dev)
    locked = _locked_versions(filename)
    for name, requirement in requirements.items():
        assert name in locked, f"{name} is missing from {filename}"
        assert requirement.specifier.contains(locked[name], prereleases=True), (
            f"{name}=={locked[name]} from {filename} does not satisfy "
            f"{requirement.specifier}"
        )


def test_runtime_lock_matches_project_dependencies() -> None:
    _assert_locked_versions_satisfy_constraints("requirements.lock", include_dev=False)


def test_development_lock_matches_all_project_dependencies() -> None:
    _assert_locked_versions_satisfy_constraints(
        "requirements-dev.lock", include_dev=True
    )


def test_every_locked_requirement_has_a_sha256_hash() -> None:
    for filename in ("requirements.lock", "requirements-dev.lock"):
        text = (ROOT / filename).read_text(encoding="utf-8")
        starts = [match.start() for match in LOCK_LINE.finditer(text)]
        blocks = [
            text[start : starts[index + 1] if index + 1 < len(starts) else None]
            for index, start in enumerate(starts)
        ]
        assert blocks, f"{filename} contains no locked requirements"
        assert all("--hash=sha256:" in block for block in blocks)
