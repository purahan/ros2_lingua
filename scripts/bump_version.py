#!/usr/bin/env python3
"""Set or check every version string in the repository at once.

A release has the same version in every package.xml, every setup.py,
ros2_lingua_core.__version__ and the README's citation:

    python3 scripts/bump_version.py 0.3.0            # set them all to 0.3.0, rebuild the site
    python3 scripts/bump_version.py --check          # exit 1 unless they all agree
    python3 scripts/bump_version.py --check --tag v0.3.0
                                                     # ...and match the tag

Standard library only. See RELEASING.md for the whole release.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The five ROS packages. A test checks this against the package.xml files in the repo.
PACKAGES = (
    "ros2_lingua_core",
    "ros2_lingua_interfaces",
    "ros2_lingua",
    "ros2_lingua_cpp",
    "ros2_lingua_mock",
)

# Packages built with setup.py (the others are ament_cmake)
PYTHON_PACKAGES = ("ros2_lingua_core", "ros2_lingua", "ros2_lingua_mock")

# REP 149: a package version is three non-negative integers
VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Location:
    """One version string: a file and a pattern whose group 1 is the version."""

    path: str
    pattern: str

    def regex(self) -> re.Pattern:
        return re.compile(self.pattern, re.MULTILINE)


def locations() -> list[Location]:
    """Every place a version string lives, in a stable order."""
    found = [Location(f"{p}/package.xml", r"<version>([^<]*)</version>") for p in PACKAGES]
    found += [Location(f"{p}/setup.py", r'^\s*version="([^"]*)",') for p in PYTHON_PACKAGES]
    found.append(
        Location("ros2_lingua_core/ros2_lingua_core/__init__.py", r'^__version__ = "([^"]*)"$')
    )
    found.append(Location("README.md", r"^\s*version\s*=\s*\{([^}]*)\},$"))
    return found


class VersionError(Exception):
    """A version string is missing, ambiguous, malformed or disagrees."""


def _match(root: Path, location: Location) -> tuple[str, re.Match]:
    path = root / location.path
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise VersionError(f"{location.path}: file not found") from None
    matches = list(location.regex().finditer(text))
    if len(matches) != 1:
        raise VersionError(f"{location.path}: expected one version string, found {len(matches)}")
    return text, matches[0]


def read_versions(root: Path = ROOT) -> dict[str, str]:
    """The version at each location, by path."""
    return {loc.path: _match(root, loc)[1].group(1) for loc in locations()}


def parse_tag(tag: str) -> str:
    """The version of a release tag like v0.3.0."""
    if not tag.startswith("v") or not VERSION.match(tag[1:]):
        raise VersionError(f"tag '{tag}' is not a release tag: expected vX.Y.Z, like v0.3.0")
    return tag[1:]


def check(root: Path = ROOT, expected: str | None = None) -> str:
    """
    Check every version string agrees (and equals expected, if given).
    Returns the version; raises VersionError listing every problem.
    """
    versions = read_versions(root)
    problems = [
        f"{path}: '{v}' is not X.Y.Z" for path, v in versions.items() if not VERSION.match(v)
    ]
    if expected is not None:
        wrong = [f"{path}: {v}" for path, v in versions.items() if v != expected]
        if wrong:
            problems += [f"these version strings are not {expected}:", *wrong]
    elif len(set(versions.values())) > 1:
        problems += [f"{path}: {v}" for path, v in versions.items()]
        problems.insert(0, "the version strings disagree:")
    if problems:
        raise VersionError("\n".join(dict.fromkeys(problems)))
    return next(iter(versions.values()))


def bump(new_version: str, root: Path = ROOT) -> list[str]:
    """Set every version string to new_version. Returns the files changed."""
    if not VERSION.match(new_version):
        raise VersionError(f"'{new_version}' is not a version: expected X.Y.Z, like 0.3.0")
    # Read everything first, so a problem in one file changes no file
    edits = []
    for loc in locations():
        text, match = _match(root, loc)
        start, end = match.span(1)
        edits.append((loc.path, text, text[:start] + new_version + text[end:]))
    changed = []
    for path, old, new in edits:
        if new != old:
            (root / path).write_text(new, encoding="utf-8")
            changed.append(path)
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="the new version, X.Y.Z")
    parser.add_argument("--check", action="store_true", help="check the versions agree")
    parser.add_argument("--tag", help="with --check: the versions must match this tag (vX.Y.Z)")
    parser.add_argument(
        "--no-site", action="store_true", help="don't rebuild docs/index.html after a bump"
    )
    args = parser.parse_args(argv)
    if args.check == bool(args.version):
        parser.error("give either a new version or --check")
    if args.tag and not args.check:
        parser.error("--tag needs --check")

    try:
        if args.check:
            expected = parse_tag(args.tag) if args.tag else None
            version = check(ROOT, expected)
            print(f"All {len(locations())} version strings are {version}.")
            return 0
        changed = bump(args.version, ROOT)
    except VersionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    for path in changed:
        print(f"updated {path}")
    if not changed:
        print(f"Every version string is already {args.version}.")
    if changed and not args.no_site:
        # The README citation is on the website, which is generated from the README
        subprocess.run([sys.executable, str(ROOT / "docs/site/build.py")], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
