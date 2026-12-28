#!/usr/bin/env python3
"""Print one version's section of CHANGELOG.md, for its GitHub release notes.

    python3 scripts/release_notes.py 0.3.0   # the text under "## [0.3.0] - <date>"

Exits 1 if CHANGELOG.md has no section for that version, or it is empty.
Standard library only. See RELEASING.md for the whole release.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Keep a Changelog: "## [0.2.0] - 2026-12-07"; the link list at the end: "[0.2.0]: https://..."
HEADING = re.compile(r"^## \[(?P<version>[^\]]+)\](?: - (?P<date>\d{4}-\d{2}-\d{2}))?\s*$")
LINK = re.compile(r"^\[[^\]]+\]: \S+\s*$")


class NotesError(Exception):
    """CHANGELOG.md has no usable section for the version."""


def section(changelog: str, version: str) -> str:
    """The body of version's section, without its heading or the link list."""
    lines = changelog.splitlines()
    start = None
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if m is None:
            continue
        if start is not None:
            lines = lines[start:i]
            break
        if m["version"] == version:
            if m["date"] is None:
                raise NotesError(
                    f"the [{version}] heading has no date: '## [{version}] - YYYY-MM-DD'"
                )
            start = i + 1
    else:
        if start is None:
            raise NotesError(f"CHANGELOG.md has no '## [{version}] - YYYY-MM-DD' section")
        lines = lines[start:]

    body = "\n".join(line for line in lines if not LINK.match(line)).strip()
    if not body:
        raise NotesError(f"the [{version}] section of CHANGELOG.md is empty")
    return body + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="the version, X.Y.Z")
    parser.add_argument(
        "--changelog", type=Path, default=ROOT / "CHANGELOG.md", help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    try:
        sys.stdout.write(section(args.changelog.read_text(encoding="utf-8"), args.version))
    except NotesError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
