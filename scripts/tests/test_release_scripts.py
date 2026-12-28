"""Tests for scripts/bump_version.py and scripts/release_notes.py (#112).

The bump tests run on a copy of the repository's real version files, so they
also catch a version string that moved or changed shape.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
REPO = SCRIPTS.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up while it loads
    spec.loader.exec_module(module)
    return module


bump_version = load("bump_version")
release_notes = load("release_notes")
VersionError = bump_version.VersionError
NotesError = release_notes.NotesError


@pytest.fixture
def repo(tmp_path):
    """A copy of every file that holds a version string."""
    for loc in bump_version.locations():
        target = tmp_path / loc.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / loc.path, target)
    return tmp_path


def current():
    return bump_version.check(REPO)


# --- The real repository -----------------------------------------------------


class TestRepository:
    def test_versions_agree(self):
        assert bump_version.VERSION.match(current())

    def test_every_package_is_listed(self):
        found = {p.parent.name for p in REPO.glob("*/package.xml")}
        assert found == set(bump_version.PACKAGES)

    def test_every_setup_py_is_listed(self):
        found = {p.parent.name for p in REPO.glob("*/setup.py")}
        assert found == set(bump_version.PYTHON_PACKAGES)

    def test_current_version_has_a_changelog_section(self):
        changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        assert release_notes.section(changelog, current()).strip()


# --- bump ------------------------------------------------------------------------


class TestBump:
    def test_changes_every_version_string(self, repo):
        changed = bump_version.bump("9.8.7", repo)
        assert sorted(changed) == sorted(loc.path for loc in bump_version.locations())
        assert set(bump_version.read_versions(repo).values()) == {"9.8.7"}

    def test_changes_nothing_else(self, repo):
        old = current()
        before = {loc.path: (repo / loc.path).read_text() for loc in bump_version.locations()}
        bump_version.bump("9.8.7", repo)
        for path, text in before.items():
            after = (repo / path).read_text()
            assert after.replace("9.8.7", old) == text, path
            changed = [
                (a, b) for a, b in zip(text.splitlines(), after.splitlines(), strict=True) if a != b
            ]
            assert len(changed) == 1, path

    def test_same_version_changes_no_file(self, repo):
        assert bump_version.bump(current(), repo) == []

    @pytest.mark.parametrize("bad", ["0.3", "v0.3.0", "0.3.0-rc1", "01.2.3", "1.2.3 ", ""])
    def test_rejects_a_bad_version(self, repo, bad):
        with pytest.raises(VersionError, match="not a version"):
            bump_version.bump(bad, repo)
        assert bump_version.check(repo) == current()

    def test_a_broken_file_changes_no_file(self, repo):
        (repo / "README.md").write_text("no citation here\n")
        with pytest.raises(VersionError, match="README.md: expected one version string, found 0"):
            bump_version.bump("9.8.7", repo)
        package_xml = (repo / "ros2_lingua/package.xml").read_text()
        assert f"<version>{current()}</version>" in package_xml

    def test_cli(self, repo, monkeypatch, capsys):
        monkeypatch.setattr(bump_version, "ROOT", repo)
        assert bump_version.main(["9.8.7", "--no-site"]) == 0
        assert "updated ros2_lingua/setup.py" in capsys.readouterr().out
        assert bump_version.main(["--check", "--tag", "v9.8.7"]) == 0


# --- check -----------------------------------------------------------------------


def set_version(repo, path, version):
    file = repo / path
    loc = next(loc for loc in bump_version.locations() if loc.path == path)
    text = file.read_text()
    match = loc.regex().search(text)
    file.write_text(text[: match.start(1)] + version + text[match.end(1) :])


class TestCheck:
    def test_disagreement_names_the_files(self, repo):
        set_version(repo, "ros2_lingua_mock/setup.py", "0.0.1")
        with pytest.raises(VersionError) as e:
            bump_version.check(repo)
        assert "disagree" in str(e.value)
        assert "ros2_lingua_mock/setup.py: 0.0.1" in str(e.value)

    def test_expected_version(self, repo):
        with pytest.raises(VersionError) as e:
            bump_version.check(repo, "9.8.7")
        message = str(e.value)
        assert message.startswith("these version strings are not 9.8.7:")
        assert message.count("\n") == len(bump_version.locations())

    def test_malformed_version(self, repo):
        bump_version.bump("1.2.3", repo)
        set_version(repo, "README.md", "1.2")
        with pytest.raises(VersionError, match="README.md: '1.2' is not X.Y.Z"):
            bump_version.check(repo)

    def test_two_version_strings_in_one_file(self, repo):
        readme = repo / "README.md"
        readme.write_text(readme.read_text() + "\n  version   = {0.0.1},\n")
        with pytest.raises(VersionError, match="found 2"):
            bump_version.check(repo)

    def test_missing_file(self, repo):
        (repo / "ros2_lingua_cpp/package.xml").unlink()
        with pytest.raises(VersionError, match="ros2_lingua_cpp/package.xml: file not found"):
            bump_version.check(repo)

    def test_cli_failure_exits_1(self, repo, monkeypatch, capsys):
        monkeypatch.setattr(bump_version, "ROOT", repo)
        assert bump_version.main(["--check", "--tag", "v9.8.7"]) == 1
        assert capsys.readouterr().err.startswith("error: these version strings are not 9.8.7")


class TestTag:
    def test_release_tag(self):
        assert bump_version.parse_tag("v0.3.0") == "0.3.0"

    @pytest.mark.parametrize("tag", ["0.3.0", "v0.3", "v0.3.0-rc1", "release-0.3.0", "V0.3.0"])
    def test_not_a_release_tag(self, tag):
        with pytest.raises(VersionError, match="expected vX.Y.Z"):
            bump_version.parse_tag(tag)


class TestArguments:
    @pytest.mark.parametrize("argv", [[], ["0.3.0", "--check"], ["0.3.0", "--tag", "v0.3.0"]])
    def test_usage_errors(self, argv):
        with pytest.raises(SystemExit) as e:
            bump_version.main(argv)
        assert e.value.code == 2


# --- release notes ---------------------------------------------------------------

CHANGELOG = """# Changelog

Intro.

## [Unreleased]

### Added

- Something new.

## [0.2.0] - 2026-12-07

The 0.2.0 summary.

### Fixed

- A fix.

## [0.1.0] - 2026-05-08

First release.

## [0.0.9]

[0.2.0]: https://github.com/purahan/ros2_lingua/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/purahan/ros2_lingua/releases/tag/v0.1.0
"""


class TestReleaseNotes:
    def test_a_section(self):
        notes = release_notes.section(CHANGELOG, "0.2.0")
        assert notes == "The 0.2.0 summary.\n\n### Fixed\n\n- A fix.\n"

    def test_stops_at_the_next_section(self):
        assert release_notes.section(CHANGELOG, "0.1.0") == "First release.\n"

    def test_last_section_drops_the_link_list(self):
        changelog = CHANGELOG.replace("## [0.0.9]\n", "")
        assert release_notes.section(changelog, "0.1.0") == "First release.\n"

    def test_missing_version(self):
        with pytest.raises(NotesError, match=r"no '## \[0.3.0\] - YYYY-MM-DD' section"):
            release_notes.section(CHANGELOG, "0.3.0")

    def test_unreleased_has_no_date(self):
        with pytest.raises(NotesError, match="has no date"):
            release_notes.section(CHANGELOG, "Unreleased")

    def test_empty_section(self):
        changelog = CHANGELOG.replace("First release.\n", "")
        with pytest.raises(NotesError, match="empty"):
            release_notes.section(changelog, "0.1.0")

    def test_version_is_not_a_pattern(self):
        with pytest.raises(NotesError):
            release_notes.section(CHANGELOG, "0.2.")

    def test_real_changelog(self):
        changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        notes = release_notes.section(changelog, "0.2.0")
        assert notes.startswith("0.1.0 was a working prototype.")
        assert "## [0.1.0]" not in notes
        assert "### Upgrading from 0.1.0" in notes

    def test_cli(self, tmp_path, capsys):
        path = tmp_path / "CHANGELOG.md"
        path.write_text(CHANGELOG)
        assert release_notes.main(["0.1.0", "--changelog", str(path)]) == 0
        assert capsys.readouterr().out == "First release.\n"
        assert release_notes.main(["0.3.0", "--changelog", str(path)]) == 1
        assert "error:" in capsys.readouterr().err
