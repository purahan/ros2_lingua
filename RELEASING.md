# Releasing ros2_lingua

A release is one version for all five packages, set everywhere at once, a changelog section, and a `vX.Y.Z` tag on `main`. Pushing the tag creates the GitHub release and publishes `ros2_lingua_core` to PyPI.

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version (0.x.0) may break things; list those changes under "Upgrading" in the changelog.

## Where the version lives

The version is in ten places, and they must all agree:

- the five `package.xml` files;
- `setup.py` in `ros2_lingua_core`, `ros2_lingua` and `ros2_lingua_mock`;
- `__version__` in `ros2_lingua_core/ros2_lingua_core/__init__.py`;
- the `version` in the README's citation (and so the website).

Don't edit them by hand. `scripts/bump_version.py` sets them all, and CI checks on every PR that they agree:

```bash
python3 scripts/bump_version.py --check   # what CI runs
```

## Steps

1. **Bump the version** on a branch:

   ```bash
   python3 scripts/bump_version.py 0.3.0
   ```

   This changes the version in all ten places and nothing else, then rebuilds `docs/index.html`.

2. **Write the changelog.** In `CHANGELOG.md`:
   - rename `## [Unreleased]` to `## [0.3.0] - YYYY-MM-DD` (the release date) and add a new, empty `## [Unreleased]` above it;
   - start the section with a short summary, and list breaking changes under `### Upgrading from 0.2.0`;
   - add the link at the bottom: `[0.3.0]: https://github.com/purahan/ros2_lingua/compare/v0.2.0...v0.3.0`.

   Everything between the `## [0.3.0]` heading and the next heading becomes the release notes. Check them with:

   ```bash
   python3 scripts/release_notes.py 0.3.0
   ```

3. **Open a PR** titled `release: 0.3.0` and merge it once CI passes.

4. **Tag the merge commit on `main`** and push the tag:

   ```bash
   git switch main && git pull --ff-only
   ```

   ```bash
   git tag -a v0.3.0 -m "ros2_lingua 0.3.0"
   ```

   ```bash
   git push origin v0.3.0
   ```

5. **The Release workflow** (`.github/workflows/release.yml`) builds `ros2_lingua_core`, then checks that:
   - every version string is `0.3.0`;
   - the tag is on `main`;
   - `CHANGELOG.md` has a dated `## [0.3.0]` section that isn't empty.

   If they pass, it creates the GitHub release `v0.3.0` with that section as its notes, then publishes the package to PyPI. If one fails, the job says which file or section is wrong and nothing is released. Fix it on `main` with a new PR, then move the tag to the fixed commit:

   ```bash
   git tag -d v0.3.0 && git push origin :refs/tags/v0.3.0
   ```

   and tag again from step 4.

   Only move a tag when nothing was released. A version can be uploaded to PyPI once, ever: if 0.3.0 is on PyPI and something is wrong with it, release 0.3.1.

## PyPI

`ros2_lingua_core` is published as [`ros2-lingua-core`](https://pypi.org/project/ros2-lingua-core/) with [Trusted Publishing](https://docs.pypi.org/trusted-publishers/): PyPI trusts this repository's Release workflow, so there is no API token to store.

That trust has to be set up once by the maintainer ([#114](https://github.com/purahan/ros2_lingua/issues/114)). Add a pending publisher on both sites with these values:

| | [PyPI](https://pypi.org/manage/account/publishing/) | [TestPyPI](https://test.pypi.org/manage/account/publishing/) |
|---|---|---|
| Project name | `ros2-lingua-core` | `ros2-lingua-core` |
| Owner / repository | `purahan` / `ros2_lingua` | `purahan` / `ros2_lingua` |
| Workflow | `release.yml` | `release.yml` |
| Environment | `pypi` | `testpypi` |

To approve each upload yourself, add required reviewers to the `pypi` environment in the repository settings.

**Rehearse before a release.** After bumping the version, run the workflow by hand on that branch. It publishes to TestPyPI only:

```bash
gh workflow run release.yml --ref <branch>
```

**If only the PyPI job fails**, for example because the publisher isn't set up yet, the GitHub release stays as it is. Fix the cause and re-run the failed job; don't move the tag.

## ROS buildfarm

Not automated yet ([#110](https://github.com/purahan/ros2_lingua/issues/110), [#113](https://github.com/purahan/ros2_lingua/issues/113)): after the GitHub release, `bloom-release` for each supported distro, which opens a pull request on [ros/rosdistro](https://github.com/ros/rosdistro). The packages' `CHANGELOG.rst` files need updating before that; #110 adds them.
