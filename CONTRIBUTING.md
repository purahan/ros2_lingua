# Contributing to ros2_lingua

Thanks for taking the time to contribute! This document covers everything you need to get the dev environment running, follow the project conventions, and open a pull request that passes CI.

---

## Table of Contents

- [Development Setup](#development-setup)
- [Running Tests](#running-tests)
- [Linting](#linting)
- [C++ Contributions](#c-contributions)
- [Before Submitting a PR](#before-submitting-a-pr)
- [Areas That Need Help](#areas-that-need-help)
- [Releasing](#releasing)

---

## Development Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/purahan/ros2_lingua.git
cd ros2_lingua

# 2. Create a colcon workspace and copy all packages in
mkdir -p ~/ros2_lingua_ws/src
cp -r ros2_lingua_core   ~/ros2_lingua_ws/src/
cp -r ros2_lingua        ~/ros2_lingua_ws/src/
cp -r ros2_lingua_interfaces ~/ros2_lingua_ws/src/
cp -r ros2_lingua_mock   ~/ros2_lingua_ws/src/
cp -r ros2_lingua_cpp    ~/ros2_lingua_ws/src/

# 3. Build
cd ~/ros2_lingua_ws
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

For faster iteration on Python-only changes, use `--symlink-install` so edits are picked up without rebuilding:

```bash
colcon build --symlink-install
```

---

## Running Tests

### Python unit tests (no ROS 2 required)

```bash
cd ros2_lingua_core
python3 -m pytest tests/ -v
```

Core tests are organised by module (for example `tests/test_schema.py` and `tests/test_grounding.py`), with shared fixtures in `tests/conftest.py`. The suite runs in a few seconds with no nodes, no DDS, and no LLM needed. These must pass before any PR is merged.

### Integration tests (ROS 2 + Ollama required)

Make sure Ollama is running with a model pulled (`ollama pull granite4.1:8b`), then:

```bash
cd ~/ros2_lingua_ws
colcon test --packages-select ros2_lingua ros2_lingua_mock
colcon test-result --verbose
```

The 16 integration tests cover the full ROS 2 pipeline — grounding node, dispatcher node, state updates, multi-robot namespaces, and mock robot stack behaviour.

### C++ tests

```bash
cd ~/ros2_lingua_ws
colcon test --packages-select ros2_lingua_cpp
colcon test-result --verbose
```

C++ tests use `ament_cmake_gtest`. New C++ contributions should include gtest coverage of the added functionality.

---

## Linting

This project uses [Ruff](https://docs.astral.sh/ruff/) for Python linting and formatting. Configuration lives in `ruff.toml` at the repo root.

```bash
# Install Ruff (if not already installed)
pip install ruff --break-system-packages

# Check for issues
ruff check .

# Auto-fix what can be fixed
ruff check --fix .

# Check formatting
ruff format --check .

# Apply formatting
ruff format .
```

CI runs `ruff check` and `ruff format --check` on every push and pull request. PRs with lint failures will not be merged.

For C++, `ament_lint_auto` handles `cpplint` and `ament_cppcheck` as part of `colcon test`. Make sure both pass before opening a C++ PR.

---

## C++ Contributions

`ros2_lingua_cpp` is a **header-only** package. All logic lives in `include/ros2_lingua_cpp/lingua_mixin.hpp`. The build system is `ament_cmake`.

Key conventions:
- Keep the package header-only. Do not introduce `.cpp` source files — the entire value of this package is zero compilation overhead for downstream consumers.
- Follow the ROS 2 C++ style guide (enforced by `ament_cpplint` and `ament_cppcheck`).
- Any new field added to `LinguaCapability` must have a matching field in the Python `Capability` dataclass in `ros2_lingua_core/schema.py`, and vice versa. The two must remain in sync.
- Test with `ament_cmake_gtest`. Place tests under `ros2_lingua_cpp/test/`.

To build only the C++ package:

```bash
cd ~/ros2_lingua_ws
colcon build --packages-select ros2_lingua_cpp ros2_lingua_interfaces
colcon test  --packages-select ros2_lingua_cpp
```

---

## Before Submitting a PR

- [ ] All Python unit tests pass (`cd ros2_lingua_core && pytest tests/ -v`)
- [ ] All integration tests pass (if your change touches the ROS 2 layer)
- [ ] `ruff check .` returns no errors
- [ ] `ruff format --check .` returns no errors
- [ ] C++ changes: `ament_cpplint` and `ament_cppcheck` pass
- [ ] New capabilities include `preconditions`, `postconditions`, and `tags`
- [ ] New Python features have pytest coverage in `ros2_lingua_core/tests/`
- [ ] New C++ features have gtest coverage in `ros2_lingua_cpp/test/`
- [ ] If you added a field to `LinguaCapability` (C++) or `Capability` (Python), both sides are updated

---

## Areas That Need Help

New to the project? Check the 
[good first issue label](https://github.com/purahan/ros2_lingua/labels/good%20first%20issue) 
for self-contained tasks that don't require deep familiarity with the codebase.

### Good First Issues
See the [issues page](https://github.com/purahan/ros2_lingua/issues) for 
the current list — typically small CLI/docs/mock-node additions.


### Claiming an Issue
**Claim an issue before you start working on it, and wait until you're assigned before opening a PR.**
This keeps two people from doing the same work, and it's fair to whoever asked first.

1. Comment `/assign-me` on the issue. The bot assigns you right away if nobody else has it.
2. Once you're assigned, start working. If you have questions about the approach, ask them on the issue before writing a lot of code.
3. Open your PR and link the issue (`Fixes #123`).

- `/assign-me`: assign yourself to the issue
- `/unassign-me`: release the issue if you can no longer work on it

**Rules**
- **Assigned issues only.** If you open a PR for an issue that isn't assigned to you, it may be closed without review, even if the code is good. That includes issues that are assigned to someone else.
- **First claim wins.** If an issue is already assigned, don't start on it. Comment on the issue if you want to help, or pick another one.
- **One `good first issue` at a time.** Finish or release one before claiming the next, so newcomers all get a chance.
- **Inactive claims expire.** If an assigned issue shows no activity for a while, it's automatically unassigned (the bot's welcome comment says how long), and someone else can claim it.
- Maintainers may reassign an issue if the claimant stops responding to review.

**Using AI tools**
AI coding assistants are fine. Please say in the PR description that you used one, and be ready to explain your change and respond to review yourself. A PR whose author can't explain it may be closed.


### Larger Contributions
- **Voice input** — Whisper integration for spoken natural language instructions
- **Capability versioning** — detect and handle schema drift when nodes are updated independently
- **Parameter validation in the dispatcher** — reject plans with malformed or out-of-range parameter values before they are sent to the robot
- **Testing on real robots** — validated integrations with nav2, MoveIt 2, and other common ROS 2 stacks are very welcome; open an issue to coordinate

If you're using `ros2_lingua` on a real robot, we'd especially love to hear 
about it — open an issue and tell us what you're building.

---

## Releasing

Maintainers: the release steps are in [RELEASING.md](./RELEASING.md). Never edit version numbers by hand; `python3 scripts/bump_version.py X.Y.Z` sets every one, and CI fails a PR whose version strings disagree.

---

## Questions and Ideas

Not sure if something's a bug, or want to float an idea before opening a formal issue? Use [Discussions](https://github.com/purahan/ros2_lingua/discussions) instead — keeps Issues focused on actionable bugs and features.
