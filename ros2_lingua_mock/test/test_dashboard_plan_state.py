"""Runs the dashboard's JavaScript plan-tracker tests with Node (issue #51).

The dashboard's step states come from plan_state.js; its tests are in
dashboard_plan_state.test.js. They are skipped when Node isn't installed.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

TEST_FILE = Path(__file__).with_name("dashboard_plan_state.test.js")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_dashboard_plan_state() -> None:
    result = subprocess.run(
        ["node", "--test", str(TEST_FILE)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
