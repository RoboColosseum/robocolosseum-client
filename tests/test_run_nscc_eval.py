"""scripts/run_nscc_eval.sh on stations with and without config sync."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/run_nscc_eval.sh"
# Like the real one: `launch` becomes the program it is given.
SYNC = """#!/usr/bin/env python3
import os, sys
def launch(program):
    with open(os.environ["HOME"] + "/launched", "a") as out:
        out.write("\\n".join(program) + "\\n--\\n")
    if os.environ.get("REFUSE"):
        sys.exit("the config files may not fit together")
    os.execvp(program[0], program)
assert sys.argv[1] == "launch"
launch(sys.argv[2:])
"""


def run(home, *arguments, sync=None, **env):
    if sync is not None:
        path = home / ".local/bin/colosseum-sync"
        path.parent.mkdir(parents=True)
        path.write_text(sync)
        path.chmod(0o755)
    # There is no such Policy Server folder, so the script stops at its first check.
    done = subprocess.run(
        ["bash", str(SCRIPT), "--policy-dir", str(home / "no such folder"), *arguments],
        env={"PATH": os.environ["PATH"], "HOME": str(home), **env}, capture_output=True, text=True, timeout=30,
    )
    launched = home / "launched"
    return done, launched.read_text() if launched.exists() else None


def test_starts_itself_once_through_config_sync(tmp_path):
    done, launched = run(tmp_path, "--offline", "-e", "so101", sync=SYNC)
    assert launched == f"bash\n{SCRIPT}\n--policy-dir\n{tmp_path / 'no such folder'}\n--offline\n-e\nso101\n--\n"
    assert done.returncode == 1 and "pass --policy-dir" in done.stderr


def test_does_not_start_when_config_sync_refuses(tmp_path):
    done, _ = run(tmp_path, sync=SYNC, REFUSE="1")
    assert done.returncode == 1 and "may not fit together" in done.stderr and "--policy-dir" not in done.stderr


def test_runs_as_before_without_config_sync(tmp_path):
    done, launched = run(tmp_path)
    assert launched is None and "pass --policy-dir" in done.stderr


def test_does_not_start_when_config_sync_is_installed_but_its_command_is_gone(tmp_path):
    (tmp_path / ".config/colosseum").mkdir(parents=True)
    (tmp_path / ".config/colosseum/sync.json").write_text("{}")
    done, _ = run(tmp_path)
    assert done.returncode == 1 and "Install config sync again" in done.stderr and "--policy-dir" not in done.stderr


@pytest.mark.parametrize("arguments, words", [(["--help"], "Options:"), (["--nonsense"], "unknown option")])
def test_help_and_mistakes(tmp_path, arguments, words):
    done, _ = run(tmp_path, *arguments)
    assert words in done.stdout + done.stderr and "COLOSSEUM_SCRIPT_HELD_BY" not in done.stdout
