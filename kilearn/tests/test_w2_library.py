"""T0: the two-bit stages as library modules (seam 10). kilearn.w2.distill, kilearn.w2.sft and kilearn.w2.policy hold what a
program built on kilearn uses of the two-bit pilot and stages; the command lines in kilearn.cli are wrappers around them
that export only `main`. A program imports the library, never a command line."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from kilearn.w2 import distill
from kilearn.w2 import policy
from kilearn.w2 import sft

pytestmark = pytest.mark.t0

LIBRARY = (distill, sft, policy)

# What a program built on the stages uses: each name is public in its library module (listed in its __all__, so
# docs/public-api.txt holds it).
SURFACE = {
    distill: ("read_rows", "take_targets", "confidence", "teacher_slice", "evaluate", "memory", "mesh_memory",
              "GATHERED_FILE", "GATHERED_WEIGHTS", "write_gathered", "gather_student", "read_gathered", "assemble",
              "refuse_existing", "shards_file", "part_folder", "CodeLog", "packed_codes", "schedule",
              "stage_optimizer", "protected_names", "WeightAverage", "offset_line", "offset_numbers", "probe_offsets",
              "offset_ramp", "rotation_trains", "rotation_moved", "angle_count", "sign_count", "signs_flipped",
              "CODES_FILE", "offset_steps", "offsets_changed", "offsets_in_use"),
    sft: ("SCHEMA", "ChatRows", "check_chat", "write_mask", "read_chat", "epoch_order", "chat_batch", "evaluate",
          "train", "main"),
    policy: ("Prompts", "read_prompts", "rewards_of", "hold_for_good", "decode_in_graphs", "sample_groups",
             "sample_staged", "responses", "reverse_kl", "rollouts", "evaluate", "ROLLOUTS", "RUN", "write_step",
             "read_step", "step_file", "step_files", "read_parts", "staging_of", "step_parts", "part_seed", "parser",
             "write", "train", "main"),
}


def _imported(module) -> set[str]:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
    return found


@pytest.mark.parametrize("module", LIBRARY, ids=lambda m: m.__name__)
def test_a_library_module_imports_no_command_line(module):
    """The library is below the command lines: a module of it that imported one would make the command line a
    library again."""
    assert not {name for name in _imported(module) if name == "kilearn.cli" or name.startswith("kilearn.cli.")}


@pytest.mark.parametrize("module", LIBRARY, ids=lambda m: m.__name__)
def test_what_a_program_uses_is_public_in_the_library(module):
    missing = [name for name in SURFACE[module] if name not in module.__all__ or not hasattr(module, name)]
    assert not missing and not [name for name in SURFACE[module] if name.startswith("_")]


@pytest.mark.parametrize("name", ["w2_sft", "w2_policy", "w2_pilot"])
def test_a_command_line_module_exports_only_its_main(name):
    """A command line is not a second path to the library: it exports `main`, and is not the library module."""
    command = importlib.import_module(f"kilearn.cli.{name}")
    assert command.__all__ == ["main"] and command not in LIBRARY


@pytest.mark.parametrize("command", ["kilearn.cli.w2_sft", "kilearn.cli.w2_policy", "kilearn.cli.w2_pilot"])
def test_each_command_line_still_runs(command):
    """`python -m` on each command line reaches its parser (the stage itself is tested where it is defined)."""
    done = subprocess.run([sys.executable, "-m", command, "--help"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "usage:" in done.stdout
