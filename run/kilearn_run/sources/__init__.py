"""Sources: where conversations come from, each a module that verifies its files and yields `Conversation`s.

A *task* is a source that is also a benchmark. Its module has, by these names:

    NAME, REPO, REVISION, FILES     what it is called here, and the pinned files it reads (`hub.py`)
    ANSWER_LINE                     the instruction that asks a model for a readable answer line
    APART                           groups scored apart from the headline (GSM-Plus's questions with no answer)
    verify(data_dir)                the files against their pins; the source record
    source_record, conversations    as every source; a conversation's meta has `final_answer`, and `group` if the
                                    task's score is read by group
    read_answer(reply)              the answer a reply gives, or None
    same_answer(got, gold)          whether that answer is the gold one
    cluster(id)                     optional: the unit questions come in, where they are not independent
    STRATUM                         optional: the meta key a probe draws its items stratified by (MATH's `subject`);
                                    without it, a probe takes a split's first items

The tasks are a registry. GSM8K, GSM-Plus and MATH are built in; a project adds its own with `register(module, by=)`,
and `answers`, `probe`, `score` and the teacher-answers source then work on it through these names (`REQUIRED`,
all of them but the optional `cluster` and `STRATUM`). `TASKS` is the registry as it stands, name to module, in the
order the tasks were added. A task's name may not end in `-answers` (`compile <task>-answers` names its teacher
answers), and one repository is read by one task (`task_of` finds a compiled set's task by it).
"""

from __future__ import annotations

from types import ModuleType
from typing import Mapping

from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import gsm8k, gsm_plus, hendrycks_math

__all__ = ["REQUIRED", "connector", "register", "register_connector", "registered", "task", "task_of"]


REQUIRED = ("NAME", "REPO", "REVISION", "FILES", "ANSWER_LINE", "APART", "verify", "source_record", "conversations",
            "read_answer", "same_answer")
TASKS: dict[str, ModuleType] = {module.NAME: module for module in (gsm8k, gsm_plus, hendrycks_math)}
_BY: dict[str, str] = {name: "kilearn-run" for name in TASKS}


def register(module: ModuleType, *, by: str) -> None:
    """Add a task: a module with the names above. Registering the same module again for the same project changes
    nothing; another module under a name already taken, or the same name from another project, is refused."""
    missing = [name for name in REQUIRED if not hasattr(module, name)]
    if missing:
        raise ValueError(f"a task module needs {', '.join(missing)}")
    if not isinstance(by, str) or not by:
        raise ValueError("register needs `by`, the project that adds the task")
    name = module.NAME
    if not isinstance(name, str) or not name or name.endswith("-answers"):
        raise ValueError(f"a task's NAME is a name not ending in -answers (`compile <task>-answers` names the task's "
                         f"teacher answers), got {name!r}")
    held = TASKS.get(name)
    if held is not None and (held is not module or _BY[name] != by):
        raise ValueError(f"task {name!r} is already {'built in' if _BY[name] == 'kilearn-run' else 'registered by ' + _BY[name]}")
    reads = next((other for other, m in TASKS.items() if other != name and m.REPO == module.REPO), None)
    if reads is not None:  # a compiled set names its task by repository: two would make `task_of` pick one
        raise ValueError(f"task {reads!r} already reads {module.REPO!r}; a repository is read by one task")
    TASKS[name], _BY[name] = module, by


def registered() -> dict[str, str]:
    """Every task by name, with who added it (`kilearn-run` for the built-in ones)."""
    return dict(_BY)


def task(name: str):
    """The task of that name."""
    if name not in TASKS:
        raise DatasetError("source.unknown", f"unknown source {name!r}; have {', '.join(TASKS)}")
    return TASKS[name]


def task_of(source: Mapping):
    """The task a compiled set was made from, by the repository in its source record (a teacher-answers set names
    the task's record under `of`)."""
    repo = source.get("of", source).get("repo")
    for module in TASKS.values():
        if module.REPO == repo:
            return module
    raise DatasetError("source.unknown", f"no task reads {repo!r}")


# Connectors: a named function that turns a project's export (a folder or a file of some format) into kilearn records,
# which kilearn's records route then compiles. A command line lists them and calls one by name; what an export looks like
# is the connector's.
CONNECTORS: dict[str, tuple[object, str]] = {}


def register_connector(name: str, connect, *, by: str) -> None:
    """Add a connector `connect(source, out_dir, **options) -> summary` under `name`. The same one again changes
    nothing; another function under a name already taken is refused."""
    if not isinstance(name, str) or not name or not callable(connect):
        raise ValueError("a connector is a name and a callable")
    if not isinstance(by, str) or not by:
        raise ValueError("register_connector needs `by`, the project that adds the connector")
    held = CONNECTORS.get(name)
    if held is not None and held != (connect, by):
        raise ValueError(f"connector {name!r} is already registered by {held[1]}")
    CONNECTORS[name] = (connect, by)


def connector(name: str):
    """The connector of that name."""
    if name not in CONNECTORS:
        raise DatasetError("connector.unknown", f"unknown connector {name!r}; have {', '.join(CONNECTORS) or 'none'}")
    return CONNECTORS[name][0]
