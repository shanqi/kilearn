"""T0: a dispatch (`kilearn_run.envs.dispatch`) plays each task of a mixed suite on its own environment, under the
policy its case asks for, and classifies, grades and keys it there; `envs.outcome` is the default rule it falls back
on."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from kilearn_run import envs
from kilearn_run.envs import Episode, Grade
from kilearn_run.envs.dispatch import Case, Dispatch
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.groups import GroupSampler, attempt
from kilearn_run.serve import Policy

pytestmark = pytest.mark.t0

POLICY = Policy(base_url="http://127.0.0.1:1/v1", model="m", sampling={"temperature": 0.8, "extra": {"a": 1}},
                timeout=600.0)


@dataclass(frozen=True)
class Task:
    id: str
    family: str


class Fake:
    """An environment that keeps the policy each try was played under, fails its tries when told, and marks every
    key, family and grade with its NAME. `kind`, when given, is its own `outcome` for every try."""

    def __init__(self, name: str, ids: list[str], *, kind: str | None = None, fail: bool = False):
        self.NAME = name
        self.listed = [Task(i, i.split("-")[0]) for i in ids]
        self.played: list[tuple[str, Policy]] = []
        self.fail = fail
        if kind is not None:
            self.outcome = lambda task, episode: kind

    def tasks(self, split: str) -> list[Task]:
        return list(self.listed)

    def task_key(self, task: Task) -> str:
        return f"{self.NAME}:{task.id}"

    def task_family(self, task: Task) -> str:
        return f"{self.NAME}/{task.family}"

    def run(self, task, policy, *, attempt, seed, work_dir) -> Episode:
        self.played.append((task.id, policy))
        return Episode(task=task.id, attempt=attempt, seed=seed, error="down" if self.fail else None)

    def grade(self, task, episode) -> Grade:
        return Grade(passed=True, reward=1.0, details={"graded_by": self.NAME})


class Checked(Fake):
    """A fake with a preflight that keeps the policy it was given."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checked: list[Policy | None] = []

    def preflight(self, policy, *, work_dir):
        self.checked.append(policy)


class Coded(Fake):
    """A fake with the task JSON pair, which marks each task it writes with its NAME and refuses one it did not."""

    def task_to_json(self, task: Task) -> dict:
        return {"id": task.id, "family": task.family, "by": self.NAME}

    def task_from_json(self, data) -> Task:
        assert data["by"] == self.NAME, f"{self.NAME} read a task {data['by']} wrote"
        return Task(data["id"], data["family"])


def _json_task(task: Task) -> bool:
    return task.family == "json"


def test_each_task_is_played_keyed_and_graded_on_the_environment_that_takes_it(tmp_path):
    agent, direct = Fake("agent", ["chat-0", "json-0"]), Fake("direct", ["json-0"])
    mixed = Dispatch(agent, [Case(direct, _json_task)])
    assert all(hasattr(mixed, name) for name in envs.REQUIRED) and mixed.NAME == "agent"
    assert Dispatch(agent, [Case(direct, _json_task)], name="mixed").NAME == "mixed"
    chat, json_task = Task("chat-0", "chat"), Task("json-0", "json")
    for task, env in ((chat, agent), (json_task, direct)):
        episode, grade = envs.play(mixed, task, POLICY, attempt=0, seed=1, work_dir=tmp_path)
        assert grade.details == {"graded_by": env.NAME} and episode.error is None
        assert mixed.task_key(task) == f"{env.NAME}:{task.id}"
        assert mixed.task_family(task) == f"{env.NAME}/{task.family}"
        assert mixed.env(task) is env
    assert [i for i, _ in agent.played] == ["chat-0"] and [i for i, _ in direct.played] == ["json-0"]


def test_the_first_case_that_takes_a_task_plays_it():
    agent, first, second = Fake("agent", []), Fake("first", []), Fake("second", [])
    mixed = Dispatch(agent, [Case(first, _json_task), Case(second, lambda task: True)])
    assert mixed.env(Task("json-0", "json")) is first and mixed.env(Task("chat-0", "chat")) is second
    assert Dispatch(agent).env(Task("json-0", "json")) is agent


def test_a_case_plays_its_tasks_under_its_sampling_and_a_capped_timeout(tmp_path):
    agent, direct = Fake("agent", []), Fake("direct", [])
    mixed = Dispatch(agent, [Case(direct, _json_task, sampling={"extra": {"b": 2}, "effort": "none"},
                                  max_timeout=45)])
    for task in (Task("chat-0", "chat"), Task("json-0", "json")):
        mixed.run(task, POLICY, attempt=0, seed=1, work_dir=tmp_path)
    assert agent.played == [("chat-0", POLICY)]
    (_, played), = direct.played
    assert dict(played.sampling) == {"temperature": 0.8, "extra": {"b": 2}, "effort": "none"}
    assert played.timeout == 45.0 and (played.base_url, played.model) == (POLICY.base_url, POLICY.model)
    assert dict(POLICY.sampling) == {"temperature": 0.8, "extra": {"a": 1}} and POLICY.timeout == 600.0
    # the cap never raises a lower timeout, and a case with nothing to change plays the policy as it is
    short = Policy(base_url="u", model="m", sampling={"temperature": 0.8}, timeout=30.0)
    assert mixed.cases[0].policy(short).timeout == 30.0
    assert Case(direct, _json_task).policy(POLICY) == POLICY


def test_a_try_is_classified_by_the_environment_that_played_it_else_by_the_default_rule(tmp_path):
    agent, direct = Fake("agent", [], kind="policy_failure"), Fake("direct", [], fail=True)
    mixed = Dispatch(agent, [Case(direct, _json_task)])
    chat, json_task = Task("chat-0", "chat"), Task("json-0", "json")
    assert attempt(mixed, chat, 0, 1, POLICY, tmp_path).kind == "policy_failure"
    assert attempt(mixed, json_task, 0, 1, POLICY, tmp_path).kind == "infra"
    direct.fail = False
    tried = attempt(mixed, json_task, 0, 1, POLICY, tmp_path)
    assert tried.kind == "ok" and tried.grade.details == {"graded_by": "direct"}
    # the default rule on its own: an environment without `outcome`
    assert envs.outcome(direct, json_task, Episode(task="json-0", attempt=0, seed=1, error="down")) == "infra"
    assert envs.outcome(direct, json_task, Episode(task="json-0", attempt=0, seed=1)) == "ok"
    assert envs.outcome(agent, chat, Episode(task="chat-0", attempt=0, seed=1, error="down")) == "policy_failure"


def test_tasks_lists_each_task_once_on_the_environment_that_plays_it():
    agent = Fake("agent", ["chat-0", "json-0", "chat-1", "json-1"])
    direct = Fake("direct", ["json-0", "json-1", "json-2"])
    other = Fake("other", ["chat-9"])
    mixed = Dispatch(agent, [Case(direct, _json_task), Case(other, lambda task: task.id == "chat-9")])
    listed = mixed.tasks("test")
    assert [t.id for t in listed] == ["chat-0", "chat-1", "json-0", "json-1", "json-2", "chat-9"]
    assert [mixed.env(t).NAME for t in listed] == ["agent", "agent", "direct", "direct", "direct", "other"]


def test_preflight_runs_each_environments_own_once_under_its_cases_policy(tmp_path):
    agent, direct, plain = Checked("agent", []), Checked("direct", []), Fake("plain", [])
    mixed = Dispatch(agent, [Case(direct, _json_task, sampling={"effort": "none"}, max_timeout=45),
                             Case(direct, lambda task: True), Case(plain, lambda task: True),
                             Case(agent, lambda task: True)])
    mixed.preflight(POLICY, work_dir=tmp_path)
    assert agent.checked == [POLICY]
    (checked,) = direct.checked
    assert checked.timeout == 45.0 and checked.sampling["effort"] == "none"
    mixed.preflight(None, work_dir=tmp_path)
    assert agent.checked[-1] is None and direct.checked[-1] is None and len(direct.checked) == 2


def test_describe_records_the_routing_as_json():
    agent, direct = Fake("agent", []), Fake("direct", [])
    mixed = Dispatch(agent, [Case(direct, _json_task, sampling={"effort": "none"}, max_timeout=45)])
    tasks = [Task("json-1", "json"), Task("chat-0", "chat"), Task("json-0", "json")]
    described = mixed.describe(tasks)
    assert described == {"name": "agent", "default": "agent",
                         "cases": [{"env": "direct", "sampling": {"effort": "none"}, "max_timeout": 45,
                                    "tasks": ["json-0", "json-1"]}]}
    assert json.loads(json.dumps(described)) == described
    assert mixed.describe()["cases"][0]["tasks"] == []
    # another routing reads differently
    assert Dispatch(agent, [Case(direct, _json_task, max_timeout=45)]).describe(tasks) != described


def test_a_case_or_dispatch_with_bad_settings_is_refused():
    direct = Fake("direct", [])
    with pytest.raises(TypeError, match="when"):
        Case(direct, "json")
    with pytest.raises(TypeError, match="sampling"):
        Case(direct, _json_task, sampling=[("effort", "none")])
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match="max_timeout"):
            Case(direct, _json_task, max_timeout=bad)
    with pytest.raises(TypeError, match="Case"):
        Dispatch(Fake("agent", []), [direct])


def test_a_case_can_play_its_tasks_without_some_of_the_policys_sampling(tmp_path):
    agent, direct = Fake("agent", []), Fake("direct", [])
    case = Case(direct, _json_task, sampling={"effort": "none"}, unset=["extra", "extra", "absent"])
    assert case.unset == ("extra", "absent")
    mixed = Dispatch(agent, [case])
    for task in (Task("chat-0", "chat"), Task("json-0", "json")):
        mixed.run(task, POLICY, attempt=0, seed=1, work_dir=tmp_path)
    assert agent.played == [("chat-0", POLICY)]
    (_, played), = direct.played
    assert dict(played.sampling) == {"temperature": 0.8, "effort": "none"} and played.timeout == POLICY.timeout
    assert dict(POLICY.sampling) == {"temperature": 0.8, "extra": {"a": 1}}
    # a case's preflight sees the same policy its tries are played under
    checked = Checked("direct", [])
    Dispatch(agent, [Case(checked, _json_task, unset=("extra",))]).preflight(POLICY, work_dir=tmp_path)
    assert dict(checked.checked[0].sampling) == {"temperature": 0.8}
    # the routing names the keys a case unsets, and only where it unsets any
    assert mixed.describe()["cases"][0]["unset"] == ["extra", "absent"]
    assert "unset" not in Dispatch(agent, [Case(direct, _json_task)]).describe()["cases"][0]
    with pytest.raises(TypeError, match="unset"):
        Case(direct, _json_task, unset="extra")
    with pytest.raises(ValueError, match="extra"):
        Case(direct, _json_task, sampling={"extra": {}}, unset=("extra",))


def test_settings_is_the_routing_without_task_ids_and_a_run_records_it():
    agent, direct = Fake("agent", ["chat-0", "json-0"]), Fake("direct", ["json-0"])
    mixed = Dispatch(agent, [Case(direct, _json_task, sampling={"effort": "none"}, max_timeout=45, unset=("x",))],
                     name="mixed")
    settings = mixed.settings()
    assert settings == {"name": "mixed", "default": "agent",
                        "cases": [{"env": "direct", "sampling": {"effort": "none"}, "max_timeout": 45,
                                   "unset": ["x"]}]}
    described = mixed.describe(mixed.tasks("train"))
    assert {**described, "cases": [{k: v for k, v in c.items() if k != "tasks"} for c in described["cases"]]} \
        == settings
    curriculum = Curriculum(mixed.tasks("train"), behavior=lambda task: task.id, level=lambda task: "0")
    recorded = GroupSampler(mixed, curriculum, group_size=2, groups=1).settings()
    assert recorded["env"] == "mixed" and recorded["env_settings"] == settings
    # another routing is another run; an environment with no settings records none, as before
    other = Dispatch(agent, [Case(direct, _json_task, sampling={"effort": "low"}, max_timeout=45, unset=("x",))],
                     name="mixed")
    assert GroupSampler(other, curriculum, group_size=2, groups=1).settings() != recorded
    assert "env_settings" not in GroupSampler(agent, curriculum, group_size=2, groups=1).settings()


def test_a_dispatch_writes_and_reads_tasks_where_every_environment_has_the_pair():
    agent, direct, other = Coded("agent", []), Coded("direct", []), Coded("other", [])
    mixed = Dispatch(agent, [Case(direct, _json_task), Case(other, lambda task: task.id == "chat-9")])
    for task, env in ((Task("chat-0", "chat"), "agent"), (Task("json-0", "json"), "direct"),
                      (Task("chat-9", "chat"), "other")):
        written = json.loads(json.dumps(mixed.task_to_json(task)))
        assert written == {"env": env, "task": {"id": task.id, "family": task.family, "by": env}}
        assert mixed.task_from_json(written) == task
    with pytest.raises(ValueError, match="'gone'"):
        mixed.task_from_json({"env": "gone", "task": {}})
    # one environment without the pair: the dispatch has none, as an environment without it
    for partial in (Dispatch(agent, [Case(Fake("direct", []), _json_task)]),
                    Dispatch(Fake("agent", []), [Case(direct, _json_task)])):
        assert getattr(partial, "task_to_json", None) is None and getattr(partial, "task_from_json", None) is None
        assert not hasattr(partial, "task_to_json")
