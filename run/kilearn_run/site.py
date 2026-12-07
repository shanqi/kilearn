"""The project a process runs for: what it sets once (run/README.md, "The site").

A project built on kilearn-run has a few things that are one per process: the record of the software its runs used, how
it admits an architecture to train, and its options for each kind of device. It registers them together, once, as a
`Site`. kilearn-run reads the site where it needs one of them and does without when none is registered: a run then
records the software without a project's commit, admits through kilearn-run's own admission
(`kilearn_run.hub.admission.admit`, under the recipe's policy and through the records folder the run is given), and
starts a device with no options of a project's.

What a project adds to open-ended sets (tasks, read-time checks, connectors, schema aliases, signal kinds) goes into
those sets' own registries, not here.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

__all__ = ["Site", "admit_for", "current", "device_defaults", "environment", "register"]


@dataclass(frozen=True)
class Site:
    """One project's settings for a process.

    - `name`: the project, as its registrations name it (`by=`).
    - `environment()`: the record of the software a run used (`kilearn_run.run.environment.environment` with the
      project's checkout); None records it without a project.
    - `admission(policy, records_dir)`: the `admit(model, precision)` a backend's `prepare` takes, under the recipe's
      admission policy and a support-records folder (None: the project's own); it must pickle, for replicas. None
      admits through kilearn-run's own admission, as without a site (`admit_for`).
    - `device_defaults(device_type)`: `RunOptions` fields the project wants on a kind of device when a recipe says
      nothing; called when a backend starts on a device and when it prepares a model, and may raise to refuse.
    """

    name: str
    environment: Callable[[], dict] | None = None
    admission: Callable[[str, Path | None], Callable] | None = None
    device_defaults: Callable[[str], Mapping] | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a site is named by its project")
        for field in ("environment", "admission", "device_defaults"):
            if getattr(self, field) is not None and not callable(getattr(self, field)):
                raise ValueError(f"Site.{field} is a callable or None")


_SITE: list[Site] = []  # at most one


def register(site: Site) -> None:
    """Make `site` the process's. The same project registering again replaces its site (a module imported again);
    another project's is refused: which project's admission or defaults a run got would depend on import order."""
    if not isinstance(site, Site):
        raise TypeError(f"register takes a Site, got {type(site).__name__}")
    if _SITE and _SITE[0].name != site.name:
        raise ValueError(f"this process runs for {_SITE[0].name}; {site.name} cannot register a site too")
    _SITE[:] = [site]


def current() -> Site | None:
    """The registered site, or None."""
    return _SITE[0] if _SITE else None


def environment() -> dict[str, Any]:
    """The record of the software a run used: the site's, or kilearn-run's without a project."""
    site = current()
    if site is not None and site.environment is not None:
        return site.environment()
    from kilearn_run.run.environment import environment as without_project

    return without_project(project=None)


def admit_for(policy: str, records_dir: Path | None = None) -> Callable | None:
    """The `admit` a backend's `prepare` takes for a recipe's admission policy and the support-records folder a run is
    given: the site's; without one (or a site without an admission), kilearn-run's own, which honours both."""
    site = current()
    if site is None or site.admission is None:
        return functools.partial(_admit, policy=policy, records=None if records_dir is None else Path(records_dir))
    return site.admission(policy, None if records_dir is None else Path(records_dir))


def _admit(model, precision: str, *, policy: str, records: Path | None) -> dict:
    """kilearn-run's own admission, where no site gives one: `kilearn_run.hub.admission.admit` under the recipe's
    policy, through the records folder the run was given (recorded as `records_dir`), then kilearn's package, then
    the records installed packages contribute, kilearn's own deciding over a contributed one. `strict` raises a
    refusal; `experimental` records it and the run goes on. The record says which admission applied (`by`). A
    module-level function in a partial, so it pickles for replicas."""
    from kilearn_run.hub import admission

    return {"by": "kilearn_run.hub.admission",
            **admission.admit(model, precision, policy=policy, records=records, label="records_dir")}


def device_defaults(device_type: str) -> dict:
    """The site's options on a kind of device (`cpu`, `mps`, `cuda`), as `RunOptions` fields; {} without a site."""
    site = current()
    if site is None or site.device_defaults is None:
        return {}
    given = site.device_defaults(device_type)
    if not isinstance(given, Mapping):
        raise TypeError(f"the device defaults of {site.name} for {device_type!r} are not a mapping: {given!r}")
    return dict(given)
