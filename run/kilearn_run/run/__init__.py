"""A run: its folder, the record of the software it ran on, its schedule, its verdict, its runner and the dashboard.

`folder.RunFolder` is the only interface between a run and what reads it: the verdict, a dashboard, a person
(run/README.md, "The run folder"). `environment.environment` is the record of the software a run used.
`schedule.lr_at` is the learning rate at a step; `convergence.verdict` decides from a folder whether the run learned
(run/README.md, "The schedule and the verdict").
"""

from kilearn_run.run.folder import RunFolder, find_runs, now_iso, run_id

__all__ = ["RunFolder", "find_runs", "now_iso", "run_id"]
