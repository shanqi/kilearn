"""Reinforcement learning on environments (`kilearn_run.envs`): groups of tries, a curriculum, the rounds, and the
trainer (run/README.md, "RL").

- `kilearn_run.rl.groups`: a step's groups. A curriculum draws tasks; each is tried K times against the served policy
  (each try under its own seed, the same on every machine); infrastructure failures are tried again with the same
  seed; a group counts only when all K tries are valid; its grades become rewards and advantages (`drgrpo`, or the
  project's rule); its tries' calls become rows (`kilearn_run.rl.rows`). A step whose captured calls are not exact
  stops there and is refused.

Only `kilearn_run.rl.trainer` imports torch: the trainer that keeps the adapter and its optimizer across rounds, and
how rows become kilearn batches. Every other module here runs without a training stack: the sampling side's, and the
training side's (`rl.training` calls the trainer it is given).
"""

from __future__ import annotations

__all__: list[str] = []
