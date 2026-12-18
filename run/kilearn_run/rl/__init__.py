"""Reinforcement learning on environments (`kilearn_run.envs`): groups of tries, a curriculum, and the rounds.

- `kilearn_run.rl.groups`: a step's groups. A curriculum draws tasks; each is tried K times against the served policy
  (each try under its own seed, the same on every machine); infrastructure failures are tried again with the same
  seed; a group counts only when all K tries are valid; its grades become rewards and advantages (`drgrpo`, or the
  project's rule); its tries' calls become rows (`kilearn_run.stages.rows`). A step whose captured calls are not exact
  stops there and is refused.

Nothing here imports torch: the rollout side runs without a training stack. The training side (the trainer that keeps
the adapter and its optimizer across rounds) is `kilearn_run.stages.rollout`.
"""

from __future__ import annotations

__all__: list[str] = []
