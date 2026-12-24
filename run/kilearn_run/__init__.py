"""kilearn-run: framework services on kilearn (run/README.md). It depends on kilearn, and kilearn never imports it.

Its modules:
- `kilearn_run.site`: what a project sets once for a process (its run records' identity, admission, device options).
- `kilearn_run.recipe`: a training run as data, validated and identified by its digest; `kilearn_run.recipe.sweep` expands a
  recipe and its points into whole recipes.
- `kilearn_run.data`: compiled sets (`kiln.dataset/1`), their compilers and streams, and read checks; `kilearn_run.sources`:
  tasks and connectors.
- `kilearn_run.run`: the run folder, the record of the software a run used, the runner, the schedule, the verdict and
  the dashboard; `kilearn_run.signals`: the pair and soft signals.
- `kilearn_run.envs`, `kilearn_run.serve` and `kilearn_run.rl`: environments, a served policy's recorded calls, and
  reinforcement learning on them; `kilearn_run.rl.trainer` is the RL trainer.
- `kilearn_run.device`: the backends (kilearn's loop on one PyTorch device, or a replica on each of several) and the typed
  options of how a run uses its device (`RunOptions`), applied in one place and recorded for a recipe's digest.
- `kilearn_run.evals`: the task probe, scores over answers folders, and text measures.
- `kilearn_run.hub`: model releases from the Hugging Face Hub, fetched, admitted and made into kilearn artifacts.
- `kilearn_run.cli`: the command line, `kilearn-run`, which a project can run under its own program.
- `kilearn_run.hashing`: SHA-256 over text, kilearn's canonical JSON and files; `kilearn_run.testing`: the helpers kilearn-run's
  own tests share.
"""

__all__: list[str] = []


__version__ = "0.0.1"
