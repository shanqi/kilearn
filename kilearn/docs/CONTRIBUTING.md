# Contributing to the kilearn core

The core is kept small enough that a new reader can read it and predict what it does. The rules below make failures
explicit and require measurements for claims about behaviour.

## Outside contributions

The repository is read-only for anyone outside the project. Issues, discussions and pull requests from outside are not
accepted. The code is Apache-2.0 ([LICENSE](../../LICENSE)): read it, run it, and fork it. The rules below are the ones
the project's own changes follow.

## The rules

1. **Few concepts.** The core is five things: `model`, `loop`, `mesh`, `checkpoint`, `data`. A change that needs a sixth
   concept belongs in a workload, not the core.
2. **One obvious way.** No callbacks, no config layers that resolve at runtime, no implicit discovery. Import by path.
   No abstraction without two callers in the code today. kilearn's registries are explicit, named and checked: a caller
   registers what kilearn does not define with one call per kind (`spec.register_stream`, `spec.register_signal`,
   `params.register_contract`, `onboard.register`), each entry names who registered it (`by=`, reported by
   `registered()`), and an installed package contributes contracts and support records only through the one named
   entry point, `kilearn.contracts` (`kilearn.contributions`), registered under the package's name. Every registration
   refuses a name kilearn already defines, and any second definition of a registered name. `loop.start(admit=)` takes
   the caller's admission policy (D2).
3. **Breadth lives in workloads.** A new model family, algorithm, adapter kind or precision must not add code to the loop.
4. **Make it raise.** Nothing fails silently:
   - **no `strict=False`** anywhere — partial loads are a separate, named, audited function;
   - **no default for a missing input** — `batch.get("teacher_logprobs", zeros)` would silently substitute a phantom
     teacher when the required probabilities are missing;
   - **every filter counts what it drops**, and a drop above its threshold (default 0) raises;
   - **no warn-and-continue** on a load, a conversion, or a config key.
5. **Every gate has a negative control.** A test that has never been seen to fail is not a test. Each gate comes with a
   known-bad input it must reject, and CI fails if that input passes.
6. **A tolerance is smaller than the effect it guards**, and its derivation is written next to it.
7. **References come from the training side**, never from the artifact under test.

## Budgets

| | Limit |
|---|---|
| `kilearn/loop.py` | ~1,000 lines (701 on 2026-12-24, its scorers moved to `kilearn/scoring.py`): the signal and resume paths |
| the core: the package's modules and command lines without the two-bit family (`kilearn.w2`, `kilearn.cli.w2_*`, `kilearn.gguf`) and without the examples | ~11k lines (11,320 on 2026-12-27): past the budget on purpose, for a mesh across machines, for `kilearn.testing.patched` refusing a copy of what it patches, for the header of the new `kilearn/scoring.py`, and for `kilearn.gptq` with `kilearn.peft.deltas` (202 lines on 2026-12-25): a trained adapter folded into a quantized model's own grid, only the codes chosen again, and `kept`, the measure that shows how much of the update a fold keeps (folded from the model's decoded weight, a sub-step update rounds back to the base; from the weight its grid was fitted to, it is kept); a downstream project held its own copy of that GPTQ core and deletes it; for the tests' start on frozen-code grids (`kilearn.testing.frozen_code_start`, 28 lines); and for a stage's load of a model in the dtypes it is stored in (`checkpoint.load_as_saved`, with the record of each held parameter's dtype, 42 lines): a base kept in bf16 starts a stage as it is, where its fp32 copy takes twice the memory. Until something moves out of the core or the budget is raised, every line added to it needs its own written reason |
| T0 test tier | ≤20 minutes on CPU for each job: the T0 workflow (`.github/workflows/t0.yml`) runs each install mode as eight parts in parallel, and each part's test step times out at twenty minutes |

Exceeding a budget needs a written reason.

## Every change answers

1. What does this let us delete?
2. What is the simplest version that works?
3. Which test proves it — and which known-bad input does that test reject?

## Specs

Each interface has a specification, and code follows it: changing an interface means changing its specification and
its tests first. The specifications are not part of this repository; code comments and docstrings name them, and the
module docstrings and tests state what each interface does.

| Spec | Interface |
|---|---|
| F1 | the manifest on every artifact (`kilearn.manifest`) |
| F2 | the on-disk artifact (`kilearn.checkpoint`) |
| F3 | `train(...)` and `Signal` (`kilearn.loop`, `kilearn.signals`) |
| F4 | model definitions and strict load (`kilearn.model`) |
| F5 | the codec, the compiler and the shard stream (`kilearn.codec`, `kilearn.compile`, `kilearn.data`) |
| F10 | the records people provide, purposes and the policy, deletion (`kilearn.records`) |
| adapters | LoRA adapters and the adapter bank (`kilearn.adapters`) |
| precision | the precision contracts, two-bit weights included (`kilearn.params`, `kilearn.w2`) |
| onboarding | the onboarding gate and the support record (`kilearn.onboard`) |
| accelerator gate | the single-device accelerator gate (`kilearn.cli.accelerator_gate`) |

The decisions D1 to D3 that code comments name are kept with the specifications: D1, a small core of its own on
PyTorch; D2, keep a training API possible (the interface is data, the step is the unit); D3, training for a reply
served with thinking on (decided, not built).

## Text files

- **Every text read and write names `encoding="utf-8"`**, so a config or a history reads the same on every machine
  (the Mac for development, Linux on the GPU nodes). `tests/test_portability.py` enforces it.

## Test seams

A test that patches a module's global (`monkeypatch.setattr(onboard, "RECORDS", folder)`) reaches only the code that
reads it in that module. Once that code moves, the patch reaches nothing, and the test fails, sleeps, or passes without
checking anything. So a test changes what kilearn reads through a named seam in `kilearn.testing`:

- **A hook** (a function a test breaks, counts or replaces): `patched(package, NAME=value)` sets it on every module of
  the package that binds it, and refuses a name no module binds. A hook of a module inside a package such as
  `kilearn.w2` is patched on the package (`patched(w2, sample_groups=...)` for `w2.policy`'s), so that the patch still
  reaches every reader after the module's code is split or moved within the package. A hook of a module directly
  under kilearn is patched on that module (`patched(onboard, pins=...)`): it still reaches every reader once the
  module is split into a package, and a copy that another loaded kilearn module binds is refused by name, where
  `patched(kilearn, ...)` would refuse no copy, and would be refused itself once any kilearn module bound something
  else under the name. The test checks what the patch changed (what a spy was asked, the slices a smaller bound cut,
  the pins a refusal names), so that a patch that reaches no reader fails it. A name the module imports rather than
  defines (`patched(fp, load_file=...)`, safetensors') is never refused as a copy, so that check is all that catches a
  reader binding it elsewhere.
- **A registry**: its own seam puts it back in place after the block (`kilearn_records`, `isolated_onboarding`,
  `isolated_contracts`; kilearn-run's `isolated_signal_kinds`).
- **The mesh** (`kilearn.mesh`): a test that plays a rank replaces what it reads of the mesh with `patched(kmesh,
  gather=..., rank=...)`. kilearn's modules read the mesh through it when they call it (`from kilearn import mesh as
  kmesh`, then `kmesh.gather(...)`), never `from kilearn.mesh import gather`, so the patch reaches every reader:
  `tests/test_testing_seams.py` imports every module of kilearn and fails while one binds a function of the mesh
  (exported or private) itself. What `join` keeps (`_held`) is a dict filled in place, under `restored`.
- **A test that asserts something never runs**, by patching it to raise, also shows that the patch fires where it must.
- **A hook replaced only to save time** (a retry's wait, a timeout) is checked by what it was asked for, or by a bound
  on the test's time well clear of the real wait. A patch that reaches nothing would otherwise pass, only slower.
  kilearn-run's `backoff` fixture records the waits `kilearn_run.serve` asks for between tries
  (`patched(serve, _sleep=...)`), and the tests that retry assert them.
- **A hook replaced only to save memory** is seen to reach its reader on something small first, since a patch that
  reaches nothing would spend the memory before an assert could fail. The test that fingerprints a model's whole
  vocabulary with 4 probes (`patched(fp, N_PROBES=4, probes=...)`) first saves a tiny model and checks it was
  fingerprinted with 4. kilearn's modules read the fingerprint through its module (`fp.write(...)`), and
  `tests/test_testing_seams.py` fails while one binds a function of it itself.

kilearn-run's environments and kilearn-cloud's providers have registry seams of their own too:
`kilearn_run.testing.isolated_environments` and `kilearn_cloud.testing.isolated_providers`. kilearn-cloud does not
depend on kilearn, so its seam has its own copy of `restored`. kilearn-run's site has one as well,
`kilearn_run.testing.isolated_site()`: its block starts with no site, so it may register another project's, which
`site.register` refuses outside it, and the list `register` fills in place gets back what it held, in place.

A test replaces how kilearn-run builds a backend with `patched(kilearn_run.device, backend_for=...)`. kilearn-run's
modules import `backend_for` inside the function that calls it (`from kilearn_run.device import backend_for`), never
at import, so the patch reaches every reader: `tests/test_testing_seams.py` imports every module of kilearn-run too, and
fails while one binds a function of `kilearn_run.device` itself. Its types (`Backend`, `Session`) may be imported for
annotations. A hook of a module directly under `kilearn_run` is patched on that module, as onboard's is:
`patched(site, admit_for=...)`, `patched(site, environment=...)`. kilearn-run's modules read the site through it when
they call it (`from kilearn_run import site`, then `site.environment()`), and the same test fails while one binds a
function of `kilearn_run.site` itself.

`monkeypatch.setitem` on a registry's own dict reaches every reader already, and so does a setting read through its
package when it is used (`w2.DENSE_BLOCK`). What belongs to the process (`sys.argv`, `sys.path`, `torch.load`,
`subprocess.run`) is patched as before, on its own module (`subprocess`, not a gate's `gate.subprocess`), so that the
patch names nothing of kilearn's for a move to take away. Older tests that patch module globals are converted as their
files are next touched. A stub that the test's path no longer reaches (the test still passes with the real function
made to raise) is removed instead.

A registry that another package fills when it is imported (kilearn-run's pair and soft signals, in `kilearn.spec`'s
tables) is cut down to kilearn's own entries in place, inside `restored`, never rebound to filtered copies:
`tests/test_signal_registry.py`'s `kilearns_own` takes the other entries out and puts them back after the block.

kilearn's own support records (`kilearn/support/`, `onboard.RECORDS`) are never a test's to write. A test that gates
names a records folder of its own (`onboard.gate(..., records=folder)`), even where a fixture has redirected `RECORDS`
there with `kilearn_records`, so that the write does not depend on the redirect. Only a test of the default itself
(the gate command told no folder) writes through the redirect. The conftests check the folder after every test and
at the end of the run (`tools/records_guard.py`): a test that writes, changes or deletes anything there fails at its
tear-down, naming what it touched, and the run fails too. What the folder held when the run started (your own edits,
committed or not) fails nothing.

A test registers inside the registry's seam, in the test or in a fixture of the test's own scope: kilearn's onboard
tables (`isolated_onboarding()`), contracts (`isolated_contracts()`) and spec tables (`restored` over all four),
kilearn-run's signal kinds (`isolated_signal_kinds()`), environments (`isolated_environments()`) and site
(`isolated_site()`), kilearn-cloud's providers (`isolated_providers()`). The conftests compare each registry's tables,
and every kilearn-run module's binding of `SIGNAL_KINDS`, before and after every test (`tools/registry_guard.py`): a
test that leaves one changed fails at its tear-down, naming each change, and the guard puts it back as it was before
the test; a registration while the tests are collected fails the run and no test. A fixture of a wider scope that
registers is blamed on its first test, so kilearn-run's tests register the site they run as for each test
(`run/tests/conftest.py`'s `site_of_the_tests`). A control that shows what a run did before a guard turns it off:
`-p no:kilearn-registry-guard` (or its first name, `-p no:kilearn-signal-kind-guard`), or `-p no:kilearn-records-guard`
for the records guard.

A value kilearn binds anew as it runs, such as what `kilearn.contributions` has loaded (`_LOADED`, bound when a load
ends), is patched in the module that binds and reads it. A copy bound in another module, such as a re-export after a
split, keeps the value it was imported with: once anything has loaded, `patched` on the package would take that copy
for the one to replace and leave the loader's alone. `tests/test_contributions.py`'s `installed` finds the loader
through `contributions.loaded`. A seam that only puts such a value back, setting nothing, puts back every binding of
it, each to what it held, and need not know which module binds it anew: kilearn-run's `isolated_signal_kinds` does so
for `recipe.SIGNAL_KINDS`, which `register_signal_kind` binds anew.
