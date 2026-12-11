"""kilearn-run's mutation registry, checked by kilearn's own runner (tools/mutation_check.py).

    .venv/bin/python tools/run_mutation_check.py [--log-dir DIR] [-- pytest options]

A tool of the source checkout, not part of the kilearn-run package.

The runner copies a project that holds `kilearn/` and `tests/`, applies one change at a time, and counts a change as
caught only when a test call fails. It knows one package, kilearn. So the project it is given here is staged: kilearn as
installed, kilearn_run from this checkout, and kilearn-run's tests, side by side in a temporary folder. A staged conftest
refuses a run that would import kilearn_run from anywhere else. Every entry is (label, path under run/, old text,
new text), and the old text occurs exactly once (tools/tests/test_mutation_registry.py).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import kilearn

RUN = Path(__file__).resolve().parents[1] / "run"  # run/: kilearn_run/ and tests/


def _tool(name: str):
    """A sibling module in tools/ (not a package), loaded once by path."""
    import importlib.util
    import sys

    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # before executing it: its dataclasses look their module up
        spec.loader.exec_module(module)
    return sys.modules[name]


mc = _tool("mutation_check")

OPTIONS = "kilearn_run/device/options.py"
RECIPE, SWEEP = "kilearn_run/recipe/__init__.py", "kilearn_run/recipe/sweep.py"
FOLDER, ENVIRONMENT = "kilearn_run/run/folder.py", "kilearn_run/run/environment.py"
HASHING, PASSES = "kilearn_run/hashing.py", "kilearn_run/device/passes.py"
TORCH, DEFAULTS = "kilearn_run/device/torch_backend.py", "kilearn_run/device/defaults.py"
REPLICATED, PROFILING = "kilearn_run/device/replicated.py", "kilearn_run/device/profiling.py"
PRECISION, DEVICE = "kilearn_run/device/precision.py", "kilearn_run/device/__init__.py"
SCHEDULE, VERDICT = "kilearn_run/run/schedule.py", "kilearn_run/run/convergence.py"
COMPILED, CHECKS, STREAM = "kilearn_run/data/compiled.py", "kilearn_run/data/checks.py", "kilearn_run/data/stream.py"
SOURCES, SITE = "kilearn_run/sources/__init__.py", "kilearn_run/site.py"
REPLICATED_INIT = "kilearn_run/device/replicated.py"
RUNNER, SIGNALS, ROLLOUT = "kilearn_run/run/runner.py", "kilearn_run/signals.py", "kilearn_run/stages/rollout.py"
DASHBOARD = "kilearn_run/run/dashboard.py"
FETCH, RELEASE = "kilearn_run/hub/fetch.py", "kilearn_run/hub/release.py"
TEMPLATES, ADMISSION = "kilearn_run/hub/templates.py", "kilearn_run/hub/admission.py"
PROBES, SCORING, TEXT = "kilearn_run/evals/probes.py", "kilearn_run/evals/scoring.py", "kilearn_run/evals/text.py"
CLI = "kilearn_run/cli.py"
MUTATIONS = [
    # The record.
    ("run options: a field at its default is recorded", OPTIONS,
     "            if value == f.default:\n                continue", "            if False:\n                continue"),
    ("run options: names are kept in the order given, so one set has several records", OPTIONS,
     "    return tuple(sorted(names))", "    return names"),
    ("run options: a record key that is not a field is accepted", OPTIONS,
     "        if unknown:\n            raise ValueError(f\"run options have no field", "        if False:\n            raise ValueError(f\"run options have no field"),
    ("run options: a low MPS watermark above the high one is accepted", OPTIONS,
     "        if high is not None and low is not None and high and low > high:", "        if False:"),
    # The process.
    ("run options: sdp_backends leaves on a kernel it does not name", OPTIONS,
     "                enable(name in self.sdp_backends)", "                enable(True)"),
    ("run options: tf32 sets the matrix-product flag only", OPTIONS,
     "            torch.backends.cudnn.allow_tf32 = self.tf32", "            pass"),
    ("run options: deterministic is recorded and not set", OPTIONS,
     "            torch.use_deterministic_algorithms(self.deterministic)", "            pass"),
    ("run options: the CUDA allocator setting acts on another kind of device", OPTIONS,
     "            if kind == \"cuda\":\n                _cuda_allocator(self.allocator)", "            if True:\n                _cuda_allocator(self.allocator)"),
    ("run options: the environment's other allocator setting is overridden", OPTIONS,
     "    if other:\n        raise ValueError(f\"the environment sets the allocator otherwise", "    if False:\n        raise ValueError(f\"the environment sets the allocator otherwise"),
    ("run options: the allocator setting is taken after CUDA started without it", OPTIONS,
     "    if not held and torch.cuda.is_initialized():", "    if False:"),
    ("run options: the environment's other MPS watermark is overridden", OPTIONS,
     "        if held is not None and float(held) != value:", "        if False:"),
    ("run options: the high MPS watermark is not set through torch", OPTIONS,
     "        torch.mps.set_per_process_memory_fraction(high)", "        pass"),
    # The model.
    ("run options: the recompute pattern is recorded and not applied", OPTIONS,
     "            km.recompute_layers(model, **self.recompute.record())", "            pass"),
    ("run options: the rotary wrapper acts off MPS", OPTIONS,
     "            if kind == \"mps\":\n                facts[\"mps_fp32_rotary\"]", "            if True:\n                facts[\"mps_fp32_rotary\"]"),
    ("run options: the rotary wrapper leaves MPS autocast on", OPTIONS,
     "        with torch.autocast(\"mps\", enabled=False):", "        with torch.autocast(\"mps\", enabled=True):"),
    ("run options: each module gets its own compiled function", OPTIONS,
     "        if cls not in shared:", "        if True:"),
    ("run options: a misspelt class to compile is a silent no-op", OPTIONS,
     "    if missing:\n        raise ValueError(f\"the run options compile", "    if False:\n        raise ValueError(f\"the run options compile"),
    # The step.
    ("run options: the pool is trimmed off MPS", OPTIONS,
     "        if not self.mps_pool_trim or torch.device(device).type != \"mps\":", "        if not self.mps_pool_trim:"),
    ("run options: the pool is not trimmed after the step", OPTIONS,
     "            hook.remove()\n            trim(0.0)", "            hook.remove()"),
    # Recipes.
    ("recipe: a recipe that gives no run options imports the device layer to read them", RECIPE,
     "    if not record:  # nothing to check", "    if False:  # nothing to check"),
    ("recipe: an unknown top-level key is accepted", RECIPE,
     "    if unknown:\n        raise RecipeError(f\"recipe has unknown keys", "    if False:\n        raise RecipeError(f\"recipe has unknown keys"),
    ("recipe: max_grad_norm 0 or NaN is accepted", RECIPE,
     "        _positive_finite(self.max_grad_norm, \"max_grad_norm\", allow_none=True)", "        pass"),
    ("recipe: the digest leaves the optimizer out", RECIPE,
     "        return sha256_json(self.to_dict())", "        return sha256_json({k: v for k, v in self.to_dict().items() if k != \"optimizer\"})"),
    ("recipe: no ranks are written as an empty list, so the digest moves", RECIPE,
     "        if ranks:  # without them", "        if True:  # without them"),
    ("recipe: a recorded recipe is not given the fields added since", RECIPE,
     "            data[section].setdefault(key, value)", "            pass"),
    ("recipe: a registered signal kind is still refused", RECIPE,
     "        _one_of(self.kind, tuple(_SIGNAL_KINDS), \"signals[].kind\")", "        _one_of(self.kind, (\"ce\", \"pair\", \"soft\"), \"signals[].kind\")"),
    ("recipe: another project's registration replaces a signal kind", RECIPE,
     "    if held is not None and held != by:", "    if False:"),
    # Sweeps.
    ("sweep: two points that are one recipe are accepted", SWEEP,
     "        if same is not None:", "        if False:"),
    ("sweep: a grid is zipped, not multiplied", SWEEP,
     "        for combo in itertools.product(*grid.values()):", "        for combo in zip(*grid.values()):"),
    ("sweep: a point is not named after its sweep", SWEEP,
     "\"name\": f\"{name}-{label}\"}", "\"name\": label}"),
    # The run folder.
    ("run folder: a folder that exists is written over", FOLDER,
     "        if path.exists():\n            raise FileExistsError", "        if False:\n            raise FileExistsError"),
    ("run folder: a non-finite number is written as it is", FOLDER,
     "        if isinstance(v, float) and (v != v or v in (float(\"inf\"), float(\"-inf\"))):", "        if False:"),
    ("run folder: a line still being written fails the reader", FOLDER,
     "            except json.JSONDecodeError:\n                return", "            except KeyError:\n                return"),
    ("run folder: a summary is written twice", FOLDER,
     "        if target.exists():\n            raise FileExistsError", "        if False:\n            raise FileExistsError"),
    ("run folder: an amended summary drops what it replaces", FOLDER,
     "\"supersedes\": [{**previous, \"reason\": reason}, *earlier]", "\"supersedes\": [*earlier]"),
    # The environment record.
    ("environment: a project's checkout is recorded with no source", ENVIRONMENT,
     "            if isinstance(source, str) or not source:  # else every", "            if False:  # else every"),
    ("environment: a project's source that names nothing in its checkout is taken", ENVIRONMENT,
     "            if not any((Path(root) / area).exists() for area in source):", "            if False:"),
    ("environment: a changed source is not marked dirty", ENVIRONMENT,
     "    return commit + (\"-dirty\" if dirty else \"\")", "    return commit"),
    ("environment: compiled files count as source", ENVIRONMENT,
     "    return \"__pycache__\" in path.parts or path.suffix == \".pyc\" or path.name == \".DS_Store\"",
     "    return path.name == \".DS_Store\""),
    ("environment: a folder inside the checkout is taken for the checkout", ENVIRONMENT,
     "        if Path(top).resolve() != repo.resolve():\n            return None", "        if False:\n            return None"),
    ("environment: an installed file edited after install leaves the commit clean", ENVIRONMENT,
     "    return Code(came_from, commit and commit + (\"-dirty\" if changed else \"\"), digest,",
     "    return Code(came_from, commit, digest,"),
    ("environment: an installed file's content is not checked against its RECORD", ENVIRONMENT,
     "            changed = changed or actual != expected.value", "            changed = changed"),
    ("environment: a file added after install is not noticed", ENVIRONMENT,
     "    changed = set(present) != set(recorded)", "    changed = False"),
    ("environment: git's placeholder in a build stamp is taken for a commit", ENVIRONMENT,
     "    return commit if isinstance(commit, str) and _COMMIT.fullmatch(commit) else None",
     "    return commit if isinstance(commit, str) else None"),
    ("environment: an editable install is digested as if built", ENVIRONMENT,
     "    if (direct.get(\"dir_info\") or {}).get(\"editable\"):", "    if False:"),
    ("environment: a commit not known is left unexplained", ENVIRONMENT,
     "            unknown[f\"{key}_commit\"] = found.commit_why", "            pass"),
    ("environment: a stamp that names no commit is always called a working-tree build", ENVIRONMENT,
     "                None if commit else _stamp_unread(dist, name),",
     "                None if commit else f\"{name} was built from a working tree, not from `git archive`\","),
    ("environment: an installed file removed after the install is not noticed", ENVIRONMENT,
     "    for path in _listed(dist):", "    for path in dist.files or ():"),
    ("environment: a stamp removed after the install is read as unreadable", ENVIRONMENT,
     "        if not file.is_file():\n            return f\"{name}'s build stamp is missing",
     "        if False:\n            return f\"{name}'s build stamp is missing"),
    ("environment: kilearn-run's version is listed only when asked for", ENVIRONMENT,
     "    names = list(dict.fromkeys([*packages, *(dist for _, dist in CODE)]))", "    names = list(packages)"),
    ("environment: the build stamp counts in the installed digest", ENVIRONMENT,
     "        if not _stamp(name):\n            digest.update(_entry(name, content))",
     "        if True:\n            digest.update(_entry(name, content))"),
    # Hashes and passes.
    ("hashing: a JSON digest is not kilearn's canonical one", HASHING,
     "    return sha256_bytes(canonical_json(obj))", "    return sha256_bytes(repr(obj).encode())"),
    ("hashing: a file's size counts reads, not bytes", HASHING,
     "            size += len(chunk)", "            size += 1"),
    ("passes: the smallest pass goes first", PASSES,
     "key=lambda i: (-sizes[i], i))", "key=lambda i: (sizes[i], i))"),
    ("passes: a pass goes to the share with the most", PASSES,
     "        s = min(range(shares), key=lambda s: (load[s], s))", "        s = max(range(shares), key=lambda s: (load[s], s))"),
    # The torch backend.
    ("torch backend: a base in another dtype than declared is accepted", TORCH,
     "            assert_base_dtype(model, base_dtype, islands)\n", "            pass\n"),
    ("torch backend: the caller's admission is not what kilearn's loop starts with", TORCH,
     "                         admit=admit, packing=False, head_chunk",
     "                         admit=None, packing=False, head_chunk"),
    ("torch backend: the project's options are not read when it starts", TORCH,
     "        self.device_options = RunOptions(**dd.for_device(kind))", "        self.device_options = RunOptions()"),
    ("torch backend: a recipe's run options are not applied to the model", TORCH,
     "        self.applied = dataclasses.replace(options, **unset).apply(model, self.device)",
     "        self.applied = dataclasses.replace(options, **unset).apply_process(self.device) or {}"),
    ("torch backend: an adapter's masters stay bf16 on a bf16 base", TORCH,
     "                    p.data = p.data.float()", "                    pass"),
    # A project's options for a device.
    ("device defaults: the recipe's record does not override the project's options", DEFAULTS,
     "    values.update({name: getattr(given, name) for name in (record or {})})", "    pass"),
    ("device defaults: activation checkpointing without a pattern recomputes nothing", DEFAULTS,
     "        values[\"recompute\"] = km.Recompute(every=1)", "        pass"),
    ("device defaults: deterministic false turns deterministic algorithms off", DEFAULTS,
     "    values[\"deterministic\"] = True if deterministic else None", "    values[\"deterministic\"] = bool(deterministic)"),
    # Replicas, profiling, precision, names.
    ("replicated: one device is taken for replicas", REPLICATED,
     "        if len(devices) < 2 or len(kinds) != 1 or kinds - {\"cuda\", \"cpu\"}:", "        if len(kinds) != 1 or kinds - {\"cuda\", \"cpu\", \"mps\"}:"),
    ("replicated: passes are shared by count, not by padded positions", REPLICATED,
     "    return spread([b.input_ids.numel() for b in batches], replicas)", "    return spread([1 for b in batches], replicas)"),
    ("replicated: the replicas are not given the site's device defaults", REPLICATED,
     "        site_defaults = None if project is None else (project.name, {kind: dd.for_device(kind)})",
     "        site_defaults = None"),
    ("replicated: a replica does not register the device defaults it was given", REPLICATED,
     "    if site_defaults is not None and site.current() is None:", "    if False:"),
    ("replicated: a replica's given defaults are for another kind of device", REPLICATED,
     "    return dict(given.get(device_type, {}))", "    return {}"),
    ("replicated: prepare sends arguments that cannot pickle to its replicas", REPLICATED,
     "            ForkingPickler.dumps(kwargs)", "            pass"),
    ("profiling: operator shares are not divided by the total", PROFILING,
     "        r[\"share\"] = r[key] / total if total else 0.0", "        r[\"share\"] = r[key]"),
    ("profiling: module classes come in name order", PROFILING,
     "            for name in sorted(spent, key=lambda n: -spent[n])]", "            for name in sorted(spent)]"),
    ("precision: an island weight held in bf16 passes the base-dtype check", PRECISION,
     "                   and p.dtype != (torch.float32 if n in islands else want))", "                   and p.dtype != want)"),
    ("device: a replicated name is read on its first device as it is", DEVICE,
     "        return \":\".join([*head[:2], head[2].split(\",\")[0]])", "        return name"),
    # The schedule and the verdict.
    ("schedule: warmup starts at zero", SCHEDULE,
     "        return lr * (step + 1) / spec.warmup_steps", "        return lr * step / spec.warmup_steps"),
    ("schedule: cosine decays as linear", SCHEDULE,
     "        return floor + (lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))", "        return floor + (lr - floor) * (1 - progress)"),
    ("schedule: the decay ends one step early", SCHEDULE,
     "    span = max(total_steps - spec.warmup_steps - 1, 1)", "    span = max(total_steps - spec.warmup_steps - 2, 1)"),
    ("verdict: the train trend ignores the noise of the window means", VERDICT,
     "    passed = slope is not None and decrease > 2 * decrease_se and not rising",
     "    passed = slope is not None and decrease > 0 and not rising"),
    ("verdict: the held-out change passes whatever its interval", VERDICT,
     "    return {\"passed\": boot[\"ci95\"][1] < 0,", "    return {\"passed\": True,"),
    ("verdict: a failure after a resumed conclusion counts against training", VERDICT,
     "                      if k == \"failure\" and finals and resumed and finals[0] < i < resumed[-1]]",
     "                      if False]"),
    # The dashboard.
    ("dashboard: serving on port 0 prints port 0, not the port it took", DASHBOARD,
     "    port = server.server_address[1]  # the port", "    port = port  # the port"),
    ("dashboard: a value that is not text reaches the page as it is", DASHBOARD,
     "v if v is None or isinstance(v, str) else json.dumps(v, sort_keys=True)", "v"),
    ("dashboard: a page under any host name reads the runs", DASHBOARD,
     "            if name not in LOCAL_NAMES:\n                self.send_response(403)",
     "            if False:\n                self.send_response(403)"),
    ("dashboard: a host name is matched with its port left on", DASHBOARD,
     '            name = host[:host.index("]") + 1] if host.startswith("[") and "]" in host else host.rsplit(":", 1)[0]',
     "            name = host"),
    ("dashboard: a control is shown as a main run of its own", DASHBOARD,
     "        if main_of(v) in names:\n            continue", "        if False:\n            continue"),
    ("dashboard: a heartbeat that stopped is not noticed", DASHBOARD,
     "    stale = state == \"running\" and heartbeat is not None and now - heartbeat > STALE_S", "    stale = False"),
    ("dashboard: the environment keys given are ignored", DASHBOARD,
     "    if keys is None:\n        keys = sorted(", "    if True:\n        keys = sorted("),
    ("dashboard: by default keys that name no commit are shown", DASHBOARD,
     "sorted(k for k in record if k.endswith(\"_commit\"))", "sorted(record)"),
    ("dashboard: a regressed task probe is not shown as one", DASHBOARD,
     "\"REGRESSED\" if hi < 0 else \"UNRESOLVED\"", "\"UNRESOLVED\""),
    ("dashboard: the table's name filter is ignored", DASHBOARD,
     "        if match not in v[\"name\"]:\n            continue", "        if False:\n            continue"),
    ("dashboard: one damaged file in a run folder ends every run's view", DASHBOARD,
     "        except ValueError:  # not JSON", "        except ZeroDivisionError:  # not JSON"),
    # Data: compiled sets, their aliases, read checks.
    ("compiled: a set's paths are not found where its alias kept them", COMPILED,
     "    if alias is not None and alias.location is not None:", "    if False:"),
    ("compiled: a set under an unregistered name is read", COMPILED,
     "    if manifest.get(\"schema\") != SCHEMA and _alias(manifest) is None:", "    if False:"),
    ("compiled: a manifest's schema is looked up as a name whatever it is", COMPILED,
     "    return ALIASES.get(schema) if isinstance(schema, str) else None", "    return ALIASES.get(schema)"),
    ("compiled: a manifest that is not an object is read as one", COMPILED,
     "    if not isinstance(manifest, dict):\n        raise DatasetError(\"dataset.manifest\"",
     "    if False:\n        raise DatasetError(\"dataset.manifest\""),
    ("compiled: an alias's keys may be one string, read as its letters", COMPILED,
     "    if isinstance(leaves_out, str) or isinstance(codec_paths, str):", "    if False:"),
    ("compiled: an alias's keys given as a generator are used up by their check", COMPILED,
     "    leaves_out, codec_paths = tuple(leaves_out), tuple(codec_paths)  # read once", "    pass  # read once"),
    ("compiled: a set built from an aliased one keeps its paths in the codec", COMPILED,
     "    drop = set(alias.codec_paths) if alias else set()", "    drop = set()"),
    ("compiled: another project's alias replaces the first", COMPILED,
     "    if held is not None and held != alias:", "    if False:"),
    ("read checks: a records set is read with no check applying to it", CHECKS,
     '    if not applying and from_records(manifest.get("source")):', "    if False:"),
    ("read checks: rows of a records set inside a mixture are read with no check", CHECKS,
     '        return source.get("kind") == RECORDS or any(from_records(value) for value in source.values())',
     '        return source.get("kind") == RECORDS'),
    ("read checks: a check runs on a set it does not apply to", CHECKS,
     "    applying = [check for check in CHECKS.values() if check.applies(manifest)]",
     "    applying = list(CHECKS.values())"),
    ("stream: the read checks are not run before a batch", STREAM,
     "            checks.before_batch(self._checks, self._now)", "            pass"),
    ("stream: the read checks are not started", STREAM,
     "        self._checks = checks.start(self.set_dir, self.manifest, split, records=records, now=now)",
     "        self._checks = []"),
    # Sources and the site.
    ("sources: a built-in task is replaced", SOURCES,
     "    if held is not None and (held is not module or _BY[name] != by):", "    if False:"),
    ("sources: a connector is replaced", SOURCES,
     "    if held is not None and held != (connect, by):", "    if False:"),
    ("sources: a second task reading a repository one task reads is added", SOURCES,
     "    if reads is not None:  # a compiled set", "    if False:  # a compiled set"),
    ("sources: a task whose name compile reads as teacher answers is added", SOURCES,
     "    if not isinstance(name, str) or not name or name.endswith(\"-answers\"):",
     "    if not isinstance(name, str) or not name:"),
    ("sources: a task without the names the commands read is added", SOURCES,
     "REQUIRED = (\"NAME\", \"REPO\", \"REVISION\", \"FILES\", \"ANSWER_LINE\", \"APART\", \"verify\",",
     "REQUIRED = (\"NAME\", \"REPO\", \"verify\","),
    ("site: a second project's site replaces the first", SITE,
     "    if _SITE and _SITE[0].name != site.name:", "    if False:"),
    ("site: admission ignores the records folder given", SITE,
     "    return site.admission(policy, None if records_dir is None else Path(records_dir))",
     "    return site.admission(policy, None)"),
    ("site: without a site, the records folder a run is given is ignored", SITE,
     "records=None if records_dir is None else Path(records_dir))\n    return site.admission",
     "records=None)\n    return site.admission"),
    ("site: without a site, a recipe's admission policy is not honoured", SITE,
     "functools.partial(_admit, policy=policy,", "functools.partial(_admit, policy=\"strict\","),
    ("site: without a site, the run's record does not say which admission applied", SITE,
     "    return {\"by\": \"kilearn_run.hub.admission\",\n", "    return {\n"),
    # The runner, the signals, rollouts.
    ("runner: a recipe whose signals the set cannot train is refused only after the model loads", RUNNER,
     "        Stream = stream_class(recipe, dataset)  # noqa: N806  for a pair set, rows and positions count pairs\n"
     "        t0 = time.perf_counter()\n        loaded = self.backend.load(recipe.base, base_dtype=recipe.base_dtype)\n",
     "        t0 = time.perf_counter()\n        loaded = self.backend.load(recipe.base, base_dtype=recipe.base_dtype)\n"
     "        Stream = stream_class(recipe, dataset)  # noqa: N806\n"),
    ("runner: a registered kind's own words are not said", RUNNER,
     "        said = rc.trains_on(kind) or f\"{rc.signal_kinds().get(kind)}'s own loop\"",
     "        said = f\"{rc.signal_kinds().get(kind)}'s own loop\""),
    ("runner: the control's labels are not shuffled", RUNNER,
     "                if self.control == \"shuffled_labels\":", "                if False:"),
    ("runner: a recorded verdict's event is written before its summary", RUNNER,
     "    folder.amend_summary({**kept, \"verdict\": result, \"text\": convergence.summarize(result)}, reason=reason)\n"
     "    folder.event(\"verdict\", step=previous[\"final_step\"], verdict=result[\"verdict\"], reasons=result[\"reasons\"],\n"
     "                 rejudged=True, previous=previous[\"verdict\"][\"verdict\"], reason=reason)\n",
     "    folder.event(\"verdict\", step=previous[\"final_step\"], verdict=result[\"verdict\"], reasons=result[\"reasons\"],\n"
     "                 rejudged=True, previous=previous[\"verdict\"][\"verdict\"], reason=reason)\n"
     "    folder.amend_summary({**kept, \"verdict\": result, \"text\": convergence.summarize(result)}, reason=reason)\n"),
    ("runner: a run's manifest does not say its process's generators were seeded", RUNNER,
     "\"control_of\": self.control_of, **seeded,", "\"control_of\": self.control_of,"),
    ("runner: a run's name may leave the folder its runs go in", RUNNER,
     "        if name is not None and (not name or \"/\" in name or name in (\".\", \"..\")):  # one folder under out_root",
     "        if False:"),
    ("signals: the pair loss drops its cross-entropy term", SIGNALS,
     "        per_pair = -F.logsigmoid(self.beta * margin) + self.ce * (-total[0::2] / count[0::2])",
     "        per_pair = -F.logsigmoid(self.beta * margin)"),
    ("rollout: a row's sampled tokens are scored at their own position", ROLLOUT,
     "        at = [t - 1 for t, s in enumerate(r.sampled) if s]", "        at = [t for t, s in enumerate(r.sampled) if s]"),
    # Fetching a release.
    ("hub fetch: a branch is taken for the commit it resolves to", FETCH,
     "    if info.sha != revision:", "    if False:"),
    ("hub fetch: a size the Hub disagrees with is accepted", FETCH,
     "        if expected is not None and entry[\"bytes\"] != expected:", "        if False:"),
    ("hub fetch: an LFS hash the Hub disagrees with is accepted", FETCH,
     "        if lfs and getattr(lfs, \"sha256\", None) and lfs.sha256 != entry[\"sha256\"]:", "        if False:"),
    ("hub fetch: an excluded suffix is fetched", FETCH,
     "if not any(s.rfilename.endswith(x) for x in exclude_suffixes)", "if True"),
    ("hub fetch: a file edited after the fetch verifies", FETCH,
     "        if actual != {\"sha256\": entry[\"sha256\"], \"bytes\": entry[\"bytes\"]}:", "        if False:"),
    # Importing a release.
    ("hub release: an import writes into a folder that exists", RELEASE,
     "    if out_dir.exists():\n        raise FileExistsError", "    if False:\n        raise FileExistsError"),
    ("hub release: a failed import leaves its folder", RELEASE,
     "        shutil.rmtree(out_dir, ignore_errors=True)\n        raise", "        raise"),
    ("hub release: a bf16 base's islands stay in bf16", RELEASE,
     "    islands = realize_islands(model, onboard.fp32_modules(model, PRECISION_FOR[dtype])) if dtype == \"bf16\" else []", "    islands = []"),
    ("hub release: the project's declarations are not applied", RELEASE,
     "    extensions = declarations() if declarations is not None else onboard.registered()", "    extensions = onboard.registered()"),
    ("hub release: the tokenizer files are not recorded", RELEASE,
     "                copied[name] = sha256_file(tokenizer_dir / name)", "                pass"),
    ("hub release: a record under another schema is read", RELEASE,
     "    if schema != SCHEMA and not (isinstance(schema, str) and schema in ALIASES):", "    if False:"),
    ("hub release: a record under a registered alias is not read", RELEASE,
     " and not (isinstance(schema, str) and schema in ALIASES):", ":"),
    ("hub release: a record's schema is looked up as a name whatever it is", RELEASE,
     "(isinstance(schema, str) and schema in ALIASES)", "(schema in ALIASES)"),
    ("hub release: another project takes an alias already registered", RELEASE,
     "    if held is not None and held != alias:", "    if False:"),
    ("hub release: the native name is taken as an alias", RELEASE,
     " or not name or name == SCHEMA:", " or not name:"),
    ("hub release: a variant edits tokenizer_config.json's template where the release ships chat_template.jinja",
     RELEASE, "    if jinja.is_file():\n        return jinja.read_text", "    if False:\n        return jinja.read_text"),
    ("hub release: a variant of the template in tokenizer_config.json is refused", RELEASE,
     "    template = json.loads(config.read_text(encoding=\"utf-8\")).get(\"chat_template\") if config.is_file() else None",
     "    template = None"),
    # Template variants.
    ("hub templates: a template of another hash is edited", TEMPLATES,
     "    if sha256(template) != variant.of_sha256:", "    if False:"),
    ("hub templates: a text found twice is edited", TEMPLATES,
     "    if template.count(variant.find) != 1:", "    if template.count(variant.find) == 0:"),
    ("hub templates: the record gives the release's hash as the edited one's", TEMPLATES,
     "\"sha256\": sha256(edited)", "\"sha256\": variant.of_sha256"),
    ("hub templates: an unknown variant is looked up", TEMPLATES,
     "    if name not in VARIANTS:", "    if False:"),
    # Admission and the shrunk gate.
    ("hub admission: experimental raises like strict", ADMISSION,
     "    if policy == \"strict\":\n        raise onboard.NotOnboarded", "    if True:\n        raise onboard.NotOnboarded"),
    ("hub admission: the project's folder is recorded as kilearn's", ADMISSION,
     "\"records\": where,", "\"records\": \"kilearn\","),
    ("hub admission: the declarations given are not recorded", ADMISSION,
     "\"declaration_extensions\": declarations}", "\"declaration_extensions\": None}"),
    ("hub admission: an unknown policy is accepted", ADMISSION,
     "    if policy not in POLICIES:", "    if False:"),
    ("hub admission: the project's folder is not looked in", ADMISSION,
     "    places = ([(label, Path(records))] if records is not None else []) + [(\"kilearn\", onboard.RECORDS)]",
     "    places = [(\"kilearn\", onboard.RECORDS)]"),
    ("hub admission: a contributed folder is looked in before kilearn's package", ADMISSION,
     "    places = ([(label, Path(records))] if records is not None else []) + [(\"kilearn\", onboard.RECORDS)]\n"
     "    places += [(\"contributed\", directory) for directory in contributions.records()]",
     "    places = ([(label, Path(records))] if records is not None else [])"
     " + [(\"contributed\", d) for d in contributions.records()]\n    places += [(\"kilearn\", onboard.RECORDS)]"),
    ("hub admission: a folder without the record is asked, and kilearn reads a contributed one for it", ADMISSION,
     "        if not onboard.record_path(km.architecture(model), precision, directory).exists():\n            continue",
     "        if False:\n            continue"),
    ("hub admission: a contributed record admits what kilearn's own record refuses", ADMISSION,
     "            if i >= first:  # kilearn's own record", "            if False:  # kilearn's own record"),
    ("hub admission: the folder recorded is not the one the record was read from", ADMISSION,
     "\"directory\": str(directory),", "\"directory\": str(records or onboard.RECORDS),"),
    ("hub write_shrunk: the layer pattern is not cut to the layers kept", ADMISSION,
     "        text[\"layer_types\"] = text[\"layer_types\"][: text[\"num_hidden_layers\"]]", "        pass"),
    # A recipe's CUDA allocator, applied when its backend is built.
    ("allocator: a recipe's allocator is not applied when its backend is built", TORCH,
     "            self.start_applied = RunOptions(allocator=self.start_allocator).apply_process(device)",
     "            self.start_applied = {}"),
    ("allocator: prepare takes another allocator than the one applied at start", TORCH,
     "        if self.start_allocator is not None and options.allocator != self.start_allocator:", "        if False:"),
    ("allocator: the start allocator is applied again at prepare", TORCH,
     "            unset[\"allocator\"] = None", "            pass"),
    ("allocator: backend_for does not hand the recipe's options to the backend", DEVICE,
     "        return TorchBackend(\":\".join(head[1:]) or \"cpu\", run_options=run_options)",
     "        return TorchBackend(\":\".join(head[1:]) or \"cpu\")"),
    ("allocator: a project's allocator for its cards is left for prepare, where CUDA has started", TORCH,
     "        if self.start_allocator is None and self.device_options.allocator is not None:",
     "        if False:"),
    ("allocator: CUDA gets no allocator when nothing gives one", TORCH,
     "            if any(name in os.environ for name in ALLOC_ENV):", "            if True:"),
    ("allocator: kilearn-run's default overrides the job's environment", TORCH,
     "            if any(name in os.environ for name in ALLOC_ENV):", "            if False:"),
    ("allocator: a recipe that gives none differs from the default its backend applied", TORCH,
     "        if options.allocator is None and self.allocator_from == \"kilearn-run\":", "        if False:"),
    ("allocator: the facts do not say where the allocator came from", TORCH,
     "\"from\": self.allocator_from}}", "\"from\": None}}"),
    ("allocator: a refused backend leaves its allocator setting in the environment", TORCH,
     "            for name, value in before.items():  # a refused backend", "            for name, value in {}.items():  # a refused backend"),
    ("allocator: replicas start without the recipe's options", REPLICATED_INIT,
     "        super().__init__(devices[0], run_options=run_options)", "        super().__init__(devices[0])"),
    ("allocator: the runner builds its backend without the recipe's options", RUNNER,
     "        self.backend = backend or backend_for(recipe.backend, run_options=recipe.run_options)",
     "        self.backend = backend or backend_for(recipe.backend)"),
    # The task probe.
    ("evals probes: a reply that runs into another turn is read whole", PROBES,
     "    return text.split(marker, 1)[0] if marker and marker in text else text", "    return text"),
    ("evals probes: a stored measurement keeps its old scores", PROBES,
     "    scores = [1.0 if task.same_answer(r[\"got\"], r[\"gold\"]) else 0.0 for r in result[\"replies\"]]",
     "    scores = list(result[\"scores\"])"),
    ("evals probes: staged decoding keeps the cache of the rows that left", PROBES,
     "        cache.reorder_cache(keep)", "        pass"),
    ("evals probes: the halves of a batch that does not fit go last", PROBES,
     "        pending[:0] = [part[:len(part) // 2], part[len(part) // 2:]]",
     "        pending += [part[:len(part) // 2], part[len(part) // 2:]]"),
    # Scores.
    ("evals scoring: a reply cut off counts as one with no answer line", SCORING,
     "    cut = sum(1 for r in wrong if not r[\"stopped_at_end_of_turn\"])", "    cut = 0"),
    ("evals scoring: a row keeps the reading it was answered with", SCORING,
     "        out[i] = row | {\"got\": got, \"correct\": task.same_answer(got, row[\"gold\"])}", "        out[i] = row"),
    ("evals scoring: questions are resampled one by one where the task clusters them", SCORING,
     "    cluster = getattr(task, \"cluster\", None)", "    cluster = None"),
    ("evals scoring: the groups scored apart count in the headline", SCORING,
     "    headline = [r for r in rows.values() if r.get(\"group\") not in task.APART]",
     "    headline = list(rows.values())"),
    ("evals scoring: a pair of folders is rendered against itself", SCORING,
     "f\"+{p['better']} / -{p['worse']}  vs {p['other']}\")", "f\"+{p['better']} / -{p['worse']}  vs {p['model']}\")"),
    # Text measures.
    ("evals text: words keep their case", TEXT,
     "    return re.findall(r\"[\\w'’]+\", text.casefold())", "    return re.findall(r\"[\\w'’]+\", text)"),
    ("evals text: a shared run does not grow", TEXT,
     "                current[j] = previous[j - 1] + 1", "                current[j] = 1"),
    ("evals text: an empty reply is taken for an empty draft", TEXT,
     "            \"empty\": not d}", "            \"empty\": not r}"),
    ("evals text: overlap is half the F1", TEXT,
     "    return 2 * shared / (sum(a.values()) + sum(b.values())) if shared else 0.0",
     "    return shared / (sum(a.values()) + sum(b.values())) if shared else 0.0"),
    ("evals text: the interval draws with another seed", TEXT,
     "    rng = random.Random(seed)", "    rng = random.Random(seed + 1)"),
    ("evals text: no people gives an interval of everything", TEXT,
     "        return (min(values), max(values)) if values else (0.0, 0.0)",
     "        return (min(values), max(values)) if values else (0.0, 1.0)"),
    # The command line.
    ("cli: a project's environment keys given as one string are read as its letters", CLI,
     "        if self.environment is not None and (isinstance(self.environment, str)\n",
     "        if self.environment is not None and (False\n"),
    ("cli: a project's dashboard port is not checked when its settings are made", CLI,
     "        if self.port is not None and (isinstance(self.port, bool)", "        if False and (isinstance(self.port, bool)"),
    ("cli: a refusal names kilearn-run's command under a project's program", CLI,
     "            raise SystemExit(f\"{args.source} needs --answers DIR, the folder `{settings.prog} answers` wrote\")",
     "            raise SystemExit(f\"{args.source} needs --answers DIR, the folder `kilearn-run answers` wrote\")"),
    ("cli: a gate reads the release before the project's declarations are registered", CLI,
     "        settings.declarations()", "        pass"),
    ("cli: a gate writes into the project's folder whatever --records says", CLI,
     "        record = admission.gate(args.release_dir, args.precision, source=args.source, records=records)",
     "        record = admission.gate(args.release_dir, args.precision, source=args.source, records=settings.records)"),
    ("cli: an import is not handed the project's declarations", CLI,
     "template_kwargs=_kv(args.template_kwarg), declarations=settings.declarations)",
     "template_kwargs=_kv(args.template_kwarg), declarations=None)"),
    ("cli: an unknown template variant reaches the import", CLI,
     "    if args.template_variant is not None and args.template_variant not in VARIANTS:", "    if False:"),
    ("cli: an import is not handed its template variant", CLI,
     "                            template_variant=args.template_variant,",
     "                            template_variant=None,"),
    ("cli: an import with a template variant does not show it", CLI,
     "        shown[\"chat_template\"] = record[\"chat_template\"]", "        pass"),
    ("cli: status shows every commit, not the project's keys", CLI,
     "    view = collect([Path(r) for r in args.runs], environment=settings.environment)",
     "    view = collect([Path(r) for r in args.runs])"),
    ("cli: the dashboard has no port of the project's", CLI,
     "    p.add_argument(\"--port\", type=_whole(0, 65535), default=settings.port, required=settings.port is None)",
     "    p.add_argument(\"--port\", type=_whole(0, 65535), default=None, required=settings.port is None)"),
    ("cli: a probe builds its backend without the run's options", CLI,
     "    backend = backend_for(args.backend or first_device(recipe[\"backend\"]), run_options=recipe.get(\"run_options\"))",
     "    backend = backend_for(args.backend or first_device(recipe[\"backend\"]))"),
    ("cli: a profile builds its backend without the recipe's options", CLI,
     "    backend = backend_for(args.backend or recipe.backend, run_options=recipe.run_options)",
     "    backend = backend_for(args.backend or recipe.backend)"),
    ("cli: a refusal is printed with its traceback", CLI,
     "        if os.environ.get(\"KILEARN_RUN_TRACEBACK\") or not _refused(error):", "        if True:"),
    ("cli: KILEARN_RUN_TRACEBACK does not keep a refusal's traceback", CLI,
     "        if os.environ.get(\"KILEARN_RUN_TRACEBACK\") or not _refused(error):", "        if not _refused(error):"),
    ("cli: a bug is printed as a refusal, without its traceback", CLI,
     "    if isinstance(error, (OSError, ValueError)):", "    if True:"),
    ("cli: malformed YAML is not a refusal", CLI,
     "_REFUSALS = ((\"yaml\", \"YAMLError\"), ", "_REFUSALS = ("),
    ("cli: a refusal of kilearn's own is named by its type", CLI,
     "        what = str(error) if type(error).__module__.startswith(\"kilearn\")",
     "        what = str(error) if False"),
    ("cli: the console script runs main without program", CLI,
     "    return program(main, DEFAULT.prog)", "    return main()"),
    ("cli: train leaves the global generators unseeded, so two runs of one seed save other RNG states", CLI,
     "    seeded = _seed_process(recipe.seed, f\"{settings.prog} train\")\n", "    seeded = None\n"),
    ("cli: conclude leaves the global generators unseeded for the control it trains", CLI,
     "    seeded = _seed_process(from_record(RunFolder(args.run).manifest[\"recipe\"]).seed, f\"{settings.prog} conclude\")\n",
     "    seeded = None\n"),
    ("cli: train announces a run before its first refusals", CLI,
     "    stream_class(recipe, runner._ready()[1])\n", "\n"),
    ("cli: a verdict is given for a folder with no run in it", CLI,
     "        if run is not None and not (Path(run) / MANIFEST).is_file():", "        if False:"),
    ("cli: a profile of zero steps is accepted", CLI,
     "    p.add_argument(\"--steps\", type=_whole(1), default=3)", "    p.add_argument(\"--steps\", type=int, default=3)"),
    ("cli: a dashboard port past 65535 is accepted", CLI,
     "        if value < low or (high is not None and value > high):", "        if value < low:"),
    ("rl trainer: pg_form ppo is accepted without its clip range", ROLLOUT,
     '        if pg_form == "ppo" and pg_band is None:', "        if False:"),
    ("rl trainer: pg_form and pg_band never reach the policy gradient", ROLLOUT,
     "        self.signal = ks.PolicyGradient(aggregation=aggregation, form=pg_form, **band, **cap)",
     "        self.signal = ks.PolicyGradient(aggregation=aggregation)"),
    ("rl trainer: pg_form tis is accepted without its cap", ROLLOUT,
     '        if pg_form == "tis" and pg_cap is None:', "        if False:"),
    ("rl trainer: pg_cap never reaches the policy gradient", ROLLOUT,
     "        cap = {} if pg_cap is None else {\"cap\": float(pg_cap)}", "        cap = {}"),
    ("rl trainer: a gate other than a MismatchGate is kept", ROLLOUT,
     "        if gate is not None and not isinstance(gate, ks.MismatchGate):", "        if False:"),
    ("rl trainer: the gate never reaches the step", ROLLOUT,
     '        gated = {"gate": self.gate} if self.gate is not None else {}', "        gated = {}"),
    ("rl trainer: the gate is never tightened", ROLLOUT,
     "        if self.gate is not None and self.gate.multiple is not None:", "        if False:"),
    ("torch backend: evaluation never replays a batch's routing", TORCH,
     "                    with routing.replay(model, b.fields.get(routing.ROUTED)):",
     "                    with routing.replay(model, None):"),
    ("torch backend: evaluation checks no routing", TORCH,
     "                    routing.check(model, b)  # a batch's", "                    pass  # a batch's"),
    ("rollout: a batch carries no routing", ROLLOUT, "        fields[ROUTED] = routed", "        pass"),
    ("rollout: a row's routing sits one position late", ROLLOUT,
     "        routed[i, : t.shape[0]] = t.to(torch.int32)",
     "        routed[i, 1 : t.shape[0] + 1] = t.to(torch.int32)"),
    ("rollout: past a row's end is expert 0, not unrecorded", ROLLOUT,
     "    routed = torch.full((len(rows), width - 1, *tables[0].shape[1:]), -1, dtype=torch.int32)",
     "    routed = torch.full((len(rows), width - 1, *tables[0].shape[1:]), 0, dtype=torch.int32)"),
    ("rollout: a batch mixes routed and unrouted rows", ROLLOUT,
     "    if any(r.routing is None for r in rows):", "    if False:"),
    ("rollout: a step mixes routed and unrouted rows across its passes", ROLLOUT,
     "    if len({r.routing is None for r in keep}) > 1:", "    if False:"),
    ("rollout: routing over every token, not every forward, is taken", ROLLOUT,
     "or t.ndim != 3 or t.shape[0] != len(r.ids) - 1:", "or t.ndim != 3 or t.shape[0] > len(r.ids):"),
    ("rollout: rows of different layer counts collate", ROLLOUT, "    if len(shapes) != 1:", "    if False:"),
    ("rl trainer: the step never reports the routing it replayed", ROLLOUT,
     '            out["routing"] = m.routing', "            pass"),
    ("rl trainer: the step never reports its mismatch", ROLLOUT,
     '                   mismatch=getattr(m, "mismatch", {}).get(self.signal.name), grad_norm=m.grad_norm,',
     "                   grad_norm=m.grad_norm,"),
    ("torch backend: the gate never reaches kilearn's step", TORCH,
     "                             max_grad_norm=max_grad_norm, gate=gate)", "                             max_grad_norm=max_grad_norm)"),
    ("replicated backend: a gate is ignored", REPLICATED,
     "        if gate is not None:\n            # every replica would have to refuse together",
     "        if False:\n            # every replica would have to refuse together"),
    ("rl trainer: kl_against never reaches the reference KL", ROLLOUT,
     "        self.kl = (ks.Weighted(ks.ReferenceKL(kl_form, clip=kl_clip, aggregation=aggregation, "
     "against=kl_against),",
     "        self.kl = (ks.Weighted(ks.ReferenceKL(kl_form, clip=kl_clip, aggregation=aggregation),"),
    ("rl trainer: the start snapshot is never put on the run", ROLLOUT,
     "        self.session.run.reference_start = ka.snapshot(self.loaded.model)",
     "        self._start_later = ka.snapshot"),
    ("rl trainer: the start reference is never taken at construction", ROLLOUT,
     "        if self.kl is not None and kl_against == \"start\":\n            self.hold_reference_here()",
     "        if False:\n            self.hold_reference_here()"),
    ("rl trainer: a start reference is held for a KL against the base", ROLLOUT,
     '        if self.kl is None or self.kl.against != "start":', "        if self.kl is None:"),
    ("head chunk: the run option is never given to kilearn's start", TORCH,
     "                         admit=admit, packing=False, head_chunk=options.head_chunk)",
     "                         admit=admit, packing=False)"),
    ("head chunk: a malformed run option is accepted", OPTIONS,
     "        loop.check_head_chunk(self.head_chunk)\n", ""),
]

_CONFTEST = '''import pathlib
import kilearn_run

if not pathlib.Path(kilearn_run.__file__).resolve().is_relative_to(pathlib.Path(__file__).resolve().parent):
    raise RuntimeError(f"kilearn_run loaded from {kilearn_run.__file__}, outside the staged copy")
'''


def stage(directory: Path) -> Path:
    """The project kilearn's runner checks: kilearn as installed, kilearn_run and the tests from this checkout."""
    root = Path(directory) / "project"
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
    shutil.copytree(Path(kilearn.__file__).parent, root / "kilearn", ignore=ignore)
    shutil.copytree(RUN / "kilearn_run", root / "kilearn_run", ignore=ignore)
    shutil.copytree(RUN / "tests", root / "tests", ignore=ignore)
    (root / "conftest.py").write_text(_CONFTEST, encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\ntestpaths = tests\nmarkers =\n    t0: per-commit tier\n", encoding="utf-8")
    return root


def run(mutations=MUTATIONS, *, pytest_args: tuple[str, ...] = (), log_dir: Path | None = None,
        timeout: float = 300) -> int:
    """kilearn's runner on a staged copy: 0 all caught, 1 some survived, 2 invalid (its own exit codes)."""
    with tempfile.TemporaryDirectory(prefix="kilearn-run-mutation-stage-") as directory:
        return mc.run(stage(Path(directory)), mutations, pytest_args=pytest_args, log_dir=log_dir, timeout=timeout)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--log-dir", type=Path, help="parent directory for retained per-run evidence")
    parser.add_argument("--timeout", type=float, default=300, help="seconds allowed for each pytest process")
    args, pytest_args = parser.parse_known_args(argv)
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    return run(pytest_args=tuple(pytest_args), log_dir=args.log_dir, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
