"""A read-only view of training runs: what their folders hold, on a page and in the terminal.

`collect()` reads each run folder under the roots it is given — manifest, status, metrics, events, summary — and
returns one JSON-able view: curves downsampled for the page, the verdict, hardware, identities. It sends nothing to
any model and writes nothing. `serve()` shows the view on a page at 127.0.0.1 that reads it again every 10 seconds;
`render_text()` prints the same in the terminal, and `render_table()` puts main runs side by side. A run folder copied
back from another machine reads the same way, so one page can follow runs on several machines together.

A run with status `running` whose heartbeat is older than STALE_S is shown as making no progress: it may be paused,
stopped without writing its status, or on a machine whose folder has not been synced; the page cannot tell which.

What a project chooses is passed in: the port the page is served on, `environment`, the keys of a run's
environment record (`kilearn_run.run.environment`) the view shows, and `notes`, a file of its own shown above the runs.
By default the keys are every key that names a commit (`*_commit`): kilearn's, and the project's own under the name it
gave. The notes are an HTML fragment (a summary table, say), read again with every refresh, so an edit shows without a
restart; they are the project's own file, shown as written, and nothing in them comes from a run folder.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from kilearn_run.run.folder import RunFolder, find_runs

__all__ = ["HOST", "MAX_POINTS", "PAGE", "REFRESH_S", "STALE_S", "collect", "make_server", "read_notes", "render_table",
           "render_text", "serve"]


PAGE = Path(__file__).with_name("dashboard.html")
REFRESH_S = 10
STALE_S = 180
HOST = "127.0.0.1"  # this machine only: run folders hold paths and settings of this environment
# The names a request may give its host by. Binding to 127.0.0.1 keeps other machines out, but not a web page this
# machine's browser opens: a name it controls can be pointed at 127.0.0.1 after the page loads (DNS rebinding), and
# the browser then lets the page read what the server answers under that name. A request naming any other host is
# refused, so only pages served from this machine's own names read the runs.
LOCAL_NAMES = frozenset({"127.0.0.1", "localhost", "[::1]"})
MAX_POINTS = 600  # per curve on the page; the files keep every step

_cache: dict[tuple, Any] = {}


def _epoch(text: str | None) -> float | None:
    return None if not text else dt.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _downsample(points: list[list], n: int = MAX_POINTS) -> list[list]:
    if len(points) <= n:
        return points
    step = len(points) / n
    picked = [points[int(i * step)] for i in range(n)]
    if picked[-1] is not points[-1]:
        picked.append(points[-1])
    return picked


def _cached(path: Path, read):
    try:
        key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    except FileNotFoundError:
        return None
    if key not in _cache:
        for old in [k for k in _cache if k[0] == key[0]]:
            del _cache[old]
        try:
            _cache[key] = read(path)
        except ValueError:  # not JSON (damaged, or not utf-8): shown as missing, not the end of every run's view
            return None
    return _cache[key]


def _environment(manifest: dict, keys: Sequence[str] | None) -> dict:
    """The keys of the run's environment record the view shows; a key the record lacks shows as None. A value that is
    not text (a project may show any key: `packages`, a flag) is shown as its JSON, so the page reads text only."""
    record = manifest.get("environment") or {}
    if keys is None:
        keys = sorted(k for k in record if k.endswith("_commit"))
    shown = {k: record.get(k) for k in keys}
    return {k: v if v is None or isinstance(v, str) else json.dumps(v, sort_keys=True) for k, v in shown.items()}


def run_view(folder: RunFolder, now: float, *, environment: Sequence[str] | None = None) -> dict:
    manifest = _cached(folder.path / "manifest.json", lambda p: json.loads(p.read_text(encoding="utf-8"))) or {}
    status = _cached(folder.path / "status.json", lambda p: json.loads(p.read_text(encoding="utf-8"))) or {}
    summary = _cached(folder.path / "summary.json", lambda p: json.loads(p.read_text(encoding="utf-8")))
    metrics = _cached(folder.path / "metrics.jsonl", lambda p: RunFolder(p.parent).metrics()) or []
    events = _cached(folder.path / "events.jsonl", lambda p: RunFolder(p.parent).events()) or []
    recipe = manifest.get("recipe", {})
    steps_total = recipe.get("steps")
    heartbeat = _epoch(status.get("heartbeat"))
    state = status.get("state", "unknown")
    stale = state == "running" and heartbeat is not None and now - heartbeat > STALE_S
    signals = sorted({k for m in metrics for k in (m.get("loss") or {})})
    series: dict[str, Any] = {
        "loss": {s: _downsample([[m["step"], m["loss"].get(s)] for m in metrics if m.get("loss")]) for s in signals},
        "lr": _downsample([[m["step"], m.get("lr")] for m in metrics]),
        "grad_norm": _downsample([[m["step"], m.get("grad_norm")] for m in metrics]),
        "tokens_per_second": _downsample([[m["step"], m.get("tokens_per_second")] for m in metrics]),
        "memory_gb": _downsample([[m["step"], _memory_gb(m.get("memory"))] for m in metrics]),
        "heldout": {},
    }
    for e in events:
        if e.get("kind") == "eval":
            series["heldout"].setdefault(e["split"], []).append([e["step"], e.get("mean")])
    seconds = [m.get("seconds") for m in metrics if m.get("seconds")]
    median_step = statistics.median(seconds) if seconds else None
    done = len(metrics)
    eta = (steps_total - done) * median_step if median_step and steps_total and state == "running" else None
    started = _epoch(manifest.get("created"))
    concluded = ((summary or {}).get("supersedes") or [summary or {}])[-1].get("written")  # not a later re-verdict
    finished = _epoch(concluded) if summary else None
    verdict = (summary or {}).get("verdict", {})
    checkpoints = [e for e in events if e.get("kind") == "checkpoint"]
    failure = next((e for e in events if e.get("kind") == "failure"), None)
    backend = manifest.get("backend", {})
    probe = _probe(folder.path)
    return {
        "probe": probe,
        "name": folder.path.name, "path": str(folder.path), "state": state, "stale": stale,
        "heartbeat": status.get("heartbeat"), "step": done, "steps": steps_total,
        "recipe": {"name": recipe.get("name"), "digest": (manifest.get("recipe_digest") or "")[:12],
                   "backend": recipe.get("backend"), "params": (recipe.get("params") or {}).get("kind"),
                   "rank": (recipe.get("params") or {}).get("rank"),
                   "ranks": sorted({r.get("rank") for r in (recipe.get("params") or {}).get("ranks") or []}),
                   "precision": recipe.get("precision"),
                   "base_dtype": recipe.get("base_dtype"), "lr": (recipe.get("optimizer") or {}).get("lr"),
                   "schedule": (recipe.get("schedule") or {}).get("kind"), "batch": recipe.get("batch"),
                   "seed": recipe.get("seed")},
        "hardware": {"device": backend.get("device_name"), "type": backend.get("device_type"),
                     "memory_gb": _gb(backend.get("total_memory_bytes"))},
        "base": {"architecture": (manifest.get("base") or {}).get("architecture"),
                 "digest": ((manifest.get("base") or {}).get("digest") or "")[:12]},
        "data": {"digest": ((manifest.get("data") or {}).get("digest") or "")[:12],
                 "splits": (manifest.get("data") or {}).get("splits")},
        "parameters": {"trainable": manifest.get("trainable_parameters"), "total": manifest.get("total_parameters")},
        "admission": manifest.get("admission"), "control": manifest.get("control"),
        "control_of": manifest.get("control_of"), "verdict": verdict.get("verdict"),
        "verdict_text": (summary or {}).get("text"), "verdict_detail": verdict or None,
        "series": series, "last": metrics[-1] if metrics else None, "median_step_seconds": median_step,
        "eta_seconds": eta, "started": manifest.get("created"), "finished": concluded,
        "elapsed_seconds": (((finished or (heartbeat if state == "running" else None) or now) - started)
                            if started else None),
        "checkpoints": [{"step": c["step"], "path": c["path"], "digest": c["digest"][:12], "final": c.get("final")}
                        for c in checkpoints],
        "failure": {"error": failure.get("error")} if failure else None,
        "environment": _environment(manifest, environment),
    }


def _probe(path: Path) -> dict | None:
    """The task probe's report, when a probe of the finished run wrote one into its folder (probes/<name>.json)."""
    reports = sorted((path / "probes").glob("*.json")) if (path / "probes").is_dir() else []
    if not reports:
        return None
    r = _cached(reports[-1], lambda p: json.loads(p.read_text(encoding="utf-8"))) or {}
    c4 = r.get("C4") or {}
    d = c4.get("difference") or {}
    lo, hi = (d.get("ci95") or [None, None])
    task = None if lo is None else "IMPROVED" if lo > 0 else "REGRESSED" if hi < 0 else "UNRESOLVED"
    return {"name": c4.get("name") or reports[-1].stem, "before": c4.get("before_mean"), "after": c4.get("after_mean"),
            "difference": d.get("mean"), "ci95": d.get("ci95"), "pairs": d.get("pairs"), "task": task,
            "draw": (r.get("setting") or {}).get("draw")}  # None: the split's first items (`probes.drawn`)


def _memory_gb(memory: dict | None) -> float | None:
    if not memory:
        return None
    for key in ("peak_allocated_bytes", "allocated_bytes", "driver_allocated_bytes", "peak_rss_bytes"):
        if memory.get(key) is not None:
            return round(memory[key] / 1e9, 3)
    return None


def _gb(value) -> float | None:
    return round(value / 1e9, 1) if isinstance(value, (int, float)) else None


def read_notes(path: Path | str | None) -> dict | None:
    """The project's notes for the page: {"path", "html"} with the file's text, or {"path", "error"} when it cannot be
    read (missing, not UTF-8), so the page says so instead of quietly dropping them. None without a notes file."""
    if path is None:
        return None
    try:
        return {"path": str(path), "html": Path(path).read_text(encoding="utf-8")}
    except (OSError, UnicodeDecodeError) as e:
        return {"path": str(path), "error": f"{type(e).__name__}: {e}"}


def collect(runs_dirs: list[Path], now: float | None = None, *, environment: Sequence[str] | None = None,
            notes: Path | str | None = None) -> dict:
    now = now or time.time()
    views = [run_view(f, now, environment=environment) for f in find_runs(runs_dirs)]
    views.sort(key=lambda v: v.get("started") or "", reverse=True)
    # a main run and its controls form one group, newest first
    # a control names its main run by the path on the machine that ran it; a folder copied back from a node keeps
    # its name, so groups are by name
    names = {v["name"] for v in views}
    main_of = lambda v: Path(v["control_of"]).name if v["control_of"] else None  # noqa: E731
    groups = []
    for v in views:
        if main_of(v) in names:
            continue
        controls = [c for c in views if main_of(c) == v["name"]]
        groups.append({"main": v, "controls": controls})
    return {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "refresh_seconds": REFRESH_S,
            "roots": [str(r) for r in runs_dirs], "runs": views, "groups": groups, "notes": read_notes(notes)}


def render_text(view: dict) -> str:
    lines = [f"{len(view['runs'])} run(s) under {', '.join(view['roots'])} at {view['generated']}"]
    for g in view["groups"]:
        for v in [g["main"], *g["controls"]]:
            last = v["last"] or {}
            loss = ", ".join(f"{k} {x:.4f}" for k, x in (last.get("loss") or {}).items())
            held = ", ".join(f"{k} {pts[-1][1]:.4f}" for k, pts in v["series"]["heldout"].items()
                             if pts and pts[-1][1] is not None)
            tag = f" (control of {Path(v['control_of']).name})" if v["control_of"] else ""
            state = v["state"] + (" · no progress" if v["stale"] else "")
            where = v["hardware"]["device"] or v["recipe"]["backend"]
            lines.append(f"- {v['name']}{tag}: {state}, step {v['step']}/{v['steps']} on {where}"
                         f"; loss {loss or '—'}; held-out {held or '—'}; verdict {v['verdict'] or '—'}")
            if v["verdict_text"]:
                lines.append(f"    {v['verdict_text']}")
    return "\n".join(lines)


def render_table(view: dict, *, match: str = "") -> str:
    """Main runs side by side, oldest first: what a sweep or a set of throughput probes is read from."""
    head = ("run", "state", "steps", "lr", "rank", "held-out first", "last", "best", "s/step", "peak GB", "wall min",
            "asked", "exact before", "after", "task", "verdict")
    rows = [head]
    fmt = lambda x, spec: "—" if x is None else format(x, spec)  # noqa: E731
    for g in reversed(view["groups"]):
        v = g["main"]
        if match not in v["name"]:
            continue
        held = [y for pts in v["series"]["heldout"].values() for _, y in pts if y is not None]
        memory = [y for _, y in v["series"]["memory_gb"] if y is not None]
        probe = v["probe"] or {}
        wall = v["elapsed_seconds"] / 60 if v["elapsed_seconds"] and v["state"] != "running" else None
        rows.append((v["name"].split("Z-", 1)[-1], v["state"], f"{v['step']}/{v['steps']}",
                     fmt(v["recipe"]["lr"], "g"),
                     fmt(v["recipe"]["rank"], "d") + "".join(f"+{r}" for r in v["recipe"].get("ranks") or []),
                     fmt(held[0] if held else None, ".4f"), fmt(held[-1] if held else None, ".4f"),
                     fmt(min(held) if held else None, ".4f"), fmt(v["median_step_seconds"], ".2f"),
                     fmt(max(memory) if memory else None, ".1f"), fmt(wall, ".1f"),
                     "—" if not probe else ("line" if str(probe.get("name")).endswith("answer_line") else "bare")
                     + (f" by {probe['draw'].get('by')}" if probe.get("draw") else ""),  # its items drawn by a stratum
                     fmt(probe.get("before"), ".3f"), fmt(probe.get("after"), ".3f"), probe.get("task") or "—",
                     v["verdict"] or "—"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def make_server(runs_dirs: list[Path], port: int, *, environment: Sequence[str] | None = None,
                notes: Path | str | None = None) -> ThreadingHTTPServer:
    """The page and its data on 127.0.0.1 at `port` (0: a free one, read back from `server_address`)."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (the name http.server calls)
            host = (self.headers.get("Host") or "").strip().lower()
            name = host[:host.index("]") + 1] if host.startswith("[") and "]" in host else host.rsplit(":", 1)[0]
            if name not in LOCAL_NAMES:
                self.send_response(403)
                self.end_headers()
                return
            if self.path.startswith("/data.json"):
                body = json.dumps(collect(runs_dirs, environment=environment, notes=notes)).encode("utf-8")
                kind = "application/json; charset=utf-8"
            elif self.path in ("/", "/index.html"):
                body = PAGE.read_bytes()
                kind = "text/html; charset=utf-8"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # quiet
            return

    return ThreadingHTTPServer((HOST, port), Handler)


def serve(runs_dirs: list[Path], port: int, *, environment: Sequence[str] | None = None,
          notes: Path | str | None = None) -> None:
    server = make_server(runs_dirs, port, environment=environment, notes=notes)
    port = server.server_address[1]  # the port it is listening on: the one asked for, or the free one 0 took
    print(f"training runs on http://{HOST}:{port}/ — reading {', '.join(map(str, runs_dirs))} every {REFRESH_S} s; "
          "Ctrl-C stops")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
