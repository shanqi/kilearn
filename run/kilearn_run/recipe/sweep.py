"""Sweeps (run/README.md, "Sweeps"): a YAML that names a recipe and its points, expanded to one recipe per point.

    name: example-lr
    recipe: example-lora-r8.yaml                                      # relative to this file, as are the paths below
    fixed: {controls: [], checkpoint.every: 0}                        # applied to every point
    grid: {optimizer.lr: [5.0e-5, 1.0e-4, 2.0e-4]}                    # the product of its axes, labelled by value
    points:                                                           # fields that move together, labelled by hand
    - {label: r16, set: {params.rank: 16, params.alpha: 32.0}}

Every point is a whole recipe with its own name (`<sweep>-<label>`), digest and run folder; `<sweep>.sweep.json` names
them, so a table or a chart of the sweep is a read of that file and the run folders. A relative `base`, `data` or
`params.init` a sweep sets is resolved against the sweep's folder, where the recipe's own were resolved against the
recipe's, so a written point is the recipe sweep.json names wherever it is written. Nothing is defaulted: a sweep
with neither a grid nor points is refused, and so is a point that sets no field or repeats another.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from kilearn_run import recipe as rc
from kilearn_run.files import write_json, write_text

__all__ = ["from_dict", "load", "write"]


KEYS = {"name", "recipe", "fixed", "grid", "points"}


@dataclass(frozen=True)
class Point:
    label: str
    overrides: Mapping[str, Any]
    recipe: rc.Recipe


@dataclass(frozen=True)
class Sweep:
    name: str
    base: rc.Recipe
    fixed: Mapping[str, Any]
    points: tuple[Point, ...]

    def to_dict(self) -> dict:
        return {"name": self.name, "base_recipe": {"name": self.base.name, "digest": self.base.digest},
                "fixed": dict(self.fixed),
                "points": [{"label": p.label, "recipe": p.recipe.name, "digest": p.recipe.digest,
                            "overrides": dict(p.overrides)} for p in self.points]}


def _label(overrides: Mapping[str, Any]) -> str:
    parts = []
    for dotted, value in overrides.items():
        if isinstance(value, (list, dict)):
            raise rc.RecipeError(f"grid axis {dotted!r} has a value that is not a scalar; give such points a label "
                                 "under `points`")
        text = f"{value:g}" if isinstance(value, float) else str(value).lower()
        parts.append(f"{dotted.split('.')[-1]}{text}")
    return "-".join(parts)


def from_dict(data: Mapping, *, base: rc.Recipe, root: str | Path | None = None) -> Sweep:
    """The sweep `data` over `base`. `root`, the sweep file's folder: each point's relative paths are resolved
    against it (rc.resolved); None keeps them as written."""
    if not isinstance(data, Mapping) or set(data) - KEYS:
        raise rc.RecipeError(f"a sweep has the keys {sorted(KEYS)}; unknown: {sorted(set(data) - KEYS)}")
    missing = KEYS - set(data)
    if missing:
        raise rc.RecipeError(f"sweep is missing {sorted(missing)}; a sweep declares every field (an empty grid is "
                             "{{}}, no points is [])")
    name, fixed, grid, listed = data["name"], data["fixed"] or {}, data["grid"] or {}, data["points"] or []
    if not isinstance(name, str) or not name or "/" in name:
        raise rc.RecipeError("sweep name must be a nonempty string without '/'")
    for axis, values in grid.items():
        if not isinstance(values, list) or not values:
            raise rc.RecipeError(f"grid axis {axis!r} must be a nonempty list of values")
    todo: list[tuple[str, dict]] = []
    if grid:
        for combo in itertools.product(*grid.values()):
            overrides = dict(zip(grid, combo))
            todo.append((_label(overrides), overrides))
    for p in listed:
        if not isinstance(p, Mapping) or set(p) != {"label", "set"} or not p["set"]:
            raise rc.RecipeError("each point is {label: ..., set: {field: value, ...}} with at least one field")
        todo.append((str(p["label"]), dict(p["set"])))
    if not todo:
        raise rc.RecipeError("a sweep needs a grid or points")
    points, labels, digests = [], set(), {}
    for label, overrides in todo:
        if label in labels:
            raise rc.RecipeError(f"sweep label {label!r} repeats")
        labels.add(label)
        overlap = set(fixed) & set(overrides)
        if overlap:
            raise rc.RecipeError(f"point {label!r} sets {sorted(overlap)}, which the sweep fixes")
        recipe = rc.with_overrides(base, {**fixed, **overrides, "name": f"{name}-{label}"})
        if root is not None:
            recipe = rc.resolved(recipe, root)
        same = digests.get(_content(recipe))
        if same is not None:
            raise rc.RecipeError(f"points {same!r} and {label!r} are the same recipe")
        digests[_content(recipe)] = label
        points.append(Point(label=label, overrides=overrides, recipe=recipe))
    return Sweep(name=name, base=base, fixed=dict(fixed), points=tuple(points))


def _content(recipe: rc.Recipe) -> str:
    """A recipe's content without its name, to tell two points that are one recipe."""
    data = recipe.to_dict()
    data.pop("name")
    return json.dumps(data, sort_keys=True)


def load(path: str | Path) -> Sweep:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or "recipe" not in data:
        raise rc.RecipeError("a sweep names its recipe")
    recipe_path = Path(data["recipe"])
    base = rc.load(recipe_path if recipe_path.is_absolute() else path.parent / recipe_path)
    return from_dict(data, base=base, root=path.parent)


def write(sweep: Sweep, out_dir: str | Path) -> list[Path]:
    """One recipe file per point and `<sweep>.sweep.json` beside them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for p in sweep.points:
        target = out_dir / f"{p.recipe.name}.yaml"
        write_text(target, f"# point {p.label!r} of sweep {sweep.name}: {json.dumps(dict(p.overrides))}\n"
                   + yaml.safe_dump(p.recipe.to_dict(), sort_keys=False))
        written.append(target)
    index = out_dir / f"{sweep.name}.sweep.json"
    write_json(index, sweep.to_dict(), indent=1, newline=False)
    return [*written, index]
