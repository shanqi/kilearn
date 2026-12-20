"""T0: sweeps (`kilearn_run.recipe.sweep`): a recipe and its points, expanded to whole recipes with their own names
and digests. Moved from the downstream project that wrote them (their names are kept)."""

import json

import pytest
import yaml

from kilearn_run import recipe as rc
from kilearn_run.recipe import sweep as sw

pytestmark = pytest.mark.t0

# test_recipe.py's valid recipe, kept here too so that each file runs alone
VALID = {
    "name": "tiny-copy",
    "base": "base/artifact",
    "data": "data/compiled",
    "backend": "torch:cpu",
    "precision": "fp32",
    "base_dtype": "fp32",
    "admission": "strict",
    "params": {"kind": "full", "targets": None, "rank": None, "alpha": None},
    "signals": [{"kind": "ce"}],
    "optimizer": {"kind": "adamw", "lr": 1.0e-2, "betas": [0.9, 0.95], "weight_decay": 0.0, "eps": 1.0e-8},
    "schedule": {"kind": "cosine", "warmup_steps": 5, "min_lr_ratio": 0.1},
    "steps": 60,
    "batch": {"rows": 8, "micro_batches": 2, "seq_len": 32, "positions": None},
    "max_grad_norm": 1.0,
    "seed": 0,
    "eval": {"every": 20, "split": "test", "rows": 16},
    "checkpoint": {"every": 30, "keep": 1},
    "controls": ["shuffled_labels"],
    "activation_checkpointing": False,
    "deterministic": False,
    "tf32": False,
    "length_grouping": False,
}


def lora_base():
    return rc.from_dict({**VALID, "params": {"kind": "lora", "targets": ["q_proj"], "rank": 8, "alpha": 16.0}})


def sweep(**changes):
    return {"name": "s", "recipe": "r.yaml", "fixed": {"controls": [], "checkpoint.every": 0},
            "grid": {"optimizer.lr": [1.0e-3, 3.0e-3]},
            "points": [{"label": "r16", "set": {"params.rank": 16, "params.alpha": 32.0}}], **changes}


def test_a_sweep_expands_to_whole_recipes_with_their_own_names_and_digests():
    s = sw.from_dict(sweep(), base=lora_base())
    assert [p.label for p in s.points] == ["lr0.001", "lr0.003", "r16"]
    assert [p.recipe.name for p in s.points] == ["s-lr0.001", "s-lr0.003", "s-r16"]
    assert len({p.recipe.digest for p in s.points}) == 3
    assert all(p.recipe.controls == () and p.recipe.checkpoint.every == 0 for p in s.points)
    assert s.points[1].recipe.optimizer.lr == 3.0e-3 and s.points[2].recipe.params.alpha == 32.0
    assert s.points[2].recipe.optimizer.lr == lora_base().optimizer.lr


def test_a_grid_is_the_product_of_its_axes():
    s = sw.from_dict(sweep(grid={"optimizer.lr": [1.0e-3, 3.0e-3], "steps": [60, 120]}, points=[]), base=lora_base())
    assert [p.label for p in s.points] == ["lr0.001-steps60", "lr0.001-steps120", "lr0.003-steps60", "lr0.003-steps120"]


@pytest.mark.parametrize("changes, message", [
    ({"grid": {}, "points": []}, "needs a grid or points"),
    ({"extra": 1}, "unknown"),
    ({"grid": {"optimizer.lr": []}}, "nonempty list"),
    ({"grid": {"optimizer.momentum": [0.9]}}, "does not name"),
    ({"grid": {"optimizer.lr": [0.0]}}, "positive finite"),
    ({"points": [{"label": "lr0.001", "set": {"seed": 1}}]}, "repeats"),
    ({"points": [{"label": "same", "set": {"optimizer.lr": 1.0e-3}}]}, "same recipe"),
    ({"points": [{"label": "c", "set": {"controls": ["shuffled_labels"]}}]}, "fixes"),
    ({"points": [{"label": "t"}]}, "label"),
    ({"grid": {"params.targets": [["q_proj"], ["v_proj"]]}}, "not a scalar"),
])
def test_refusals_name_the_rule(changes, message):
    with pytest.raises(rc.RecipeError, match=message):
        sw.from_dict(sweep(**changes), base=lora_base())


def test_a_missing_field_is_refused_not_defaulted():
    data = sweep()
    del data["fixed"]
    with pytest.raises(rc.RecipeError, match="missing"):
        sw.from_dict(data, base=lora_base())


def test_written_points_load_as_the_recipes_they_name(tmp_path):
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(lora_base().to_dict()), encoding="utf-8")
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(sweep()), encoding="utf-8")
    s = sw.load(tmp_path / "s.yaml")
    written = sw.write(s, tmp_path / "out")
    index = json.loads(written[-1].read_text("utf-8"))
    assert written[-1].name == "s.sweep.json"
    assert [p["recipe"] for p in index["points"]] == [p.recipe.name for p in s.points]
    for point, path in zip(s.points, written):
        again = rc.load(path)
        assert again == point.recipe and again.digest == point.recipe.digest
        assert index["points"][s.points.index(point)]["digest"] == again.digest


def test_a_relative_path_a_sweep_sets_is_resolved_against_the_sweeps_folder(tmp_path):
    """Not against wherever its points are written: each written point loads as the recipe, and digest, that
    sweep.json names, and its data is the sweep folder's. The base recipe's own relative paths are its folder's."""
    (tmp_path / "recipes").mkdir()
    (tmp_path / "sweeps").mkdir()
    warm = {**VALID, "params": {"kind": "lora", "targets": ["q_proj"], "rank": 8, "alpha": 16.0, "init": "a/init"}}
    (tmp_path / "recipes" / "r.yaml").write_text(yaml.safe_dump(warm), encoding="utf-8")
    (tmp_path / "sweeps" / "s.yaml").write_text(yaml.safe_dump(sweep(
        recipe="../recipes/r.yaml", fixed={"controls": [], "data": "other/compiled", "params.init": "init/adapter"})),
        encoding="utf-8")
    assert rc.load(tmp_path / "recipes" / "r.yaml").params.init == str((tmp_path / "recipes" / "a" / "init").resolve())
    s = sw.load(tmp_path / "sweeps" / "s.yaml")
    written = sw.write(s, tmp_path / "out")
    index = json.loads(written[-1].read_text("utf-8"))
    for i, (point, path) in enumerate(zip(s.points, written[:-1])):
        again = rc.load(path)
        assert again == point.recipe and again.digest == point.recipe.digest == index["points"][i]["digest"]
        assert again.data == str((tmp_path / "sweeps" / "other" / "compiled").resolve())
        assert again.params.init == str((tmp_path / "sweeps" / "init" / "adapter").resolve())
        assert again.base == str((tmp_path / "recipes" / "base" / "artifact").resolve())
    kept = sw.from_dict(sweep(fixed={"data": "other/compiled"}), base=lora_base())  # no folder: as written
    assert {p.recipe.data for p in kept.points} == {"other/compiled"}


def test_resolved_resolves_relative_paths_and_keeps_absolute_ones(tmp_path):
    recipe = rc.from_dict({**VALID, "base": "/abs/base", "params": {"kind": "lora", "targets": ["q_proj"], "rank": 8,
                                                                    "alpha": 16.0, "init": "a/init"}})
    out = rc.resolved(recipe, tmp_path)
    assert out.base == "/abs/base" and out.data == str((tmp_path / "data" / "compiled").resolve())
    assert out.params.init == str((tmp_path / "a" / "init").resolve())
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(recipe.to_dict()), encoding="utf-8")
    assert rc.load(tmp_path / "r.yaml") == out
