"""T0: recipes (`kilearn_run.recipe`): a training run as data, every field declared, refused by name when wrong, and
identified by its canonical digest. Moved from the downstream project that wrote them (their names are kept)."""

import copy
import sys
import types

import pytest
import yaml

from kilearn_run import recipe as rc
from kilearn_run.testing import isolated_signal_kinds

pytestmark = pytest.mark.t0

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


def variant(**changes):
    data = copy.deepcopy(VALID)
    for dotted, value in changes.items():
        cursor = data
        parts = dotted.split("__")
        for p in parts[:-1]:
            cursor = cursor[p]
        cursor[parts[-1]] = value
    return data


def test_a_valid_recipe_round_trips_and_its_digest_is_stable():
    r = rc.from_dict(VALID)
    assert r.params.kind == "full" and r.optimizer.betas == (0.9, 0.95)
    again = rc.from_dict(r.to_dict())
    assert again == r and again.digest == r.digest and len(r.digest) == 64


def test_loading_resolves_relative_paths_against_the_recipe_file(tmp_path):
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(VALID), encoding="utf-8")
    r = rc.load(tmp_path / "r.yaml")
    assert r.base == str((tmp_path / "base" / "artifact").resolve())


@pytest.mark.parametrize("changes, message", [
    ({"unknown_key": 1}, "unknown keys"),
    ({"max_grad_norm": 0}, "positive finite"),
    ({"max_grad_norm": -1.0}, "positive finite"),
    ({"max_grad_norm": float("nan")}, "positive finite"),
    ({"base_dtype": "bf16"}, "allowed only for adapters"),
    ({"signals": [{"kind": "ce"}, {"kind": "ce"}]}, "repeat"),
    ({"optimizer__lr": 0}, "positive finite"),
    ({"schedule__warmup_steps": 100}, "exceeds steps"),
    ({"batch__rows": 7}, "divide"),
    ({"batch__positions": 16}, "hold one row"),
    ({"batch__positions": 0}, "positive integer"),
    ({"backend": "jax"}, "backend"),
    ({"params": {"kind": "lora", "targets": [], "rank": 8, "alpha": 16}}, "nonempty list"),
    ({"params": {"kind": "lora", "targets": ["q_proj"], "rank": 0, "alpha": 16}}, "positive integer"),
    ({"controls": ["shuffled_labels", "shuffled_labels"]}, "unique"),
])
def test_refusals_name_the_rule(changes, message):
    with pytest.raises(rc.RecipeError, match=message):
        rc.from_dict(variant(**changes))


def test_a_missing_field_is_refused_not_defaulted():
    data = copy.deepcopy(VALID)
    del data["max_grad_norm"]
    with pytest.raises(rc.RecipeError, match="missing"):
        rc.from_dict(data)


def test_bf16_base_is_allowed_for_an_adapter_under_the_bf16_contract():
    r = rc.from_dict(variant(precision="bf16", base_dtype="bf16",
                             params={"kind": "lora", "targets": ["q_proj", "v_proj"], "rank": 8, "alpha": 16.0}))
    assert r.base_dtype == "bf16" and r.params.rank == 8


def test_overrides_change_one_field_and_the_digest():
    r = rc.from_dict(VALID)
    r2 = rc.with_overrides(r, {"optimizer.lr": 3e-3, "params.kind": "full"})
    assert r2.optimizer.lr == 3e-3 and r2.digest != r.digest
    with pytest.raises(rc.RecipeError, match="does not name"):
        rc.with_overrides(r, {"optimizer.momentum": 0.9})


def test_a_recorded_recipe_from_before_a_field_existed_is_read_as_the_run_did_it():
    recorded = copy.deepcopy(VALID)
    del recorded["batch"]["positions"]
    with pytest.raises(rc.RecipeError, match="missing"):
        rc.from_dict(recorded)  # a recipe file declares every field
    assert rc.from_record(recorded) == rc.from_dict(VALID) and "positions" not in recorded["batch"]
    budget = rc.from_dict(variant(batch__positions=64))
    assert rc.from_record(budget.to_dict()) == budget and budget.digest != rc.from_dict(VALID).digest


def test_a_held_out_draw_is_optional_and_a_recipe_without_one_keeps_its_digest():
    plain = rc.from_dict(VALID)
    assert plain.eval.draw is None and "draw" not in plain.to_dict()["eval"]
    drawn = rc.from_dict(variant(eval={**VALID["eval"], "draw": {"by": "subject", "seed": 3}}))
    assert drawn.eval.draw == {"by": "subject", "seed": 3} and drawn.to_dict()["eval"]["draw"] == drawn.eval.draw
    assert rc.from_dict(drawn.to_dict()) == drawn and rc.from_record(drawn.to_dict()) == drawn
    assert drawn.digest != plain.digest
    assert rc.with_overrides(plain, {"eval.draw": {"by": "subject", "seed": 3}}) == drawn  # a sweep may draw
    assert rc.with_overrides(drawn, {"eval.draw": None}).digest == plain.digest


@pytest.mark.parametrize("draw, message", [
    ("subject", "a mapping of by and seed"),
    ({"by": "subject"}, "a mapping of by and seed"),
    ({"by": "subject", "seed": 0, "rows": 3}, "a mapping of by and seed"),
    ({"by": "", "seed": 0}, "names the meta key"),
    ({"by": "subject", "seed": 1.5}, "a whole number"),
    ({"by": "subject", "seed": True}, "a whole number"),
])
def test_a_held_out_draw_is_a_key_and_a_seed(draw, message):
    with pytest.raises(rc.RecipeError, match=message):
        rc.from_dict(variant(eval={**VALID["eval"], "draw": draw}))


LORA = {"kind": "lora", "targets": ["q_proj", "v_proj", "up_proj"], "rank": 8, "alpha": 16.0}


def test_an_adapter_may_hold_another_rank_at_some_of_its_binding_points():
    """`params.ranks`: by target name, by block, by both, or by a glob over a module's name."""
    ranks = [{"targets": ["up_proj"], "rank": 16, "alpha": 32.0},
             {"layers": ["0-2", 7, 5], "targets": ["q_proj"], "rank": 4, "alpha": 8.0},
             {"layers": [30], "rank": 2, "alpha": 2.0},
             {"match": "layers.31.self_attn.*", "rank": 64, "alpha": 128.0}]
    r = rc.from_dict(variant(precision="bf16", base_dtype="bf16", params={**LORA, "ranks": ranks}))
    by_name, by_both, by_block, by_match = r.params.ranks
    assert (by_name.targets, by_name.layers, by_name.rank, by_name.alpha) == (("up_proj",), None, 16, 32.0)
    assert by_both.layers == (0, 1, 2, 5, 7) and by_both.targets == ("q_proj",)
    assert by_block.layers == (30,) and by_block.targets is None and by_match.match == "layers.31.self_attn.*"
    # the recipe a run records says what was asked, without the selectors an entry did not use, and reads back
    written = r.to_dict()["params"]["ranks"]
    assert written[0] == {"targets": ["up_proj"], "rank": 16, "alpha": 32.0}
    assert written[1]["layers"] == [0, 1, 2, 5, 7] and written[3] == {"match": by_match.match, "rank": 64,
                                                                      "alpha": 128.0}
    assert rc.from_dict(r.to_dict()) == r and rc.from_dict(r.to_dict()).digest == r.digest


def test_a_recipe_without_ranks_is_the_recipe_and_the_digest_it_was_before_they_existed():
    one = rc.from_dict(variant(precision="bf16", base_dtype="bf16", params=LORA))
    assert one.params.ranks == () and "ranks" not in one.to_dict()["params"]
    assert rc.from_dict(variant(precision="bf16", base_dtype="bf16", params={**LORA, "ranks": []})).digest == one.digest
    assert "ranks" not in rc.from_dict(VALID).to_dict()["params"]
    mixed = rc.from_dict(variant(precision="bf16", base_dtype="bf16",
                                 params={**LORA, "ranks": [{"targets": ["up_proj"], "rank": 16, "alpha": 32.0}]}))
    assert mixed.digest != one.digest


def test_a_sweep_can_set_the_ranks_of_a_point():
    one = rc.from_dict(variant(precision="bf16", base_dtype="bf16", params=LORA))
    mixed = rc.with_overrides(one, {"params.ranks": [{"layers": ["0-3"], "rank": 32, "alpha": 64.0}]})
    assert mixed.params.ranks[0].layers == (0, 1, 2, 3) and mixed.params.rank == 8
    assert rc.with_overrides(mixed, {"params.ranks": []}).digest == one.digest
    assert rc.with_overrides(one, {"optimizer.lr": 1e-3}).params.ranks == ()


@pytest.mark.parametrize("ranks, message", [
    ({"targets": ["up_proj"], "rank": 16, "alpha": 32.0}, "must be a list"),
    ([{"rank": 16, "alpha": 32.0}], "must say where it applies"),
    ([{"targets": ["up_proj"], "rank": 0, "alpha": 32.0}], "positive integer"),
    ([{"targets": ["up_proj"], "rank": 16, "alpha": 0}], "positive finite"),
    ([{"targets": ["up_proj"], "rank": 16}], "missing"),
    ([{"targets": ["up_proj"], "rank": 16, "alpha": 32.0, "dropout": 0.1}], "unknown keys"),
    ([{"targets": ["k_proj"], "rank": 16, "alpha": 32.0}], "not in params.targets"),
    ([{"targets": [], "rank": 16, "alpha": 32.0}], "nonempty list of unique target names"),
    ([{"targets": ["up_proj", "up_proj"], "rank": 16, "alpha": 32.0}], "unique target names"),
    ([{"match": "layers.3.*", "layers": [3], "rank": 16, "alpha": 32.0}], "not both"),
    ([{"match": "", "rank": 16, "alpha": 32.0}], "nonempty pattern"),
    ([{"layers": [], "rank": 16, "alpha": 32.0}], "nonempty list of block numbers"),
    ([{"layers": [-1], "rank": 16, "alpha": 32.0}], "block numbers and runs"),
    ([{"layers": ["3-1"], "rank": 16, "alpha": 32.0}], "block numbers and runs"),
    ([{"layers": ["a-b"], "rank": 16, "alpha": 32.0}], "block numbers and runs"),
    ([{"layers": [True], "rank": 16, "alpha": 32.0}], "block numbers and runs"),
    ([{"layers": ["0-3", 2], "rank": 16, "alpha": 32.0}], "names a block twice"),
])
def test_ranks_that_cannot_be_read_one_way_are_refused(ranks, message):
    with pytest.raises(rc.RecipeError, match=message):
        rc.from_dict(variant(precision="bf16", base_dtype="bf16", params={**LORA, "ranks": ranks}))


def test_only_an_adapter_takes_ranks():
    entry = [{"match": "layers.3.*", "rank": 16, "alpha": 32.0}]
    with pytest.raises(rc.RecipeError, match="takes no params.ranks"):
        rc.from_dict(variant(params={"kind": "full", "targets": None, "rank": None, "alpha": None, "ranks": entry}))


@pytest.fixture
def kinds():
    """The signal-kind registry as it was, back after the test: a registration lasts for the process."""
    with isolated_signal_kinds():
        yield


def test_a_project_registers_a_signal_kind_and_recipes_name_it_with_the_digest_of_a_built_in_one(kinds):
    """A kind a project trains through its own loop is accepted once registered, recorded by name, and refused before
    (the negative control); registering it again for the same project changes nothing, for another it is refused, and
    a built-in kind cannot be taken."""
    data = variant(signals=[{"kind": "rollout_pg"}], controls=[])
    refused = r"signals\[\]\.kind must be one of \['ce', 'pair', 'soft', 'closed_set'\]"
    with pytest.raises(rc.RecipeError, match=refused):
        rc.from_dict(data)
    rc.register_signal_kind("rollout_pg", by="a-project")
    rc.register_signal_kind("rollout_pg", by="a-project")
    r = rc.from_dict(data)
    assert r.signals[0].kind == "rollout_pg" and r.to_dict()["signals"] == [{"kind": "rollout_pg"}]
    assert rc.signal_kinds() == {"ce": "kilearn-run", "pair": "kilearn-run", "soft": "kilearn-run",
                                 "closed_set": "kilearn-run", "rollout_pg": "a-project"}
    assert rc.SIGNAL_KINDS == ("ce", "pair", "soft", "closed_set", "rollout_pg")
    with pytest.raises(ValueError, match="already registered by a-project"):
        rc.register_signal_kind("rollout_pg", by="another")
    with pytest.raises(ValueError, match="already built in"):
        rc.register_signal_kind("ce", by="a-project")
    for bad in ("", "pg kind", "pg/1"):
        with pytest.raises(ValueError, match="letters, digits and underscores"):
            rc.register_signal_kind(bad, by="a-project")
    with pytest.raises(ValueError, match="needs `by`"):
        rc.register_signal_kind("other", by="")


def test_a_kind_registered_inside_the_seam_is_gone_after_it_from_every_table_of_kinds():
    """`kilearn_run.testing.isolated_signal_kinds`: the kinds, the tuple `register_signal_kind` binds anew, and what
    each kind trains on are as they were after the block, and a recipe naming the kind is refused again."""
    before = (rc.signal_kinds(), rc.SIGNAL_KINDS, rc.trains_on("seam_pg"))
    data = variant(signals=[{"kind": "seam_pg"}], controls=[])
    with isolated_signal_kinds():
        rc.register_signal_kind("seam_pg", by="a-project", trains_on="its own rounds")
        assert rc.from_dict(data).signals[0].kind == "seam_pg" and rc.SIGNAL_KINDS[-1] == "seam_pg"
        assert rc.trains_on("seam_pg") == "its own rounds"
    assert (rc.signal_kinds(), rc.SIGNAL_KINDS, rc.trains_on("seam_pg")) == before and before[1] is rc.SIGNAL_KINDS
    with pytest.raises(rc.RecipeError, match=r"signals\[\]\.kind must be one of"):
        rc.from_dict(data)


def test_the_seam_puts_back_each_binding_of_the_kinds_tuple_whichever_module_the_block_rebinds(monkeypatch):
    """Once `recipe` is split, `register_signal_kind` binds SIGNAL_KINDS anew in its own module, and the package's
    re-export is a binding apart, older than it after a kind is registered outside any seam. The seam puts each
    module's binding back to the tuple it held. Here a module of kilearn-run stands for the split one: it holds a later
    tuple than the package, and the block rebinds it, as a registration made there would."""
    split = types.ModuleType("kilearn_run.recipe._split_kinds")
    split.SIGNAL_KINDS = held = (*rc.SIGNAL_KINDS, "earlier_pg")
    monkeypatch.setitem(sys.modules, split.__name__, split)
    before = rc.SIGNAL_KINDS
    with isolated_signal_kinds():
        rc.register_signal_kind("seam_pg", by="a-project")
        split.SIGNAL_KINDS = (*held, "seam_pg")
        assert rc.SIGNAL_KINDS is not before
    assert split.SIGNAL_KINDS is held and rc.SIGNAL_KINDS is before


def test_the_closed_set_signal_takes_its_smoothing_and_avoid_weight_and_any_signal_a_coefficient():
    """closed_set names kilearn's ClosedSet with both of its settings (no defaults); a coefficient scales any signal
    (kilearn's Weighted); none of the three is taken where it means nothing, and a recipe without them keeps the
    dictionary, and so the digest, it had before they existed."""
    signals = [{"kind": "closed_set", "smoothing": 0.04, "avoid": 2.5}, {"kind": "ce", "coefficient": 0.05}]
    r = rc.from_dict(variant(signals=signals, controls=[]))
    assert r.to_dict()["signals"] == signals and rc.from_dict(r.to_dict()).digest == r.digest
    assert rc.from_dict(variant(signals=[{"kind": "closed_set", "smoothing": 0, "avoid": 0}], controls=[]))
    assert rc.from_dict(VALID).to_dict()["signals"] == [{"kind": "ce"}]  # unchanged for a recipe that gives none
    for given, message in [({"kind": "closed_set", "avoid": 2.5}, r"smoothing must be a number in \[0, 1\)"),
                           ({"kind": "closed_set", "smoothing": 1.0, "avoid": 2.5}, "smoothing must be"),
                           ({"kind": "closed_set", "smoothing": True, "avoid": 2.5}, "smoothing must be"),
                           ({"kind": "closed_set", "smoothing": 0.04}, "avoid must be a finite weight"),
                           ({"kind": "closed_set", "smoothing": 0.04, "avoid": -1}, "avoid must be a finite weight"),
                           ({"kind": "ce", "smoothing": 0.04}, "belong to the closed_set signal"),
                           ({"kind": "ce", "avoid": 1.0}, "belong to the closed_set signal"),
                           ({"kind": "ce", "avoid_floor": 1e-6}, "belong to the closed_set signal"),
                           ({"kind": "closed_set", "smoothing": 0.02, "avoid": 2.5, "avoid_floor": 1.0},
                            "avoid_floor must be a number in"),
                           ({"kind": "ce", "coefficient": 0}, "coefficient must be a positive finite number"),
                           ({"kind": "ce", "coefficient": float("inf")}, "coefficient must be a positive finite"),
                           ({"kind": "closed_set", "smoothing": 0.04, "avoid": 2.5, "beta": 0.1},
                            "belong to the pair")]:
        with pytest.raises(rc.RecipeError, match=message):
            rc.from_dict(variant(signals=[given], controls=[]))


def test_the_runner_builds_a_recipes_signals_and_refuses_to_train_closed_set_on_a_compiled_set():
    """build_signals gives kilearn's signals, a coefficient as Weighted; the runner's own stream has no candidates,
    so a recipe with closed_set is refused there with what the kind trains on (a project's loop trains it)."""
    from kilearn import signals as ks

    from kilearn_run.run.runner import build_signals, stream_class

    r = rc.from_dict(variant(signals=[{"kind": "closed_set", "smoothing": 0.04, "avoid": 2.5},
                                      {"kind": "ce", "coefficient": 0.05}], controls=[]))
    assert build_signals(r) == [ks.ClosedSet(smoothing=0.04, avoid=2.5), ks.Weighted(ks.CrossEntropy(), 0.05)]
    floored = rc.from_dict(variant(signals=[{"kind": "closed_set", "smoothing": 0.02, "avoid": 2.5,
                                             "avoid_floor": 1e-6}], controls=[]))
    assert build_signals(floored) == [ks.ClosedSet(smoothing=0.02, avoid=2.5, avoid_floor=1e-6)]
    assert floored.to_dict()["signals"][0]["avoid_floor"] == 1e-6
    assert build_signals(rc.from_dict(VALID)) == [ks.CrossEntropy()]  # the negative control: no coefficient, no wrap
    with pytest.raises(ValueError, match="closed_set signal trains on rows whose teacher lists each loss position's"):
        stream_class(r, {"source": {}})
    assert stream_class(rc.from_dict(variant(signals=[{"kind": "ce", "coefficient": 0.5}], controls=[])),
                        {"source": {}}).__name__ == "Stream"


def test_reading_a_recipe_does_not_import_torch():
    """kilearn_run.recipe is read by tools that train nothing (a sweep expanded, a recipe's digest); it imports the run
    options only to check a recipe's `run_options`: a recipe that gives none is read, and digested, without torch."""
    import json
    import subprocess
    import sys

    code = ("import sys, json, kilearn_run.recipe as rc, kilearn_run.recipe.sweep, kilearn_run.run, kilearn_run.run.environment; "
            "recipe = rc.from_dict(json.loads(sys.argv[1])); print('torch' in sys.modules, recipe.digest)")
    out = subprocess.run([sys.executable, "-c", code, json.dumps(VALID)], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", rc.from_dict(VALID).digest]  # read, digested, the same digest, and no torch
    given = subprocess.run([sys.executable, "-c", code, json.dumps({**VALID, "run_options": {"tf32_matmul": 1}})],
                           capture_output=True, text=True)
    assert given.returncode != 0 and "run_options" in given.stderr  # a recipe that gives them is still checked
    control = subprocess.run([sys.executable, "-c", "import sys, kilearn_run.device.options; print('torch' in sys.modules)"],
                             capture_output=True, text=True, check=True).stdout.strip()
    assert control == "True"  # the negative control: the run options module does import it
