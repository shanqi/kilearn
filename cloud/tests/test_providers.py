"""The provider registry: a target may name a cloud provider kilearn_cloud does not declare, once a caller registers
it; the three declared generic names (local, s3, gs) keep their meaning, and an unregistered name is still
refused."""
from importlib.resources import files
import copy
import json

import pytest

import kilearn_cloud
from kilearn_cloud import ContractError, ExecutionRequest, TargetSpec, TrainingSpec, providers, register_provider
from kilearn_cloud.testing import isolated_providers

EXAMPLES = files("kilearn_cloud").joinpath("examples")


OWN = {"local": {"artifact_scheme": "file", "by": "kilearn_cloud"},
       "s3": {"artifact_scheme": "s3", "by": "kilearn_cloud"},
       "gs": {"artifact_scheme": "gs", "by": "kilearn_cloud"}}


@pytest.fixture(autouse=True)
def clean_registry():
    """Each test starts from kilearn_cloud's own three providers and leaves no registration behind. Nothing registers
    one at import, so the start is checked, not made: a registration left by any other test fails here."""
    assert providers() == OWN
    with isolated_providers():
        yield


def example(name):
    return json.loads(EXAMPLES.joinpath(name).read_text(encoding="utf-8"))


def target(provider, artifact_root):
    value = example("target-s3.json")
    value.update(provider=provider, name=provider + "-example", artifact_root=artifact_root)
    return value


def request(target_value):
    work = example("training-cuda.json")
    inputs = [{"artifact": work[field], "uri": target_value["artifact_root"] + "/" + field}
              for field in ("base", "data", "tokenizer", "chat_template")]
    return {"schema": "kiln.cloud.request/1", "workload": work, "target": target_value,
            "submission_key": "example-training-001", "inputs": inputs}


def test_kilearn_cloud_declares_three_providers_and_exports_the_registry():
    assert providers() == OWN
    assert {"providers", "register_provider"} <= set(kilearn_cloud.__all__)


def test_a_provider_registered_inside_the_seam_is_gone_after_it():
    """`kilearn_cloud.testing.isolated_providers`: after the block both tables are the same objects with what they
    held, and a target naming the provider is refused again."""
    tables = (kilearn_cloud._PROVIDERS, kilearn_cloud._REGISTERED_PROVIDERS)
    value = target("seam-cloud", "s3://example-bucket/artifacts")
    with isolated_providers():
        register_provider("seam-cloud", artifact_scheme="s3", by="tests/2026-12-24")
        assert providers()["seam-cloud"] == {"artifact_scheme": "s3", "by": "tests/2026-12-24"}
        TargetSpec(value)
    assert kilearn_cloud._PROVIDERS is tables[0] and kilearn_cloud._REGISTERED_PROVIDERS is tables[1]  # in place
    assert providers() == OWN
    with pytest.raises(ContractError, match="provider is not declared"):
        TargetSpec(value)


def test_the_declared_providers_keep_working_with_unchanged_identities():
    for name, provider in (("target-local.json", "local"), ("target-s3.json", "s3"), ("target-gs.json", "gs")):
        value = example(name)
        assert value["provider"] == provider
        assert TargetSpec(value).to_json() == TargetSpec.from_json(json.dumps(value)).to_json()
    s3 = target("s3", "s3://example-bucket/artifacts")
    assert ExecutionRequest(request(s3)).target_id == TargetSpec(s3).target_id


def test_negative_control_an_unregistered_provider_is_refused():
    with pytest.raises(ContractError, match="provider is not declared"):
        TargetSpec(target("example-cloud", "s3://example-bucket/artifacts"))


def test_a_registered_provider_is_accepted_and_is_its_own_target_identity():
    register_provider("example-cloud", artifact_scheme="s3", by="tests/2026-12-05")
    assert providers()["example-cloud"] == {"artifact_scheme": "s3", "by": "tests/2026-12-05"}
    other = target("example-cloud", "s3://example-bucket/artifacts")
    s3 = target("s3", "s3://example-bucket/artifacts")
    s3["name"] = other["name"]  # the provider is the only difference
    first, second = ExecutionRequest(request(other)), ExecutionRequest(request(s3))
    assert first.workload_id == second.workload_id == TrainingSpec(example("training-cuda.json")).workload_id
    assert first.target_id != second.target_id and first.digest != second.digest


CPU = {"device": "cpu", "nodes": 1, "accelerators": 0, "cpu_cores": 2, "memory_bytes": 2**30,
       "accelerator_memory_bytes": 0}
# One accepted target and changes the s3 provider's rules refuse, field by field.
S3_CHANGES = [
    (), ("backend", "process"), ("region", None), ("cluster", None), ("namespace", None), ("namespace", "Uppercase"),
    ("service_account", None), ("image_repository", None), ("image_repository", "registry.example/kilearn:latest"),
    ("artifact_root", "gs://example-bucket/artifacts"), ("artifact_root", "file:///tmp/kilearn-artifacts"),
    ("artifact_root", "S3://example-bucket/artifacts"), ("accelerator_model", None), ("resources", CPU),
]


def outcome(value):
    """What TargetSpec makes of a target: its document with the provider set aside, or the refusal's message."""
    try:
        return "accepted", {**TargetSpec(value).to_dict(), "provider": None}
    except ContractError as exc:
        return "refused", str(exc)


def test_a_named_cloud_registered_with_the_s3_scheme_works_like_the_built_in_s3_provider():
    """A caller that wants its targets to name its cloud registers it with the s3 scheme: every target the built-in
    s3 provider accepts, the named one accepts with the same document, and every one s3 refuses, it refuses with the
    same message. Only the name, and so the target identity, differs."""
    register_provider("example-cloud", artifact_scheme="s3", by="tests/2026-12-05")
    seen = set()
    root = "s3://example-bucket/artifacts"
    for change in S3_CHANGES:
        named, built_in = target("example-cloud", root), target("s3", root)
        built_in["name"] = named["name"]
        if change:
            field, value = change
            named[field], built_in[field] = copy.deepcopy(value), copy.deepcopy(value)
        assert outcome(named) == outcome(built_in), change
        seen.add(outcome(named)[0])
    assert seen == {"accepted", "refused"}  # the comparison covers both outcomes, so it is not vacuous
    named, built_in = target("example-cloud", root), target("s3", root)
    first, second = ExecutionRequest(request(named)), ExecutionRequest(request(built_in))
    assert first.workload_id == second.workload_id and first.target_id != second.target_id
    refusals = []
    for value in (request(named), request(built_in)):  # an input outside the artifact root's scheme, refused alike
        value["inputs"][0]["uri"] = "gs://example-bucket/artifacts/base"
        with pytest.raises(ContractError) as refused:
            ExecutionRequest(value)
        refusals.append(str(refused.value))
    assert refusals[0] == refusals[1]


def test_negative_control_a_registered_provider_keeps_its_artifact_scheme():
    register_provider("example-cloud", artifact_scheme="gs", by="tests/2026-12-05")
    TargetSpec(target("example-cloud", "gs://example-bucket/artifacts"))
    with pytest.raises(ContractError, match="scheme does not match"):
        TargetSpec(target("example-cloud", "s3://example-bucket/artifacts"))


@pytest.mark.parametrize("field, value", [
    ("backend", "process"), ("namespace", None), ("image_repository", None),
    ("resources", {"device": "cpu", "nodes": 1, "accelerators": 0, "cpu_cores": 2, "memory_bytes": 2**30,
                   "accelerator_memory_bytes": 0}),
])
def test_negative_control_a_registered_provider_is_held_to_the_cloud_rules(field, value):
    register_provider("example-cloud", artifact_scheme="s3", by="tests/2026-12-05")
    TargetSpec(target("example-cloud", "s3://example-bucket/artifacts"))  # accepted: the field alone is refused below
    changed = target("example-cloud", "s3://example-bucket/artifacts")
    changed[field] = value
    with pytest.raises(ContractError):
        TargetSpec(changed)


def test_registering_the_same_provider_again_under_the_same_name_does_nothing():
    register_provider("example-cloud", artifact_scheme="s3", by="tests/2026-12-05")
    register_provider("example-cloud", artifact_scheme="s3", by="tests/2026-12-05")
    assert list(providers()) == ["local", "s3", "gs", "example-cloud"]


@pytest.mark.parametrize("name, scheme, by, message", [
    ("s3", "gs", "tests", "already declared by kilearn_cloud"),              # kilearn_cloud's own names win
    ("s3", "s3", "tests", "already declared by kilearn_cloud"),              # even with their own scheme
    ("local", "s3", "tests", "already declared by kilearn_cloud"),
    ("example-cloud", "file", "tests", "object storage"),               # a cloud target's root is a bucket
    ("Example", "s3", "tests", "lowercase"),
    ("example cloud", "s3", "tests", "lowercase"),
    ("x" * 64, "s3", "tests", "at most 63"),
    ("example-cloud", "s3", " ", "name who declares"),
])
def test_negative_control_a_registration_kilearn_cloud_cannot_honour_is_refused(name, scheme, by, message):
    with pytest.raises(ValueError, match=message):
        register_provider(name, artifact_scheme=scheme, by=by)
    assert set(providers()) == {"local", "s3", "gs"}


def test_negative_control_another_registration_of_a_registered_name_is_refused():
    register_provider("example-cloud", artifact_scheme="s3", by="tests/2026-12-05")
    for scheme, by in (("gs", "tests/2026-12-05"), ("s3", "someone-else")):
        with pytest.raises(ValueError, match="already declared by tests/2026-12-05"):
            register_provider("example-cloud", artifact_scheme=scheme, by=by)


def test_the_wire_schema_takes_a_provider_name_and_semantics_take_the_registry():
    """The shipped schema checks the name's form only, so an outside validator accepts a registered provider; which
    names are declared is kilearn_cloud's semantic check (negative control above)."""
    pattern = kilearn_cloud.contract_schema()["$defs"]["target"]["properties"]["provider"]
    assert pattern == {"type": "string", "pattern": "^[a-z][a-z0-9-]{0,62}(?![\\s\\S])"}
    with pytest.raises(ContractError, match="violates pattern"):
        TargetSpec(target("Example-Cloud", "s3://example-bucket/artifacts"))
