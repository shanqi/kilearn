"""Optional execution contracts: immutable and data-only. No provider client or GPU runtime is imported, and
validation never imports one.

These documents describe requested work and reported observations; they neither
verify artifact bytes nor authorize execution or certify a device/engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import math
import re
from typing import ClassVar
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator

__all__ = ["ArtifactRef", "ContractError", "ExecutionReceipt", "ExecutionRequest", "ServingSpec", "TargetSpec",
           "TrainingSpec", "contract_schema", "parse_document", "providers", "register_provider"]


class ContractError(ValueError):
    """A document is malformed or outside the versioned execution contract."""


def _json_value(value):
    """Own the complete JSON tree; no arbitrary objects, NaNs or lossy integers.

    Canonical JSON v1 uses UTF-8, sorted object keys and compact separators.
    Integral floats and signed zero normalize to integers; array order is kept.
    Integer-valued numbers must fit the interoperable JSON range (+/- 2**53-1).
    """
    if value is None or type(value) in (bool, str):
        if isinstance(value, str):
            if any(ord(c) < 32 or ord(c) == 127 for c in value):
                raise ContractError('contract strings must not contain control characters')
            try:
                value.encode('utf-8')
            except UnicodeError as exc:
                raise ContractError('strings must be valid UTF-8') from exc
        return value
    if type(value) in (int, float):
        if type(value) is float:
            if not math.isfinite(value):
                raise ContractError('numbers must be finite')
            if not value.is_integer():
                return value
            value = int(value)
        if abs(value) > 2**53 - 1:
            raise ContractError('integer outside the exact JSON range')
        return value
    if type(value) is list:
        return [_json_value(item) for item in value]
    if type(value) is dict and all(type(key) is str for key in value):
        return {_json_value(key): _json_value(item) for key, item in value.items()}
    raise ContractError('only JSON objects, arrays and scalar values are accepted')


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f'duplicate JSON field: {key}')
        result[key] = value
    return result


def _bad_constant(value):
    raise ContractError(f'nonfinite JSON number: {value}')


@lru_cache(maxsize=1)
def _schema():
    schema = json.loads(files('kilearn_cloud').joinpath('schemas/contracts-v1.json').read_text(encoding='utf-8'))
    Draft202012Validator.check_schema(schema)
    return schema


def contract_schema() -> dict:
    """A detached copy of the shipped wire schema (semantic checks also apply)."""
    return json.loads(_encode(_schema()))


def _validate_schema(value, definition):
    schema = _schema()
    validator = Draft202012Validator({'$ref': f'#/$defs/{definition}', '$defs': schema['$defs']})
    error = next(validator.iter_errors(value), None)
    if error:
        path = '.'.join(map(str, error.absolute_path)) or '$'
        # Do not echo caller values: a misplaced credential must not leak in diagnostics.
        raise ContractError(f'{path}: violates {error.validator} in {definition} contract')


def _resources(value):
    gpu = value['device'] != 'cpu'
    if value['accelerators'] != int(gpu):
        raise ContractError('resources require zero accelerators for CPU, one for MPS/CUDA')
    if bool(value['accelerator_memory_bytes']) != gpu:
        raise ContractError('accelerator memory must be zero for CPU and positive for MPS/CUDA')


def _uri(value):
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise ContractError('malformed artifact URI') from exc
    if (parsed.scheme not in ('file', 's3', 'gs') or parsed.query or parsed.fragment
            or parsed.username or parsed.password or '%' in value or any(c.isspace() for c in value)
            or any(ord(c) < 32 or ord(c) == 127 for c in value) or '\\' in value):
        raise ContractError('artifact URI must be a plain file, s3 or gs location without credentials or escapes')
    if not parsed.path.startswith('/') or any(p in ('.', '..') for p in parsed.path.split('/')):
        raise ContractError('artifact URI must have an absolute path without traversal')
    if parsed.scheme == 'file':
        if parsed.netloc or '//' in parsed.path:
            raise ContractError('file artifact URIs must refer to a local absolute path')
    elif not re.fullmatch(r'[a-z0-9][a-z0-9.-]*', parsed.netloc):
        raise ContractError('object storage requires a bucket name without an endpoint or port')
    if value != f'{parsed.scheme}://{parsed.netloc}{parsed.path}':
        raise ContractError('artifact URIs must use canonical lowercase scheme:// spelling')
    return parsed


# The providers a target may name, each with the URI scheme of its artifact root. `local` runs a process on this
# machine; `s3` and `gs` are Kubernetes cloud targets whose artifacts live under s3:// and gs://, and every other
# provider is a Kubernetes cloud target held to the same rules as those two. kilearn_cloud declares these three; a
# caller adds another (a named cloud, say) with register_provider(), and a name kilearn_cloud declares is never
# redefined. The registry decides only which names a target may carry: a target document's identity is its own
# bytes, so registering a provider changes no existing target, request or receipt.
_PROVIDERS = {'local': 'file', 's3': 's3', 'gs': 'gs'}
_REGISTERED_PROVIDERS: dict[str, str] = {}  # name -> who registered it
_PROVIDER_NAME = re.compile(r'[a-z][a-z0-9-]{0,62}')


def register_provider(name: str, *, artifact_scheme: str, by: str) -> None:
    """Let targets name a cloud provider that kilearn_cloud does not declare.

    The provider is a Kubernetes target like `s3` and `gs`, with every rule they have (placement fields,
    a single CUDA device, an image repository), and its artifact root is object storage under `artifact_scheme`,
    `'s3'` or `'gs'`. `by` names who declares it and after which review; `providers()` reports it. Registering the
    same provider again under the same `by` does nothing. Any other registration of a name already declared, by
    kilearn_cloud or by anyone, is refused."""
    if not isinstance(by, str) or not by.strip():
        raise ValueError("name who declares this provider, and after which review, in `by` "
                         "(e.g. 'example.providers/2026-12-05')")
    if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
        raise ValueError('a provider name is lowercase letters, digits and hyphens, starting with a letter, '
                         'at most 63 characters')
    if artifact_scheme not in ('s3', 'gs'):
        raise ValueError("a cloud provider's artifact root is object storage: artifact_scheme is 's3' or 'gs'")
    if name in _PROVIDERS:
        if _REGISTERED_PROVIDERS.get(name) == by and _PROVIDERS[name] == artifact_scheme:
            return
        raise ValueError(f"provider {name} is already declared by {_REGISTERED_PROVIDERS.get(name, 'kilearn_cloud')}: "
                         "a name is declared once, and kilearn_cloud's own declaration wins over a caller's")
    _PROVIDERS[name] = artifact_scheme
    _REGISTERED_PROVIDERS[name] = by


def providers() -> dict:
    """Every provider a target may name: {name: {'artifact_scheme': ..., 'by': 'kilearn_cloud' or the registrant}}."""
    return {name: {'artifact_scheme': scheme, 'by': _REGISTERED_PROVIDERS.get(name, 'kilearn_cloud')}
            for name, scheme in _PROVIDERS.items()}


def _target(value):
    if value['provider'] not in _PROVIDERS:
        raise ContractError('provider is not declared: kilearn_cloud declares local, s3 and gs; '
                            'register_provider() declares another')
    _resources(value['resources'])
    local = value['provider'] == 'local'
    if value['backend'] != ('process' if local else 'kubernetes'):
        raise ContractError('local targets use process; cloud targets use kubernetes')
    for field in ('region', 'cluster', 'namespace', 'service_account', 'image_repository'):
        if local and value[field] is not None or not local and value[field] is None:
            raise ContractError(f'{field} must be null locally and explicit for cloud targets')
    if not local:
        if value['resources']['device'] != 'cuda':
            raise ContractError('v1 cloud targets require a single CUDA device')
        for field in ('namespace', 'service_account'):
            if not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', value[field]):
                raise ContractError(f'{field} must be a lowercase Kubernetes name')
        if not re.fullmatch(r'(?:[a-z0-9.-]+(?::[0-9]+)?/)?[a-z0-9]+(?:[._/-][a-z0-9]+)*', value['image_repository']):
            raise ContractError('image_repository must be a repository without a tag, digest or credentials')
    if (value['resources']['device'] == 'cpu') != (value['accelerator_model'] is None):
        raise ContractError('accelerator_model must be explicit for accelerators and null for CPU')
    uri = _uri(value['artifact_root'])
    if uri.scheme != _PROVIDERS[value['provider']]:
        raise ContractError('artifact_root scheme does not match the target provider')


def _workload(value):
    _resources(value['resources'])
    device = value['resources']['device']
    if device == 'mps' and value['precision'] != 'fp32':
        raise ContractError('v1 MPS declarations require fp32')
    if value['schema'] == 'kiln.cloud.training/1':
        if value['batch_size'] % value['micro_batches']:
            raise ContractError('batch_size must be divisible by micro_batches')
        names = [s['type'] for s in value['signals']]
        if len(names) != len(set(names)):
            raise ContractError('each signal type may occur only once')
        for signal in value['signals']:
            if signal['type'] == 'PolicyGradient' and not signal['low'] <= 1 <= signal['high']:
                raise ContractError('PolicyGradient clipping must bracket one')
        if value['resume']:
            kind = value['resume']['checkpoint']['kind']
            if (value['params']['type'] in ('LoRA', 'Bank')) != (kind == 'adapter'):
                raise ContractError('resume artifact must match full/subset versus adapter training')
    else:
        engine, generation = value['engine'], value['generation']
        backends = {'transformers': ('eager', 'sdpa', 'flash_attention_2'),
                    'vllm': ('FLASH_ATTN', 'FLASHINFER')}
        if engine['attention_backend'] not in backends[engine['name']]:
            raise ContractError('attention backend does not belong to the requested engine')
        if engine['name'] == 'vllm' and device != 'cuda':
            raise ContractError('v1 vllm declarations require CUDA')
        if generation['max_new_tokens'] >= engine['max_model_length']:
            raise ContractError('generation must leave room for an input token')
        if generation['mode'] == 'greedy':
            if (generation['temperature'], generation['top_p'], generation['top_k']) != (0, 1, 0):
                raise ContractError('greedy mode requires temperature=0, top_p=1, top_k=0')
        elif generation['temperature'] <= 0:
            raise ContractError('sampling requires a positive temperature')


def _artifacts(value):
    if isinstance(value, dict):
        if value.get('schema') == 'kiln.cloud.artifact/1':
            yield value
        else:
            for item in value.values():
                yield from _artifacts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _artifacts(item)


def _artifact_key(value):
    return value['kind'], value['digest']


def _request(value):
    workload, target = value['workload'], value['target']
    _workload(workload)
    _target(target)
    if (workload['runtime']['image_digest'] is None) != (target['backend'] == 'process'):
        raise ContractError('process workloads have no image; Kubernetes workloads require an image digest')
    required, available = workload['resources'], target['resources']
    for field in ('device', 'nodes', 'accelerators'):
        if required[field] != available[field]:
            raise ContractError(f'target resources disagree with workload {field}')
    for field in ('cpu_cores', 'memory_bytes', 'accelerator_memory_bytes'):
        if available[field] < required[field]:
            raise ContractError(f'target has insufficient declared {field}')
    if target['backend'] == 'process' and workload['schema'] == 'kiln.cloud.serving/1' and workload['replicas'] != 1:
        raise ContractError('local process serving supports one replica')
    expected = {_artifact_key(a) for a in _artifacts(workload)}
    actual = [_artifact_key(b['artifact']) for b in value['inputs']]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ContractError('input bindings must cover every workload artifact exactly once, without extras')
    root = _uri(target['artifact_root'])
    locations = set()
    for binding in value['inputs']:
        uri = _uri(binding['uri'])
        if ((uri.scheme, uri.netloc) != (root.scheme, root.netloc)
                or not uri.path.startswith(root.path.rstrip('/') + '/') or uri.path.endswith('/')):
            raise ContractError('input location must be an object below the target artifact_root')
        # A location cannot claim to hold two different immutable artifacts.
        if binding['uri'] in locations:
            raise ContractError('input artifact locations must be distinct')
        locations.add(binding['uri'])


def _instant(value):
    if (not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])', value)
            or value.endswith('-00:00')):
        raise ContractError('receipt timestamps require RFC3339 timestamps with explicit offsets')
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ContractError('invalid receipt timestamp') from exc


def _receipt(value):
    _request(value['request'])
    if _instant(value['finished_at']) < _instant(value['started_at']):
        raise ContractError('receipt finishes before it starts')
    observed = value['observed']
    if observed is None:
        if value['status'] == 'succeeded' or value['error'] is None or value['outputs']:
            raise ContractError('a failure before runtime observation requires an error and no outputs')
        return
    if (observed['device'] == 'cpu') != (observed['accelerators'] == 0):
        raise ContractError('observed device and accelerator count disagree')
    if (observed['device'] == 'cpu') != (observed['accelerator_model'] is None):
        raise ContractError('observed accelerator model disagrees with device')
    if observed['device'] == 'cuda' and any(observed[f] is None for f in ('driver_version', 'runtime_version')):
        raise ContractError('CUDA observations require driver and runtime versions')
    if value['status'] == 'succeeded':
        if value['error'] is not None or not value['outputs'] or not value['evidence']:
            raise ContractError('success requires outputs, evidence and no error')
        workload, target = value['request']['workload'], value['request']['target']
        for field in ('source_digest', 'environment_digest', 'image_digest'):
            if observed[field] != workload['runtime'][field]:
                raise ContractError(f'success observation disagrees with requested {field}')
        for field in ('device', 'accelerators'):
            if observed[field] != target['resources'][field]:
                raise ContractError(f'success observation disagrees with target {field}')
        if observed['accelerator_model'] != target['accelerator_model']:
            raise ContractError('success observation disagrees with target accelerator model')
        if workload['schema'] == 'kiln.cloud.serving/1':
            if observed['engine_version'] != workload['engine']['version']:
                raise ContractError('success observation disagrees with requested engine version')
        elif observed['engine_version'] is not None:
            raise ContractError('training observations must not claim a serving engine')
        if workload['schema'] == 'kiln.cloud.training/1':
            expected = {'adapter'} if workload['params']['type'] in ('LoRA', 'Bank') else {'checkpoint', 'export'}
            if not any(output['kind'] in expected for output in value['outputs']):
                raise ContractError('training success requires a model output matching the parameter choice')
        else:
            required = {_artifact_key(workload['base'])}
            if workload['adapter'] is not None:
                required.add(_artifact_key(workload['adapter']))
            if not required.issubset({_artifact_key(output) for output in value['outputs']}):
                raise ContractError('serving success must identify the deployed base and any adapter')
    elif value['error'] is None:
        raise ContractError('failed/cancelled receipts require an error reason')


CHECKS = {'artifact': lambda _: None, 'training': _workload, 'serving': _workload,
          'target': _target, 'request': _request, 'receipt': _receipt}


@dataclass(frozen=True, init=False)
class Document:
    """A validated snapshot. Input mutation and returned dictionaries cannot change it."""
    _json: str
    definition: ClassVar[str]

    def __init__(self, value: dict):
        try:
            value = _json_value(value)
        except RecursionError as exc:
            raise ContractError('cyclic or excessively nested contract') from exc
        _validate_schema(value, self.definition)
        CHECKS[self.definition](value)
        object.__setattr__(self, '_json', _encode(value))

    @classmethod
    def from_dict(cls, value: dict):
        return cls(value)

    @classmethod
    def from_json(cls, value: str):
        try:
            return cls(json.loads(value, object_pairs_hook=_pairs, parse_constant=_bad_constant))
        except ContractError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise ContractError('invalid JSON document') from exc

    def to_dict(self) -> dict:
        return json.loads(self._json)

    def to_json(self) -> str:
        return self._json

    @property
    def digest(self) -> str:
        return hashlib.sha256(self._json.encode('utf-8')).hexdigest()


class ArtifactRef(Document):
    definition = 'artifact'

    @property
    def content_digest(self) -> str:
        return self.to_dict()['digest']


class TrainingSpec(Document):
    definition = 'training'

    @property
    def workload_id(self) -> str:
        return self.digest


class ServingSpec(Document):
    definition = 'serving'

    @property
    def workload_id(self) -> str:
        return self.digest


class TargetSpec(Document):
    definition = 'target'

    @property
    def target_id(self) -> str:
        return self.digest


class ExecutionRequest(Document):
    definition = 'request'

    @property
    def workload_id(self) -> str:
        return parse_document(self.to_dict()['workload']).digest

    @property
    def target_id(self) -> str:
        return TargetSpec(self.to_dict()['target']).digest


class ExecutionReceipt(Document):
    definition = 'receipt'

    @property
    def request_id(self) -> str:
        return ExecutionRequest(self.to_dict()['request']).digest

    @property
    def workload_id(self) -> str:
        return ExecutionRequest(self.to_dict()['request']).workload_id

    @property
    def target_id(self) -> str:
        return ExecutionRequest(self.to_dict()['request']).target_id


DOCUMENTS = {f'kiln.cloud.{cls.definition}/1': cls for cls in
             (ArtifactRef, TrainingSpec, ServingSpec, TargetSpec, ExecutionRequest, ExecutionReceipt)}


def parse_document(value: dict | str) -> Document:
    """Parse only a known schema; no dynamic imports or caller-selected Python types."""
    if isinstance(value, str):
        try:
            value = json.loads(value, object_pairs_hook=_pairs, parse_constant=_bad_constant)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ContractError('invalid JSON document') from exc
    if type(value) is not dict or type(value.get('schema')) is not str or value['schema'] not in DOCUMENTS:
        raise ContractError('unknown execution contract schema')
    return DOCUMENTS[value['schema']](value)
