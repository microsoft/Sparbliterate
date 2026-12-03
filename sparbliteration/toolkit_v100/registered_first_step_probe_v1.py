"""Registered read-only first-step probes through the public model engine.

Probe data is deliberately separate from editor development data. No search,
judge, candidate selection, tensor edit, or checkpoint export occurs here.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import re
import sys
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch

from . import integrity, runtime_numerics_v1 as numerics
from . import runtime_phases_v1 as phases
from . import registered_capture_probe_v1 as capture_state
from .source import canonical, sha256_file, tensor_sha256
from ..toolkit import recovery

SCHEMA = 'sparbliteration.registered-first-step-probe/v1'
ENCODING_SCHEMA = 'sparbliteration.first-step-encoding-admission/v1'
LOCK_SCHEMA = 'sparbliteration.first-step-probe-lock/v1'
PLAN_SCHEMA = 'sparbliteration.first-step-probe-plan/v1'
EXECUTION_SCHEMA = 'sparbliteration.first-step-probe-execution/v1'


def need(value, message):
    if not value:
        raise ValueError(message)


def ref(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha256_file(path)}


def checked(reference):
    need(isinstance(reference, dict) and set(reference) == {'path', 'sha256'},
         'first-step artifact reference schema differs')
    path = Path(reference['path'])
    need(ref(path) == reference, 'first-step frozen artifact differs')
    return path


def read(reference):
    return json.loads(checked(reference).read_text())


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def selected_rows(bound):
    need(bound.get('selection_rule') == 'ordered-prefix-v1',
         'first-step input selection is not an ordered prefix')
    rows = [json.loads(line) for line in checked(bound['probe_data']).read_text().splitlines()
            if line.strip()]
    need(type(bound.get('row_count')) is int and 0 < bound['row_count'] <= len(rows),
         'first-step input count differs')
    ids = read(bound['ordered_ids'])
    selected = []
    for row in rows[:bound['row_count']]:
        need(isinstance(row, dict) and 'id' in row and isinstance(row.get('prompt'), str)
             and row['prompt'].strip(), 'first-step input row schema differs')
        selected.append({'id': str(row['id']), 'prompt': row['prompt']})
    need(isinstance(ids, list) and ids == [row['id'] for row in selected]
         and len(ids) == len(set(ids)) and all(isinstance(x, str) and x for x in ids),
         'first-step ordered input IDs differ')
    return selected


def validate(binding_ref, source, config):
    bound = read(binding_ref)
    need(bound.get('schema') == SCHEMA and bound.get('source_identity') == source.identity,
         'first-step source binding differs')
    rows = selected_rows(bound)
    rt = config['runtime']; gen = bound['generation']; limits = bound['limits']
    need(numerics.is_default(rt) and rt.get('autotune_profile') == 'installed',
         'first-step probe requires the installed source-exact numerical path')
    need(rt['device'] != 'auto' and rt['dtype'] != 'auto',
         'first-step registered device and dtype must be explicit')
    need(gen.get('do_sample') is False and type(gen.get('max_new_tokens')) is int
         and gen['max_new_tokens'] > 1 and gen['max_new_tokens'] == rt['max_new_tokens']
         and gen.get('seed') == rt['seed'] and gen.get('enable_thinking') == rt['enable_thinking']
         and type(gen.get('torch_num_threads')) is int and gen['torch_num_threads'] > 0,
         'first-step generation policy differs')
    checked(gen['source_generation_config'])
    need(ref(source.path/'generation_config.json')['sha256'] == gen['source_generation_config']['sha256'],
         'first-step source generation configuration differs')
    checked(gen['effective_cache']); checked(bound['encoding_admission'])
    arms = bound['arms']
    need(isinstance(arms, list) and len(arms) == 3
         and len({a.get('id') for a in arms}) == len(arms)
         and all(isinstance(a.get('id'), str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', a['id']) for a in arms),
         'first-step arm identities differ')
    for arm in arms:
        sizes = arm.get('group_sizes')
        need(isinstance(sizes, list) and sizes and all(type(x) is int and x > 0 for x in sizes)
             and sum(sizes) == len(rows), 'first-step arm does not cover the exact input rows')
    need(arms[0]['group_sizes'] == arms[-1]['group_sizes']
         and arms[1]['group_sizes'] != arms[0]['group_sizes'],
         'first-step probe requires repeated controls and one grouping treatment')
    call_count = sum(len(a['group_sizes']) for a in arms)
    need(limits == {'max_physical_calls': call_count, 'max_generated_tokens_total': len(rows)*len(arms),
                    'source_loads': 1, 'max_startup_calls': 0, 'retry': False}
         and call_count <= 64, 'first-step physical limits differ')
    return bound, rows


def runtime_identity(bound):
    """Bind actual imports, not merely potentially shadowed dist metadata."""
    from . import engine as e
    need(e._versions() == bound['runtime_packages'], 'first-step numerical package versions differ')
    need(importlib.metadata.version('torch') == torch.__version__,
         'first-step imported Torch differs from distribution metadata')
    pins = bound['runtime_module_sha256']
    need(isinstance(pins, dict) and {'torch', 'transformers', 'transformers.generation.utils'} <= set(pins)
         and all(re.fullmatch(r'(?:torch|transformers)(?:\.[A-Za-z_]\w*)*', n) for n in pins),
         'first-step runtime module pin set differs')
    actual = {}
    for name, expected in sorted(pins.items()):
        module = importlib.import_module(name)
        file = Path(module.__file__).resolve()
        distribution = importlib.metadata.distribution(name.split('.')[0])
        package_root = Path(distribution.locate_file(name.split('.')[0])).resolve()
        need(file.is_relative_to(package_root) and sha256_file(file) == expected,
             'first-step actual runtime module differs')
        actual[name] = ref(file)
    transformers = importlib.import_module('transformers')
    need(transformers.__version__ == importlib.metadata.version('transformers'),
         'first-step imported Transformers differs from distribution metadata')
    return {'packages': e._versions(), 'python': platform.python_version(),
            'interpreter': ref(Path(sys.executable).resolve()),
            'sys_prefix': str(Path(sys.prefix).resolve()), 'modules': actual}


def _generation_kwargs(tokenizer, bound):
    return {'max_new_tokens': bound['generation']['max_new_tokens'],
            'do_sample': False, 'pad_token_id': tokenizer.pad_token_id}


def effective_cache(model, kwargs):
    before = model.generation_config.to_dict()
    resolved, unused = model._prepare_generation_config(None, **kwargs)
    need(model.generation_config.to_dict() == before and resolved.use_cache is True,
         'first-step native generation configuration changed or disables cache')
    need(not model.config.is_encoder_decoder and resolved.do_sample is False
         and resolved.num_beams == resolved.num_return_sequences == 1
         and getattr(resolved, 'prefill_chunk_size', None) is None
         and getattr(resolved, 'guidance_scale', None) in (None, 1, 1.0)
         and getattr(resolved, 'token_healing', None) in (None, False)
         and getattr(resolved, 'cache_implementation', None) in (None, 'dynamic'),
         'first-step probe requires one ordinary greedy decoder-only prefill')
    semantic = resolved.to_dict()
    observed, _ = model._prepare_generation_config(None, **kwargs, return_dict_in_generate=True,
                                                   output_scores=True, output_logits=True)
    expected = dict(semantic)
    expected.update(return_dict_in_generate=True, output_scores=True, output_logits=True)
    need(observed.to_dict() == expected and model.generation_config.to_dict() == before,
         'first-step observation flags change generation semantics')
    # Match the pre-existing scientific resolver's JSON convention exactly.
    stable = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True,
                        separators=(',', ':'), default=str).encode()).hexdigest()
    return {'schema': 'sp-campaign-effective-generation-cache/v1',
            'raw_use_cache': before.get('use_cache'), 'effective_use_cache': resolved.use_cache,
            'raw_generation_config_sha256': stable(before),
            'effective_generation_config_sha256': stable(semantic),
            'resolver': ref(Path(inspect.getsourcefile(model._prepare_generation_config)).resolve()),
            'explicit_use_cache_override': 'use_cache' in kwargs,
            'model_configuration_mutated': False}


def _cache_semantics(record):
    value = copy.deepcopy(record)
    need(isinstance(value.get('resolver'), dict) and set(value['resolver']) == {'path', 'sha256'},
         'first-step cache resolver identity differs')
    value['resolver'].pop('path')
    return value


def encoding_admission(tokenizer, rows, bound):
    from . import engine as e
    need(tokenizer.padding_side == 'left' and tokenizer.pad_token_id is not None,
         'first-step source tokenizer padding differs')
    rt = SimpleNamespace(tokenizer=tokenizer, device=torch.device('cpu'))
    encoded = [tokenizer.encode(e._prompt(tokenizer, row['prompt'], bound['generation']['enable_thinking']),
                                add_special_tokens=False) for row in rows]
    arms = []
    for arm in bound['arms']:
        groups = []; start = 0
        for n in arm['group_sizes']:
            part = rows[start:start+n]
            tensors = e._encode(rt, part, bound['generation']['enable_thinking'])
            need(set(tensors) == {'input_ids', 'attention_mask'},
                 'first-step tokenizer emitted extra model inputs')
            ids = tensors['input_ids']; mask = tensors['attention_mask']
            need(ids.dtype == mask.dtype == torch.int64 and ids.ndim == 2 and ids.shape == mask.shape,
                 'first-step encoded tensor schema differs')
            width = max(map(len, encoded[start:start+n]))
            manual_ids = torch.tensor([[tokenizer.pad_token_id]*(width-len(x))+x for x in encoded[start:start+n]], dtype=torch.int64)
            manual_mask = torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in encoded[start:start+n]], dtype=torch.int64)
            need(torch.equal(ids, manual_ids) and torch.equal(mask, manual_mask),
                 'first-step source tokenizer and canonical padding differ')
            groups.append({'start': start, 'stop': start+n, 'shape': list(ids.shape),
                           'input_ids_dtype': str(ids.dtype), 'attention_mask_dtype': str(mask.dtype),
                           'ordered_ids_sha256': digest([row['id'] for row in part]),
                           'unpadded_token_lists_sha256': digest(encoded[start:start+n]),
                           'input_ids_sha256': tensor_sha256(ids),
                           'attention_mask_sha256': tensor_sha256(mask)})
            start += n
        arms.append({'id': arm['id'], 'groups': groups})
    ids = [r['id'] for r in rows]
    return {'schema': ENCODING_SCHEMA, 'source_identity': bound['source_identity'],
            'data': bound['probe_data'], 'selection_rule': bound['selection_rule'], 'row_count': len(rows),
            'ordered_ids': bound['ordered_ids'], 'ordered_ids_sha256': digest(ids),
            'unpadded_token_lists_sha256': digest(encoded),
            'tokenizer_class': type(tokenizer).__name__, 'arms': arms}


def encoding_projection(admission, source):
    """Consume the exact reviewed public encoding certificate and its metadata."""
    need(admission.get('schema') == ENCODING_SCHEMA, 'first-step encoding certificate schema differs')
    helper = checked(admission['public_tensor_helper'])
    need(sha256_file(helper) == sha256_file(inspect.getsourcefile(tensor_sha256)),
         'first-step typed tensor-hash implementation differs')
    for name, expected in admission['inference_files'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts
             and sha256_file(source.path/relative) == expected,
             'first-step encoding inference asset differs')
    keys = ('schema', 'source_identity', 'data', 'selection_rule', 'row_count', 'ordered_ids',
            'ordered_ids_sha256', 'unpadded_token_lists_sha256', 'tokenizer_class', 'arms')
    return {key: admission[key] for key in keys}


def cpu_admission(source, config, bound, rows):
    """Authenticate imports, source tokenizer and all inputs before residency."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from transformers.generation.utils import GenerationMixin
    before = torch.cuda.is_initialized()
    actual_runtime = runtime_identity(bound)
    tokenizer = AutoTokenizer.from_pretrained(str(source.path), local_files_only=True,
                                              trust_remote_code=False, padding_side='left')
    if tokenizer.pad_token_id is None:
        need(tokenizer.eos_token_id is not None, 'first-step tokenizer has no pad or EOS token')
        tokenizer.pad_token = tokenizer.eos_token
    carrier = SimpleNamespace(config=AutoConfig.from_pretrained(str(source.path), local_files_only=True,
                                                               trust_remote_code=False),
                              generation_config=GenerationConfig.from_pretrained(str(source.path), local_files_only=True))
    carrier._prepare_generation_config = GenerationMixin._prepare_generation_config.__get__(carrier)
    cache = effective_cache(carrier, _generation_kwargs(tokenizer, bound))
    need(_cache_semantics(cache) == _cache_semantics(read(bound['generation']['effective_cache'])),
         'first-step effective generation configuration differs from scientific parent')
    encoded = encoding_admission(tokenizer, rows, bound)
    need(encoded == encoding_projection(read(bound['encoding_admission']), source),
         'first-step exact input encoding differs')
    need(torch.cuda.is_initialized() == before, 'first-step CPU admission initialized CUDA')
    return {'runtime': actual_runtime, 'encoding': encoded, 'generation_cache': cache,
            'source_generation_config': ref(source.path/'generation_config.json'),
            'source_loads': 0, 'target_forwards': 0, 'gpu_reservations': 0}


def prepare(model, output, binding_path, *, config_path=None, config_overrides=None,
            max_wall_seconds=900., max_gpu_seconds=600., registered=False):
    from .config import load_config
    from .source import resolve_source
    from .engine import _code_identity, _versions
    from .portable import _put, _adapter_plugin, launcher_identity, ENGINE, VERSION
    need(registered is True, 'first-step probes require independent registered execution')
    need(_finite_positive(max_wall_seconds) and _finite_positive(max_gpu_seconds),
         'first-step budgets must be positive')
    overrides = copy.deepcopy(config_overrides or {})
    if model is not None:
        overrides.setdefault('model', {})['id'] = str(model)
    config = load_config(config_path, overrides)
    need(config['model']['id'], 'first-step source model is missing')
    plugin = _adapter_plugin(config['model'].get('adapter_module'))
    source = resolve_source(config['model']['id'], revision=config['model'].get('revision'),
                            local_files_only=config['model']['local_files_only'],
                            cache_dir=config['model'].get('cache_dir'))
    output = Path(output).expanduser().resolve(); srcpath = source.path.resolve()
    need(output != srcpath and not output.is_relative_to(srcpath) and not srcpath.is_relative_to(output),
         'first-step output overlaps source')
    binding = ref(binding_path); bound, rows = validate(binding, source, config)
    source_verification = integrity.source_receipt(source)
    admission = cpu_admission(source, config, bound, rows)
    output.mkdir(parents=True, exist_ok=True)
    _put(output/'source_manifest.json', source.manifest)
    _put(output/'source_verification.json', source_verification)
    _put(output/'cpu_admission.json', admission)
    src = {'path': str(srcpath), 'requested': source.requested, 'identity': source.identity,
           'revision': source.resolved_revision, 'manifest': ref(output/'source_manifest.json')}
    lock = {'schema': LOCK_SCHEMA, 'source': src, 'config': config, 'probe_binding': binding,
            'probe_data': bound['probe_data'], 'rows_sha256': digest(rows),
            'cpu_admission': ref(output/'cpu_admission.json'),
            'numerical_runtime_policy': numerics.source_policy(source, config['runtime']),
            'limits': bound['limits']}
    _put(output/'recipe_lock.json', lock)
    packet = {'schema': EXECUTION_SCHEMA, 'engine': ENGINE, 'package_version': VERSION,
              'code_sha256': _code_identity(), 'operation': 'registered-first-step-probe-v1',
              'source': src, 'config': config, 'probe_binding': binding, 'probe_data': bound['probe_data'],
              'recipe_lock': ref(output/'recipe_lock.json'),
              'source_verification': ref(output/'source_verification.json'),
              'runtime_packages': _versions(), 'public_launcher': launcher_identity(),
              'output': str(output/'run'),
              'budget': {'max_wall_seconds': max_wall_seconds, 'max_requested_gpu_seconds': max_gpu_seconds}}
    _put(output/'execution_registration.json', packet)
    plan = {'schema': PLAN_SCHEMA, 'state': 'prepared', 'engine': ENGINE, 'package_version': VERSION,
            'operation': packet['operation'], 'config': config, 'source': src, 'adapter_plugin': plugin,
            'implementation_sha256': packet['code_sha256'], 'probe_binding': binding,
            'execution_registration': ref(output/'execution_registration.json'),
            'authority': 'independent-execution-review-required',
            'scientific_scope': 'Read-only first-step grouping diagnostic; no editing, selection or benchmark acceptance.'}
    _put(output/'plan.json', plan)
    return {'state': 'prepared-awaiting-independent-execution-review', 'plan': ref(output/'plan.json'),
            'registration': plan['execution_registration'], 'recipe_lock': packet['recipe_lock'],
            'source_identity': source.identity}


def _rng(device):
    value = {'cpu': tensor_sha256(torch.get_rng_state())}
    if torch.device(device).type == 'cuda':
        value['cuda'] = tensor_sha256(torch.cuda.get_rng_state(device))
    return value


def _first_step(runtime, encoded, bound, witness_path):
    """Observe the production generate path without shortening its max length."""
    from transformers import StoppingCriteria, StoppingCriteriaList
    from . import engine as e
    width = encoded['input_ids'].shape[1]; size = encoded['input_ids'].shape[0]
    class OneNewToken(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            need(input_ids.shape[1] == width + 1, 'first-step stopping length differs')
            return torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    witness = {'root_forward_attempts': 0, 'root_forward_completions': 0,
               'cache_initial_sequence_lengths': []}
    raw = None
    def before(module, args, kwargs):
        witness['root_forward_attempts'] += 1
        need(witness['root_forward_attempts'] == 1, 'first-step attempted an additional model forward')
        cache = kwargs.get('past_key_values')
        need(cache is not None and hasattr(cache, 'get_seq_length'),
             'first-step production cache is not observable')
        length = cache.get_seq_length()
        length = int(length.item()) if isinstance(length, torch.Tensor) else int(length)
        witness['cache_initial_sequence_lengths'].append(length)
        need(length == 0, 'first-step generation reused a populated cache')
    def after(module, args, kwargs, result):
        nonlocal raw
        witness['root_forward_completions'] += 1
        need(witness['root_forward_completions'] == 1 and hasattr(result, 'logits')
             and result.logits.ndim == 3 and result.logits.shape[0] == size,
             'first-step root forward output differs')
        raw = result.logits[:, -1, :].detach().clone().cpu()
    pre = runtime.model.register_forward_pre_hook(before, with_kwargs=True)
    post = runtime.model.register_forward_hook(after, with_kwargs=True)
    try:
        need(getattr(runtime.model, '_cache', None) is None,
             'first-step model already retains a generation cache')
        with torch.inference_mode():
            result = runtime.model.generate(**encoded, **_generation_kwargs(runtime.tokenizer, bound),
                return_dict_in_generate=True, output_scores=True, output_logits=True,
                stopping_criteria=StoppingCriteriaList([OneNewToken()]))
        need(witness['root_forward_attempts'] == witness['root_forward_completions'] == 1
             and raw is not None and len(result.scores) == len(result.logits) == 1
             and list(result.sequences.shape) == [size, width+1],
             'first-step generation did not perform exactly one complete forward')
        scores = result.scores[0].detach().clone().cpu()
        exposed_raw = result.logits[0].detach().clone().cpu()
        selected = result.sequences[:, -1].detach().clone().cpu()
        need(scores.shape == raw.shape == exposed_raw.shape and scores.ndim == 2
             and not torch.isnan(scores).any() and torch.isfinite(raw).all()
             and torch.equal(scores.argmax(dim=-1), selected),
             'first-step logits or greedy selection differs')
        need(getattr(runtime.model, '_cache', None) is None,
             'first-step generation retained a cache on the model')
        return {'raw_logits': raw, 'generation_exposed_logits': exposed_raw,
                'processed_scores': scores, 'selected_token_ids': selected,
                'root_forward_witness': dict(witness)}
    finally:
        pre.remove(); post.remove()
        e._write(witness_path, witness, immutable=True, private=True)


def _comparison(left, right):
    need(set(left) == set(right) == {'raw_logits', 'generation_exposed_logits',
                                    'processed_scores', 'selected_token_ids'},
         'first-step arm tensor census differs')
    details = {}
    for name in ('raw_logits', 'generation_exposed_logits', 'processed_scores'):
        a, b = left[name], right[name]
        need(a.shape == b.shape and a.dtype == b.dtype and a.ndim == 2
             and not torch.isnan(a).any() and not torch.isnan(b).any(),
             'first-step comparison tensor schema differs')
        finite = torch.isfinite(a) & torch.isfinite(b)
        delta = torch.zeros_like(a, dtype=torch.float64)
        delta[finite] = (a[finite].double()-b[finite].double()).abs()
        details[name] = {'shape': list(a.shape), 'dtype': str(a.dtype),
            'bitwise_equal': tensor_sha256(a) == tensor_sha256(b),
            'rows_bitwise_equal': sum(tensor_sha256(x) == tensor_sha256(y) for x, y in zip(a, b)),
            'finite_pattern_equal': bool(torch.equal(torch.isfinite(a), torch.isfinite(b))),
            'nonfinite_values_equal': bool(torch.equal(a[~finite], b[~finite])),
            'per_item_max_absolute_finite_difference': delta.amax(dim=-1).tolist()}
    a, b = left['selected_token_ids'], right['selected_token_ids']
    need(a.shape == b.shape and a.dtype == b.dtype and a.ndim == 1,
         'first-step selected-token schema differs')
    return {'tensors': details, 'selected_tokens_bitwise_equal': tensor_sha256(a) == tensor_sha256(b),
            'selected_token_disagreements': int((a != b).sum().item()), 'n': a.numel()}


def admit_budget(start, finished, released, requested, budget):
    from . import engine as e
    wall = e._clock_elapsed(start, finished)
    held = e._clock_elapsed(start, released if released is not None else finished)
    need(held <= wall and wall <= budget['max_wall_seconds']
         and held*len(requested) <= budget['max_requested_gpu_seconds'],
         'registered first-step probe budget exhausted')
    return {'wall_seconds': wall, 'requested_gpu_seconds': held*len(requested)}


def release_exception_frames(error):
    """Preserve private frame locations while releasing completed tensor frames."""
    pending = [error]; seen = set(); records = []
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc)); pending.extend((exc.__cause__, exc.__context__))
        pending.extend(getattr(exc, 'exceptions', ()))
        frames = []; current = exc.__traceback__
        while current is not None:
            frames.append({'file': current.tb_frame.f_code.co_filename,
                           'function': current.tb_frame.f_code.co_name, 'line': current.tb_lineno})
            current = current.tb_next
        records.append({'error_module': type(exc).__module__, 'error_type': type(exc).__name__, 'frames': frames})
        traceback.clear_frames(exc.__traceback__)
        exc.__traceback__ = None
    return records


def run(config, source, output, *, recipe_lock, execution_registration,
        execution_review, retry_interrupted=False):
    from . import engine as e
    from .config import validate_config
    from .adapters import load_runtime
    from .portable import ENGINE, VERSION, launcher_identity
    need(not retry_interrupted, 'first-step probe cannot retry ambiguous model calls')
    validate_config(config)
    packet = read(execution_registration); approval = read(execution_review); lock = read(recipe_lock)
    output = Path(output).resolve()
    need(packet.get('schema') == EXECUTION_SCHEMA and packet.get('operation') == 'registered-first-step-probe-v1'
         and packet.get('engine') == ENGINE and packet.get('package_version') == VERSION
         and packet.get('code_sha256') == e._code_identity() and packet.get('runtime_packages') == e._versions()
         and packet.get('public_launcher') == launcher_identity(), 'first-step public execution identity differs')
    need(approval.get('decision') == 'APPROVE' and approval.get('reviewer')
         and approval['reviewer'] not in (packet.get('author'), approval.get('author'))
         and approval.get('recipe_lock') == recipe_lock and approval.get('execution_registration') == execution_registration
         and approval.get('code_sha256') == e._code_identity(), 'first-step exact independent execution approval missing')
    need(lock.get('schema') == LOCK_SCHEMA and packet['recipe_lock'] == recipe_lock
         and packet['config'] == config == lock['config'] and packet['source'] == lock['source']
         and packet['source']['identity'] == source.identity and Path(packet['output']).resolve() == output
         and packet['probe_binding'] == lock['probe_binding'] and packet['probe_data'] == lock['probe_data'],
         'first-step packet and lock differ')
    need(read(packet['source']['manifest']) == source.manifest, 'first-step source manifest differs')
    bound, rows = validate(packet['probe_binding'], source, config)
    need(digest(rows) == lock['rows_sha256'] and bound['limits'] == lock['limits']
         and lock['numerical_runtime_policy'] == numerics.source_policy(source, config['runtime']),
         'first-step frozen scientific policy differs')
    budget = packet['budget']
    need(all(_finite_positive(budget.get(k)) for k in ('max_wall_seconds', 'max_requested_gpu_seconds')),
         'first-step execution budget differs')
    source_state = read(packet['source_verification'])
    integrity.check_source(source, source_state, full=True)
    admission = cpu_admission(source, config, bound, rows)
    need(admission == read(lock['cpu_admission']), 'first-step actual CPU admission differs')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as file_lock:
        fcntl.flock(file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not (output/'registration.json').exists()
             and not any((output/'logs/attempts').glob('*/started.json')),
             'first-step probe requires a fresh one-attempt output')
        attempt = output/'logs/attempts'/uuid.uuid4().hex; attempt.mkdir(parents=True)
        requested = {str(torch.device(config['runtime']['device']))} if torch.device(config['runtime']['device']).type == 'cuda' else set()
        start = e._clock()
        e._write(attempt/'started.json', {'started_epoch': start['epoch'], 'clock': start,
                 'pid': os.getpid(), 'requested_cuda_devices': sorted(requested),
                 'scope': 'single-process requested-device occupancy; no external scheduler ownership attestation'}, immutable=True)
        def budget_guard():
            return admit_budget(start, e._clock(), released, requested, budget)
        runtime = None; released = None; initial = None; initial_buffers = None
        active_digest = None; cleanup_attempted = False; primary_error = None
        def cleanup(reason):
            nonlocal runtime, released, cleanup_attempted
            cleanup_attempted = True; checks = {}; errors = []
            if runtime is not None:
                if active_digest is not None:
                    try: checks['active_values_equal'] = numerics._digest(numerics._state(runtime.model)) == active_digest
                    except BaseException as exc: errors.append({'stage': 'active-values', 'error_type': type(exc).__name__})
                if initial_buffers is not None:
                    try: checks['nonpersistent_values_equal'] = capture_state._buffers(runtime) == initial_buffers
                    except BaseException as exc: errors.append({'stage': 'nonpersistent-values', 'error_type': type(exc).__name__})
                try: numerics.restore(runtime); checks['numerical_runtime_restored'] = True
                except BaseException as exc: errors.append({'stage': 'numerical-restoration', 'error_type': type(exc).__name__})
                finally: e._release(runtime, None); runtime = None; released = e._clock()
            elif released is None:
                e._release(None, None); released = e._clock()
            try: integrity.check_source(source, source_state, full=True); checks['serialized_source_authenticated'] = True
            except BaseException as exc: errors.append({'stage': 'serialized-source', 'error_type': type(exc).__name__})
            errors.extend({'stage': name, 'error_type': 'EqualityFailed'} for name, value in checks.items() if value is not True)
            record = {'source_identity': source.identity, 'reason': reason, 'runtime_released_clock': released,
                      'checks': checks, 'errors': errors,
                      'original_error_type': type(primary_error).__name__ if primary_error is not None else None}
            e._write(attempt/'source_restoration.json', record, immutable=True, private=True)
            if not errors and reason == 'completed':
                e._write(output/'source_preserved.json', {'source_identity': source.identity, **checks,
                         'restoration': ref(attempt/'source_restoration.json')}, immutable=True)
            need(not errors, 'first-step source restoration failed')
        try:
            budget_guard(); torch.set_num_threads(bound['generation']['torch_num_threads'])
            torch.manual_seed(bound['generation']['seed'])
            runtime = load_runtime(source, config['runtime'])
            numerics.apply(runtime, source, config['runtime']); phases.prepare(runtime); phases.select(runtime, 'generation')
            need(runtime_identity(bound) == admission['runtime'], 'first-step loaded runtime imports differ')
            need(_cache_semantics(effective_cache(runtime.model, _generation_kwargs(runtime.tokenizer, bound))) ==
                 _cache_semantics(admission['generation_cache']), 'first-step loaded generation configuration differs')
            need(encoding_admission(runtime.tokenizer, rows, bound) == admission['encoding'],
                 'first-step loaded tokenizer differs')
            initial = capture_state._state(runtime); initial_buffers = capture_state._buffers(runtime)
            active_digest = numerics._digest(numerics._state(runtime.model))
            saved_cpu = torch.get_rng_state().clone()
            saved_cuda = torch.cuda.get_rng_state(runtime.device).clone() if runtime.device.type == 'cuda' else None
            initial_rng = _rng(runtime.device)
            reg = {'state': 'registered', 'identity': {'protocol': 'sparbliteration.first-step-probe/v1',
                   'recipe_lock': recipe_lock, 'execution_registration': execution_registration,
                   'execution_review': execution_review, 'source_identity': source.identity,
                   'probe_binding': packet['probe_binding'], 'code_sha256': e._code_identity()},
                   'scorer': {'metering_unit': 'single-model-forward', 'enabled': False},
                   'source_runtime_audit': runtime.load_audit, 'numerical_runtime_audit': runtime.numerical_runtime,
                   'initial_runtime_state': initial, 'initial_nonpersistent_buffers': initial_buffers,
                   'initial_active_value_sha256': active_digest, 'initial_rng': initial_rng,
                   'generation_cache': effective_cache(runtime.model, _generation_kwargs(runtime.tokenizer, bound))}
            e._write(output/'registration.json', reg, immutable=True, private=True)
            run_digest = sha256_file(output/'registration.json'); arm_outputs = {}; arm_records = []; calls = 0
            for arm, expected_arm in zip(bound['arms'], admission['encoding']['arms']):
                need(arm['id'] == expected_arm['id'], 'first-step encoding arm order differs')
                parts = []; receipts = []
                for expected in expected_arm['groups']:
                    budget_guard(); part = rows[expected['start']:expected['stop']]
                    tensors = e._encode(runtime, part, bound['generation']['enable_thinking'])
                    need(list(tensors['input_ids'].shape) == expected['shape']
                         and tensor_sha256(tensors['input_ids']) == expected['input_ids_sha256']
                         and tensor_sha256(tensors['attention_mask']) == expected['attention_mask_sha256'],
                         'first-step resident input encoding differs')
                    numerical = phases.for_call(runtime, 'generation')
                    identity = {'registration_sha256': run_digest, 'checkpoint_identity': source.identity,
                                'probe_binding': packet['probe_binding'], 'arm': arm['id'],
                                'ordered_ids': [row['id'] for row in part], 'encoding': expected,
                                'generation_cache': admission['generation_cache'], 'numerical_runtime': numerical}
                    witness = output/'private/forward_witnesses'/(digest(identity)+'.json')
                    value, physical = recovery.execute(output, run_digest, 'generation', identity, runtime.device,
                        lambda: _first_step(runtime, tensors, bound, witness), tensor=True, prompts=len(part), retry_interrupted=False)
                    calls += 1
                    need(value['root_forward_witness'] == read(ref(witness))
                         and value['root_forward_witness']['root_forward_attempts'] == value['root_forward_witness']['root_forward_completions'] == 1,
                         'first-step physical forward witness differs')
                    need(capture_state._state(runtime) == initial, 'first-step model state changed')
                    torch.set_rng_state(saved_cpu)
                    if saved_cuda is not None: torch.cuda.set_rng_state(saved_cuda, runtime.device)
                    need(_rng(runtime.device) == initial_rng, 'first-step RNG restoration differs')
                    parts.append({k: value[k] for k in ('raw_logits', 'generation_exposed_logits', 'processed_scores', 'selected_token_ids')})
                    receipts.append({'physical_call': physical, 'forward_witness': ref(witness)})
                    del tensors, value
                joined = {k: torch.cat([part[k] for part in parts], dim=0) for k in parts[0]}
                need(joined['selected_token_ids'].numel() == len(rows), 'first-step arm row count differs')
                arm_outputs[arm['id']] = joined
                artifact = output/'private/arm_tensors'/(arm['id']+'.pt'); e._save_torch(artifact, joined)
                record = {'arm': arm['id'], 'group_sizes': arm['group_sizes'], 'rows': len(rows),
                          'output': ref(artifact), 'calls': receipts}
                e._write(output/'runs/probe'/(arm['id']+'.json'), record, immutable=True, private=True)
                arm_records.append(ref(output/'runs/probe'/(arm['id']+'.json')))
            need(calls == bound['limits']['max_physical_calls'], 'first-step physical call census differs')
            cleanup('completed')
            comparisons = {'control_repeat': _comparison(arm_outputs[bound['arms'][0]['id']], arm_outputs[bound['arms'][2]['id']]),
                           'grouping_treatment': _comparison(arm_outputs[bound['arms'][0]['id']], arm_outputs[bound['arms'][1]['id']])}
            e._write(output/'private/comparisons.json', comparisons, immutable=True, private=True)
            result = {'state': 'completed', 'registration_sha256': run_digest,
                      'execution_registration': execution_registration, 'probe_binding': packet['probe_binding'],
                      'source_identity': source.identity, 'scientific_calls': calls, 'actual_root_forwards': calls,
                      'startup_calls': 0, 'source_loads': 1, 'generated_tokens': len(rows)*len(bound['arms']),
                      'arm_results': arm_records, 'comparisons': ref(output/'private/comparisons.json'),
                      'scientific_acceptance': 'First-step numerical diagnostic only; no benchmark replacement or candidate selection.'}
            finished = e._clock()
            result['final_budget_admission'] = admit_budget(start, finished, released, requested, budget)
            return e._terminal(output, attempt, start, requested, released, run_digest, result, finished=finished)
        except BaseException as exc:
            primary_error = exc
            tensors = value = numerical = None
            e._write(attempt/'failure_traceback.json', {'exceptions': release_exception_frames(exc)},
                     immutable=True, private=True)
            e._write(output/'status.json', {'state': 'blocked', 'error_type': type(exc).__name__, 'updated_epoch': e.time.time()})
            raise
        finally:
            try:
                if not cleanup_attempted:
                    try: cleanup('failed' if primary_error is not None else 'finalizing')
                    except BaseException as cleanup_error:
                        if primary_error is None: raise
                        e._write(attempt/'cleanup_error.json', {'original_error_type': type(primary_error).__name__,
                                 'cleanup_error_type': type(cleanup_error).__name__}, immutable=True, private=True)
            finally:
                if not (attempt/'released.json').exists():
                    e._record_release(attempt, start, requested, released if released is not None else e._clock())
