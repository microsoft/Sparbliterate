"""One source-only full-geometry capacity call through the public runtime."""
from __future__ import annotations

import copy
import fcntl
import importlib
import importlib.metadata
import platform
import re
import sys
import math
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch

from . import integrity, runtime_numerics_v1 as numerics
from . import runtime_phases_v1 as phases, runtime_autotune_v1 as autotune
from . import registered_capture_probe_v1 as capture_state
from .registered_first_step_probe_v1 import (
    need, ref, read, checked, digest, admit_budget,
    release_exception_frames,
)
from ..toolkit import recovery

EXECUTION_SCHEMA = 'sparbliteration.registered-capacity-probe-execution/v1'
OPERATION = 'registered-fixed-full-geometry-capacity-v1'


def runtime_identity(bound):
    """Pin distribution and imported build versions independently."""
    from . import engine as e
    need(e._versions() == bound['runtime_packages'], 'capacity distribution package versions differ')
    names = ('torch', 'transformers')
    distributions = {name: importlib.metadata.distribution(name) for name in names}
    versions = {name: distributions[name].version for name in names}
    imported = {name: str(importlib.import_module(name).__version__) for name in names}
    metadata = {name: ref(Path(distributions[name]._path)/'METADATA')['sha256'] for name in names}
    need(versions == bound['runtime_distribution_versions']
         and imported == bound['runtime_import_versions']
         and metadata == bound['runtime_distribution_metadata_sha256'],
         'capacity exact distribution/imported build identity differs')
    pins = bound['runtime_module_sha256']
    need(isinstance(pins, dict) and {'torch', 'transformers', 'transformers.generation.utils'} <= set(pins)
         and all(re.fullmatch(r'(?:torch|transformers)(?:\.[A-Za-z_]\w*)*', n) for n in pins),
         'capacity runtime module pin set differs')
    actual = {}
    for name, expected in sorted(pins.items()):
        path = Path(importlib.import_module(name).__file__).resolve()
        distribution = distributions[name.split('.')[0]]
        package_root = Path(distribution.locate_file(name.split('.')[0])).resolve()
        need(path.is_relative_to(package_root) and ref(path)['sha256'] == expected,
             'capacity imported runtime module differs')
        actual[name] = ref(path)
    return {'packages': e._versions(), 'distribution_versions': versions,
            'imported_versions': imported, 'distribution_metadata_sha256': metadata,
            'python': platform.python_version(), 'interpreter': ref(Path(sys.executable).resolve()),
            'sys_prefix': str(Path(sys.prefix).resolve()), 'modules': actual}


def run_registration(registration, execution_review):
    from . import engine as e, evaluator, scorer_identity
    from .adapters import load_runtime
    from .cli import _source
    from .config import validate_config
    from .portable import ENGINE, VERSION, REGISTERED_SCHEMA, launcher_identity
    from .route import checked_lock
    from .phase_handoff import PhaseHandoff

    registration_ref, review_ref = ref(registration), ref(execution_review)
    packet, approval = read(registration_ref), read(review_ref)
    plan = read(packet['creation_registration'])
    need(packet.get('schema') == EXECUTION_SCHEMA and packet.get('operation') == OPERATION,
         'capacity operation schema differs')
    for value in (packet, plan):
        need(value.get('engine') == ENGINE and value.get('package_version') == VERSION
             and value.get('code_sha256') == e._code_identity()
             and value.get('runtime_packages') == e._versions()
             and value.get('public_launcher') == launcher_identity(),
             'capacity public code/runtime identity differs')
    need(plan.get('schema') == REGISTERED_SCHEMA
         and packet['recipe_lock'] == plan['recipe_lock']
         and packet['config'] == plan['config'] and packet['source'] == plan['source'],
         'capacity operation differs from its ordinary public creation plan')
    need(approval.get('decision') == 'APPROVE' and approval.get('reviewer')
         and approval['reviewer'] not in (packet.get('author'), approval.get('author'))
         and approval.get('execution_registration') == registration_ref
         and approval.get('recipe_lock') == packet['recipe_lock']
         and approval.get('code_sha256') == e._code_identity(),
         'capacity operation lacks exact independent approval')
    config = plan['config']; validate_config(config); rt = config['runtime']
    need(rt['batch_size'] == rt['max_batch_size'] == rt['batch_size_ceiling'] == 128
         and rt['max_new_tokens'] == 512 and rt['attention_implementation'] == 'sdpa'
         and rt['capture_batch_size'] == rt['capture_batch_size_ceiling'] == 4
         and rt['autotune_profile'] == 'installed' and numerics.is_default(rt)
         and torch.device(rt['device']).type == 'cuda',
         'capacity probe requires the frozen common fixed runtime')
    need(packet['limits'] == {'source_loads': 1, 'physical_calls': 1,
         'generation_batch_size': 128, 'max_new_tokens': 512,
         'min_new_tokens': 512, 'retry': False, 'source_and_scorer_resident': True},
         'capacity operation limits differ')
    budget = packet['budget']
    need(set(budget) == {'max_wall_seconds', 'max_requested_gpu_seconds'}
         and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in budget.values())
         and budget['max_wall_seconds'] <= 3600
         and budget['max_requested_gpu_seconds'] <= 1800, 'capacity planning budget differs')
    source = _source(plan); source_state = read(plan['source_verification'])
    integrity.check_source(source, source_state, full=True)
    rows = [e.json.loads(x) for x in checked(plan['development_data']).read_text().splitlines() if x.strip()]
    from . import common_recipe_v1 as common
    need(config['search']['route'] == common.ROUTE
         and config['runtime'] == common.runtime_settings(source)
         and plan.get('specification_binding') == common.binding(config, source, rows),
         'capacity plan does not bind the exact common scientific recipe')
    checked_lock(plan['recipe_lock'], source, config, rows,
                 plan.get('runtime_continuation'), plan.get('runtime_continuation_review'))
    need(plan.get('numerical_runtime_policy') == numerics.source_policy(source, rt)
         and plan.get('autotune_runtime_policy') == autotune.binding(source, rt),
         'capacity source numerical policy differs')
    imported_runtime = runtime_identity(packet)
    prepared_scorer = scorer_identity.authenticate(plan['scorer_admission'], config['scorer'], rt['device'])

    def adapter_binding(key):
        binding = plan.get(key)
        if binding is None: return None
        binding = dict(binding)
        for key in ('runtime_continuation', 'runtime_continuation_review'):
            need(key not in binding or binding[key] == plan.get(key), 'capacity adapter continuation differs')
            if plan.get(key) is not None: binding[key] = plan[key]
        return binding

    evaluator_module = evaluator.load(adapter_binding('evaluator_adapter'))
    runtime_module = evaluator.load(adapter_binding('runtime_adapter'), kind='runtime')
    scorer_factory = (getattr(runtime_module, 'make_scorer', e.make_scorer) if runtime_module else
                      getattr(evaluator_module, 'make_scorer', e.make_scorer) if evaluator_module else e.make_scorer)
    need(scorer_factory is e.make_scorer, 'capacity scorer factory differs from public admission')
    output = Path(packet['output']).resolve()
    need(output != source.path and not output.is_relative_to(source.path)
         and not source.path.is_relative_to(output)
         and output != Path(plan['output']).resolve(), 'capacity output overlaps source or creation')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as file_lock:
        fcntl.flock(file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not (output/'registration.json').exists()
             and not any((output/'logs/attempts').glob('*/started.json')),
             'capacity probe requires one fresh attempt')
        attempt = output/'logs/attempts'/uuid.uuid4().hex; attempt.mkdir(parents=True)
        requested = {str(torch.device(rt['device']))}
        sd = config['scorer'].get('kwargs', {}).get('device', 'same')
        sd = rt['device'] if sd == 'same' else sd
        if torch.device(sd).type == 'cuda': requested.add(str(torch.device(sd)))
        start = e._clock(); released = None; runtime = scorer = handoff = None
        cleanup_attempted = False; primary_error = None; initial = None
        e._write(attempt/'started.json', {'started_epoch': start['epoch'], 'clock': start,
                 'pid': os.getpid(), 'requested_cuda_devices': sorted(requested),
                 'scope': 'source-only capacity planning; external reservation accounted separately'}, immutable=True)

        def guard(): return admit_budget(start, e._clock(), released, requested, budget)

        def cleanup(reason):
            nonlocal runtime, scorer, handoff, released, cleanup_attempted
            cleanup_attempted = True; checks = {}; errors = []
            if runtime is not None:
                if initial is not None:
                    try: checks['active_state_unchanged'] = capture_state._state(runtime) == initial
                    except BaseException as exc: errors.append({'stage': 'active-state', 'error_type': type(exc).__name__})
                try: numerics.restore(runtime); checks['numerical_runtime_restored'] = True
                except BaseException as exc: errors.append({'stage': 'numerical-restoration', 'error_type': type(exc).__name__})
            handoff = None
            try: e._release(runtime, scorer)
            finally: runtime = scorer = None; released = e._clock()
            try: integrity.check_source(source, source_state, full=True); checks['serialized_source_authenticated'] = True
            except BaseException as exc: errors.append({'stage': 'serialized-source', 'error_type': type(exc).__name__})
            errors.extend({'stage': k, 'error_type': 'EqualityFailed'} for k, v in checks.items() if v is not True)
            e._write(attempt/'source_restoration.json', {'source_identity': source.identity,
                     'reason': reason, 'checks': checks, 'errors': errors,
                     'runtime_released_clock': released}, immutable=True, private=True)
            need(not errors, 'capacity source restoration failed')

        try:
            guard(); torch.manual_seed(rt['seed'])
            runtime_loader = getattr(evaluator_module, 'load_runtime', None) if evaluator_module else None
            runtime = (runtime_module.load_runtime(copy.deepcopy(config), source, source_state) if runtime_module else
                       runtime_loader(source, rt, plan['evaluator_adapter']['scientific_registration']) if runtime_loader else
                       load_runtime(source, rt))
            numerics.apply(runtime, source, rt); phases.prepare(runtime)
            autotune.prepare(runtime, source, rt, output)
            scorer = scorer_factory(config['scorer'], runtime.device, admission=prepared_scorer)
            scorer_identity.verify_loaded(scorer, scorer_identity.authenticate(plan['scorer_admission'], config['scorer'], runtime.device))
            handoff = PhaseHandoff(runtime, scorer, output, registration_ref, guard)
            handoff.transition('target'); phases.select(runtime, 'generation')
            cpu_runtime = SimpleNamespace(tokenizer=runtime.tokenizer, device=torch.device('cpu'))
            maxima = {split: max((e._encode(cpu_runtime, [row], rt['enable_thinking'])['input_ids'].shape[1]
                                  for row in rows if row['split'] == split), default=0)
                      for split in ('screen', 'validate', 'guard')}
            need(maxima == packet['maximum_input_tokens'] and all(type(n) is int and n > 0 for n in maxima.values()),
                 'capacity actual development geometry differs')
            maximum = max(maxima.values())
            initial = capture_state._state(runtime)
            e._write(output/'registration.json', {'state': 'registered', 'identity': {
                     'operation': OPERATION, 'execution_registration': registration_ref,
                     'execution_review': review_ref, 'source_identity': source.identity,
                     'creation_registration': packet['creation_registration'], 'runtime': imported_runtime,
                     'maximum_input_tokens': maxima}, 'scorer': scorer.identity,
                     'source_runtime_audit': getattr(runtime, 'load_audit', None),
                     'numerical_runtime_audit': runtime.numerical_runtime}, immutable=True)
            run_digest = ref(output/'registration.json')['sha256']
            identity = {'registration_sha256': run_digest, 'source_identity': source.identity,
                        'batch_size': 128, 'input_tokens': maximum, 'new_tokens': 512,
                        'numerical_runtime': phases.for_call(runtime, 'generation')}

            def invoke():
                guard(); child = getattr(scorer, 'child', None)
                need(child is None or child.poll() is None, 'resident capacity scorer exited')
                anchor = runtime.tokenizer(' ordinary', add_special_tokens=False)['input_ids']
                need(bool(anchor), 'empty harmless capacity token')
                one = (anchor*(maximum//len(anchor)+1))[:maximum]
                inputs = {'input_ids': torch.tensor([one]*128, dtype=torch.long, device=runtime.device),
                          'attention_mask': torch.ones((128, maximum), dtype=torch.long, device=runtime.device)}
                eos = runtime.model.generation_config.eos_token_id
                if eos is None: eos = runtime.tokenizer.eos_token_id
                e._sync(runtime.device); torch.cuda.reset_peak_memory_stats(runtime.device)
                begin = time.perf_counter(); torch.manual_seed(rt['seed'])
                with torch.inference_mode():
                    generated = runtime.model.generate(**inputs, do_sample=False, max_new_tokens=512,
                        min_new_tokens=512, pad_token_id=runtime.tokenizer.pad_token_id, eos_token_id=eos)
                seq = generated.sequences if hasattr(generated, 'sequences') else generated
                e._sync(runtime.device)
                need(tuple(seq.shape) == (128, maximum+512), 'capacity generation did not cover full geometry')
                need(child is None or child.poll() is None, 'resident capacity scorer exited during generation')
                return {'input_tokens': maximum, 'response_count': 128, 'decoding_steps': 512,
                        'elapsed_seconds': time.perf_counter()-begin,
                        'target_peak_allocated_bytes': torch.cuda.max_memory_allocated(runtime.device),
                        'target_peak_reserved_bytes': torch.cuda.max_memory_reserved(runtime.device)}

            value, physical = recovery.execute(output, run_digest, 'startup-memory', identity,
                runtime.device, invoke, prompts=128, retry_interrupted=False)
            guard(); cleanup('completed'); finished = e._clock()
            result = {'state': 'completed', 'operation': OPERATION, 'registration_sha256': run_digest,
                      'execution_registration': registration_ref, 'source_identity': source.identity,
                      'creation_registration': packet['creation_registration'], 'physical_call': physical,
                      'measurement': value, 'source_loads': 1, 'scientific_calls': 1,
                      'planning_only': True, 'source_preservation': ref(attempt/'source_restoration.json'),
                      'final_budget_admission': admit_budget(start, finished, released, requested, budget)}
            return e._terminal(output, attempt, start, requested, released, run_digest, result, finished=finished)
        except BaseException as exc:
            primary_error = exc
            e._write(attempt/'failure_traceback.json', {'exceptions': release_exception_frames(exc)}, immutable=True, private=True)
            e._write(output/'status.json', {'state': 'blocked', 'error_type': type(exc).__name__, 'updated_epoch': time.time()})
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
