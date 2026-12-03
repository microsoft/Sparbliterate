"""Choose a fixed generation batch from metered source-only measurements.

The caller owns the resident model/scorer, GPU reservation, physical-call
receipts and OOM cleanup. This module never loads a model or allocates a GPU.
Only aggregate measurements enter its resolution receipt.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
import time

SCHEMA = 'sparbliteration.measured-batch-resolution/v1'
CONTEXT_KEYS = frozenset(('source_identity', 'runtime_identity', 'scorer_identity',
    'calibration_rows_sha256', 'device_identity', 'max_input_tokens',
    'recipe_max_new_tokens', 'usable_device_memory_bytes'))


class ProbeOOM(Exception):
    """The caller recorded a real OOM and completed its cleanup."""


class CalibrationBudgetExceeded(RuntimeError):
    """No unmeasured fallback is silently substituted for this calibration."""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return value


def policy(*, ceiling=32, candidates=(1, 2, 4, 8, 16, 32), repetitions=3,
           throughput_tokens=128, minimum_rows=32, memory_fraction=0.9,
           max_calibration_seconds=900):
    """Build a deterministic, serializable calibration policy."""
    _positive_int(ceiling, 'ceiling')
    values = sorted(set(candidates))
    if not values or any(type(x) is not int or x < 1 for x in values):
        raise ValueError('candidates must contain positive integers')
    values = [x for x in values if x <= ceiling]
    if not values:
        raise ValueError('no candidate is within the ceiling')
    for name, value in (('repetitions', repetitions), ('throughput_tokens', throughput_tokens),
                        ('minimum_rows', minimum_rows)):
        _positive_int(value, name)
    if (type(memory_fraction) not in (int, float) or not math.isfinite(memory_fraction)
            or not 0 < memory_fraction <= 1):
        raise ValueError('memory_fraction must be in (0, 1]')
    if (type(max_calibration_seconds) not in (int, float)
            or not math.isfinite(max_calibration_seconds) or max_calibration_seconds <= 0):
        raise ValueError('max_calibration_seconds must be positive and finite')
    return dict(ceiling=ceiling, candidates=values, repetitions=repetitions,
                throughput_tokens=throughput_tokens, minimum_rows=minimum_rows,
                memory_fraction=float(memory_fraction),
                max_calibration_seconds=float(max_calibration_seconds))


def _context(value):
    if not isinstance(value, dict) or set(value) != CONTEXT_KEYS:
        raise ValueError('calibration context must contain only the declared identity/geometry fields')
    result = copy.deepcopy(value)
    for name in ('max_input_tokens', 'recipe_max_new_tokens', 'usable_device_memory_bytes'):
        _positive_int(result[name], name)
    for name in CONTEXT_KEYS - {'max_input_tokens', 'recipe_max_new_tokens', 'usable_device_memory_bytes'}:
        if not result[name]:
            raise ValueError('missing calibration identity: ' + name)
    _digest(result)
    return result


def _measurement(value, request, context):
    wanted = {'elapsed_seconds', 'completed_rows', 'generated_tokens', 'peak_reserved_bytes'}
    if not isinstance(value, dict) or set(value) != wanted:
        raise ValueError('probe must return only the four aggregate measurement fields')
    value = copy.deepcopy(value)
    elapsed = value['elapsed_seconds']
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('invalid measured probe duration')
    for name in ('completed_rows', 'generated_tokens', 'peak_reserved_bytes'):
        _positive_int(value[name], name)
    if (value['completed_rows'] != request['total_rows']
            or value['generated_tokens'] != request['total_rows'] * request['new_tokens']):
        raise ValueError('probe did not complete the fixed amount of decoding work')
    value['elapsed_seconds'] = float(elapsed)
    return value


def _choose(measurements, spec, context):
    budget = int(context['usable_device_memory_bytes'] * spec['memory_fraction'])
    eligible = []
    for batch in spec['candidates']:
        rows = [x for x in measurements if x['request']['batch_size'] == batch]
        stress = [x for x in rows if x['request']['kind'] == 'memory']
        speed = [x for x in rows if x['request']['kind'] == 'throughput']
        if (len(stress) != 1 or stress[0]['status'] != 'ok'
                or stress[0]['measurement']['peak_reserved_bytes'] > budget
                or len(speed) != spec['repetitions'] or any(x['status'] != 'ok' for x in speed)):
            continue
        if any(x['measurement']['peak_reserved_bytes'] > budget for x in speed):
            continue
        rate = statistics.median(x['measurement']['generated_tokens'] /
                                 x['measurement']['elapsed_seconds'] for x in speed)
        eligible.append({'batch_size': batch, 'median_tokens_per_second': rate,
                         'peak_reserved_bytes': max(x['measurement']['peak_reserved_bytes'] for x in rows)})
    if not eligible:
        raise RuntimeError('no measured batch satisfies the fixed memory and work requirements')
    # Exact throughput ties resolve to the smaller memory/work grouping.
    winner = max(eligible, key=lambda x: (x['median_tokens_per_second'], -x['batch_size']))
    return winner['batch_size'], eligible


def resolve(requested, *, context, calibration_policy=None, probe=None,
            record=None, check_budget=None, clock=time.monotonic):
    """Return ``(batch_size, receipt)``; ``probe(request)`` does real decoding.

    Auto probes use a common fixed number of rows/tokens. The memory probe must
    decode the full recipe output cap at its maximum admitted input length.
    Callbacks must record physical calls and never include prompt/output text in
    their returned aggregates. A known OOM excludes that batch; other failures
    propagate. ``record`` receives each completed aggregate immediately.
    """
    ctx = _context(context)
    spec = policy(**(calibration_policy or {}))
    identity = dict(requested=requested, context=ctx, policy=spec)
    if requested != 'auto':
        batch = _positive_int(requested, 'requested batch')
        body = dict(schema=SCHEMA, identity=identity, identity_sha256=_digest(identity),
                    mode='explicit', resolved_batch_size=batch, measurements=[], eligible=[],
                    selection='explicit configuration', source_only=True)
        return batch, {**body, 'receipt_sha256': _digest(body)}
    if not callable(probe):
        raise ValueError('auto requires a metered resident-runtime probe callback')
    if spec['throughput_tokens'] > ctx['recipe_max_new_tokens']:
        raise ValueError('throughput probe exceeds the recipe output cap')
    total_rows = max(spec['minimum_rows'], max(spec['candidates']))
    memory_budget = int(ctx['usable_device_memory_bytes'] * spec['memory_fraction'])
    measurements = []
    started = clock()

    def invoke(batch, kind, repeat):
        if check_budget is not None:
            check_budget()
        if clock() - started >= spec['max_calibration_seconds']:
            raise CalibrationBudgetExceeded('generation batch calibration budget exhausted')
        request = dict(batch_size=batch, kind=kind, repeat=repeat,
                       total_rows=batch if kind == 'memory' else total_rows,
                       input_tokens=ctx['max_input_tokens'],
                       new_tokens=ctx['recipe_max_new_tokens'] if kind == 'memory' else spec['throughput_tokens'])
        try:
            value = _measurement(probe(copy.deepcopy(request)), request, ctx)
            row = dict(request=request, status='ok', measurement=value)
        except ProbeOOM:
            row = dict(request=request, status='oom', measurement=None)
        measurements.append(row)
        if record is not None:
            record(copy.deepcopy(row))
        if check_budget is not None:
            check_budget()
        if clock() - started > spec['max_calibration_seconds']:
            raise CalibrationBudgetExceeded('generation batch calibration budget exhausted')
        return row

    for batch in spec['candidates']:
        stress = invoke(batch, 'memory', 0)
        if stress['status'] != 'ok' or stress['measurement']['peak_reserved_bytes'] > memory_budget:
            continue
        for repeat in range(spec['repetitions']):
            result = invoke(batch, 'throughput', repeat)
            if result['status'] != 'ok' or result['measurement']['peak_reserved_bytes'] > memory_budget:
                break
    batch, eligible = _choose(measurements, spec, ctx)
    body = dict(schema=SCHEMA, identity=identity, identity_sha256=_digest(identity),
                mode='measured-auto', resolved_batch_size=batch, measurements=measurements,
                eligible=eligible, selection='maximum median fixed-work decoding throughput',
                source_only=True)
    return batch, {**body, 'receipt_sha256': _digest(body)}


def resume(receipt, *, requested, context, calibration_policy=None):
    """Authenticate and reuse a completed resolution; never probe on resume."""
    value = copy.deepcopy(receipt)
    received = value.pop('receipt_sha256', None)
    if value.get('schema') != SCHEMA or received != _digest(value):
        raise ValueError('measured-batch receipt differs')
    identity = dict(requested=requested, context=_context(context),
                    policy=policy(**(calibration_policy or {})))
    if value.get('identity') != identity or value.get('identity_sha256') != _digest(identity):
        raise ValueError('resume batch policy, source, runtime, scorer or calibration data differs')
    if requested == 'auto':
        batch, eligible = _choose(value['measurements'], identity['policy'], identity['context'])
        if value.get('mode') != 'measured-auto' or value.get('eligible') != eligible:
            raise ValueError('recorded batch measurements do not reproduce the selection')
    else:
        batch = _positive_int(requested, 'requested batch')
        if value.get('mode') != 'explicit' or value.get('measurements') != []:
            raise ValueError('explicit batch receipt differs')
    if value.get('resolved_batch_size') != batch:
        raise ValueError('resolved generation batch changed')
    return batch
