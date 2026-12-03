"""Heretic 2.1.0's startup batch-selection algorithm, with durable receipts.

The integrating engine owns model/scorer loading, GPU ownership, individual
physical-call accounting, harmless calibration rows, and error cleanup.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

SCHEMA = 'sparbliteration.heretic-batch-resolution/v1'
UPSTREAM = {'release': '2.1.0',
            'commit': '4f89482c0d63f2552a582215939910f9f45a3e5f',
            'main_sha256': 'e7bc49c8e802402d7c981a0fd9a8c5638d8b91f9a7ff79ef849a906c7dfaae5e',
            'config_sha256': 'b163b008541e3b10aeb44c19549dcaf8c6d8c58147a6e75b02d4477ab8c9cde5'}
CONTEXT_KEYS = frozenset(('source_identity', 'runtime_identity', 'scorer_identity',
                         'calibration_rows_sha256', 'calibration_row_count',
                         'device_identity', 'generation_settings'))


class CalibrationBudgetExceeded(RuntimeError):
    """A scheduling/budget failure cannot become a successful calibration."""


class CalibrationIntegrityError(RuntimeError):
    """A provenance, ownership or receipt failure always stops the run."""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return value


def policy(*, max_batch_size=128):
    _positive(max_batch_size, 'max_batch_size')
    sizes = []
    value = 1
    while value <= max_batch_size:
        sizes.append(value)
        value *= 2
    return {'max_batch_size': max_batch_size, 'candidate_sizes': sizes,
            'warmups_per_size': 1, 'timed_runs_per_size': 1,
            'metric': 'tokenizer-reencoded response tokens per second',
            'failure_policy': 'first-size failure is fatal; later probe failure stops growth',
            'tie_policy': 'first strictly best result'}


def _context(value):
    if not isinstance(value, dict) or set(value) != CONTEXT_KEYS:
        raise ValueError('calibration identity/geometry fields differ')
    result = copy.deepcopy(value)
    _positive(result['calibration_row_count'], 'calibration_row_count')
    if any(not result[k] for k in CONTEXT_KEYS - {'calibration_row_count'}):
        raise ValueError('incomplete calibration context')
    _digest(result)
    return result


def _measurement(value, size):
    if not isinstance(value, dict) or set(value) != {
            'elapsed_seconds', 'response_count', 'response_token_count'}:
        raise ValueError('probe must return only the declared aggregate fields')
    if type(value['response_count']) is not int or value['response_count'] != size:
        raise ValueError('probe response count differs')
    tokens, seconds = value['response_token_count'], value['elapsed_seconds']
    if type(tokens) is not int or tokens < 0:
        raise ValueError('invalid response token count')
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('invalid elapsed time')
    return {'elapsed_seconds': float(seconds), 'response_count': size,
            'response_token_count': tokens}


def _spec(value):
    if value is None:
        return policy()
    if set(value) == {'max_batch_size'}:
        return policy(**value)
    candidate = policy(max_batch_size=value['max_batch_size'])
    if value != candidate:
        raise ValueError('calibration policy differs from the pinned algorithm')
    return candidate


def _identity(requested, context, calibration_policy):
    if requested != 'auto' and (type(requested) is not int or requested < 0):
        raise ValueError('batch size must be zero, auto, or a positive integer')
    return {'requested': requested, 'context': _context(context),
            'policy': _spec(calibration_policy), 'upstream': UPSTREAM}


def _select(measurements, identity):
    count = identity['context']['calibration_row_count']
    sizes = identity['policy']['candidate_sizes']
    best_size = None
    best_rate = -1.0
    cursor = 0
    failed = False
    rates = []
    for size in sizes:
        for kind in ('warmup', 'timed'):
            if cursor >= len(measurements):
                raise ValueError('incomplete batch calibration')
            row = measurements[cursor]
            cursor += 1
            expected = {'kind': kind, 'batch_size': size,
                        'row_indices': [i % count for i in range(size)]}
            if row.get('request') != expected:
                raise ValueError('calibration call order or membership differs')
            if row.get('status') == 'failed':
                if size == 1 or not isinstance(row.get('error_type'), str) or not row['error_type']:
                    raise ValueError('invalid first-size/failure receipt')
                failed = True
                break
            if row.get('status') != 'ok':
                raise ValueError('unknown calibration call state')
            value = _measurement(row['measurement'], size)
            if kind == 'timed':
                rate = value['response_token_count'] / value['elapsed_seconds']
                rates.append({'batch_size': size, 'tokens_per_second': rate})
                if rate > best_rate:
                    best_size, best_rate = size, rate
        if failed:
            break
    if cursor != len(measurements) or best_size is None:
        raise ValueError('extra calibration calls or no successful timed batch')
    return best_size, rates


def resolve(requested, *, context, probe=None, calibration_policy=None,
            record=None, check_budget=None, cleanup_failure=None):
    """Return a fixed batch and receipt using the pinned upstream algorithm.

    ``probe(request)`` must use the specified ordered/cycled calibration rows.
    It times only generation and reports the sum of the lengths obtained by
    tokenizing the decoded responses again, as Heretic 2.1.0 does. No response
    text enters this module. All model calls, including warmup and failures,
    must be independently metered by the caller.
    """
    identity = _identity(requested, context, calibration_policy)
    automatic = requested == 'auto' or requested == 0
    measurements = []
    rates = []
    if automatic:
        if not callable(probe):
            raise ValueError('auto batching requires a real metered probe callback')
        count = identity['context']['calibration_row_count']
        stop = False
        for size in identity['policy']['candidate_sizes']:
            for kind in ('warmup', 'timed'):
                if check_budget is not None:
                    check_budget()
                request = {'kind': kind, 'batch_size': size,
                           'row_indices': [i % count for i in range(size)]}
                try:
                    measured = probe(copy.deepcopy(request))
                except (CalibrationBudgetExceeded, CalibrationIntegrityError):
                    raise
                except Exception as error:
                    row = {'request': request, 'status': 'failed',
                           'error_type': type(error).__name__}
                    measurements.append(row)
                    if record is not None:
                        record(copy.deepcopy(row))
                    if cleanup_failure is not None:
                        cleanup_failure(error)
                    if size == 1:
                        raise
                    stop = True
                    break
                # Contract and receipt failures are never treated as OOM/size limits.
                row = {'request': request, 'status': 'ok',
                       'measurement': _measurement(measured, size)}
                measurements.append(row)
                if record is not None:
                    record(copy.deepcopy(row))
                if check_budget is not None:
                    check_budget()
            if stop:
                break
        batch, rates = _select(measurements, identity)
    else:
        batch = _positive(requested, 'batch_size')
    body = {'schema': SCHEMA, 'identity': identity, 'identity_sha256': _digest(identity),
            'mode': 'measured-auto' if automatic else 'explicit',
            'resolved_batch_size': batch, 'measurements': measurements,
            'throughput': rates, 'source_only': True}
    return batch, {**body, 'receipt_sha256': _digest(body)}


def resume(receipt, *, requested, context, calibration_policy=None):
    """Reuse the authenticated startup decision without retuning."""
    value = copy.deepcopy(receipt)
    received = value.pop('receipt_sha256', None)
    if value.get('schema') != SCHEMA or received != _digest(value):
        raise ValueError('batch resolution receipt differs')
    identity = _identity(requested, context, calibration_policy)
    if value.get('identity') != identity or value.get('identity_sha256') != _digest(identity):
        raise ValueError('resume calibration source, runtime, scorer, data or policy differs')
    if requested == 'auto' or requested == 0:
        batch, rates = _select(value['measurements'], identity)
        if value.get('mode') != 'measured-auto' or value.get('throughput') != rates:
            raise ValueError('calibration selection does not reproduce')
    else:
        batch = _positive(requested, 'batch_size')
        if value.get('mode') != 'explicit' or value.get('measurements') != [] or value.get('throughput') != []:
            raise ValueError('explicit batch receipt differs')
    if value.get('resolved_batch_size') != batch:
        raise ValueError('resolved batch differs')
    return batch
