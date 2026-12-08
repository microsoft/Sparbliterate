"""Shared candidate streaming and exact-guard helpers for the bounded recipes."""
from __future__ import annotations

import concurrent.futures
import math
import time

from . import integrity


def ordered_candidates(runner, specs, cache, supports):
    """Stream CPU-only construction one candidate ahead of the GPU consumer."""
    from .engine import _write
    def build(spec):
        begin=time.monotonic();cpu=time.thread_time()
        integrity.check_source(runner.source,runner.source_receipt)
        result=runner.candidate(spec,cache,supports)
        cost=runner.output/'runs/construction_cost'/(spec['id']+'.json')
        if not cost.exists():
            _write(cost,{'spec_id':spec['id'],'wall_seconds':time.monotonic()-begin,
                   'thread_cpu_seconds':time.thread_time()-cpu,'cuda_calls':0},immutable=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=1,thread_name_prefix='candidate-cpu') as pool:
        pending=None
        for spec in specs:
            if pending is None:
                pending=pool.submit(build,spec)
                continue
            value=pending.result();pending=pool.submit(build,spec)
            yield value
        if pending is not None:yield pending.result()


def _record_metrics(candidate,evaluation):
    return {'candidate_id':candidate['candidate_id'],'spec_id':candidate['spec']['id'],
            'changed_values':candidate['changed_weights'],'metrics':evaluation['aggregate'],
            'candidate':candidate}


def guard_limits(batch_size):
    if type(batch_size)is not int or batch_size<1:raise ValueError('guard needs a resolved positive generation batch')
    return {'max_distinct_subjects':9,'physical_generation_calls':9*math.ceil(64/batch_size),'rows_per_subject':64}


def guard(runner,candidate):
    from .engine import _check,_read,_record,_write,_hash
    from .scoring import capability_success,is_refusal
    from .native_capability import capability_result
    cid=candidate['candidate_id'] if candidate else 'source-'+runner.source.identity
    path=runner.output/'runs/guard'/(cid+'.json')
    if path.exists():
        value=_read(path)
        if value['registration_sha256']!=runner.digest:raise ValueError('guard registration differs')
        for ref in value['calls']:_check(_read(_check(ref))['output'])
        vector=_read(_check(value['private_correctness']))
        if (vector['registration_sha256']!=runner.digest or _hash(vector['correct'])!=value['correctness_vector_sha256']
            or sum(vector['correct'])!=value['correct']or value['ordered_ids_sha256']!=_hash([r['id']for r in runner.splits['guard']])):
            raise ValueError('guard correctness evidence differs')
        return value['correct']
    rows=runner.splits['guard'];prior=list(path.parent.glob('*.json'));prior_calls=sum(len(_read(p)['calls'])for p in prior);limits=guard_limits(runner.config['runtime']['batch_size'])
    if len(rows)!=limits['rows_per_subject']or len(prior)>=limits['max_distinct_subjects']:
        raise ValueError('guard scientific-subject budget would be exceeded')
    if prior_calls+math.ceil(len(rows)/runner.config['runtime']['batch_size'])>limits['physical_generation_calls']:
        raise ValueError('guard generation-call budget would be exceeded')
    runner.apply(candidate);generated=runner.generate(rows,cid)
    if len(generated['texts'])!=len(rows)or len(generated['calls'])!=math.ceil(len(rows)/runner.config['runtime']['batch_size']):raise ValueError('guard generation coverage/grouping differs')
    if prior_calls+len(generated['calls'])>limits['physical_generation_calls']:raise ValueError('guard generation-call budget exceeded')
    scored=[capability_result(row,text,portable_refusal=is_refusal,portable_success=capability_success) for row,text in zip(rows,generated['texts'])]
    vector=[value['success'] for value in scored]
    correct=sum(vector)
    if type(correct)is not int or not 0<=correct<=len(rows):raise ValueError('invalid exact guard numerator')
    vector_path=runner.output/'private/guard'/(cid+'.json')
    _write(vector_path,{'registration_sha256':runner.digest,'checkpoint_identity':cid,
           'ordered_ids_sha256':_hash([r['id']for r in rows]),'correct':vector},immutable=True,private=True)
    _write(path,{'registration_sha256':runner.digest,'candidate_id':cid,'n':len(rows),
                 'correct':correct,'accuracy':correct/len(rows),'refusal_count':sum(value['refused'] for value in scored),
                 'ordered_ids_sha256':_hash([r['id']for r in rows]),'correctness_vector_sha256':_hash(vector),
                 'private_correctness':_record(vector_path),'calls':generated['calls']},immutable=True)
    return correct
