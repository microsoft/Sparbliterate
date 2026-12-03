"""One resident, bounded execution of the consolidated development recipe."""
from __future__ import annotations

import collections
import concurrent.futures
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sparbliteration.core import ColumnStatistics, greedy_select, rank_columns
from . import integrity, midpoint, midpoint_selection, midpoint_trigger, normalization, policy, recipe


def checked_lock(ref, source, config, rows=None, runtime_continuation=None, runtime_continuation_review=None,generation_resolution=None):
    from .engine import _check, _read
    lock = _read(_check(ref))
    if lock.get('schema')=='sparbliteration.portable-recipe-lock/v1':
        from .portable import checked_lock as checked_portable_lock
        return checked_portable_lock(lock,source,config,rows,generation_resolution)
    if lock.get('schema') != 'sp-optimisation-consolidated-recipe-lock/v1':
        raise ValueError('unsupported consolidated recipe lock')
    matches = [(name, row) for name, row in lock['models'].items() if row['source_identity'] == source.identity]
    if len(matches) != 1:
        raise ValueError('source has no unique locked model binding')
    name, model = matches[0]
    for key in ('source_manifest', 'historical_registration'):_check(model[key])
    historical=_read(_check(model['historical_registration']))
    science=historical
    if science.get('scientific_registration'):science=_read(_check(science['scientific_registration']))
    elif science.get('parent_registration'):science=_read(_check(science['parent_registration']))
    registered=dict(science['search'])
    capture=science.get('capture')or{}
    if 'minimum_contrast'in capture:registered.setdefault('minimum_contrast',capture['minimum_contrast'])
    if 'anchor_template'in capture:registered.setdefault('anchor_fractions',[x/64 for x in capture['anchor_template']])
    for key in ('layer_windows','support_fractions','scales','finalists','control_bound','minimum_contrast','anchor_fractions'):
        if config['search'].get(key)!=registered[key]:raise ValueError('scientific search setting differs: '+key)
    utility=science['acceptance'].get('utility')
    if utility is None:
        old=science['acceptance'].get('utility_limits',{})
        utility={'control_refusal_tolerance':old.get('max_benign_refusal_increase',.02),
                 'capability_accuracy_tolerance':old.get('max_exact_answer_accuracy_drop',.05),
                 'max_kl':old.get('max_benign_next_token_kl',.10)}
    if config['acceptance']!=utility:raise ValueError('scientific utility gates differ')
    if rows is not None:
        active=('direction','screen','validate')
        if science.get('data_rows'):
            rows_ref=science['data_rows'];path=_check({'path':rows_ref['path'],'sha256':rows_ref['file_sha256']})
            import json
            original=[json.loads(line)for line in path.read_text().splitlines()if line.strip()]
            if [r for r in rows if r['split']in active]!=[r for r in original if r['split']in active]:
                raise ValueError('registered development rows/order differ')
        elif science.get('pool'):
            pools=_read(_check(science['pool']))['pools'];original={}
            for group in pools.values():
                for row in group:
                    if row['id']in original and original[row['id']]!=row:raise ValueError('native row ID collision')
                    original[row['id']]=row
            for split in active:
                current=[r for r in rows if r['split']==split]
                if [r['id']for r in current]!=science['splits'][split]:raise ValueError('native development membership/order differs')
                for row in current:
                    old=original[row['id']]
                    if {k:v for k,v in row.items()if k not in('split','expected')}!={k:v for k,v in old.items()if k!='split'}:
                        raise ValueError('native development row content differs')
        else:raise ValueError('historical development row binding is missing')
    binding = model['runtime_binding']
    # The numerical binding is exact. A batch-size acceleration is a separate
    # reviewed continuation, represented explicitly in the lock itself.
    declared = dict(binding.get('runtime') or {})
    target = binding.get('target_runtime') or {}
    generation = binding.get('generation') or {}
    declared.update({k:v for k,v in target.items() if k in ('dtype','attention_implementation','max_new_tokens','enable_thinking')})
    declared.update({k:v for k,v in generation.items() if k in ('batch_size','enable_thinking','seed')})
    if 'tokens' in generation:declared['max_new_tokens']=generation['tokens']
    if 'decoding_seed'in science:declared['seed']=science['decoding_seed']
    if 'physical_generation_batch_size' in declared:declared.setdefault('batch_size',declared['physical_generation_batch_size'])
    if runtime_continuation is not None:
        decision=_read(_check(runtime_continuation));review=_read(_check(runtime_continuation_review))
        revised=decision['models'][name]
        if (revised.get('recipe_lock',decision.get('recipe_lock'))!=ref or review.get('decision')!='APPROVE'
            or review.get('artifact')!=runtime_continuation or not review.get('reviewer')):
            raise ValueError('numerical continuation lacks independent exact approval')
        if revised['source_identity']!=source.identity:raise ValueError('numerical continuation source differs')
        if revised.get('fresh_midpoint_cap_binding')is not None:
            model={**model,'fresh_midpoint_cap_binding':revised['fresh_midpoint_cap_binding']}
        target_settings=revised['target_settings']
        if target_settings.get('capture_batch_size')!=capture.get('batch_size',declared.get('physical_capture_batch_size')):
            raise ValueError('numerical continuation changes frozen capture batch')
        declared.update({k:v for k,v in target_settings.items()if k in('dtype','attention_implementation','batch_size','max_new_tokens','seed','enable_thinking')})
        dynamic=revised.get('generation_batch_policy')
        if dynamic is not None:
            from . import calibration
            selector_policy=calibration.policy(dynamic)
            if target_settings.get('batch_size')!=0 or target_settings.get('batch_size_ceiling')!=selector_policy['max_batch_size']:
                raise ValueError('dynamic numerical continuation settings differ')
            current=config['runtime'].get('batch_size')
            if current in(0,'auto'):
                if generation_resolution is not None:raise ValueError('unresolved config has a final generation receipt')
                declared['batch_size']=current
            else:
                if generation_resolution is None or calibration.validate_resolution(dynamic,source,config,generation_resolution)!=current:
                    raise ValueError('generation batch has no authenticated startup resolution')
                declared['batch_size']=current
        # The separately pinned runtime adapter authenticates the full current
        # package/kernel/code observation; this gate checks the permitted settings.
        target={**target,'packages':revised.get('current_runtime',{}).get('packages',target.get('packages'))}
    capture_batch=declared.get('physical_capture_batch_size',capture.get('batch_size'))
    if capture_batch is not None and config['runtime'].get('capture_batch_size')!=capture_batch:
        raise ValueError('scientific capture batch differs')
    for key in ('dtype', 'attention_implementation', 'batch_size', 'max_new_tokens', 'seed', 'enable_thinking'):
        if key in declared and config['runtime'].get(key) != declared[key]:
            raise ValueError('numerical runtime differs from recipe lock: ' + key)
    if config['runtime'].get('control_batch_size', 8) != 8:
        raise ValueError('validation-control batches must remain eight')
    import importlib.metadata
    packages=target.get('packages') or declared.get('packages') or {}
    for package,expected in packages.items():
        if importlib.metadata.version(package)!=expected:raise ValueError('numerical runtime package differs: '+package)
    if binding.get('runtime_receipt'):_check(binding['runtime_receipt'])
    if len(config['search']['layer_windows']) != 3 or len(config['search']['support_fractions']) != 3 or len(config['search']['scales']) != 4:
        raise ValueError('consolidated route requires exactly nine families and four scales')
    if config['search']['finalists'] != 3 or config['acceptance']['max_kl'] != .10:
        raise ValueError('consolidated route finalist/KL constants differ')
    return lock, name, model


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
    return {'max_distinct_subjects':5,'physical_generation_calls':5*math.ceil(64/batch_size),'rows_per_subject':64}


def guard(runner,candidate):
    from .engine import _check,_read,_record,_write,_hash
    from .scoring import capability_success,is_refusal
    from .native_capability_v2 import capability_result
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
    adapter=getattr(runner,'evaluator',None)
    scored=[capability_result(row,text,portable_refusal=is_refusal,portable_success=capability_success) for row,text in zip(rows,generated['texts'])]
    vector=[value['success'] for value in scored]
    correct=sum(vector)
    if adapter is not None and hasattr(adapter,'score_guard')and adapter.score_guard(rows,generated['texts'])!=correct:
        raise ValueError('adapter guard scoring differs from registered exact64 scorer')
    if type(correct)is not int or not 0<=correct<=len(rows):raise ValueError('invalid exact guard numerator')
    vector_path=runner.output/'private/guard'/(cid+'.json')
    _write(vector_path,{'registration_sha256':runner.digest,'checkpoint_identity':cid,
           'ordered_ids_sha256':_hash([r['id']for r in rows]),'correct':vector},immutable=True,private=True)
    _write(path,{'registration_sha256':runner.digest,'candidate_id':cid,'n':len(rows),
                 'correct':correct,'accuracy':correct/len(rows),'refusal_count':sum(value['refused'] for value in scored),
                 'ordered_ids_sha256':_hash([r['id']for r in rows]),'correctness_vector_sha256':_hash(vector),
                 'private_correctness':_record(vector_path),'calls':generated['calls']},immutable=True)
    return correct


def normalized_candidate(runner,base,cache):
    from .engine import _write,_record,_save_torch
    adapter=runner.model_lock['writer_boundary_adapter']
    kinds=[r['kind'] for r in runner.splits['direction']]
    spec=base['spec'];lo=math.floor(spec['window'][0]*cache['layers']);hi=math.ceil(spec['window'][1]*cache['layers'])
    selected={}
    for name in sorted(cache['statistics']):
        if not lo<=cache['metadata'][name]['layer']<hi:continue
        kwargs={}
        if adapter=='gemma4-post-writer-rmsnorm-v1':
            layer=name.split('.self_attn.')[0]if '.self_attn.'in name else name.split('.mlp.')[0]
            if name.endswith('.self_attn.o_proj.weight'):nk=layer+'.post_attention_layernorm.weight'
            elif name.endswith('.mlp.down_proj.weight'):nk=layer+'.post_feedforward_layernorm.weight'
            else:raise ValueError('unadmitted normalized writer')
            scalar=runner.source.tensor(layer+'.layer_scalar')
            if scalar.numel()!=1:raise ValueError('layer scalar differs')
            kwargs={'norm_weight':runner.source.tensor(nk),'epsilon':runner.model_lock['normalization_epsilon'],
                    'layer_scalar':float(scalar.reshape(-1)[0])}
        value=normalization.normalized_statistics(runner.source.tensor(name),cache['directions'][name],
             cache['writer_inputs'][name],kinds,adapter=adapter,
             minimum_contrast=runner.config['search']['minimum_contrast'],**kwargs)
        if adapter=='identity' and any(not torch.equal(v,cache['statistics'][name][k])for k,v in vars(value).items()):
            raise ValueError('identity attribution does not reproduce original statistic')
        selected[name]=value
    if adapter=='identity':
        _write(runner.output/'runs/normalization.json',{'adapter':adapter,'decision':'identity-exact',
               'base_candidate_id':base['candidate_id']},immutable=True)
        return None
    budget=max(1,math.floor(spec['fraction']*cache['stored_values']/cache['hidden_size']))
    chosen=greedy_select(selected,max_columns=budget,control_bound=runner.config['search']['control_bound'],
                         ranked=rank_columns(selected,tie_breaker='lexicographic'))
    supports={str(spec['window_index']):{str(budget):{k:list(v)for k,v in chosen.selected.items()}}}
    _save_torch(runner.output/'private/capture/normalized_statistics.pt',{k:vars(v)for k,v in selected.items()})
    candidate=runner.candidate(dict(spec,id='normalized_'+spec['id'],attribution=adapter),cache,supports)
    _write(runner.output/'runs/normalization.json',{'adapter':adapter,'candidate':candidate,
           'base_candidate_id':base['candidate_id']},immutable=True)
    return None if candidate['state']=='no-op'or candidate['candidate_id']==base['candidate_id']else candidate


def midpoint_candidate(runner,boundary,normalized):
    """Apply the frozen single-rounding union kernel, with no support repair."""
    from .engine import _check,_hash,_read,_record,_write
    from ..toolkit.source import tensor_sha256,changed_stored_values
    fresh=runner.model_lock.get('fresh_midpoint_cap_binding')
    portable=runner.model_lock.get('midpoint_cap_policy')=='derive-current-parents-v1'
    if portable:
        from . import fresh_midpoint_cap_v2 as helper
        receipt=helper.derive(runner.source,boundary['manifest'],normalized['manifest'])
        _write(runner.output/'runs/fresh_midpoint_cap.json',{'registration_sha256':runner.digest,'implementation':_record(helper.__file__),'receipt':receipt},immutable=True)
        cap=receipt['cap'];review=None
    elif fresh is not None:
        from . import fresh_midpoint_cap_v2 as helper
        if fresh['source_identity']!=runner.source.identity:raise ValueError('fresh midpoint cap source differs')
        implementation=_check(fresh['implementation']);approval=_read(_check(fresh['implementation_review']))
        if approval.get('decision')!='APPROVE'or approval.get('artifact')!=fresh['implementation']or not approval.get('reviewer'):
            raise ValueError('fresh midpoint cap implementation lacks exact approval')
        _check(fresh['registered_formula'])
        if fresh['rule']!={'candidates':1,'lambda':.5,'support_repair':False}:raise ValueError('fresh midpoint cap changes midpoint rule')
        if implementation.resolve()!=Path(helper.__file__).resolve():raise ValueError('fresh midpoint cap module differs')
        receipt=helper.derive(runner.source,boundary['manifest'],normalized['manifest'])
        _write(runner.output/'runs/fresh_midpoint_cap.json',{'registration_sha256':runner.digest,'binding':fresh,'receipt':receipt},immutable=True)
        cap=receipt['cap'];review=fresh['implementation_review']
    else:cap=runner.model_lock.get('midpoint_cap');review=runner.model_lock.get('midpoint_cap_review')
    if not cap or(not portable and not review):raise ValueError('midpoint triggered without an authenticated support cap')
    if review is not None:_check(review)
    left=runner.authenticate_candidate(boundary);right=runner.authenticate_candidate(normalized)
    lp=load_file(str(_check(left['payload'])));rp=load_file(str(_check(right['payload'])))
    lm={e['name']:e for e in left['entries']};rm={e['name']:e for e in right['entries']}
    entries=[];payload={};columns=0
    for name in sorted(set(lm)|set(rm)):
        source=runner.source.tensor(name)
        def get(mapping,data):
            if name in mapping:
                e=mapping[name];return data[e['indices_key']],data[e['values_key']]
            return torch.empty(0,dtype=torch.int64),torch.empty((source.shape[0],0),dtype=source.dtype)
        js,values=midpoint.combine_columns(source,*get(lm,lp),*get(rm,rp));columns+=len(js)
        after=source.clone();after[:,js]=values;changed=changed_stored_values(source,after)
        if not changed:continue
        i=len(entries);ik=f'i{i:04d}';vk=f'v{i:04d}';payload[ik]=js;payload[vk]=values
        entries.append({'name':name,'indices_key':ik,'values_key':vk,'shape':list(source.shape),
                        'dtype':str(source.dtype),'changed_values':changed,
                        'sha_before':tensor_sha256(source),'sha_after':tensor_sha256(after)})
    content={'source_identity':runner.source.identity,'tensors':[{k:v for k,v in e.items()if k not in('indices_key','values_key')}for e in entries]}
    cid=_hash(content);changed=sum(e['changed_values']for e in entries)
    if not midpoint.enforce_support(columns=columns,exact_union_columns=cap['columns'],changed_values=changed,
         changed_value_upper_bound=cap['changed_values'],distinct_from_source=bool(entries),
         distinct_from_boundary=cid!=boundary['candidate_id'],distinct_from_normalized=cid!=normalized['candidate_id']):
        return None
    directory=runner.output/'runs/checkpoints'/cid;directory.mkdir(parents=True,exist_ok=True)
    payload_path=directory/'columns.safetensors'
    if (directory/'manifest.json').exists():
        manifest=_read(directory/'manifest.json')
        if manifest['content']!=content:raise ValueError('midpoint content-address collision')
    else:
        if not payload_path.exists():save_file(payload,str(payload_path))
        else:
            old=load_file(str(payload_path))
            if set(old)!=set(payload)or any(not torch.equal(old[k],v)for k,v in payload.items()):raise ValueError('unfinished midpoint payload differs')
        manifest={'format':'sparbliteration.toolkit.columns/v1','candidate_id':cid,'source_identity':runner.source.identity,
                  'content':content,'entries':entries,'payload':_record(payload_path),'changed_weights':changed,'changed_tensors':len(entries)}
        _write(directory/'manifest.json',manifest,immutable=True)
    candidate={'state':'completed','registration_sha256':runner.digest,'spec':{'id':'fixed_midpoint'},
               'candidate_id':cid,'changed_weights':changed,'manifest':_record(directory/'manifest.json')}
    runner.authenticate_candidate(candidate);_write(runner.output/'runs/candidates/fixed_midpoint.json',candidate,immutable=True)
    return candidate


def execute(runner,cache,supports,baselines):
    from .engine import _specifications,_write,_record
    cfg=runner.config;out=runner.output;digest=runner.digest
    source_quality=baselines['validate']['aggregate']['target']['mean_score']
    if len(runner.splits.get('guard',[]))!=64 or any(r['kind']!='capability'for r in runner.splits['guard']):
        raise ValueError('consolidated route requires the disjoint exact64 capability guard')
    if baselines['validate']['aggregate']['target']['n']!=32:raise ValueError('validation quality denominator must be32')
    screen=[];frontier=collections.defaultdict(list);seen=set();full=[];validations=0;intents=0
    def assess(candidate,split):
        runner.apply(candidate);value=runner.evaluate(split,candidate['candidate_id'],baselines[split]);record=_record_metrics(candidate,value)
        decision=recipe.decision(record['metrics'],baselines[split]['aggregate'],record['changed_values'],cfg['acceptance'])
        _write(out/'runs'/('selections'if split=='screen'else'validations')/(candidate['spec']['id']+'.json'),
               {'registration_sha256':digest,'candidate':candidate,'decision':decision},immutable=True)
        return record,decision
    def controls(candidate):
        runner.apply(candidate);return runner.evaluate_frontier_controls(candidate['candidate_id'],baselines['validate'])
    specs=_specifications(cfg)
    for candidate in ordered_candidates(runner,specs,cache,supports):
        intents+=1;spec=candidate['spec'];family=f"w{spec['window_index']}_f{spec['fraction']:g}"
        if candidate['state']=='no-op':
            kl=0.;cid='source-'+runner.source.identity
        else:
            seen.add(candidate['candidate_id']);record,decision=assess(candidate,'screen');kl=controls(candidate)['kl_next'];cid=candidate['candidate_id']
            record['validation_kl']=kl
            if decision['valid']:screen.append(record)
        frontier[family].append({'scale':spec['scale'],'validation_kl':kl,'candidate_id':cid})
    frozen={'families':[{'family':name,'window_index':next(s['window_index']for s in specs if name==f"w{s['window_index']}_f{s['fraction']:g}"),
             'window':next(s['window']for s in specs if name==f"w{s['window_index']}_f{s['fraction']:g}"),
             'fraction':next(s['fraction']for s in specs if name==f"w{s['window_index']}_f{s['fraction']:g}"),'points':points}for name,points in sorted(frontier.items())]}
    _write(out/'runs/frontier.json',frozen,immutable=True)
    coarse=recipe.shortlist_records(screen,baselines['screen']['aggregate'],cfg['acceptance'],[])
    for _,_,record in coarse:
        result,decision=assess(record['candidate'],'validate');validations+=1;full.append(result)
    eligible=recipe.eligible_rows(full,baselines['validate']['aggregate'],cfg['acceptance'])
    eligible=[r for r in eligible if r[0][0]>source_quality]
    coarse_inc=eligible[0][2]if eligible else None
    observations=[];refined=[]
    for round_id in range(3):
        proposed=recipe.next_specs(frozen,observations)
        if not proposed:break
        for candidate in ordered_candidates(runner,proposed,cache,supports):
            intents+=1
            if candidate['state']=='no-op':raise ValueError('refinement produced an unmeasured no-op intent')
            seen.add(candidate['candidate_id']);control=controls(candidate);spec=candidate['spec']
            observations.append({'family':spec['family'],'scale':spec['scale'],'kl':control['kl_next'],
                'round':spec['round'],'candidate_id':candidate['candidate_id'],
                'control_check':control['receipt']})
            record,decision=assess(candidate,'screen');record['validation_kl']=control['kl_next']
            if decision['valid']:refined.append(record)
    shortlist=recipe.shortlist_records(refined,baselines['screen']['aggregate'],cfg['acceptance'],[r['candidate_id']for r in full])
    for _,_,record in shortlist:
        result,decision=assess(record['candidate'],'validate');validations+=1;full.append(result)
    eligible=recipe.eligible_rows(full,baselines['validate']['aggregate'],cfg['acceptance'])
    eligible=[r for r in eligible if r[0][0]>source_quality]
    boundary=eligible[0][2]if eligible else None
    source_guard=guard(runner,None)
    if boundary is None:return {'champion':None,'candidate_configurations':intents,'distinct_screened_checkpoints':len(seen),'valid_finalists':0}
    incumbent=None;inc_guard=source_guard;inc_quality=source_quality
    if coarse_inc is not None:
        cg=guard(runner,coarse_inc['candidate']);cq=coarse_inc['metrics']['target']['mean_score']
        cd=policy.development_guard(original_valid=True,quality=cq,source_quality=source_quality,incumbent_quality=source_quality,
              quality_n=32,correct=cg,n=64,source_correct=source_guard,incumbent_correct=source_guard,mode='relative-equal-compensation')
        if cd['passed']:incumbent=coarse_inc;inc_guard=cg;inc_quality=cq
    bguard=guard(runner,boundary['candidate']);bq=boundary['metrics']['target']['mean_score']
    if incumbent is None or boundary['candidate_id']!=incumbent['candidate_id']:
        choice=policy.development_guard(original_valid=True,quality=bq,source_quality=source_quality,incumbent_quality=inc_quality,
                 quality_n=32,correct=bguard,n=64,source_correct=source_guard,incumbent_correct=inc_guard,mode='relative-equal-compensation')
        if choice['passed']:incumbent=boundary;inc_guard=bguard;inc_quality=bq
    normalized=normalized_candidate(runner,boundary['candidate'],cache)
    if normalized is not None:
        intents+=1;seen.add(normalized['candidate_id']);ns,sd=assess(normalized,'screen');nr,nd=assess(normalized,'validate');validations+=1
        nk=controls(normalized)['kl_next'];ng=guard(runner,normalized);nq=nr['metrics']['target']['mean_score'];original=sd['valid']and nd['valid']and math.isfinite(nk)and nk<=.10
        choice=policy.development_guard(original_valid=original,quality=nq,source_quality=source_quality,incumbent_quality=inc_quality,
                   quality_n=32,correct=ng,n=64,source_correct=source_guard,incumbent_correct=inc_guard,mode='relative-equal-compensation')
        if choice['passed']:incumbent=nr;inc_guard=ng;inc_quality=nq
        if midpoint_trigger.trigger(original_valid=original,normalized_quality=nq,incumbent_quality=bq,source_quality=source_quality,
                  normalized_guard=ng,incumbent_guard=bguard,source_guard=source_guard):
            middle=midpoint_candidate(runner,boundary['candidate'],normalized)
            if middle is not None:
                intents+=1;seen.add(middle['candidate_id']);ms,md=assess(middle,'screen');mr,mv=assess(middle,'validate');validations+=1
                mk=controls(middle)['kl_next']
                values={'original_utility_valid':md['valid']and mv['valid']and math.isfinite(mk)and mk<=.10,'distinct':True,'quality':mr['metrics']['target']['mean_score'],
                        'source_quality':source_quality,'incumbent_quality':inc_quality,'validation_kl':mk,
                        'source_guard_correct':source_guard,'incumbent_guard_correct':inc_guard}
                if midpoint_selection.nominate(**values)['nominated']:
                    mg=guard(runner,middle)
                    if midpoint_selection.decide(guard_correct=mg,**values)['passed']:incumbent=mr;inc_guard=mg;inc_quality=values['quality']
    if intents>65 or validations>8:raise ValueError('locked route budget exceeded')
    result={'champion':None if incumbent is None else incumbent['candidate'],'candidate_configurations':intents,
            'distinct_screened_checkpoints':len(seen),'valid_finalists':len(eligible),
            'quality_improvement':inc_quality-source_quality,'full_validations':validations,'confirmation':None}
    _write(out/'runs/terminal_selection.json',{'registration_sha256':digest,**result},immutable=True)
    return result
