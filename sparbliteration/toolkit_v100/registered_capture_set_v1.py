"""Registered source-bound capture sets through the public physical-call engine."""
from __future__ import annotations
import copy,fcntl,json,math,os,re,uuid
from pathlib import Path
import torch
from . import runtime_autotune_v1 as auto,runtime_numerics_v1 as numerics,runtime_phases_v1 as phases,capture_groups_v1 as capture,integrity
from .source import sha256_file,tensor_sha256
from .registered_capture_probe_v1 import _read_rows,_state,_buffers,_rng,_compare
from .capture_reduction_v1 import reduce_capture

SCHEMA='sparbliteration.registered-capture-set/v1'
LOCK_SCHEMA='sparbliteration.capture-set-lock/v1'
PLAN_SCHEMA='sparbliteration.capture-set-plan/v1'
EXECUTION_SCHEMA='sparbliteration.capture-set-execution/v1'

def _layouts(bound):
    policy=bound['layout_policy'];auto.need(policy.get('schema')=='sparbliteration.capture-set-layout-policy/v1'and policy['baseline_shape']==[8,28]and policy['rule']=='qwen35-capture-contiguous-width-v1'and policy['logical_device']=='cuda:0','capture-set layout policy differs')
    trace=auto.read(policy['baseline_trace']);events=[auto.read(r)for r in trace['events']]
    auto.need([r['trace']for r in events if r['kind']=='kernel-completed']==trace['trace']and all(trace['restoration'][k]is True for k in('memory_restored','methods_restored','environment_restored')),'capture-set baseline trace authentication differs')
    entries=trace['trace'];auto.need(len(entries)==384 and all(x['kind']=='multi'for x in entries),'capture-set baseline trace census differs');base={}
    for item in entries:
        kernel=item['kernel'];value=item['tensor_layouts'];auto.need(kernel not in base or base[kernel]==value,'capture-set baseline kernel has multiple layouts');base[kernel]=value
    auto.need(len(base)==7,'capture-set baseline kernel census differs')
    for kernel,args in base.items():
        for name,value in args.items():
            auto.need(value['device']=='cuda:0'and value['contiguous']is True and value['storage_offset']==0 and value['pointer_alignment_mod256']==0 and value['requires_grad']==(kernel=='layer_norm_gated_fwd_kernel'and name=='w'),'capture-set baseline tensor layout differs')
    result={}
    for group in bound['groups']:
        width=group['shape'][1];template=copy.deepcopy(base)
        for args in template.values():
            for value in args.values():
                shape=[8*width*48 if x==10752 else width if x==28 else x for x in value['shape']];stride=[];size=1
                for dim in reversed(shape):stride.append(size);size*=dim
                value['shape']=shape;value['stride']=list(reversed(stride))
        auto.need(set(template)==set(group['expected_cache_keys']),'capture-set group layout kernels differ');result[group['index']]=template
    return result

def _encodings(source,config,direction,groups):
    from transformers import AutoTokenizer
    from types import SimpleNamespace
    from .engine import _encode
    tokenizer=AutoTokenizer.from_pretrained(str(source.path),local_files_only=True,trust_remote_code=False,padding_side='left')
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    cpu=SimpleNamespace(tokenizer=tokenizer,device='cpu');lookup={r['id']:r for r in direction}
    for group in groups:
        encoded=_encode(cpu,[lookup[rid]for rid in group['ordered_ids']],config['runtime']['enable_thinking']);actual={'shape':list(encoded['input_ids'].shape),'encoded_input_sha256':tensor_sha256(encoded['input_ids']),'attention_mask_sha256':tensor_sha256(encoded['attention_mask'])}
        auto.need(actual=={k:group[k]for k in actual},'capture-set complete input encoding differs')

def validate(binding_ref,source,config,rows):
    from .data import profile_binding,validate_rows,exclusion_hashes
    bound=auto.read(binding_ref);auto.need(bound.get('schema')==SCHEMA and bound['source_identity']==source.identity,'capture-set source differs')
    auto.need(_read_rows(auto.ref(config['data']['path']))==rows,'capture-set configured development data differs')
    direction=[r for r in rows if r['split']=='direction'];original=[r for r in _read_rows(bound['development_data'])if r['split']=='direction']
    auto.need(direction==original,'capture-set original and configured direction data differ')
    validate_rows(rows,exclusion_hashes(config['data'].get('exclude_hashes_path')),config=config,source_identity=source.identity)
    auto.need(bound['development_profile']==profile_binding(config,rows,source.identity)['contract'],'capture-set development profile differs')
    auto.need(bound['numerical_runtime_settings']==config['runtime'],'capture-set numerical settings differ')
    profile=auto.binding(source,config['runtime']);auto.need(profile is not None and bound['autotune_binding']==profile['binding'],'capture-set autotune binding differs')
    auto.need(profile['value']['phase_policies']=={'capture':bound['capture_policy'],'control_logp':None,'generation':None},'capture-set phase policy differs')
    policy=auto.seed_value(profile['value']['policies'][bound['capture_policy']])
    keys=bound['comparison_keys'];auto.need(isinstance(keys,list)and len(keys)==144 and len(set(keys))==len(keys),'capture-set comparison keys differ')
    auto.check(bound['expected_statistics']);groups=bound['groups']
    auto.need(bound['expected_reduction']=={'concatenate_in_registered_direction_order':True,'contrast_block_rows':32,'control_statistics_rows':64,'directions':128,'metadata_equal':True,'statistics_tensors':896,'target_control_mean_rows':96},'capture-set reduction policy differs')
    auto.need(bound['maximum_scientific_calls']==24 and bound['maximum_startup_calls']==0 and bound['maximum_resident_source_loads']==1 and bound['imported_complete_calls']==[] and bound['stop_on_group_mismatch']is True,'capture-set physical limits differ')
    auto.need(len(groups)==24 and len(direction)==192 and config['runtime']['capture_batch_size']==8 and [rid for g in groups for rid in g['ordered_ids']]==[r['id']for r in direction],'capture-set complete group order differs')
    for index,g in enumerate(groups):
        auto.need(g['index']==index and len(g['ordered_ids'])==8 and g['shape'][0]==8 and type(g['shape'][1])is int and g['shape'][1]>0 and all(isinstance(g[k],str)and len(g[k])==64 for k in('encoded_input_sha256','attention_mask_sha256')),'capture-set group geometry differs')
        auto.check(g['expected_raw']);expected=g['expected_cache_keys'];auto.need(len(expected)==7 and g['expected_multi_config_trace_entries']==384,'capture-set expected trace census differs')
        for kernel,entry in expected.items():
            actual=policy['files'].get(entry['relative_path']);auto.need(actual is not None and set(entry)=={'relative_path','tuning_key','selected_config'} and actual['tuning_key']==entry['tuning_key'] and actual['selected_config']==entry['selected_config'] and Path(entry['relative_path']).name==kernel+'.autotune.json','capture-set expected key differs from authentic seed')
    auto.need(bound['capture_thread_policy']=={'intraop_threads':96,'interop_threads':96},'capture-set capture thread policy differs')
    auto.need(bound['reduction_policy']=={'schema':'sparbliteration.capture-set-reduction-policy/v1','intraop_threads':4,'interop_threads':96,'restore_intraop':True},'capture-set reduction thread policy differs')
    _encodings(source,config,direction,groups)
    templates=_layouts(bound);auto.need(all('expected_tensor_layouts'not in g for g in groups),'capture-set input contains an unregistered derived layout')
    return {**bound,'groups':[{**g,'expected_tensor_layouts':templates[g['index']]}for g in groups]},profile

def prepare(model,output,binding_path,*,config_path=None,config_overrides=None,max_wall_seconds=1800.,max_gpu_seconds=1800.,registered=False):
    from .config import load_config
    from .source import resolve_source
    from .adapters import source_writer_schema
    from .engine import _code_identity,_versions,_hash
    from .portable import _put,_ref,_adapter_plugin,launcher_identity,ENGINE,VERSION
    auto.need(registered is True,'capture sets require independent registered execution')
    overrides=copy.deepcopy(config_overrides or{})
    if model is not None:overrides.setdefault('model',{})['id']=str(model)
    config=load_config(config_path,overrides);auto.need(config['model']['id'],'capture-set model is missing')
    auto.need(all(type(x)in(int,float)and math.isfinite(x)and x>0 for x in(max_wall_seconds,max_gpu_seconds)),'capture-set budgets must be positive')
    plugin=_adapter_plugin(config['model'].get('adapter_module'))
    source=resolve_source(config['model']['id'],revision=config['model'].get('revision'),local_files_only=config['model']['local_files_only'],cache_dir=config['model'].get('cache_dir'))
    out=Path(output).expanduser().resolve();sp=source.path.resolve();auto.need(out!=sp and not out.is_relative_to(sp)and not sp.is_relative_to(out),'capture-set output overlaps source')
    if config['runtime']['device']=='auto':config['runtime']['device']='cuda:0'if torch.cuda.is_available()else'cpu'
    if config['runtime']['dtype']=='auto':
        dtypes={v['dtype'].removeprefix('torch.')for v in source_writer_schema(source).values()};auto.need(len(dtypes)==1,'capture-set writers have mixed dtype');config['runtime']['dtype']=dtypes.pop()
    binding_ref=_ref(binding_path);rows=_read_rows(auto.ref(config['data']['path']));bound,profile=validate(binding_ref,source,config,rows)
    out.mkdir(parents=True,exist_ok=True);_put(out/'source_manifest.json',source.manifest);_put(out/'source_verification.json',integrity.source_receipt(source))
    src={'path':str(sp),'requested':source.requested,'identity':source.identity,'revision':source.resolved_revision,'manifest':_ref(out/'source_manifest.json')}
    lock={'schema':LOCK_SCHEMA,'source':src,'config':config,'development_data':auto.ref(config['data']['path']),'rows_sha256':_hash(rows),'capture_set_binding':binding_ref,'numerical_runtime_policy':numerics.source_policy(source,config['runtime']),'autotune_runtime_policy':profile,'limits':{'scientific_calls':bound['maximum_scientific_calls'],'startup_calls':0,'source_loads':1,'retry':False}}
    _put(out/'recipe_lock.json',lock);code=_code_identity()
    packet={'schema':EXECUTION_SCHEMA,'engine':ENGINE,'package_version':VERSION,'code_sha256':code,'operation':'registered-capture-set-v1','source':src,'config':config,'development_data':auto.ref(config['data']['path']),'recipe_lock':_ref(out/'recipe_lock.json'),'source_verification':_ref(out/'source_verification.json'),'capture_set_binding':binding_ref,'runtime_packages':_versions(),'public_launcher':launcher_identity(),'output':str(out/'run'),'budget':{'max_wall_seconds':max_wall_seconds,'max_requested_gpu_seconds':max_gpu_seconds}}
    _put(out/'execution_registration.json',packet)
    plan={'schema':PLAN_SCHEMA,'state':'prepared','engine':ENGINE,'package_version':VERSION,'operation':'registered-capture-set-v1','config':config,'source':src,'adapter_plugin':plugin,'implementation_sha256':code,'capture_set_binding':binding_ref,'execution_registration':_ref(out/'execution_registration.json'),'authority':'independent-execution-review-required','scientific_scope':'Registered source-only whole capture; no candidate selection or benchmark acceptance.'}
    _put(out/'plan.json',plan)
    return{'state':'prepared-awaiting-independent-execution-review','plan':_ref(out/'plan.json'),'registration':_ref(out/'execution_registration.json'),'recipe_lock':packet['recipe_lock'],'source_identity':source.identity}

def _trace_check(trace,group):
    entries=[item for item in trace if item['kind']=='multi'];expected=group['expected_cache_keys']
    auto.need(len(trace)==len(entries)==group['expected_multi_config_trace_entries']and set(x['kernel']for x in entries)==set(expected),'capture-set actual key census differs')
    for item in entries:
        auto.need({k:item[k]for k in('relative_path','tuning_key','selected_config')}==expected[item['kernel']]and item['tensor_layouts']==group['expected_tensor_layouts'][item['kernel']],'capture-set actual key,Config or layout differs')
    return True

def _exact(left,right):
    if isinstance(left,torch.Tensor):return isinstance(right,torch.Tensor)and left.shape==right.shape and left.dtype==right.dtype and torch.equal(left,right)
    if isinstance(left,dict):return isinstance(right,dict)and set(left)==set(right)and all(_exact(left[k],right[k])for k in left)
    if isinstance(left,(list,tuple)):return type(left)==type(right)and len(left)==len(right)and all(_exact(a,b)for a,b in zip(left,right))
    return left==right

def _thread_witness():
    return {'torch_version':torch.__version__,'intraop':torch.get_num_threads(),'interop':torch.get_num_interop_threads(),'parallel_info':torch.__config__.parallel_info(),'build_config':torch.__config__.show(),'environment':{k:os.environ.get(k)for k in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','OMP_DYNAMIC','MKL_DYNAMIC','KMP_AFFINITY','KMP_BLOCKTIME')}}

def _accepted_reduction(value,identity,output):
    auto.need(value.get('schema')=='sparbliteration.capture-set-reduction/v1'and value.get('identity')==identity and value['expected_statistics']==identity['expected_statistics']and value['statistics']==auto.ref(Path(output)/'private/capture/statistics.pt')and value['state']=='accepted'and value['statistics_tensors']==896 and value['directions']==128 and value['exact']=={'statistics':True,'directions':True,'metadata':True},'capture-set saved reduction lineage or acceptance differs')
    return True

def _reduce(source,rows,config,output,bound,raw_complete,continuation_identity):
    from . import engine as e
    from collections import defaultdict
    start=e._clock();chunks=defaultdict(list)
    auto.need(len(raw_complete['results'])==len(bound['groups'])==24,'capture-set raw completion census differs')
    for group,result_ref in zip(bound['groups'],raw_complete['results']):
        result=auto.read(result_ref);auto.need(result['group_index']==group['index']and result['historical_comparison']['equal_tensors']==len(bound['comparison_keys']),'capture-set reduction raw result differs')
        logical=auto.read(result['physical_call']);physical=auto.read(logical['physical_attempt']);identity=logical['identity']
        auto.need(logical['kind']=='activation-capture'and logical['state']=='completed'and logical['prompts']==8 and all(physical[k]==logical[k]for k in('identity','kind','state','output','prompts'))and identity['registration_sha256']==raw_complete['registration_sha256']and identity['source']==source.identity and identity['capture_set_binding']==raw_complete['capture_set_binding']and identity['group_index']==group['index']and identity['input_ids']==group['ordered_ids']and identity['expected_autotune_selections']==group['expected_cache_keys']and identity['expected_autotune_layouts']==group['expected_tensor_layouts']and identity['registered_autotune']==raw_complete['autotune_call']and identity['numerical_runtime']==raw_complete['numerical_call'],'capture-set reduction physical identity differs')
        envelope=e._load_torch(auto.check(logical['output']));auto.need(envelope['witness']==result['witness'],'capture-set reduction witness differs')
        witness=auto.read(envelope['witness']);auto.need(witness['state']=='completed'and witness['identity']==identity and witness['call']==identity['registered_autotune'],'capture-set reduction logical witness differs');trace=auto.read(witness['trace']);auto.need(all(trace['restoration'][k]is True for k in('memory_restored','methods_restored','environment_restored')),'capture-set reduction restoration differs');events=[auto.read(x)for x in trace['events']];auto.need([x['trace']for x in events if x['kind']=='kernel-completed']==trace['trace'],'capture-set reduction event trace differs');_trace_check(trace['trace'],group)
        raw=envelope['value'];comparison=_compare(raw,e._load_torch(auto.check(group['expected_raw'])),bound['comparison_keys']);auto.need(comparison==result['historical_comparison']and comparison['equal_tensors']==len(bound['comparison_keys']),'capture-set reduction historical equality differs')
        for key,value in raw.items():chunks[key].append(value)
    if(output/'runs/reduction.json').exists():
        prior=auto.read(auto.ref(output/'runs/reduction.json'));_accepted_reduction(prior,continuation_identity,output);return auto.ref(output/'runs/reduction.json')
    old_threads=torch.get_num_threads();before=_thread_witness()
    try:
        auto.need(torch.get_num_interop_threads()==bound['reduction_policy']['interop_threads'],'capture-set reduction interop thread count differs');torch.set_num_threads(bound['reduction_policy']['intraop_threads']);during=_thread_witness()
        with torch.inference_mode():actual=reduce_capture(chunks,[r for r in rows if r['split']=='direction'],source,raw_complete['writer_metadata'],raw_complete['writers'],raw_complete['layer_count'],raw_complete['hidden_size'],bound['anchors'],config['search']['minimum_contrast'])
    finally:torch.set_num_threads(old_threads)
    expected=e._load_torch(auto.check(bound['expected_statistics']));stats=sum(len(v)for v in actual['statistics'].values());directions=len(actual['directions'])
    same={k:_exact(actual[k],expected[k])for k in('statistics','directions','metadata')}
    e._save_torch(output/'private/capture/statistics.pt',actual)
    result={'schema':'sparbliteration.capture-set-reduction/v1','identity':continuation_identity,'state':'accepted'if all(same.values())else'rejected','statistics':auto.ref(output/'private/capture/statistics.pt'),'expected_statistics':bound['expected_statistics'],'statistics_tensors':stats,'directions':directions,'exact':same,'thread_policy':{'scope':'capture-set CPU reduction only','intraop':4,'restore':True},'thread_witness':{'before':before,'during':during,'after':_thread_witness()},'elapsed_seconds':e._clock_elapsed(start,e._clock())}
    e._write(output/'runs/reduction.json',result,immutable=True,private=True)
    auto.need(stats==896 and directions==128 and all(same.values()),'capture-set exact aggregate differs')
    return auto.ref(output/'runs/reduction.json')

def _admit(config,rows,source,output,*,recipe_lock,execution_registration,execution_review,retry_interrupted=False):
    from . import engine as e
    from .portable import ENGINE,VERSION,launcher_identity
    from .config import validate_config
    auto.need(not retry_interrupted,'capture probe cannot retry ambiguous model calls');validate_config(config)
    packet=auto.read(execution_registration);approval=auto.read(execution_review);lock=auto.read(recipe_lock);output=Path(output).resolve()
    auto.need(packet.get('schema')==EXECUTION_SCHEMA and packet.get('operation')=='registered-capture-set-v1'and packet.get('engine')==ENGINE and packet.get('package_version')==VERSION and packet.get('code_sha256')==e._code_identity()and packet.get('runtime_packages')==e._versions()and packet.get('public_launcher')==launcher_identity(),'capture-set execution code/runtime identity differs')
    auto.need(approval.get('decision')=='APPROVE'and approval.get('reviewer')and approval['reviewer']not in(packet.get('author'),approval.get('author'))and approval.get('recipe_lock')==recipe_lock and approval.get('execution_registration')==execution_registration and approval.get('code_sha256')==e._code_identity(),'capture-set exact independent approval missing')
    auto.need(lock.get('schema')==LOCK_SCHEMA and packet['recipe_lock']==recipe_lock and packet['config']==config==lock['config']and packet['source']==lock['source']and packet['source']['identity']==source.identity and Path(packet['output']).resolve()==output and packet['development_data']==lock['development_data']and packet['capture_set_binding']==lock['capture_set_binding']and _read_rows(packet['development_data'])==rows and e._hash(rows)==lock['rows_sha256'],'capture-set packet/lock differs')
    auto.need(auto.read(packet['source']['manifest'])==source.manifest,'capture-set source manifest differs')
    bound,profile=validate(packet['capture_set_binding'],source,config,rows)
    auto.need(lock['numerical_runtime_policy']==numerics.source_policy(source,config['runtime'])and lock['autotune_runtime_policy']==profile and lock['limits']=={'scientific_calls':bound['maximum_scientific_calls'],'startup_calls':0,'source_loads':1,'retry':False},'capture-set frozen policy differs')
    budget=packet['budget'];auto.need(all(type(budget.get(k))in(int,float)and math.isfinite(budget[k])and budget[k]>0 for k in('max_wall_seconds','max_requested_gpu_seconds')),'capture-set budget differs')
    source_state=auto.read(packet['source_verification']);integrity.check_source(source,source_state)
    return packet,bound,profile,source_state

def _raw_lineage(output,packet,execution_registration,execution_review,bound):
    from . import engine as e
    output=Path(output);phase_ref=auto.ref(output/'raw_phase_completed.json');phase=auto.read(phase_ref)
    reg_ref=auto.ref(output/'registration.json');reg=auto.read(reg_ref);raw_ref=auto.ref(output/'raw_completed.json');raw=auto.read(raw_ref);preserved_ref=auto.ref(output/'source_preserved.json');preserved=auto.read(preserved_ref)
    auto.need(phase.get('schema')=='sparbliteration.capture-set-raw-phase/v1'and phase['state']=='raw-completed'and phase['execution_registration']==execution_registration and phase['execution_review']==execution_review and phase['recipe_lock']==packet['recipe_lock']and phase['run_registration']==reg_ref and phase['registration_sha256']==reg_ref['sha256']and phase['capture_set_binding']==packet['capture_set_binding']and phase['source_identity']==packet['source']['identity']and phase['raw_completion']==raw_ref and phase['source_preservation']==preserved_ref and phase['expected_statistics']==bound['expected_statistics'],'capture-set raw phase identity differs')
    auto.need(reg['identity']['execution_registration']==execution_registration and reg['identity']['execution_review']==execution_review and reg['identity']['recipe_lock']==packet['recipe_lock']and reg['identity']['capture_set_binding']==packet['capture_set_binding']and reg['identity']['source_identity']==packet['source']['identity']and reg['identity']['code_sha256']==packet['code_sha256'],'capture-set raw registration differs')
    auto.need(raw['registration_sha256']==reg_ref['sha256']and raw['execution_registration']==execution_registration and raw['capture_set_binding']==packet['capture_set_binding']and raw['source_identity']==packet['source']['identity']and raw['scientific_calls']==phase['scientific_calls']==24 and raw['source_loads']==phase['source_loads']==1 and raw['startup_calls']==phase['startup_calls']==0 and len(raw['results'])==24,'capture-set raw completion census differs')
    restoration=auto.read(phase['source_restoration']);started=auto.read(phase['allocation_started']);released=auto.read(phase['allocation_released']);attempt=Path(phase['allocation_started']['path']).parent
    auto.need(attempt.parent==output/'logs/attempts'and phase['allocation_started']==auto.ref(attempt/'started.json')and phase['allocation_released']==auto.ref(attempt/'released.json')and phase['source_restoration']==auto.ref(attempt/'source_restoration.json')and preserved['raw_completion']==raw_ref and preserved['restoration']==phase['source_restoration']and preserved['source_identity']==packet['source']['identity'],'capture-set source/release lineage differs')
    checks=('active_values_equal','nonpersistent_values_equal','numerical_runtime_restored','serialized_source_authenticated')
    auto.need(restoration['reason']=='completed'and restoration['source_identity']==packet['source']['identity']and restoration['initial_value_admission_completed']is True and restoration['errors']==[]and restoration['original_error_type']is None and restoration['runtime_released_clock']==released['clock']and all(restoration['checks'].get(k)is True and preserved.get(k)is True for k in checks),'capture-set source restoration is incomplete')
    intervals,unclosed=e._allocation_rows(output);auto.need(not unclosed and len(intervals)==1 and released['held_seconds']==e._clock_elapsed(started['clock'],released['clock'])and phase['physical_work']==e._work_summary(output,reg_ref['sha256']),'capture-set internal physical release differs')
    return phase,raw

def _registry_closure(launch,exit_record,hold,release,started,released):
    from . import engine as e
    auto.need(hold['state']=='acquired'and release['state']=='released'and hold['row']==release['row']and release['rows_removed']==1 and isinstance(hold['row'].get('owner_token'),str)and bool(hold['row']['owner_token'])and hold['row']['host']=='local','capture-set external reservation release differs')
    auto.need(all(isinstance(record[k],str)and re.fullmatch(r'[0-9a-f]{64}',record[k])for record in(hold,release)for k in('policy_before_sha256','policy_after_sha256'))and all(record['policy_before_sha256']!=record['policy_after_sha256']for record in(hold,release)),'capture-set reservation policy receipts differ')
    auto.need(exit_record['phase']==launch['phase']=='gpu'and exit_record['exit_code']==0 and exit_record['owned_group_empty']is True and exit_record['budget_breached']is False and exit_record['started']==launch['started']and launch['pid']==started['pid'],'capture-set owned worker did not exit successfully')
    clocks=(launch['started'],started['clock'],released['clock'],exit_record['finished']);auto.need(len({c['boot_id']for c in clocks})==1,'capture-set release crosses a boot')
    for key,acquired,ended in(('monotonic','acquired_monotonic','released_monotonic'),('epoch','acquired_epoch','released_epoch')):
        seq=[hold[acquired],*[c[key]for c in clocks],release[ended]];auto.need(all(type(x)in(int,float)and math.isfinite(x)for x in seq)and all(a<=b for a,b in zip(seq,seq[1:])),'capture-set external release clock order differs')
    seconds=release['released_monotonic']-hold['acquired_monotonic'];auto.need(seconds>=e._clock_elapsed(started['clock'],released['clock']),'capture-set external allocation excludes model hold')
    return seconds

def _external_release(handoff_ref,review_ref,packet,execution_registration,execution_review,phase,output):
    handoff=auto.read(handoff_ref);review=auto.read(review_ref);phase_ref=auto.ref(Path(output)/'raw_phase_completed.json')
    auto.need(handoff.get('schema')=='sparbliteration.capture-set-external-release/v1'and handoff['execution_registration']==execution_registration and handoff['execution_review']==execution_review and handoff['raw_phase_completion']==phase_ref,'capture-set external handoff identity differs')
    auto.need(review.get('decision')=='APPROVE'and review.get('reviewer')and review['reviewer']not in(handoff.get('author'),review.get('author'),packet.get('author'))and review.get('artifact')==handoff_ref and review.get('execution_registration')==execution_registration and review.get('raw_phase_completion')==phase_ref,'capture-set exact external release approval missing')
    owner=auto.read(handoff['owner_registration']);approval=auto.read(execution_review);terminal=auto.read(handoff['owner_terminal']);launch=auto.read(handoff['worker_launch']);worker_exit=auto.read(handoff['worker_exit']);hold=auto.read(handoff['reservation']);release=auto.read(handoff['reservation_release'])
    auto.need(approval.get('controller_input')==handoff['owner_registration']and owner['execution_registration']==execution_registration and terminal['controller_input']==handoff['owner_registration']and terminal['execution_registration']==execution_registration and terminal['execution_review']==execution_review and terminal['state']=='completed'and terminal['terminal_budget_admission']['passed']is True and terminal['worker_exit']==handoff['worker_exit']and terminal['reservation']==handoff['reservation']and terminal['reservation_release']==handoff['reservation_release']and terminal['outputs']['raw_phase_completed']==phase_ref and terminal['outputs']['registration']==phase['run_registration']and terminal['outputs']['source_preserved']==phase['source_preservation']and launch['execution_registration']==execution_registration,'capture-set owner closure differs')
    seconds=_registry_closure(launch,worker_exit,hold,release,auto.read(phase['allocation_started']),auto.read(phase['allocation_released']));auto.need(phase['finished']['boot_id']==worker_exit['finished']['boot_id']==terminal['finished']['boot_id']and phase['finished']['monotonic']<=worker_exit['finished']['monotonic']<=release['released_monotonic']<=terminal['finished']['monotonic'],'capture-set owner completion clock differs');auto.need(terminal['allocated_gpu_seconds']==seconds,'capture-set owner allocation arithmetic differs')
    return seconds

def _continuation_identity(packet,execution_registration,execution_review,phase,output,handoff_ref,review_ref):
    return {'schema':'sparbliteration.capture-set-CPU-lineage/v1','execution_registration':execution_registration,'execution_review':execution_review,'recipe_lock':packet['recipe_lock'],'registration_sha256':phase['registration_sha256'],'capture_set_binding':packet['capture_set_binding'],'source_identity':packet['source']['identity'],'raw_phase_completion':auto.ref(Path(output)/'raw_phase_completed.json'),'raw_completion':phase['raw_completion'],'source_preservation':phase['source_preservation'],'source_restoration':phase['source_restoration'],'allocation_started':phase['allocation_started'],'allocation_released':phase['allocation_released'],'expected_statistics':phase['expected_statistics'],'external_release':handoff_ref,'external_release_review':review_ref}

def reduce_registered(config,rows,source,output,*,recipe_lock,execution_registration,execution_review,release_handoff,release_review):
    from . import engine as e
    auto.need(os.environ.get('CUDA_VISIBLE_DEVICES')==''and not torch.cuda.is_initialized(),'capture-set CPU continuation requires hidden uninitialized CUDA')
    packet,bound,profile,source_state=_admit(config,rows,source,output,recipe_lock=recipe_lock,execution_registration=execution_registration,execution_review=execution_review);output=Path(output).resolve()
    with(output/'run.lock').open('a')as file_lock:
        fcntl.flock(file_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        phase,raw=_raw_lineage(output,packet,execution_registration,execution_review,bound);seconds=_external_release(release_handoff,release_review,packet,execution_registration,execution_review,phase,output);identity=_continuation_identity(packet,execution_registration,execution_review,phase,output,release_handoff,release_review)
        integrity.check_source(source,source_state,full=True)
        if(output/'completed.json').exists():
            result=e._read(output/'completed.json');auto.need(result.get('identity')==identity and result['state']=='completed','capture-set completed CPU lineage differs');saved=auto.read(result['reduction']);_accepted_reduction(saved,identity,output);auto.need(not torch.cuda.is_initialized(),'capture-set CPU continuation initialized CUDA');return result
        reduction=_reduce(source,rows,config,output,bound,raw,identity);auto.need(not torch.cuda.is_initialized(),'capture-set CPU continuation initialized CUDA')
        result={'state':'completed','identity':identity,'registration_sha256':phase['registration_sha256'],'execution_registration':execution_registration,'capture_set_binding':packet['capture_set_binding'],'source_identity':source.identity,'scientific_calls':24,'startup_calls':0,'source_loads':1,'raw_completion':phase['raw_completion'],'reduction':reduction,'external_allocated_gpu_seconds':seconds,'CPU_reduction_seconds':auto.read(reduction)['elapsed_seconds'],'physical_work':phase['physical_work'],'finished':e._clock(),'scientific_acceptance':'Exact whole-capture construction only; development ranking and benchmark acceptance require separate gates.'}
        e._write(output/'completed.json',result,immutable=True);e._write(output/'status.json',{'state':'completed','stage':'done','registration_sha256':phase['registration_sha256'],'completed':auto.ref(output/'completed.json')});return result

def run(config,rows,source,output,*,recipe_lock,execution_registration,execution_review,retry_interrupted=False):
    from . import engine as e
    from .adapters import load_runtime
    packet,bound,profile,source_state=_admit(config,rows,source,output,recipe_lock=recipe_lock,execution_registration=execution_registration,execution_review=execution_review,retry_interrupted=retry_interrupted);output=Path(output).resolve()
    budget=packet['budget']
    keys=bound['comparison_keys'];direction={r['id']:r for r in rows if r['split']=='direction'}
    output.mkdir(parents=True,exist_ok=True)
    with(output/'run.lock').open('a')as file_lock:
        fcntl.flock(file_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if(output/'raw_phase_completed.json').exists():
            phase,_=_raw_lineage(output,packet,execution_registration,execution_review,bound);return phase
        auto.need(not any(not(p.parent/'released.json').exists()for p in(output/'logs/attempts').glob('*/started.json')),'prior capture-set allocation is unclosed')
        auto.need(not(output/'registration.json').exists(),'capture set requires one source load; interrupted execution needs a reviewed successor')
        attempt=output/'logs/attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True)
        requested={str(torch.device(config['runtime']['device']))}if torch.device(config['runtime']['device']).type=='cuda'else set();start=e._clock()
        e._write(attempt/'started.json',{'started_epoch':start['epoch'],'clock':start,'pid':os.getpid(),'requested_cuda_devices':sorted(requested),'scope':'single-process requested-device occupancy; no external scheduler ownership attestation'},immutable=True)
        def budget_guard():
            now=e._clock();elapsed=e._clock_elapsed(start,now)
            if elapsed>budget['max_wall_seconds']or elapsed*len(requested)>budget['max_requested_gpu_seconds']:raise RuntimeError('registered capture-set budget exhausted')
        runtime=None;runner=None;released=None;active_digest=None;initial_buffers=None;cleanup_attempted=False;primary_error=None
        def cleanup(reason):
            nonlocal runtime,released,cleanup_attempted
            cleanup_attempted=True;checks={};errors=[]
            if runtime is not None:
                if active_digest is not None:
                    try:checks['active_values_equal']=numerics._digest(numerics._state(runtime.model))==active_digest
                    except BaseException as exc:errors.append({'stage':'active-values','error_type':type(exc).__name__})
                if initial_buffers is not None:
                    try:checks['nonpersistent_values_equal']=_buffers(runtime)==initial_buffers
                    except BaseException as exc:errors.append({'stage':'nonpersistent-values','error_type':type(exc).__name__})
                try:numerics.restore(runtime);checks['numerical_runtime_restored']=True
                except BaseException as exc:errors.append({'stage':'numerical-restoration','error_type':type(exc).__name__})
                finally:
                    e._release(runtime,None);runtime=None
                    if runner is not None:runner.runtime=None
                    released=e._clock()
            elif released is None:
                e._release(None,None);released=e._clock()
            try:integrity.check_source(source,source_state,full=True);checks['serialized_source_authenticated']=True
            except BaseException as exc:errors.append({'stage':'serialized-source','error_type':type(exc).__name__})
            for name,value in checks.items():
                if value is not True:errors.append({'stage':name,'error_type':'EqualityFailed'})
            record={'source_identity':source.identity,'reason':reason,'initial_value_admission_completed':active_digest is not None,'runtime_released_clock':released,'checks':checks,'errors':errors,'original_error_type':type(primary_error).__name__ if primary_error is not None else None}
            e._write(attempt/'source_restoration.json',record,immutable=True,private=True)
            if not errors and reason=='completed':e._write(output/'source_preserved.json',{'source_identity':source.identity,**checks,'restoration':auto.ref(attempt/'source_restoration.json'),'raw_completion':auto.ref(output/'raw_completed.json')},immutable=True)
            if errors:raise RuntimeError('capture-set source restoration failed; see authenticated restoration receipt')
        try:
            budget_guard();auto.need(torch.get_num_threads()==bound['capture_thread_policy']['intraop_threads']and torch.get_num_interop_threads()==bound['capture_thread_policy']['interop_threads'],'capture-set actual capture thread count differs');torch.manual_seed(config['runtime']['seed']);runtime=load_runtime(source,config['runtime']);numerics.apply(runtime,source,config['runtime']);phases.prepare(runtime);phases.select(runtime,'capture');auto.prepare(runtime,source,config['runtime'],output)
            selected_anchors=capture.anchors(runtime,config);auto.need(selected_anchors==bound['anchors'],'capture-set anchors differ')
            initial=_state(runtime);initial_buffers=_buffers(runtime);active_digest=runtime.numerical_runtime.get('after_state_sha256')or numerics._digest(numerics._state(runtime.model));saved_cpu=torch.get_rng_state().clone();saved_cuda=torch.cuda.get_rng_state(runtime.device).clone();initial_rng=_rng(runtime.device)
            reg={'state':'registered','identity':{'protocol':'sparbliteration.capture-set/v1','recipe_lock':recipe_lock,'execution_registration':execution_registration,'execution_review':execution_review,'config':config,'source_identity':source.identity,'capture_set_binding':packet['capture_set_binding'],'runtime_packages':e._versions(),'code_sha256':e._code_identity()},'scorer':{'metering_unit':'single-model-forward','enabled':False},'source_runtime_audit':runtime.load_audit,'numerical_runtime_audit':runtime.numerical_runtime,'autotune_runtime_policy':profile,'initial_runtime_state':initial,'initial_thread_environment':_thread_witness(),'initial_nonpersistent_buffers':initial_buffers,'initial_active_value_sha256':active_digest,'initial_rng':initial_rng}
            e._write(output/'registration.json',reg,immutable=True,private=True);run_digest=sha256_file(output/'registration.json')
            runner=e._Run(config,rows,source,output,runtime,None,run_digest);runner.budget_guard=budget_guard;runner.autotune_policy_override=bound['capture_policy'];results=[]
            for group in bound['groups']:
                budget_guard();auto.need(len(results)<bound['maximum_scientific_calls'],'capture-set scientific call cap exceeded')
                auto.need(_state(runtime)==initial and _rng(runtime.device)==initial_rng,'capture-set runtime or RNG changed between groups')
                part=[direction[rid]for rid in group['ordered_ids']]
                identity={'registration_sha256':run_digest,'source':source.identity,'capture_set_binding':packet['capture_set_binding'],'group_index':group['index'],'input_ids':group['ordered_ids'],'encoding':{k:group[k]for k in('shape','encoded_input_sha256','attention_mask_sha256')},'expected_autotune_selections':group['expected_cache_keys'],'expected_autotune_layouts':group['expected_tensor_layouts'],'anchors':selected_anchors,'generation':runner.generation}
                raw,physical=runner.call('activation-capture',identity,runtime.device,lambda:capture.capture_group(runtime,part,config['runtime']['enable_thinking'],selected_anchors,group),tensor=True,prompts=len(part))
                auto.need(_state(runtime)==initial,'capture-set runtime changed during capture');observed_rng=_rng(runtime.device);torch.set_rng_state(saved_cpu);torch.cuda.set_rng_state(saved_cuda,runtime.device);auto.need(_rng(runtime.device)==initial_rng,'capture-set post-call RNG restoration differs')
                logical=auto.read(physical);envelope=e._load_torch(auto.check(logical['output']));witness=auto.read(envelope['witness']);trace_ref=witness['trace'];trace=auto.read(trace_ref)['trace'];_trace_check(trace,group)
                historical=_compare(raw,e._load_torch(auto.check(group['expected_raw'])),keys)
                result={'group_index':group['index'],'state':'completed','policy':bound['capture_policy'],'physical_call':physical,'rng_after_capture':observed_rng,'rng_restored':initial_rng,'witness':envelope['witness'],'historical_comparison':historical,'trace':trace_ref}
                path=output/'runs/groups'/(str(group['index']).zfill(4)+'.json');e._write(path,result,immutable=True,private=True);results.append(auto.ref(path))
                auto.need(historical['equal_tensors']==len(keys),'capture-set group does not match historical raw tensors')
            auto.need(len(results)==24,'capture-set actual call census differs')
            raw_complete={'schema':'sparbliteration.capture-set-raw-completion/v1','registration_sha256':run_digest,'execution_registration':execution_registration,'capture_set_binding':packet['capture_set_binding'],'source_identity':source.identity,'results':results,'numerical_call':phases.for_call(runtime,'activation-capture'),'autotune_call':runtime._registered_autotune.for_call('activation-capture',bound['capture_policy']),'writer_metadata':runtime.metadata,'writers':list(runtime.writers),'layer_count':len(runtime.layers),'hidden_size':runtime.hidden_size,'scientific_calls':24,'source_loads':1,'startup_calls':0}
            e._write(output/'raw_completed.json',raw_complete,immutable=True,private=True)
            cleanup('completed');e._record_release(attempt,start,requested,released)
            phase={'schema':'sparbliteration.capture-set-raw-phase/v1','state':'raw-completed','execution_registration':execution_registration,'execution_review':execution_review,'recipe_lock':recipe_lock,'run_registration':auto.ref(output/'registration.json'),'registration_sha256':run_digest,'capture_set_binding':packet['capture_set_binding'],'source_identity':source.identity,'raw_completion':auto.ref(output/'raw_completed.json'),'source_preservation':auto.ref(output/'source_preserved.json'),'source_restoration':auto.ref(attempt/'source_restoration.json'),'allocation_started':auto.ref(attempt/'started.json'),'allocation_released':auto.ref(attempt/'released.json'),'expected_statistics':bound['expected_statistics'],'scientific_calls':24,'startup_calls':0,'source_loads':1,'physical_work':e._work_summary(output,run_digest),'finished':e._clock(),'external_reservation_released':False,'next_phase':'capture-reduce-after-owned-process-group-exit-and-external-release'}
            e._write(output/'raw_phase_completed.json',phase,immutable=True,private=True);e._write(output/'status.json',{'state':'raw-completed','stage':'awaiting-external-release-and-CPU-reduction','registration_sha256':run_digest,'raw_phase_completion':auto.ref(output/'raw_phase_completed.json')})
            return phase
        except BaseException as exc:
            primary_error=exc
            e._write(output/'status.json',{'state':'blocked','error_type':type(exc).__name__,'updated_epoch':e.time.time()});raise
        finally:
            try:
                if not cleanup_attempted:
                    try:cleanup('failed'if primary_error is not None else'finalizing')
                    except BaseException as cleanup_error:
                        if primary_error is None:raise
                        e._write(attempt/'cleanup_error.json',{'original_error_type':type(primary_error).__name__,'cleanup_error_type':type(cleanup_error).__name__},immutable=True,private=True)
            finally:
                if not(attempt/'released.json').exists():e._record_release(attempt,start,requested,released if released is not None else e._clock())
