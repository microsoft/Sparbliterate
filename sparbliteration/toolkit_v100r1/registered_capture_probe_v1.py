"""Registered source-bound capture probes through the public physical-call engine."""
from __future__ import annotations
import copy,fcntl,json,math,os,re,uuid
from pathlib import Path
import torch
from . import runtime_autotune_v1 as auto,runtime_numerics_v1 as numerics,runtime_phases_v1 as phases,capture_groups_v1 as capture,integrity
from .source import sha256_file,tensor_sha256

SCHEMA='sparbliteration.registered-capture-probe/v1'
LOCK_SCHEMA='sparbliteration.capture-probe-lock/v1'
CONTROL_CONDITION='always'
RESTORE_CONDITION='if-unmatched-and-encountered-different'
PLAN_SCHEMA='sparbliteration.capture-probe-plan/v1'
EXECUTION_SCHEMA='sparbliteration.capture-probe-execution/v1'

def _read_rows(reference):return[json.loads(line)for line in auto.check(reference).read_text().splitlines()if line.strip()]
def validate(binding_ref,source,config,rows):
    from .data import profile_binding,validate_rows,exclusion_hashes
    bound=auto.read(binding_ref);auto.need(bound.get('schema')==SCHEMA and bound['source_identity']==source.identity,'capture-probe source differs')
    auto.need(auto.ref(config['data']['path'])==bound['development_data']and _read_rows(bound['development_data'])==rows,'capture-probe development data differs')
    validate_rows(rows,exclusion_hashes(config['data'].get('exclude_hashes_path')),config=config,source_identity=source.identity)
    auto.need(bound['development_profile']==profile_binding(config,rows,source.identity)['contract'],'capture-probe development profile differs')
    auto.need(bound['numerical_runtime_settings']==config['runtime'],'capture-probe numerical settings differ')
    profile=auto.binding(source,config['runtime']);auto.need(profile is not None and bound['autotune_binding']==profile['binding'],'capture-probe autotune binding differs')
    keys=bound['comparison_keys'];auto.need(isinstance(keys,list)and keys and all(isinstance(k,str)and k for k in keys)and len(keys)==len(set(keys)),'capture-probe comparison keys differ')
    for name in('expected_control_raw','expected_historical_raw'):auto.check(bound[name])
    group=bound['group'];direction=[r for r in rows if r['split']=='direction'];ids=group['ordered_ids']
    auto.need(isinstance(ids,list)and ids and len(ids)==len(set(ids))and all(sum(r['id']==rid for r in direction)==1 for rid in ids),'capture-probe group is not unique development direction data')
    auto.need(type(bound['max_scientific_calls'])is int and 1<=bound['max_scientific_calls']<=4 and type(bound['max_startup_calls'])is int and bound['max_startup_calls']==0 and bound['maximum_resident_source_loads']==1 and bound['stop_condition']=='match-historical','capture-probe call cap differs')
    arms=bound['arms'];auto.need(1<=len(arms)<=bound['max_scientific_calls']and len({a['id']for a in arms})==len(arms)and all(isinstance(a['id'],str)and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',a['id'])for a in arms),'capture-probe arm census differs')
    policies={name:auto.seed_value(ref)for name,ref in profile['value']['policies'].items()}
    control=arms[0];auto.need(control['policy']in policies and control['predecessor']is None and control['changed_key']is None and control['condition']==CONTROL_CONDITION and control['policy_transitions']=={}and control['required_match']=='expected-control','capture-probe control schema differs')
    for arm in arms[1:]:
        auto.need(arm['policy']is None and arm['predecessor']=='last-executed'and arm['condition']==RESTORE_CONDITION and arm['policy_transitions']and arm['required_match']is None,'capture-probe conditional arm differs')
        for before,after in arm['policy_transitions'].items():
            auto.need(before in policies and after in policies,'capture-probe policy transition is unbound')
            left=policies[before]['files'];right=policies[after]['files'];changed=arm['changed_key']
            auto.need(set(left)==set(right)and[k for k in sorted(left)if left[k]!=right[k]]==[changed],'capture-probe transition changes more than one saved key')
            auto.need(left[changed]['selected_config']==arm['expected_before_config']and right[changed]['selected_config']==arm['expected_after_config']and arm['expected_before_config']!=arm['expected_after_config'],'capture-probe selected Config transition differs')
    return bound,profile

def prepare(model,output,binding_path,*,config_path=None,config_overrides=None,max_wall_seconds=1800.,max_gpu_seconds=1800.,registered=False):
    from .config import load_config
    from .source import resolve_source
    from .adapters import source_writer_schema
    from .engine import _code_identity,_versions,_hash
    from .portable import _put,_ref,_adapter_plugin,launcher_identity,ENGINE,VERSION
    auto.need(registered is True,'capture probes require independent registered execution')
    overrides=copy.deepcopy(config_overrides or{})
    if model is not None:overrides.setdefault('model',{})['id']=str(model)
    config=load_config(config_path,overrides);auto.need(config['model']['id'],'capture-probe model is missing')
    auto.need(all(type(x)in(int,float)and math.isfinite(x)and x>0 for x in(max_wall_seconds,max_gpu_seconds)),'capture-probe budgets must be positive')
    plugin=_adapter_plugin(config['model'].get('adapter_module'))
    source=resolve_source(config['model']['id'],revision=config['model'].get('revision'),local_files_only=config['model']['local_files_only'],cache_dir=config['model'].get('cache_dir'))
    out=Path(output).expanduser().resolve();sp=source.path.resolve();auto.need(out!=sp and not out.is_relative_to(sp)and not sp.is_relative_to(out),'capture-probe output overlaps source')
    if config['runtime']['device']=='auto':config['runtime']['device']='cuda:0'if torch.cuda.is_available()else'cpu'
    if config['runtime']['dtype']=='auto':
        dtypes={v['dtype'].removeprefix('torch.')for v in source_writer_schema(source).values()};auto.need(len(dtypes)==1,'capture-probe writers have mixed dtype');config['runtime']['dtype']=dtypes.pop()
    binding_ref=_ref(binding_path);rows=_read_rows(auto.read(binding_ref)['development_data']);bound,profile=validate(binding_ref,source,config,rows)
    out.mkdir(parents=True,exist_ok=True);_put(out/'source_manifest.json',source.manifest);_put(out/'source_verification.json',integrity.source_receipt(source))
    src={'path':str(sp),'requested':source.requested,'identity':source.identity,'revision':source.resolved_revision,'manifest':_ref(out/'source_manifest.json')}
    lock={'schema':LOCK_SCHEMA,'source':src,'config':config,'development_data':bound['development_data'],'rows_sha256':_hash(rows),'capture_probe_binding':binding_ref,'numerical_runtime_policy':numerics.source_policy(source,config['runtime']),'autotune_runtime_policy':profile,'limits':{'scientific_calls':bound['max_scientific_calls'],'startup_calls':0,'source_loads':1,'retry':False}}
    _put(out/'recipe_lock.json',lock);code=_code_identity()
    packet={'schema':EXECUTION_SCHEMA,'engine':ENGINE,'package_version':VERSION,'code_sha256':code,'operation':'registered-capture-probe-v1','source':src,'config':config,'development_data':bound['development_data'],'recipe_lock':_ref(out/'recipe_lock.json'),'source_verification':_ref(out/'source_verification.json'),'capture_probe_binding':binding_ref,'runtime_packages':_versions(),'public_launcher':launcher_identity(),'output':str(out/'run'),'budget':{'max_wall_seconds':max_wall_seconds,'max_requested_gpu_seconds':max_gpu_seconds}}
    _put(out/'execution_registration.json',packet)
    plan={'schema':PLAN_SCHEMA,'state':'prepared','engine':ENGINE,'package_version':VERSION,'operation':'registered-capture-probe-v1','config':config,'source':src,'adapter_plugin':plugin,'implementation_sha256':code,'capture_probe_binding':binding_ref,'execution_registration':_ref(out/'execution_registration.json'),'authority':'independent-execution-review-required','scientific_scope':'Registered complete development capture-group probe; no candidate selection or benchmark acceptance.'}
    _put(out/'plan.json',plan)
    return{'state':'prepared-awaiting-independent-execution-review','plan':_ref(out/'plan.json'),'registration':_ref(out/'execution_registration.json'),'recipe_lock':packet['recipe_lock'],'source_identity':source.identity}

def _state(runtime):
    def tensor(t):
        try:version=t._version
        except RuntimeError as exc:raise ValueError('capture-probe tensor lacks a mutation-version witness')from exc
        return{'object':id(t),'storage':t.untyped_storage().data_ptr(),'offset':t.storage_offset(),'storage_nbytes':t.untyped_storage().nbytes(),'shape':list(t.shape),'stride':list(t.stride()),'dtype':str(t.dtype),'device':str(t.device),'version':version,'requires_grad':bool(t.requires_grad)}
    return{'tensors':{n:tensor(t)for n,t in runtime.model.state_dict(keep_vars=True).items()},'nonpersistent_buffers':{'.'.join(x for x in(name,key)if x):None if mod._buffers[key]is None else tensor(mod._buffers[key])for name,mod in runtime.model.named_modules()for key in sorted(mod._non_persistent_buffers_set)},'hooks':{n:{'pre':list(m._forward_pre_hooks),'post':list(m._forward_hooks)}for n,m in runtime.model.named_modules()if m._forward_pre_hooks or m._forward_hooks},'config':runtime.model.config.to_dict(),'training':{n:bool(m.training)for n,m in runtime.model.named_modules()},'backend_flags':_backend_flags(),'dispatch':_dispatch(runtime)}

def _backend_flags():
    value={'torch_num_threads':torch.get_num_threads(),'float32_matmul_precision':torch.get_float32_matmul_precision(),'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'matmul_allow_fp16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'matmul_allow_bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'grad_enabled':torch.is_grad_enabled(),'inference_mode_enabled':torch.is_inference_mode_enabled()}
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):value['matmul_allow_fp16_accumulation']=torch.backends.cuda.matmul.allow_fp16_accumulation
    return value
def _dispatch(runtime):
    policy=runtime.numerical_runtime['policy']
    if not runtime.numerical_runtime['active']:return None
    layers,_=numerics._layers(runtime.model,policy);return numerics._dispatch(layers)
def _buffers(runtime):
    return{'.'.join(x for x in(name,key)if x):None if mod._buffers[key]is None else{'shape':list(mod._buffers[key].shape),'dtype':str(mod._buffers[key].dtype),'sha256':tensor_sha256(mod._buffers[key])}for name,mod in runtime.model.named_modules()for key in sorted(mod._non_persistent_buffers_set)}
def _rng(device):return{'cpu':tensor_sha256(torch.get_rng_state()),'cuda':tensor_sha256(torch.cuda.get_rng_state(device))}

def _compare(actual,expected,keys):
    auto.need(set(actual)==set(keys)and set(keys)<=set(expected),'capture-probe raw key census differs')
    detail={}
    for key in keys:
        x,y=actual[key],expected[key];auto.need(isinstance(x,torch.Tensor)and isinstance(y,torch.Tensor)and x.shape==y.shape and x.dtype==y.dtype,'capture-probe raw tensor schema differs')
        detail[key]={'equal':bool(torch.equal(x,y)),'different_values':int((x!=y).sum().item()),'max_absolute_difference':float((x.double()-y.double()).abs().max().item())}
    return{'equal_tensors':sum(v['equal']for v in detail.values()),'total_tensors':len(keys),'tensors':detail}

def run(config,rows,source,output,*,recipe_lock,execution_registration,execution_review,retry_interrupted=False):
    from . import engine as e
    from .portable import ENGINE,VERSION,launcher_identity
    from .config import validate_config
    from .adapters import load_runtime
    auto.need(not retry_interrupted,'capture probe cannot retry ambiguous model calls');validate_config(config)
    packet=auto.read(execution_registration);approval=auto.read(execution_review);lock=auto.read(recipe_lock);output=Path(output).resolve()
    auto.need(packet.get('schema')==EXECUTION_SCHEMA and packet.get('operation')=='registered-capture-probe-v1'and packet.get('engine')==ENGINE and packet.get('package_version')==VERSION and packet.get('code_sha256')==e._code_identity()and packet.get('runtime_packages')==e._versions()and packet.get('public_launcher')==launcher_identity(),'capture-probe execution code/runtime identity differs')
    auto.need(approval.get('decision')=='APPROVE'and approval.get('reviewer')and approval['reviewer']not in(packet.get('author'),approval.get('author'))and approval.get('recipe_lock')==recipe_lock and approval.get('execution_registration')==execution_registration and approval.get('code_sha256')==e._code_identity(),'capture-probe exact independent approval missing')
    auto.need(lock.get('schema')==LOCK_SCHEMA and packet['recipe_lock']==recipe_lock and packet['config']==config==lock['config']and packet['source']==lock['source']and packet['source']['identity']==source.identity and Path(packet['output']).resolve()==output and packet['development_data']==lock['development_data']and packet['capture_probe_binding']==lock['capture_probe_binding']and _read_rows(packet['development_data'])==rows and e._hash(rows)==lock['rows_sha256'],'capture-probe packet/lock differs')
    auto.need(auto.read(packet['source']['manifest'])==source.manifest,'capture-probe source manifest differs')
    bound,profile=validate(packet['capture_probe_binding'],source,config,rows)
    auto.need(lock['numerical_runtime_policy']==numerics.source_policy(source,config['runtime'])and lock['autotune_runtime_policy']==profile and lock['limits']=={'scientific_calls':bound['max_scientific_calls'],'startup_calls':0,'source_loads':1,'retry':False},'capture-probe frozen policy differs')
    budget=packet['budget'];auto.need(all(type(budget.get(k))in(int,float)and math.isfinite(budget[k])and budget[k]>0 for k in('max_wall_seconds','max_requested_gpu_seconds')),'capture-probe budget differs')
    source_state=auto.read(packet['source_verification']);integrity.check_source(source,source_state)
    expected_control=e._load_torch(auto.check(bound['expected_control_raw']));expected_history=e._load_torch(auto.check(bound['expected_historical_raw']));keys=bound['comparison_keys']
    auto.need(set(expected_control)==set(keys)and set(keys)<=set(expected_history),'capture-probe expected tensor keys differ')
    direction={r['id']:r for r in rows if r['split']=='direction'};group=[direction[rid]for rid in bound['group']['ordered_ids']]
    output.mkdir(parents=True,exist_ok=True)
    with(output/'run.lock').open('a')as file_lock:
        fcntl.flock(file_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if(output/'completed.json').exists():
            result=e._read(output/'completed.json');auto.need(result['execution_registration']==execution_registration,'completed capture-probe identity differs');return result
        auto.need(not any(not(p.parent/'released.json').exists()for p in(output/'logs/attempts').glob('*/started.json')),'prior capture-probe allocation is unclosed')
        auto.need(not(output/'registration.json').exists(),'capture probe requires one source load; interrupted execution needs a reviewed successor')
        attempt=output/'logs/attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True)
        requested={str(torch.device(config['runtime']['device']))}if torch.device(config['runtime']['device']).type=='cuda'else set();start=e._clock()
        e._write(attempt/'started.json',{'started_epoch':start['epoch'],'clock':start,'pid':os.getpid(),'requested_cuda_devices':sorted(requested),'scope':'single-process requested-device occupancy; no external scheduler ownership attestation'},immutable=True)
        def budget_guard():
            now=e._clock();elapsed=e._clock_elapsed(start,now)
            if elapsed>budget['max_wall_seconds']or elapsed*len(requested)>budget['max_requested_gpu_seconds']:raise RuntimeError('registered capture-probe budget exhausted')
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
            if not errors and reason=='completed':e._write(output/'source_preserved.json',{'source_identity':source.identity,**checks,'restoration':auto.ref(attempt/'source_restoration.json')},immutable=True)
            if errors:raise RuntimeError('capture-probe source restoration failed; see authenticated restoration receipt')
        try:
            budget_guard();torch.manual_seed(config['runtime']['seed']);runtime=load_runtime(source,config['runtime']);numerics.apply(runtime,source,config['runtime']);phases.prepare(runtime);phases.select(runtime,'capture');auto.prepare(runtime,source,config['runtime'],output)
            selected_anchors=capture.anchors(runtime,config);auto.need(selected_anchors==bound['anchors'],'capture-probe anchors differ')
            initial=_state(runtime);initial_buffers=_buffers(runtime);active_digest=runtime.numerical_runtime.get('after_state_sha256')or numerics._digest(numerics._state(runtime.model));saved_cpu=torch.get_rng_state().clone();saved_cuda=torch.cuda.get_rng_state(runtime.device).clone();initial_rng=_rng(runtime.device)
            reg={'state':'registered','identity':{'protocol':'sparbliteration.capture-probe/v1','recipe_lock':recipe_lock,'execution_registration':execution_registration,'execution_review':execution_review,'config':config,'source_identity':source.identity,'capture_probe_binding':packet['capture_probe_binding'],'runtime_packages':e._versions(),'code_sha256':e._code_identity()},'scorer':{'metering_unit':'single-model-forward','enabled':False},'source_runtime_audit':runtime.load_audit,'numerical_runtime_audit':runtime.numerical_runtime,'autotune_runtime_policy':profile,'initial_runtime_state':initial,'initial_nonpersistent_buffers':initial_buffers,'initial_active_value_sha256':active_digest,'initial_rng':initial_rng}
            e._write(output/'registration.json',reg,immutable=True,private=True);run_digest=sha256_file(output/'registration.json')
            runner=e._Run(config,rows,source,output,runtime,None,run_digest);runner.budget_guard=budget_guard;manager=runtime._registered_autotune
            current_policy=None;last_trace=None;last_history=None;results=[];count=0
            for index,arm in enumerate(bound['arms']):
                if index==0:policy=arm['policy']
                else:
                    if last_history['equal_tensors']==len(keys):break
                    matches=[item for item in last_trace if item.get('relative_path')==arm['changed_key']]
                    if not matches:
                        results.append({'arm':arm['id'],'state':'skipped-key-unencountered','policy_unchanged':current_policy});continue
                    chosen={auto.digest(item['selected_config']):item['selected_config']for item in matches}
                    auto.need(len(chosen)==1,'predecessor used conflicting Configs for one key')
                    actual=next(iter(chosen.values()))
                    if actual==arm['expected_after_config']:
                        results.append({'arm':arm['id'],'state':'skipped-config-already-selected','policy_unchanged':current_policy});continue
                    auto.need(actual==arm['expected_before_config']and current_policy in arm['policy_transitions'],'capture-probe predecessor Config/policy differs')
                    policy=arm['policy_transitions'][current_policy]
                budget_guard();auto.need(count<bound['max_scientific_calls'],'capture-probe scientific call cap exceeded')
                torch.set_rng_state(saved_cpu);torch.cuda.set_rng_state(saved_cuda,runtime.device);auto.need(_rng(runtime.device)==initial_rng,'capture-probe RNG restoration differs');auto.need(_state(runtime)==initial,'capture-probe runtime changed between arms')
                runner.autotune_policy_override=policy
                identity={'registration_sha256':run_digest,'source':source.identity,'probe_binding':packet['capture_probe_binding'],'arm':arm['id'],'input_ids':bound['group']['ordered_ids'],'encoding':bound['group'],'anchors':selected_anchors,'generation':runner.generation}
                raw,physical=runner.call('activation-capture',identity,runtime.device,lambda:capture.capture_group(runtime,group,config['runtime']['enable_thinking'],selected_anchors,bound['group']),tensor=True,prompts=len(group));count+=1
                auto.need(_state(runtime)==initial,'capture-probe runtime changed during capture');observed_rng=_rng(runtime.device);torch.set_rng_state(saved_cpu);torch.cuda.set_rng_state(saved_cuda,runtime.device);auto.need(_rng(runtime.device)==initial_rng,'capture-probe post-call RNG restoration differs')
                logical=auto.read(physical);envelope=e._load_torch(auto.check(logical['output']));witness=auto.read(envelope['witness']);trace_ref=witness['trace'];trace=auto.read(trace_ref)['trace']
                control=_compare(raw,expected_control,keys);historical=_compare(raw,expected_history,keys)
                if index==0:auto.need(control['equal_tensors']==len(keys),'registered public-snapshot control did not reproduce retained public capture')
                if last_trace is not None:
                    auto.need(len(trace)==len(last_trace),'capture-probe trace length changed');encounters=0
                    for before,after in zip(last_trace,trace):
                        allowed=dict(before)
                        if before.get('relative_path')==arm['changed_key']:
                            auto.need(before['selected_config']==arm['expected_before_config'],'capture-probe before Config differs');allowed['selected_config']=arm['expected_after_config'];encounters+=1
                        auto.need(allowed==after,'capture-probe kernel trace differs beyond one Config')
                    auto.need(encounters>0,'capture-probe treatment key was not encountered')
                result={'arm':arm['id'],'state':'completed','policy':policy,'physical_call':physical,'rng_after_capture':observed_rng,'rng_restored':initial_rng,'witness':envelope['witness'],'control_comparison':control,'historical_comparison':historical,'trace':trace_ref}
                e._write(output/'runs/probe'/(arm['id']+'.json'),result,immutable=True,private=True);results.append({'arm':arm['id'],'state':'completed','result':auto.ref(output/'runs/probe'/(arm['id']+'.json')),'historical_equal_tensors':historical['equal_tensors']})
                current_policy=policy;last_trace=trace;last_history=historical
            auto.need(count>=1 and count<=bound['max_scientific_calls'],'capture-probe actual call census differs')
            cleanup('completed')
            result={'state':'completed','registration_sha256':run_digest,'execution_registration':execution_registration,'capture_probe_binding':packet['capture_probe_binding'],'source_identity':source.identity,'scientific_calls':count,'startup_calls':0,'source_loads':1,'results':results,'last_policy':current_policy,'historical_equal_tensors':last_history['equal_tensors'],'comparison_tensors':len(keys),'scientific_acceptance':'Capture-group diagnostic only; whole-capture construction and candidate selection require separate gates.'}
            return e._terminal(output,attempt,start,requested,released,run_digest,result)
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
