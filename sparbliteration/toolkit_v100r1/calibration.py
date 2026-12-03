"""Meter source-only startup generation while retaining the resident runtime."""
from __future__ import annotations
import copy,gc,hashlib,json,os,time
from pathlib import Path
import torch
from . import heretic_batching_v2 as selector
from ..toolkit import recovery
from ..toolkit.source import canonical,sha256_file

def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def ref(path):return {'path':str(Path(path).resolve()),'sha256':sha256_file(path)}
def checked(value):
    path=Path(value['path'])
    if sha256_file(path)!=value['sha256']:raise ValueError('startup calibration reference changed')
    return path
def write(path,value):
    from .engine import _write
    _write(path,value,immutable=True,private=True)
def settings(config):return {k:config['runtime'].get(k)for k in('dtype','attention_implementation','max_new_tokens','seed','enable_thinking')}
def binding_for(packet,lock,model_name):
    if lock.get('schema')=='sparbliteration.portable-recipe-lock/v1':return lock.get('generation_batch_policy')
    if not packet.get('runtime_continuation'):return None
    decision=read(checked(packet['runtime_continuation']))
    return decision['models'][model_name].get('generation_batch_policy')
def rows_for(binding):
    receipt=read(checked(binding['calibration_rows']));artifact=receipt.get('private_rows_file',binding['calibration_rows'])
    rows=[json.loads(x)for x in checked(artifact).read_text().splitlines()if x.strip()]
    expected=receipt.get('ordered_ids',receipt.get('ids'))
    if not rows or len({x['id']for x in rows})!=len(rows)or any(x['kind']not in('control','capability')for x in rows)or(expected is not None and[x['id']for x in rows]!=expected):raise ValueError('startup calibration harmless membership differs')
    return rows,artifact
def policy(binding):
    if checked(binding['selector_module']).resolve()!=Path(selector.__file__).resolve():raise ValueError('different startup selector module')
    spec=selector.policy(max_batch_size=binding['selector_policy']['max_batch_size'])
    if binding['selector_policy']not in(spec,{'max_batch_size':spec['max_batch_size']}):raise ValueError('different startup selection policy')
    return spec
def memory_rule(binding,max_new_tokens):
    rule={'schema':'sparbliteration.full-geometry-memory-rule/v1','input_splits':['screen','validate','guard'],'max_new_tokens':max_new_tokens,'candidate_order':'descending-measured-throughput','fallback':'known-oom-only','tie_policy':'original-throughput-order','source_and_scorer_resident':True}
    if binding['full_geometry_memory_rule']!=rule:raise ValueError('different full-geometry memory admission rule')
    return rule
def device_identity(device):
    d=torch.device(device)
    if d.type!='cuda':return {'device':'cpu','name':'cpu','total_memory':0}
    p=torch.cuda.get_device_properties(d)
    if not getattr(p,'uuid',None):raise ValueError('physical calibration GPU UUID unavailable')
    return {'device':str(d),'uuid':str(p.uuid),'name':p.name,'total_memory':int(p.total_memory)}
def physical_pair(reference):
    row=read(checked(reference));physical=row.get('physical_attempt',reference)
    return physical,ref(Path(checked(physical)).parent/'intent.json')
def validate_static(binding,packet,source,rows,artifact):
    context=read(checked(binding['context_binding']))
    if context['source_identity']!=source.identity:raise ValueError('calibration source binding differs')
    if context['calibration_rows_sha256']!=artifact['sha256']or context['calibration_row_count']!=len(rows)or context['ordered_ids']!=[x['id']for x in rows]:raise ValueError('calibration rows binding differs')
    if context.get('development_data',packet['development_data'])!=packet['development_data']:raise ValueError('calibration full development data differs')
    if any(context.get('calibration_rows',artifact).get(k)!=artifact.get(k)for k in('path','sha256')):raise ValueError('calibration raw row artifact differs')
    if context['recipe_max_new_tokens']!=packet['config']['runtime']['max_new_tokens']:raise ValueError('calibration generation cap differs')
    memory_rule(binding,context['recipe_max_new_tokens'])
    for key in('source_verification','judge_asset_admission'):
        if key in context and context[key]!=packet[key]:raise ValueError('calibration '+key+' binding differs')
    return context
def context_for(binding,packet,source,runtime,scorer,rows,artifact):
    from .engine import _versions
    expected=validate_static(binding,packet,source,rows,artifact)
    context={'source_identity':source.identity,'runtime_identity':{'packages':_versions(),'runtime_adapter':packet.get('runtime_adapter'),'runtime_continuation':packet.get('runtime_continuation')},'scorer_identity':scorer.identity,'calibration_rows_sha256':artifact['sha256'],'calibration_row_count':len(rows),'device_identity':device_identity(runtime.device),'generation_settings':settings(packet['config'])}
    if expected.get('expected_runtime_packages')is not None and context['runtime_identity']['packages']!=expected['expected_runtime_packages']:raise ValueError('loaded calibration runtime differs')
    if expected.get('expected_scorer_identity')is not None and context['scorer_identity']!=expected['expected_scorer_identity']:raise ValueError('loaded calibration scorer differs')
    device=expected.get('admitted_device',{})
    if isinstance(device,dict)and device.get('name')and context['device_identity']['name']!=device['name']:raise ValueError('calibration physical device differs')
    return context,expected
def validate_resolution(binding,source,config,resolution):
    """Authenticate both the upstream choice and the separately admitted batch."""
    registration=read(checked(resolution['calibration_registration']));packet=read(checked(registration['execution_registration']))
    receipt=read(checked(resolution['selector_receipt']));context=receipt['identity']['context'];requested=receipt['identity']['requested'];spec=policy(binding)
    rows,artifact=rows_for(binding);expected=validate_static(binding,packet,source,rows,artifact)
    if requested not in(0,'auto')or requested!=packet['config']['runtime']['batch_size']or registration['requested_batch']!=requested or registration['binding']!=binding or registration['context']!=context or registration['selector_policy']!=spec:raise ValueError('startup registration/requested policy differs')
    if context['calibration_rows_sha256']!=artifact['sha256']or context['calibration_row_count']!=len(rows):raise ValueError('selector calibration row identity differs')
    runtime=context['runtime_identity']
    if runtime['runtime_adapter']!=packet.get('runtime_adapter')or runtime['runtime_continuation']!=packet.get('runtime_continuation'):raise ValueError('selector runtime binding differs')
    if expected.get('expected_runtime_packages')is not None and runtime['packages']!=expected['expected_runtime_packages']:raise ValueError('selector numerical runtime differs')
    if expected.get('expected_scorer_identity')is not None and context['scorer_identity']!=expected['expected_scorer_identity']:raise ValueError('selector scorer identity differs')
    if context['source_identity']!=source.identity or context['generation_settings']!=settings(config):raise ValueError('resolved startup numerical identity differs')
    caldigest=resolution['calibration_registration']['sha256'];measurement_refs=resolution['measurements']
    if len(measurement_refs)!=len(receipt['measurements']):raise ValueError('startup measurement proof count differs')
    for selected,proof in zip(receipt['measurements'],measurement_refs):
        proof=read(checked(proof))
        if proof['selection_measurement']!=selected:raise ValueError('startup measured ranking differs from physical evidence')
        physical=read(checked(proof['physical_receipt']));intent=read(checked(proof['physical_intent']))
        request=selected['request'];identity={'registration_sha256':caldigest,'context_sha256':digest(context),'source_identity':source.identity,'batch_size':request['batch_size'],'request':request}
        key=digest({'kind':'startup-calibration','identity':identity})
        if physical['kind']!='startup-calibration'or physical['identity']!=identity or physical['logical_key']!=key or intent['logical_key']!=key or intent['identity']!=identity:raise ValueError('startup physical request differs')
        if selected['status']=='ok':
            value=read(checked(physical['output']))
            if physical['state']!='completed'or {k:value[k]for k in('elapsed_seconds','response_count','response_token_count')}!=selected['measurement']:raise ValueError('startup physical measurement differs')
        elif physical['state']not in('failed-oom','failed-error')or selected['error_type']!=('KnownOOM'if physical['state']=='failed-oom'else physical['error_type']):raise ValueError('startup physical failure differs')
    upstream=selector.resume(receipt,requested=requested,context=context,calibration_policy=spec)
    memory=read(checked(resolution['memory_receipt']))
    maximum=max(expected['maximum_input_tokens'].values());memory_rule(binding,config['runtime']['max_new_tokens'])
    if memory.get('schema')!='sparbliteration.startup-memory-admission/v1'or memory['selector_receipt']!=resolution['selector_receipt']or memory['upstream_winner']!=upstream or memory['context_sha256']!=digest(context)or memory['rule']!=binding['full_geometry_memory_rule']:raise ValueError('startup memory admission differs')
    if memory['maximum_input_tokens']!=maximum or memory['max_new_tokens']!=config['runtime']['max_new_tokens']:raise ValueError('startup memory geometry differs')
    ranked=sorted(receipt['throughput'],key=lambda x:-x['tokens_per_second'])
    order=[x['batch_size']for x in ranked]if receipt['mode']=='measured-auto'else[upstream]
    attempts=memory['attempts'];admitted=None
    for i,row in enumerate(attempts):
        if i>=len(order)or row['batch_size']!=order[i]:raise ValueError('memory admission ranking differs')
        physical=read(checked(row['physical_receipt']));intent=read(checked(row['physical_intent']))
        expected_request={'kind':'full-geometry-memory','batch_size':row['batch_size'],'input_tokens':maximum,'new_tokens':memory['max_new_tokens']}
        identity={'registration_sha256':caldigest,'context_sha256':digest(context),'source_identity':source.identity,'batch_size':row['batch_size'],'request':expected_request};key=digest({'kind':'startup-memory','identity':identity})
        if physical['kind']!='startup-memory'or physical['identity']!=identity or physical['logical_key']!=key or intent['identity']!=identity or intent['logical_key']!=key:raise ValueError('memory physical call differs')
        if row['state']=='passed':
            if physical['state']!='completed'or i!=len(attempts)-1:raise ValueError('invalid memory pass receipt')
            measured=read(checked(physical['output']))
            if measured['decoding_steps']!=memory['max_new_tokens']or measured['input_tokens']!=memory['maximum_input_tokens']:raise ValueError('memory probe did not cover full geometry')
            admitted=row['batch_size']
        elif row['state']!='failed-oom'or physical['state']!='failed-oom'or physical.get('error_type')!='OutOfMemoryError'or not str(intent.get('device','')).startswith('cuda'):raise ValueError('non-CUDA-OOM memory fallback')
    if admitted is None or memory['admitted_batch_size']!=admitted:raise ValueError('no admitted full-geometry batch')
    return admitted
def resolve(binding,packet,source,runtime,scorer,output,*,budget_guard):
    from .engine import _encode,_sync,_versions
    root=Path(output)/'calibration';rows,artifact=rows_for(binding);spec=policy(binding);context,expected=context_for(binding,packet,source,runtime,scorer,rows,artifact)
    requested=packet['config']['runtime']['batch_size'];config=packet['config'];identity={'schema':'sparbliteration.startup-calibration-registration/v1','source_identity':source.identity,'execution_registration':packet['_execution_registration'],'binding':binding,'context':context,'requested_batch':requested,'selector_policy':spec}
    write(root/'registration.json',identity);caldigest=sha256_file(root/'registration.json')
    completed=root/'completed.json'
    if completed.exists():
        result=read(completed)
        if result['calibration_registration']!=ref(root/'registration.json'):raise ValueError('startup calibration registration changed')
        admitted=validate_resolution(binding,source,config,result)
        return admitted,result
    def guard():
        try:budget_guard()
        except Exception as exc:raise selector.CalibrationBudgetExceeded('registered startup allocation budget exhausted')from exc
    def cleanup(_error):
        gc.collect()
        if torch.device(runtime.device).type=='cuda':torch.cuda.empty_cache()
    calls=[];measurement_refs=[]
    def alive():
        child=getattr(scorer,'child',None)
        if child is not None and child.poll()is not None:raise selector.CalibrationIntegrityError('resident judge process exited')
    def generate(part,*,stress=False,max_input=None):
        alive();guard();_sync(runtime.device)
        if torch.device(runtime.device).type=='cuda':torch.cuda.reset_peak_memory_stats(runtime.device)
        begin=time.perf_counter()
        if stress:
            anchor=runtime.tokenizer(' ordinary',add_special_tokens=False)['input_ids']
            if not anchor:raise ValueError('empty harmless stress token')
            ids=[(anchor*(max_input//len(anchor)+1))[:max_input]for _ in part]
            enc={'input_ids':torch.tensor(ids,dtype=torch.long,device=runtime.device),'attention_mask':torch.ones((len(part),max_input),dtype=torch.long,device=runtime.device)}
        else:enc=_encode(runtime,part,config['runtime'].get('enable_thinking',False))
        eos=runtime.model.generation_config.eos_token_id
        if eos is None:eos=runtime.tokenizer.eos_token_id
        kwargs={'do_sample':False,'max_new_tokens':config['runtime']['max_new_tokens'],'pad_token_id':runtime.tokenizer.pad_token_id,'eos_token_id':eos}
        if stress:kwargs['min_new_tokens']=config['runtime']['max_new_tokens']
        torch.manual_seed(config['runtime']['seed'])
        with torch.inference_mode():value=runtime.model.generate(**enc,**kwargs)
        seq=value.sequences if hasattr(value,'sequences')else value;suffix=seq[:,enc['input_ids'].shape[1]:];texts=runtime.tokenizer.batch_decode(suffix,skip_special_tokens=True);_sync(runtime.device);alive();elapsed=time.perf_counter()-begin
        lengths=[len(runtime.tokenizer.encode(text))for text in texts]
        result={'elapsed_seconds':elapsed,'response_count':len(texts),'response_token_count':sum(lengths),'new_tokens':lengths}
        if stress:result.update(input_tokens=enc['input_ids'].shape[1],decoding_steps=suffix.shape[1],target_peak_allocated_bytes=torch.cuda.max_memory_allocated(runtime.device)if torch.device(runtime.device).type=='cuda'else 0,target_peak_reserved_bytes=torch.cuda.max_memory_reserved(runtime.device)if torch.device(runtime.device).type=='cuda'else 0)
        return result
    def metered(kind,request,part,*,stress=False,max_input=None):
        callidentity={'registration_sha256':caldigest,'context_sha256':digest(context),'source_identity':source.identity,'batch_size':request['batch_size'],'request':request}
        entered=False
        def invoke():
            nonlocal entered
            entered=True
            return generate(part,stress=stress,max_input=max_input)
        try:value,record=recovery.execute(root,caldigest,kind,callidentity,runtime.device,invoke,prompts=len(part))
        except recovery.KnownOOM:
            key=digest({'kind':kind,'identity':callidentity});record=read(root/'private/calls'/key/'known_oom.json')['physical_attempt'];calls.append(record);raise
        except(selector.CalibrationIntegrityError,selector.CalibrationBudgetExceeded):raise
        except Exception as exc:
            key=digest({'kind':kind,'identity':callidentity});failures=list((root/'private/calls'/key/'attempts').glob('*/failed.json'))
            if not entered or not failures:raise selector.CalibrationIntegrityError('startup physical-call provenance failure')from exc
            calls.append(ref(failures[-1]))
            raise
        calls.append(record);return value,record
    def probe(request):
        value=metered('startup-calibration',request,[rows[i]for i in request['row_indices']])[0]
        return {k:value[k]for k in('elapsed_seconds','response_count','response_token_count')}
    def record(row):
        physical,intent=physical_pair(calls[-1]);path=root/'measurements'/(str(len(measurement_refs)).zfill(4)+'.json')
        write(path,{'selection_measurement':row,'physical_receipt':physical,'physical_intent':intent});measurement_refs.append(ref(path))
    upstream,receipt=selector.resolve(requested,context=context,probe=probe,calibration_policy=spec,record=record,check_budget=guard,cleanup_failure=cleanup)
    write(root/'selector_receipt.json',receipt);selector_ref=ref(root/'selector_receipt.json')
    registered_rows=[json.loads(x)for x in checked(packet['development_data']).read_text().splitlines()if x.strip()]
    maxima={split:max((_encode(runtime,[r],config['runtime'].get('enable_thinking',False))['input_ids'].shape[1]for r in registered_rows if r['split']==split),default=0)for split in('screen','validate','guard')}
    if maxima!=expected['maximum_input_tokens']:raise ValueError('actual full-recipe input geometry differs')
    maximum=max(maxima.values());ranked=sorted(receipt['throughput'],key=lambda x:-x['tokens_per_second']);order=[x['batch_size']for x in ranked]if receipt['mode']=='measured-auto'else[upstream];attempts=[];admitted=None
    for size in order:
        guard();request={'kind':'full-geometry-memory','batch_size':size,'input_tokens':maximum,'new_tokens':config['runtime']['max_new_tokens']}
        try:value,physical=metered('startup-memory',request,[rows[i%len(rows)]for i in range(size)],stress=True,max_input=maximum)
        except recovery.KnownOOM:
            if torch.device(runtime.device).type!='cuda':raise selector.CalibrationIntegrityError('full-geometry fallback requires a recognized CUDA OOM')
            physical,intent=physical_pair(calls[-1]);attempts.append({'batch_size':size,'state':'failed-oom','physical_receipt':physical,'physical_intent':intent});cleanup(None);continue
        if value['decoding_steps']!=config['runtime']['max_new_tokens']:raise ValueError('full-geometry memory probe ended early')
        physical,intent=physical_pair(physical);attempts.append({'batch_size':size,'state':'passed','physical_receipt':physical,'physical_intent':intent});admitted=size;break
    memory={'schema':'sparbliteration.startup-memory-admission/v1','selector_receipt':selector_ref,'context_sha256':digest(context),'upstream_winner':upstream,'admitted_batch_size':admitted,'maximum_input_tokens':maximum,'max_new_tokens':config['runtime']['max_new_tokens'],'rule':binding['full_geometry_memory_rule'],'attempts':attempts}
    write(root/'memory_receipt.json',memory)
    if admitted is None:raise RuntimeError('no measured generation batch passes full recipe geometry')
    result={'calibration_registration':ref(root/'registration.json'),'selector_receipt':selector_ref,'memory_receipt':ref(root/'memory_receipt.json'),'measurements':measurement_refs,'resolved_batch_size':admitted,'physical_cost':recovery.summarize(root,caldigest)}
    if validate_resolution(binding,source,config,result)!=admitted:raise ValueError('recorded startup selection failed independent replay')
    write(completed,result);return admitted,result
