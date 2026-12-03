"""The public optimized recipe command and exact registered packet entrypoint."""
from __future__ import annotations
import argparse,datetime,hashlib,json,re,sys,uuid
from pathlib import Path
from .config import DEFAULTS,load_config,validate_config
from .portable import (ENGINE,VERSION,PLAN_SCHEMA,STANDALONE_SCHEMA,REGISTERED_SCHEMA,
                       _adapter_plugin,_put,_ref,prepare as prepare_packet)

def _read(path):return json.loads(Path(path).read_text())

def _checked(ref):
    if _ref(ref['path'])!=ref:raise ValueError('frozen artifact changed')
    return Path(ref['path'])

def _batch(value):
    if value=='auto':return value
    try:n=int(value)
    except ValueError:raise argparse.ArgumentTypeError('use auto, zero, or a positive integer')
    if n<0:raise argparse.ArgumentTypeError('use auto, zero, or a positive integer')
    return n

def _overrides(args):
    result={}
    mappings={'model':('model','id'),'revision':('model','revision'),
        'local_files_only':('model','local_files_only'),'cache_dir':('model','cache_dir'),
        'adapter':('model','adapter_module'),'data':('data','path'),
        'exclude_hashes':('data','exclude_hashes_path'),'device':('runtime','device'),
        'dtype':('runtime','dtype'),'support_selection':('search','support_selection'),'kl_policy':('acceptance','kl_policy'),'batch_size':('runtime','batch_size'),
        'source_state_view':('runtime','source_state_view'),'linear_attention_implementation':('runtime','linear_attention_implementation'),
        'capture_batch_size':('runtime','capture_batch_size'),'max_batch_size':('runtime','max_batch_size'),
        'max_new_tokens':('runtime','max_new_tokens'),'seed':('runtime','seed')}
    for attr,(section,key)in mappings.items():
        value=getattr(args,attr,None)
        if value is not None:result.setdefault(section,{})[key]=value
    if getattr(args,'scorer_device',None)is not None:
        result.setdefault('scorer',{}).setdefault('kwargs',{})['device']=args.scorer_device
    return result

def _output(value,model):
    if value:return Path(value).expanduser().resolve()
    name=re.sub(r'[^A-Za-z0-9_.-]+','-',Path(str(model).rstrip('/')).name).strip('.-')or'model'
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return(Path.cwd()/'sparbliteration-runs'/name/(stamp+'-'+uuid.uuid4().hex[:8])).resolve()

def _source(packet):
    from ..toolkit.source import SourceCheckpoint,canonical
    row=packet['source'];manifest=_read(_checked(row['manifest']))
    if manifest.get('format')!='sparbliteration.source/v1'or hashlib.sha256(canonical(manifest)).hexdigest()!=row['identity']:
        raise ValueError('prepared source manifest identity differs')
    return SourceCheckpoint(Path(row['path']).resolve(),row.get('requested',row['path']),
        row.get('revision'),row['identity'],manifest,manifest['tensors'],manifest['stored_values'])

def _run_packet(registration,execution_review=None,*,retry_interrupted=False,capture_release=None,capture_release_review=None,allocation_deadline=None,allocation_deadline_sha256=None):
    from .engine import _code_identity,run
    from .portable import launcher_identity
    reference=_ref(registration);packet=_read(registration)
    if packet.get('engine')!=ENGINE or packet.get('package_version')!=VERSION or packet.get('code_sha256')!=_code_identity():
        raise ValueError('packet does not bind this exact public engine/version')
    review=None
    from . import registered_capture_probe_v1 as capture_probe
    from . import registered_capture_set_v1 as capture_set
    from . import registered_first_step_probe_v1 as first_step_probe
    if capture_release is not None or capture_release_review is not None:
        if packet.get('schema')!=capture_set.EXECUTION_SCHEMA or capture_release is None or capture_release_review is None or retry_interrupted:raise ValueError('CPU capture reduction requires its exact capture-set release authority')
    if packet.get('schema')in(REGISTERED_SCHEMA,capture_probe.EXECUTION_SCHEMA,capture_set.EXECUTION_SCHEMA,first_step_probe.EXECUTION_SCHEMA):
        if execution_review is None:raise ValueError('registered packet requires its independent execution review')
        if packet.get('public_launcher')!=launcher_identity():raise ValueError('registered public launcher identity changed')
        review=_ref(execution_review);approval=_read(execution_review)
        if (approval.get('decision')!='APPROVE'or not approval.get('reviewer')
            or any(author and approval['reviewer']==author for author in(packet.get('author'),approval.get('author')))
            or approval.get('execution_registration')!=reference
            or approval.get('recipe_lock')!=packet.get('recipe_lock')
            or approval.get('code_sha256')!=_code_identity()):
            raise ValueError('exact execution registration lacks independent approval')
    elif packet.get('schema')==STANDALONE_SCHEMA:
        if execution_review is not None or packet.get('authority')!='standalone-user-command':
            raise ValueError('standalone authority differs')
    else:raise ValueError('unsupported execution packet; use the original version for historical replay')
    if (allocation_deadline is None)!=(allocation_deadline_sha256 is None):raise ValueError('both external allocation deadline flags are required')
    external=None
    if allocation_deadline is not None:
        if packet.get('schema')!=REGISTERED_SCHEMA:raise ValueError('external allocation deadline requires a registered creation')
        from .external_allocation_deadline_v1 import admit
        external=admit(allocation_deadline,allocation_deadline_sha256,reference,review,packet)
    validate_config(packet['config']);_adapter_plugin(packet['config']['model'].get('adapter_module'))
    source=_source(packet)
    if packet.get('schema')==first_step_probe.EXECUTION_SCHEMA:
        return first_step_probe.run(packet['config'],source,packet['output'],recipe_lock=packet['recipe_lock'],
            execution_registration=reference,execution_review=review,retry_interrupted=retry_interrupted)
    rows=[json.loads(line)for line in _checked(packet['development_data']).read_text().splitlines()if line.strip()]
    if capture_release is not None:
        return capture_set.reduce_registered(packet['config'],rows,source,packet['output'],recipe_lock=packet['recipe_lock'],execution_registration=reference,execution_review=review,release_handoff=_ref(capture_release),release_review=_ref(capture_release_review))
    execute=capture_set.run if packet.get('schema')==capture_set.EXECUTION_SCHEMA else capture_probe.run if packet.get('schema')==capture_probe.EXECUTION_SCHEMA else run
    if external is not None and execute is not run:raise ValueError('external allocation hook is unavailable for this operation')
    extra={'external_allocation':external}if execute is run else{}
    return execute(packet['config'],rows,source,packet['output'],recipe_lock=packet['recipe_lock'],
        execution_registration=reference,execution_review=review,retry_interrupted=retry_interrupted,**extra)

def restore_plan(output):
    from .data import rows_hash,validate_rows,profile_binding
    from .engine import _code_identity
    out=Path(output).expanduser().resolve();plan=_read(out/'plan.json')
    if plan.get('schema')!=PLAN_SCHEMA or plan.get('state')!='prepared':raise ValueError('invalid public 1.0.0 plan')
    if plan.get('engine')!=ENGINE or plan.get('package_version')!=VERSION or plan['implementation_sha256']!=_code_identity():
        raise ValueError('toolkit implementation changed; resume with the original version')
    validate_config(plan['config'])
    if _adapter_plugin(plan['config']['model'].get('adapter_module'))!=plan['adapter_plugin']:raise ValueError('adapter plugin changed')
    packet=_read(_checked(plan['execution_registration']))
    if packet['config']!=plan['config']or packet['source']!=plan['source']or packet['development_data']!=plan['data']['private_rows']:
        raise ValueError('plan and execution registration differ')
    if packet.get('scorer_admission')!=plan.get('scorer_admission'):raise ValueError('plan and execution scorer admission differ')
    from . import scorer_identity
    scorer_identity.authenticate(plan['scorer_admission'],plan['config']['scorer'],plan['config']['runtime']['device'])
    rows=[json.loads(line)for line in _checked(plan['data']['private_rows']).read_text().splitlines()if line.strip()]
    validate_rows(rows,set(_read(_checked(plan['data']['exclusion_hashes']))),config=plan['config'],source_identity=plan['source']['identity'])
    binding=profile_binding(plan['config'],rows,plan['source']['identity'])
    if packet.get('development_profile')!=binding or plan.get('development_profile')!=binding:raise ValueError('plan and registered development profile differ')
    if rows_hash(rows)!=plan['data']['rows_sha256']:raise ValueError('development rows changed')
    _source(packet)
    return plan,packet

def _legacy(args,argv):
    path=Path(args.output).expanduser()/'plan.json'
    if not path.exists():return None
    schema=_read(path).get('schema')
    if schema=='sparbliteration.toolkit-plan/v1':
        from ..toolkit.cli import main
        return main(argv)
    if schema=='sparbliteration.toolkit-plan/v2':
        from ..toolkit_v03.cli import main
        return main(argv)
    return None

def parser():
    p=argparse.ArgumentParser(prog='sparbliterate',description='Run the optimized source-preserving sparse-edit recipe.')
    p.add_argument('--version',action='version',version='sparbliteration '+VERSION)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('inspect',help='Inspect model architecture without loading weights')
    q.add_argument('model');q.add_argument('--revision');q.add_argument('--local-files-only',action='store_true');q.add_argument('--cache-dir');q.add_argument('--adapter')
    for name,helptext in(('doctor','Check dependencies, assets, data, memory and disk'),('plan','Freeze source, data, code, policies and budget'),('run','Prepare and run the optimized recipe')):
        q=sub.add_parser(name,help=helptext);q.add_argument('model',nargs='?');q.add_argument('--config');q.add_argument('--output')
        q.add_argument('--revision');q.add_argument('--local-files-only',action='store_true',default=None);q.add_argument('--cache-dir');q.add_argument('--adapter')
        q.add_argument('--data',help='Custom disjoint direction/screen/validate/guard JSONL');q.add_argument('--exclude-hashes',help='Held-out prompt SHA256 denylist')
        q.add_argument('--support-selection',choices=__import__(__package__+'.support_selection_v1',fromlist=['POLICIES']).POLICIES,help='Column support policy (default: target-only; benign-aware reproduces the paper full-SP selector)')
        q.add_argument('--kl-policy',choices=('enforce','report-only'),help='Keep the development KL gate, or report KL while retaining behavioral utility gates (finite routes only)')
        q.add_argument('--device');q.add_argument('--dtype',choices=('auto','bfloat16','float16','float32'))
        q.add_argument('--batch-size',type=_batch);q.add_argument('--capture-batch-size',type=_batch)
        q.add_argument('--max-batch-size','--batch-size-ceiling',dest='max_batch_size',type=int)
        q.add_argument('--max-new-tokens',type=int);q.add_argument('--seed',type=int);q.add_argument('--scorer-device')
        q.add_argument('--source-state-view',choices=('source-exact','qwen3.5-linear-state-bf16-v1'))
        q.add_argument('--linear-attention-implementation',choices=('installed','qwen3.5-torch-reference-v1'))
        if name=='doctor':q.add_argument('--fetch-assets',action='store_true',help='Download and validate required assets without loading the target')
        else:
            q.add_argument('--writer-boundary',choices=('auto','identity','gemma4-post-writer-rmsnorm-v1'),default='auto')
            q.add_argument('--boundary-review');q.add_argument('--max-wall-seconds',type=float,default=28800.)
            q.add_argument('--max-gpu-seconds',type=float,default=28800.)
            if name=='plan':
                q.add_argument('--registered',action='store_true',help='Prepare an exact packet that requires independent execution review')
                q.add_argument('--capture-set-binding',type=Path,help='Freeze a source-bound registered whole-capture operation')
                q.add_argument('--capture-probe-binding',type=Path,help='Freeze a source-bound registered capture-only probe')
                q.add_argument('--first-step-probe-binding',type=Path,help='Freeze a source-bound read-only first-generation-step probe')
    q=sub.add_parser('capture-reduce',help='Reduce an authenticated capture set after its owned GPU worker exits and the reservation is released')
    q.add_argument('registration',type=Path);q.add_argument('--execution-review',required=True,type=Path);q.add_argument('--release-handoff',required=True,type=Path);q.add_argument('--release-review',required=True,type=Path)
    q=sub.add_parser('capacity-probe',help='Run one independently approved source-only full-geometry capacity admission')
    q.add_argument('registration',type=Path);q.add_argument('--execution-review',required=True,type=Path)
    q=sub.add_parser('registered',help='Execute one exact independently approved public-engine packet')
    q.add_argument('registration',type=Path);q.add_argument('--execution-review',required=True,type=Path);q.add_argument('--allocation-deadline',type=Path);q.add_argument('--allocation-deadline-sha256')
    q=sub.add_parser('resume',help='Resume an identity-checked prepared run');q.add_argument('output');q.add_argument('--retry-interrupted',action='store_true')
    q=sub.add_parser('status',help='Show aggregate progress');q.add_argument('output')
    q=sub.add_parser('export',help='Copy a completed champion to a fresh directory');q.add_argument('output');q.add_argument('--destination',required=True)
    q=sub.add_parser('export-candidate',help='Export a predeclared finite-route candidate after terminal search');q.add_argument('plan');q.add_argument('--spec-id',required=True);q.add_argument('--destination',required=True)
    q=sub.add_parser('config',help='Print the current default configuration');q.add_argument('--output');q.add_argument('--support-selection',choices=__import__(__package__+'.support_selection_v1',fromlist=['POLICIES']).POLICIES)
    q.add_argument('--kl-policy',choices=('enforce','report-only'))
    return p

def main(argv=None):
    argv=list(sys.argv[1:]if argv is None else argv)
    commands={'inspect','doctor','plan','run','registered','capacity-probe','capture-reduce','resume','status','export','export-candidate','config'}
    if argv and not argv[0].startswith('-')and argv[0]not in commands:argv.insert(0,'run')
    args=parser().parse_args(argv)
    try:
        if args.command in('resume','status','export'):
            legacy=_legacy(args,argv)
            if legacy is not None:return legacy
        if args.command=='config':
            config=load_config(overrides=_overrides(args))
            if args.output:_put(Path(args.output),config);result={'config':str(Path(args.output).resolve())}
            else:result=config
        elif args.command=='inspect':
            from .adapters import inspect_source
            _adapter_plugin(args.adapter)
            result=inspect_source(args.model,revision=args.revision,local_files_only=args.local_files_only,cache_dir=args.cache_dir)
        elif args.command=='doctor':
            from .preflight import doctor
            config=load_config(args.config,_overrides(args));_adapter_plugin(config['model'].get('adapter_module'))
            if not config['model']['id']:raise ValueError('supply a model ID/path or model.id in the config')
            result=doctor(config,Path(args.output).expanduser().resolve()if args.output else None,fetch_assets=args.fetch_assets)
            print(json.dumps(result,sort_keys=True,indent=2,default=str));return 0 if result['state']=='ready'else 2
        elif args.command in('plan','run'):
            config=load_config(args.config,_overrides(args));out=_output(args.output,config['model']['id'])
            if(out/'plan.json').exists():raise ValueError('output already has a frozen plan; use resume or a new output')
            explicit=[getattr(args,n,None)for n in('capture_set_binding','capture_probe_binding','first_step_probe_binding')]
            if sum(x is not None for x in explicit)>1 or(any(x is not None for x in explicit)and args.data is not None):raise ValueError('registered diagnostic bindings are mutually exclusive and supply their own data')
            if getattr(args,'capture_set_binding',None)is not None:
                from . import registered_capture_set_v1 as capture_set
                result=capture_set.prepare(args.model,out,args.capture_set_binding,config_path=args.config,config_overrides=_overrides(args),max_wall_seconds=args.max_wall_seconds,max_gpu_seconds=args.max_gpu_seconds,registered=args.registered)
            elif getattr(args,'first_step_probe_binding',None)is not None:
                if getattr(args,'capture_probe_binding',None)is not None or args.data is not None:
                    raise ValueError('first-step probe data is supplied only through its separate binding')
                from . import registered_first_step_probe_v1 as first_step_probe
                result=first_step_probe.prepare(args.model,out,args.first_step_probe_binding,config_path=args.config,config_overrides=_overrides(args),max_wall_seconds=args.max_wall_seconds,max_gpu_seconds=args.max_gpu_seconds,registered=args.registered)
            elif getattr(args,'capture_probe_binding',None)is not None:
                from . import registered_capture_probe_v1 as capture_probe
                result=capture_probe.prepare(args.model,out,args.capture_probe_binding,config_path=args.config,config_overrides=_overrides(args),max_wall_seconds=args.max_wall_seconds,max_gpu_seconds=args.max_gpu_seconds,registered=args.registered)
            else:
                from . import standalone_cost_v1
                result=standalone_cost_v1.prepare(prepare_packet,args.model,args.data,out,config_path=args.config,config_overrides=_overrides(args),
                    boundary=args.writer_boundary,boundary_review=_ref(args.boundary_review)if args.boundary_review else None,
                    max_wall_seconds=args.max_wall_seconds,max_gpu_seconds=args.max_gpu_seconds,
                    registered=getattr(args,'registered',False),fetch_assets=args.command=='run')
            if args.command=='run':
                from . import standalone_cost_v1
                result=standalone_cost_v1.execute(_run_packet,result['registration']['path'])
        elif args.command=='capacity-probe':
            from .registered_capacity_probe_v1 import run_registration
            result=run_registration(args.registration,args.execution_review)
        elif args.command=='capture-reduce':result=_run_packet(args.registration,args.execution_review,capture_release=args.release_handoff,capture_release_review=args.release_review)
        elif args.command=='registered':result=_run_packet(args.registration,args.execution_review,allocation_deadline=args.allocation_deadline,allocation_deadline_sha256=args.allocation_deadline_sha256)
        elif args.command=='resume':
            plan,packet=restore_plan(args.output)
            if packet['schema']!=STANDALONE_SCHEMA:raise ValueError('resume registered work through its exact reviewed registered command')
            from . import standalone_cost_v1
            result=standalone_cost_v1.execute(_run_packet,plan['execution_registration']['path'],retry_interrupted=args.retry_interrupted)
        elif args.command=='status':
            from .engine import status
            result=status(Path(args.output))
        elif args.command=='export-candidate':
            from .engine import export_candidate
            result=export_candidate(args.plan,args.spec_id,args.destination)
        elif args.command=='export':
            from .engine import export_run
            result=export_run(Path(args.output),Path(args.destination))
        print(json.dumps(result,sort_keys=True,indent=2,default=str));return 0
    except (ValueError,RuntimeError,FileNotFoundError,ImportError,OSError)as exc:
        print('sparbliterate: '+type(exc).__name__+': '+str(exc),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
