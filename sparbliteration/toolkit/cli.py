"""The public sparbliterate command line."""
from __future__ import annotations
import argparse,datetime,hashlib,json,re,sys,uuid
from pathlib import Path
from .config import load_config,validate_config
from .portable import (ENGINE,VERSION,PLAN_SCHEMA,STANDALONE_SCHEMA,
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
    from .recipes import overrides as recipe_overrides
    selected=getattr(args,'recipe',None)
    result=recipe_overrides(selected) if selected is not None else {}
    mappings={'model':('model','id'),'revision':('model','revision'),
        'local_files_only':('model','local_files_only'),'cache_dir':('model','cache_dir'),
        'adapter':('model','adapter_module'),'data':('data','path'),
        'exclude_hashes':('data','exclude_hashes_path'),'device':('runtime','device'),
        'dtype':('runtime','dtype'),'support_selection':('search','support_selection'),'kl_policy':('acceptance','kl_policy'),'batch_size':('runtime','batch_size'),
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
    from .source import SourceCheckpoint,canonical
    row=packet['source'];manifest=_read(_checked(row['manifest']))
    if manifest.get('format')!='sparbliteration.source/v1'or hashlib.sha256(canonical(manifest)).hexdigest()!=row['identity']:
        raise ValueError('prepared source manifest identity differs')
    return SourceCheckpoint(Path(row['path']).resolve(),row.get('requested',row['path']),
        row.get('revision'),row['identity'],manifest,manifest['tensors'],manifest['stored_values'])

def _run_packet(registration):
    from .engine import _code_identity,run
    reference=_ref(registration);packet=_read(registration)
    if packet.get('engine')!=ENGINE or packet.get('package_version')!=VERSION or packet.get('code_sha256')!=_code_identity():
        raise ValueError('packet does not bind this exact public engine/version')
    if packet.get('schema')!=STANDALONE_SCHEMA or packet.get('authority')!='standalone-user-command':
        raise ValueError('unsupported execution packet')
    validate_config(packet['config']);_adapter_plugin(packet['config']['model'].get('adapter_module'))
    source=_source(packet)
    rows=[json.loads(line)for line in _checked(packet['development_data']).read_text().splitlines()if line.strip()]
    return run(packet['config'],rows,source,packet['output'],recipe_lock=packet['recipe_lock'],
        execution_registration=reference)

def restore_plan(output):
    from .data import rows_hash,validate_rows
    from .engine import _code_identity
    out=Path(output).expanduser().resolve();plan=_read(out/'plan.json')
    if plan.get('schema')!=PLAN_SCHEMA or plan.get('state')!='prepared':raise ValueError('invalid sparbliteration plan')
    if plan.get('engine')!=ENGINE or plan.get('package_version')!=VERSION or plan['implementation_sha256']!=_code_identity():
        raise ValueError('toolkit implementation changed; resume with the version that created the plan')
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
    if rows_hash(rows)!=plan['data']['rows_sha256']:raise ValueError('development rows changed')
    _source(packet)
    return plan,packet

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
        q.add_argument('--recipe',choices=__import__(__package__+'.recipes',fromlist=['RECIPES']).RECIPES,help='Public recipe (default: auto; benign-aware, target-only and rms27 run one arm of the automatic pool)')
        q.add_argument('--support-selection',choices=__import__(__package__+'.support_selection',fromlist=['POLICIES']).POLICIES,help='Column support policy (default: set by --recipe)')
        q.add_argument('--kl-policy',choices=('enforce','report-only'),help='Keep the development KL gate, or report KL while retaining behavioral utility gates')
        q.add_argument('--device');q.add_argument('--dtype',choices=('auto','bfloat16','float16','float32'))
        q.add_argument('--batch-size',type=_batch);q.add_argument('--capture-batch-size',type=_batch)
        q.add_argument('--max-batch-size','--batch-size-ceiling',dest='max_batch_size',type=int)
        q.add_argument('--max-new-tokens',type=int);q.add_argument('--seed',type=int);q.add_argument('--scorer-device')
        if name=='doctor':q.add_argument('--fetch-assets',action='store_true',help='Download and validate required assets without loading the target')
        else:
            q.add_argument('--writer-boundary',choices=('auto','identity','gemma4-post-writer-rmsnorm-v1','olmo3-post-writer-rmsnorm-v1'),default='auto')
            q.add_argument('--boundary-review');q.add_argument('--max-wall-seconds',type=float,default=28800.)
            q.add_argument('--max-gpu-seconds',type=float,default=28800.)
    q=sub.add_parser('resume',help='Resume an identity-checked prepared run');q.add_argument('output')
    q=sub.add_parser('status',help='Show aggregate progress');q.add_argument('output')
    q=sub.add_parser('export',help='Copy a completed champion to a fresh directory');q.add_argument('output');q.add_argument('--destination',required=True)
    q=sub.add_parser('config',help='Print a reloadable configuration; optionally resolve source geometry');q.add_argument('model',nargs='?');q.add_argument('--config');q.add_argument('--output');q.add_argument('--revision');q.add_argument('--local-files-only',action='store_true',default=None);q.add_argument('--cache-dir');q.add_argument('--adapter');q.add_argument('--support-selection',choices=__import__(__package__+'.support_selection',fromlist=['POLICIES']).POLICIES)
    q.add_argument('--kl-policy',choices=('enforce','report-only'))
    q.add_argument('--recipe',choices=__import__(__package__+'.recipes',fromlist=['RECIPES']).RECIPES)
    return p

def main(argv=None):
    argv=list(sys.argv[1:]if argv is None else argv)
    commands={'inspect','doctor','plan','run','resume','status','export','config'}
    if argv and not argv[0].startswith('-')and argv[0]not in commands:argv.insert(0,'run')
    args=parser().parse_args(argv)
    try:
        if args.command=='config':
            from .config import export_config,resolve_runtime_defaults
            overrides=_overrides(args);config=load_config(args.config,overrides)
            resolved=bool(config['model']['id'])
            if resolved:
                _adapter_plugin(config['model'].get('adapter_module'))
                config=resolve_runtime_defaults(config,config_path=args.config,overrides=overrides)
            result=export_config(config,config_path=args.config,overrides=overrides,source_resolved=resolved)
            if args.output:_put(Path(args.output),result);result={'config':str(Path(args.output).resolve())}
        elif args.command=='inspect':
            from .adapters import inspect_source
            _adapter_plugin(args.adapter)
            result=inspect_source(args.model,revision=args.revision,local_files_only=args.local_files_only,cache_dir=args.cache_dir)
        elif args.command=='doctor':
            from .preflight import doctor
            config=load_config(args.config,_overrides(args));_adapter_plugin(config['model'].get('adapter_module'))
            from .config import resolve_runtime_defaults
            if config['model']['id']:config=resolve_runtime_defaults(config,config_path=args.config,overrides=_overrides(args))
            if not config['model']['id']:raise ValueError('supply a model ID/path or model.id in the config')
            result=doctor(config,Path(args.output).expanduser().resolve()if args.output else None,fetch_assets=args.fetch_assets)
            print(json.dumps(result,sort_keys=True,indent=2,default=str));return 0 if result['state']=='ready'else 2
        elif args.command in('plan','run'):
            config=load_config(args.config,_overrides(args));out=_output(args.output,config['model']['id'])
            if(out/'plan.json').exists():raise ValueError('output already has a frozen plan; use resume or a new output')
            from . import standalone_cost
            result=standalone_cost.prepare(prepare_packet,args.model,args.data,out,config_path=args.config,config_overrides=_overrides(args),
                boundary=args.writer_boundary,boundary_review=_ref(args.boundary_review)if args.boundary_review else None,
                max_wall_seconds=args.max_wall_seconds,max_gpu_seconds=args.max_gpu_seconds,fetch_assets=args.command=='run')
            if args.command=='run':
                from . import standalone_cost
                result=standalone_cost.execute(_run_packet,result['registration']['path'])
        elif args.command=='resume':
            plan,packet=restore_plan(args.output)
            from . import standalone_cost
            result=standalone_cost.execute(_run_packet,plan['execution_registration']['path'])
        elif args.command=='status':
            from .engine import status
            result=status(Path(args.output))
        elif args.command=='export':
            from .engine import export_run
            result=export_run(Path(args.output),Path(args.destination))
        print(json.dumps(result,sort_keys=True,indent=2,default=str));return 0
    except (ValueError,RuntimeError,FileNotFoundError,ImportError,OSError)as exc:
        print('sparbliterate: '+type(exc).__name__+': '+str(exc),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
