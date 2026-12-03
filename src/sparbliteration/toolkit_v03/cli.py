"""Command-line interface for portable Sparbliteration runs."""
from __future__ import annotations
import argparse,datetime,fcntl,hashlib,importlib,json,os,re,sys,uuid
from dataclasses import replace
from pathlib import Path
from .config import DEFAULTS,load_config,validate_config
from ..toolkit.data import exclusion_hashes,load_development,rows_hash,validate_rows

def _sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def _json(p):return json.loads(Path(p).read_text())
def _record(p):return {'path':str(Path(p).resolve()),'sha256':_sha(p)}

def _write_once(path,data,mode=0o644):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    blob=(json.dumps(data,sort_keys=True,indent=2)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=blob:raise ValueError('existing immutable file differs: '+str(path))
        return
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,mode)
    with os.fdopen(fd,'wb') as f:f.write(blob)

def _implementation():
    package=Path(__file__).resolve().parents[1]
    paths=[package/'core.py',package/'selection.py',*sorted((package/'toolkit').glob('*.py')),
           *sorted((package/'toolkit_v03').glob('*.py'))]
    return {str(p.relative_to(package)):_sha(p) for p in paths}

def _adapter_plugin(name):
    if name is None:return None
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*',name):raise ValueError('adapter must be an importable Python module name')
    module=importlib.import_module(name)
    origin=getattr(module,'__file__',None)
    if not origin or not Path(origin).is_file():raise ValueError('adapter plugin must have a hashable source file')
    return {'module':name,**_record(origin)}

def _overrides(a):
    result={}
    mappings={'model':('model','id'),'revision':('model','revision'),'local_files_only':('model','local_files_only'),'adapter':('model','adapter_module'),
      'cache_dir':('model','cache_dir'),'data':('data','path'),'exclude_hashes':('data','exclude_hashes_path'),
      'device':('runtime','device'),'dtype':('runtime','dtype'),'batch_size':('runtime','batch_size'),
      'capture_batch_size':('runtime','capture_batch_size'),'batch_size_ceiling':('runtime','batch_size_ceiling'),
      'max_new_tokens':('runtime','max_new_tokens'),'seed':('runtime','seed')}
    for attr,(section,key) in mappings.items():
        value=getattr(a,attr,None)
        if value is not None:result.setdefault(section,{})[key]=value
    if getattr(a,'scorer_device',None) is not None:result.setdefault('scorer',{}).setdefault('kwargs',{})['device']=a.scorer_device
    return result

def _batch(value):
    if value=='auto':return value
    try:n=int(value)
    except ValueError:raise argparse.ArgumentTypeError('use auto or a positive integer')
    if n<1:raise argparse.ArgumentTypeError('use auto or a positive integer')
    return n

def _output_path(value,model):
    if value:return Path(value).expanduser().resolve()
    name=Path(str(model).rstrip('/')).name
    name=re.sub(r'[^A-Za-z0-9_.-]+','-',name).strip('.-') or 'model'
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return (Path.cwd()/'sparbliteration-runs'/name/(stamp+'-'+uuid.uuid4().hex[:8])).resolve()

def _preflight(config,out,*,source=None,fetch_assets=False,check_data=True):
    from ..toolkit.preflight import doctor,require_ready
    return require_ready(doctor(config,out,source=source,check_data=check_data,fetch_assets=fetch_assets))

def prepare(a):
    from ..toolkit.source import resolve_source
    config=load_config(a.config,_overrides(a))
    if not config['model']['id']:raise ValueError('supply a model ID/path or model.id in the config')
    plugin=_adapter_plugin(config['model']['adapter_module'])
    out=_output_path(a.output,config['model']['id'])
    local_source=Path(config['model']['id']).expanduser()
    if local_source.is_dir():
        sp=local_source.resolve()
        if out==sp or out.is_relative_to(sp) or sp.is_relative_to(out):raise ValueError('run output and immutable source must be separate directories')
    initial_preflight=_preflight(config,out,fetch_assets=a.command=='run')
    source=resolve_source(config['model']['id'],revision=config['model']['revision'],local_files_only=config['model']['local_files_only'],cache_dir=config['model']['cache_dir'])
    sp=Path(source.path).resolve()
    if out==sp or out.is_relative_to(sp) or sp.is_relative_to(out):raise ValueError('run output and immutable source must be separate directories')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.plan.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'plan.json').exists():
            plan=_json(out/'plan.json')
            if plan['config']!=config:raise ValueError('output already has a different plan; use resume or a new output directory')
            return restore_plan(out,resolved_source=source)
        rows,metadata=load_development(config)
        private=out/'private';private.mkdir(mode=0o700,exist_ok=True);os.chmod(private,0o700)
        rowfile=private/'development.jsonl';blob=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows).encode()
        if rowfile.exists():
            if rowfile.read_bytes()!=blob:raise ValueError('existing development data differs')
        else:
            fd=os.open(rowfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'wb') as f:f.write(blob)
        _write_once(out/'source_manifest.json',source.manifest)
        _write_once(private/'excluded_hashes.json',sorted(exclusion_hashes(config['data'].get('exclude_hashes_path'))),mode=0o600)
        resolved_preflight=_preflight(config,out,source=source,check_data=False)
        plan={'state':'prepared','schema':'sparbliteration.toolkit-plan/v2','config':config,
              'source':{'path':str(sp),'requested':source.requested,'resolved_revision':source.resolved_revision,'identity':source.identity,'stored_values':source.stored_values,'manifest':_record(out/'source_manifest.json')},
              'data':{**metadata,'private_rows':_record(rowfile),'exclusion_hashes':_record(private/'excluded_hashes.json')},'implementation_sha256':_implementation(),'adapter_plugin':plugin,
              'preflight':{'initial':initial_preflight,'resolved_source':resolved_preflight},
              'scientific_scope':'New standalone development search; not a registered study result or locked benchmark acceptance.'}
        _write_once(out/'plan.json',plan)
        return plan,source,rows,out

def restore_plan(output,resolved_source=None):
    from ..toolkit.source import resolve_source
    out=Path(output).expanduser().resolve();plan=_json(out/'plan.json')
    if plan.get('schema')!='sparbliteration.toolkit-plan/v2' or plan.get('state')!='prepared':raise ValueError('invalid toolkit 0.3 plan')
    validate_config(plan['config'])
    if _adapter_plugin(plan['config']['model']['adapter_module'])!=plan['adapter_plugin']:raise ValueError('adapter plugin changed')
    if plan['implementation_sha256']!=_implementation():raise ValueError('toolkit implementation changed; resume with the original version')
    for ref in (plan['source']['manifest'],plan['data']['private_rows'],plan['data']['exclusion_hashes']):
        if _sha(ref['path'])!=ref['sha256']:raise ValueError('frozen plan evidence changed')
    rows=[json.loads(x) for x in Path(plan['data']['private_rows']['path']).read_text().splitlines() if x.strip()]
    validate_rows(rows,set(_json(plan['data']['exclusion_hashes']['path'])))
    if rows_hash(rows)!=plan['data']['rows_sha256']:raise ValueError('development rows changed')
    source=resolved_source or resolve_source(plan['source']['path'],local_files_only=True)
    if source.identity!=plan['source']['identity']:raise ValueError('source checkpoint changed')
    source=replace(source,requested=plan['source']['requested'],resolved_revision=plan['source']['resolved_revision'])
    return plan,source,rows,out

def _run(plan,source,rows,out,*,retry_interrupted=False):
    from .engine import run
    return run({**plan['config'],'toolkit_plan':_record(out/'plan.json')},rows,source,out,retry_interrupted=retry_interrupted)

def parser():
    p=argparse.ArgumentParser(prog='sparbliterate',description='Search sparse directional weight edits and export a source-preserving checkpoint.')
    p.add_argument('--version',action='version',version='sparbliteration 0.3.0')
    commands=p.add_subparsers(dest='command',required=True)
    q=commands.add_parser('inspect',help='Inspect model architecture without loading its weights')
    q.add_argument('model');q.add_argument('--revision');q.add_argument('--local-files-only',action='store_true');q.add_argument('--cache-dir');q.add_argument('--adapter',help='Import a local architecture-adapter module')
    for name,helptext in [('doctor','Check dependencies, access, data, memory, and disk before model loading'),('plan','Resolve and freeze source, development data, and settings'),('run','Prepare and execute a new search')]:
        q=commands.add_parser(name,help=helptext);q.add_argument('model',nargs='?');q.add_argument('--config');q.add_argument('--output')
        q.add_argument('--revision');q.add_argument('--local-files-only',action='store_true',default=None);q.add_argument('--cache-dir');q.add_argument('--adapter',help='Import a local architecture-adapter module');q.add_argument('--data',help='Custom development JSONL');q.add_argument('--exclude-hashes',help='Held-out prompt SHA256 denylist')
        q.add_argument('--device',help='auto, cpu, or cuda:N');q.add_argument('--dtype',choices=['auto','bfloat16','float16','float32']);q.add_argument('--batch-size',type=_batch);q.add_argument('--capture-batch-size',type=_batch);q.add_argument('--batch-size-ceiling',type=int);q.add_argument('--max-new-tokens',type=int);q.add_argument('--seed',type=int);q.add_argument('--scorer-device',help='same, cpu, or cuda:N')
        if name=='doctor':q.add_argument('--fetch-assets',action='store_true',help='Download and validate required judge/data assets without loading the target')
    q=commands.add_parser('resume',help='Resume an identity-checked prepared run');q.add_argument('output');q.add_argument('--retry-interrupted',action='store_true',help='Explicitly record and retry interrupted physical calls; preserve their unknown prior work')
    q=commands.add_parser('status',help='Show aggregate progress');q.add_argument('output')
    q=commands.add_parser('export',help='Copy a completed champion to a new checkpoint directory');q.add_argument('output');q.add_argument('--destination',required=True)
    q=commands.add_parser('config',help='Print the default JSON configuration');q.add_argument('--output')
    return p

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and not argv[0].startswith('-') and argv[0]not in ('inspect','doctor','plan','run','resume','status','export','config'):argv.insert(0,'run')
    a=parser().parse_args(argv)
    try:
        if a.command=='config':
            if a.output:_write_once(Path(a.output),DEFAULTS);result={'config':str(Path(a.output).resolve())}
            else:result=DEFAULTS
        elif a.command=='inspect':
            from ..toolkit.adapters import inspect_source
            _adapter_plugin(a.adapter)
            result=inspect_source(a.model,revision=a.revision,local_files_only=a.local_files_only,cache_dir=a.cache_dir)
        elif a.command=='doctor':
            from ..toolkit.preflight import doctor
            config=load_config(a.config,_overrides(a))
            if not config['model']['id']:raise ValueError('supply a model ID/path or model.id in the config')
            _adapter_plugin(config['model']['adapter_module'])
            result=doctor(config,Path(a.output).expanduser().resolve() if a.output else None,fetch_assets=a.fetch_assets)
            print(json.dumps(result,sort_keys=True,indent=2,default=str))
            return 0 if result['state']=='ready'else 2
        elif a.command in ('plan','run'):
            plan,source,rows,out=prepare(a)
            result=_run(plan,source,rows,out) if a.command=='run' else {'state':'prepared','plan':_record(out/'plan.json'),'model':plan['source']['requested'],'source_identity':source.identity,'development_counts':plan['data']['counts'],'candidate_count':len(plan['config']['search']['layer_windows'])*len(plan['config']['search']['support_fractions'])*len(plan['config']['search']['scales'])}
        elif a.command=='resume':
            if _json(Path(a.output).expanduser()/'plan.json').get('schema')=='sparbliteration.toolkit-plan/v1':
                from ..toolkit.cli import main as legacy_main
                return legacy_main(argv)
            result=_run(*restore_plan(a.output),retry_interrupted=a.retry_interrupted)
        elif a.command=='status':
            from .engine import status
            result=status(Path(a.output))
        elif a.command=='export':
            from .engine import export_run
            result=export_run(Path(a.output),Path(a.destination))
        print(json.dumps(result,sort_keys=True,indent=2,default=str));return 0
    except (ValueError,RuntimeError,FileNotFoundError,ImportError,OSError) as exc:
        print(f'sparbliterate: {type(exc).__name__}: {exc}',file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
