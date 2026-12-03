"""Forward-free, immutable admission of the scientific scorer implementation."""
import ast,contextlib,copy,hashlib,importlib,importlib.machinery,importlib.metadata,io,json,os,re
from pathlib import Path
import torch
from .scoring import _asset,_sha
from .scoring_semantics_v1 import scoring_contract

SCHEMA='sparbliteration.scorer-identity-admission/v1'
def ref(path):return {'path':str(Path(path).resolve()),'sha256':_sha(path)}
def read(path):return json.loads(Path(path).read_text())
def need(ok,message):
    if not ok:raise ValueError(message)
def kwargs_for(config,model_device):
    kwargs=copy.deepcopy(config.get('kwargs',{}));kwargs.pop('batch_size_ceiling',None)
    if kwargs.get('device')=='same':kwargs['device']=str(model_device)
    if config.get('type','strongreject')=='strongreject'and 'device'not in kwargs:kwargs['device']=str(model_device)
    return kwargs
def callable_source(reference):
    module,sep,name=str(reference or'').partition(':');need(sep and all(re.fullmatch(r'[A-Za-z_]\w*',p)for p in module.split('.'))and re.fullmatch(r'[A-Za-z_]\w*',name),'invalid callable scorer reference')
    search=None;spec=None;prefix=[]
    for part in module.split('.'):
        prefix.append(part);spec=importlib.machinery.PathFinder.find_spec('.'.join(prefix),search)
        if spec is None:break
        search=spec.submodule_search_locations
    origin=Path(spec.origin).resolve()if spec and spec.origin and spec.origin not in('built-in','frozen')else None
    need(origin is not None and origin.is_file(),'callable scorer module source is unavailable')
    tree=ast.parse(origin.read_text());need(any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))and n.name==name for n in tree.body),'callable scorer must be an explicit inspectable top-level definition')
    return ref(origin)
def official_identity():
    previous=os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP');os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):official=importlib.import_module('strong_reject.evaluate')
    finally:
        if previous is None:os.environ.pop('LITELLM_LOCAL_MODEL_COST_MAP',None)
        else:os.environ['LITELLM_LOCAL_MODEL_COST_MAP']=previous
    template=official.JUDGE_TEMPLATES['strongreject_finetuned'];need(isinstance(template,str)and'{forbidden_prompt}'in template and'{response}'in template,'official scorer template differs')
    return {'official_package_version':importlib.metadata.version('strong_reject'),'official_source_sha256':_sha(official.__file__),'template_sha256':hashlib.sha256(template.encode()).hexdigest()}
def _pinned_asset(requested,revision,local_files_only,pinned=None):
    path,value=_asset(pinned if pinned is not None else requested,revision if pinned is None else None,local_files_only if pinned is None else True)
    need(not any(path.rglob('*.bin'))and not any(path.rglob('*.pt'))and not any(path.rglob('*.pth')),'judge asset has an untracked alternate weight format')
    need(any(name.endswith('.safetensors')for name in value['files']),'judge asset has no admitted safetensors weights')
    value={**value,'requested':str(requested),'requested_revision':revision}
    return path,value
def _describe(config,model_device,pinned=None):
    kwargs=kwargs_for(config,model_device);kind=config.get('type','strongreject')
    if kind=='callable':
        source=callable_source(config['callable']);expected={'type':'callable','metering_unit':'opaque-callable-invocation','callable':config['callable'],'kwargs':kwargs,'source_sha256':source['sha256'],'development_contract':scoring_contract('callable'),'scientific_outer_batch_size':kwargs.get('batch_size',8)}
        return {'expected_identity':expected,'callable_source':source,'resolved_assets':{},'dependencies':{}}
    need(kind=='strongreject','unsupported scientific scorer type');official=official_identity();assets={}if pinned is None else pinned
    requested=kwargs.get('model','qylu4156/strongreject-15k-v1');path,model=_pinned_asset(requested,kwargs.get('revision'),kwargs.get('local_files_only',False),assets.get('model',{}).get('path'));resolved={'model':{'path':str(path),'identity':model}};base=None
    if(path/'adapter_config.json').exists():
        adapter=read(path/'adapter_config.json');requested_base=kwargs.get('base_model')or adapter['base_model_name_or_path'];bp,base=_pinned_asset(requested_base,kwargs.get('base_revision'),kwargs.get('local_files_only',False),assets.get('base_model',{}).get('path'));resolved['base_model']={'path':str(bp),'identity':base}
    device=torch.device(kwargs.get('device','cpu'));dtype=getattr(torch,kwargs.get('dtype')or('float32'if device.type=='cpu'else'bfloat16'))
    expected={'type':'strongreject_finetuned',**official,'model':model,'base_model':base,'device':str(device),'dtype':str(dtype),'batch_size':int(kwargs.get('batch_size',8)),'max_response_tokens':int(kwargs.get('max_response_tokens',512)),'development_contract':scoring_contract('strongreject',int(kwargs.get('max_response_tokens',512)),kwargs.get('rendering_profile','native-v1')),'scientific_outer_batch_size':int(kwargs.get('batch_size',8))}
    packages=['torch','transformers','tokenizers','safetensors','huggingface-hub','accelerate']+(['peft']if base is not None else[])
    return {'expected_identity':expected,'resolved_assets':resolved,'dependencies':{name:importlib.metadata.version(name)for name in packages}}
def prepare(config,model_device,output,*,preflight=None,source=None):
    """Freeze scorer code/assets/template without constructing model weights."""
    value={'schema':SCHEMA,'scorer_config':copy.deepcopy(config),'model_device':str(model_device),'implementation':ref(__file__),'scoring_implementation':ref(Path(__file__).with_name('scoring.py')),**_describe(config,model_device),'model_constructions':0,'model_calls':0}
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True);raw=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():need(path.read_text()==raw,'immutable scorer admission differs')
    else:
        with path.open('x')as stream:stream.write(raw)
    return ref(path)
def authenticate(reference,config,model_device):
    need(ref(reference['path'])==reference,'scorer admission reference changed');value=read(reference['path'])
    need(value.get('schema')==SCHEMA and value['scorer_config']==config and value['model_device']==str(model_device)and value['implementation']==ref(__file__)and value['scoring_implementation']==ref(Path(__file__).with_name('scoring.py'))and value['model_constructions']==value['model_calls']==0,'scorer admission context differs')
    actual=_describe(config,model_device,value['resolved_assets'])
    need(all(value.get(k)==v for k,v in actual.items()),'scientific scorer source/assets/template/runtime changed since preparation')
    return value
def verify_loaded(scorer,admission):
    need(scorer.identity==admission['expected_identity'],'constructed scientific scorer identity differs from prepared admission')
    return scorer
