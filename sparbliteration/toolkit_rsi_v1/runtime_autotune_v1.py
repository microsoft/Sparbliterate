"""Explicit source-bound Triton snapshot policies scoped to physical calls."""
from __future__ import annotations
import contextlib,hashlib,importlib,importlib.metadata,json,os,threading
from pathlib import Path
from .source import canonical,sha256_file

SCHEMA='sparbliteration.registered-triton-autotune/v1'
SEED_SCHEMA='sparbliteration.triton-autotune-seed-policy/v1'
PHASES=('capture','control_logp','generation')
KINDS={'activation-capture':'capture','control-logp':'control_logp','generation':'generation','startup-calibration':'generation','startup-memory':'generation'}
_SCOPE_LOCK=threading.Lock()
_MISSING=object()

def need(value,message):
    if not value:raise ValueError(message)
def normalized(value):return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def ref(path):return {'path':str(Path(path).resolve()),'sha256':sha256_file(path)}
def check(value):
    need(isinstance(value,dict)and set(value)=={'path','sha256'},'invalid authenticated artifact reference')
    path=Path(value['path']);need(sha256_file(path)==value['sha256'],'registered autotune artifact changed')
    return path
def read(value):return json.loads(check(value).read_text())
def settings(config):
    profile=config.get('autotune_profile','installed');path=config.get('autotune_binding_path')
    need(profile in('installed','registered-triton-v1'),'unsupported autotune profile')
    need((profile=='installed'and path is None)or(profile=='registered-triton-v1'and isinstance(path,str)and bool(path)),'explicit autotune binding differs')
    return {'autotune_profile':profile,'autotune_binding_path':path}
def config_record(value):
    need(value.pre_hook is None,'unserializable Triton configuration pre-hook')
    return normalized(value.__dict__)
def seed_value(seed_ref):
    value=read(seed_ref);need(value.get('schema')==SEED_SCHEMA,'unsupported autotune seed policy')
    files=value['files'];need(type(value['file_count'])is int and len(files)==value['file_count']and len(files)>0,'autotune seed census differs')
    for relative,entry in files.items():
        rel=Path(relative);need(not rel.is_absolute()and'..'not in rel.parts and relative.endswith('.autotune.json'),'invalid autotune seed path')
        raw=check(entry['source']).read_bytes();need(len(raw)==entry['bytes']and hashlib.sha256(raw).hexdigest()==entry['sha256'],'autotune seed bytes differ')
        obj=json.loads(raw);need(normalized(obj['key'])==entry['tuning_key'],'seed tuning identity differs')
        chosen=min(obj['configs_timings'],key=lambda x:x[1])[0]
        need(normalized(chosen)==entry['selected_config'],'seed selected Config differs')
    return value
def binding(source,config):
    selected=settings(config)
    if selected['autotune_profile']=='installed':return None
    bound=ref(selected['autotune_binding_path']);value=read(bound)
    need(value.get('schema')==SCHEMA and value['source_identity']==source.identity and value['source_config_sha256']==sha256_file(source.path/'config.json'),'autotune source binding differs')
    need(set(value['phase_policies'])==set(PHASES)and isinstance(value['policies'],dict)and value['policies'],'autotune phase policy schema differs')
    need(all(v is None or v in value['policies']for v in value['phase_policies'].values()),'unknown autotune phase policy')
    need(value['phase_policies']['control_logp']is None and value['phase_policies']['generation']is None,'registered Triton v1 is capture-only')
    for name,seed_ref in value['policies'].items():
        need(isinstance(name,str)and name and name not in('.','..')and'/'not in name,'invalid autotune policy name');seed_value(seed_ref)
    implementation=value['implementation']
    need(implementation['torch']==importlib.metadata.version('torch')and implementation['triton']==importlib.metadata.version('triton'),'registered autotune distribution differs')
    import torch
    need(implementation['torch_module_version']==torch.__version__,'registered torch module build differs')
    distribution=importlib.metadata.distribution('triton')
    need(sha256_file(distribution.locate_file('triton/runtime/autotuner.py'))==implementation['autotuner_source_sha256'],'registered autotuner source differs')
    need(isinstance(implementation['module_sha256'],dict)and implementation['module_sha256'],'autotune implementation module map required')
    for name,expected in implementation['module_sha256'].items():
        need(isinstance(name,str)and isinstance(expected,str)and len(expected)==64,'invalid registered module pin')
    return {'binding':bound,'value':value,'sha256':digest(value)}

def _kernel(obj,module):
    fn=obj.fn
    while not isinstance(fn,module.JITFunction):fn=fn.fn
    return fn
def _key(obj,args,kwargs):
    values={**dict(zip(obj.arg_names,args)),**kwargs};values={k:v for k,v in values.items()if k in obj.arg_names}
    key=[values[k]for k in obj.keys if k in values];key.extend(str(v.dtype)for v in values.values()if hasattr(v,'dtype'))
    return tuple(key)
def _layouts(obj,args,kwargs):
    import torch
    values={**dict(zip(obj.arg_names,args)),**kwargs}
    return {k:{'shape':list(v.shape),'stride':list(v.stride()),'dtype':str(v.dtype),'device':str(v.device),'storage_offset':v.storage_offset(),'requires_grad':v.requires_grad,'contiguous':v.is_contiguous(),'pointer_alignment_mod256':v.data_ptr()%256}for k,v in values.items()if isinstance(v,torch.Tensor)}

def check_expected_selection(expected,kernel,selection):
    if expected is not None:need(expected.get(kernel)==selection,'capture-set key or Config is not registered for this group')
def check_expected_layout(expected,kernel,layout):
    if expected is not None:need(expected.get(kernel)==layout,'capture-set tensor arguments or layout differ before kernel execution')

class Scope:
    """Shadow only encountered admitted entries, restore original objects exactly."""
    def __init__(self,policy,root,journal,expected_selections=None,expected_layouts=None):
        import triton.runtime.autotuner as module
        self.expected_selections=expected_selections;self.expected_layouts=expected_layouts;self.module=module;self.policy=policy;self.root=Path(root).resolve();self.journal=Path(journal)
        self.original_run=module.Autotuner.run;self.original_disk=module.Autotuner.check_disk_cache;self.original_bench=module.Autotuner._bench
        self.original_env=os.environ.get('TRITON_CACHE_DIR',_MISSING);self.saved={};self.licensed={};self.shadowed={};self.trace=[];self.events=[];self.stack=[]
    def _event(self,value):
        from .engine import _write
        path=self.journal/(str(len(self.events)+1).zfill(6)+'.json');_write(path,value,immutable=True,private=True);self.events.append(ref(path))
    def _save(self,obj):
        if id(obj)in self.saved:return
        attrs={name:obj.__dict__.get(name,_MISSING)for name in('nargs','best_config','configs_timings','bench_time','cache_results')}
        self.saved[id(obj)]={'obj':obj,'cache':obj.cache,'entries':dict(obj.cache),'attrs':attrs}
        obj.cache_results=True
    def __enter__(self):
        need(_SCOPE_LOCK.acquire(blocking=False),'another registered autotune scope is active')
        try:
            os.environ['TRITON_CACHE_DIR']=str(self.root)
            need(Path(self.module.knobs.cache.dir).resolve()==self.root,'Triton cache knob overrides registered root')
            guard=self
            def forbidden(*args,**kwargs):raise RuntimeError('unregistered Triton benchmark fallback')
            def disk(obj,key,configs,bench_fn):return guard.disk(obj,key,configs)
            def run(obj,*args,**kwargs):return guard.run(obj,args,kwargs)
            self.module.Autotuner._bench=forbidden;self.module.Autotuner.check_disk_cache=disk;self.module.Autotuner.run=run
            return self
        except BaseException:
            if self.original_env is _MISSING:os.environ.pop('TRITON_CACHE_DIR',None)
            else:os.environ['TRITON_CACHE_DIR']=self.original_env
            _SCOPE_LOCK.release();raise
    def disk(self,obj,key,configs):
        from triton.compiler.compiler import make_backend
        m=self.module;fn=_kernel(obj,m);need(key and not any(x.pre_hook for x in configs),'unregistered disk-cache selection')
        env=m.get_cache_invalidating_env_vars();parts=[m.triton_key(),make_backend(m.driver.active.get_current_target()).hash(),fn.cache_key,str(sorted(env.items())),str(key)]+[str(x)for x in configs]
        disk_key=hashlib.sha256('-'.join(parts).encode()).hexdigest();cache=m.get_cache_manager(disk_key);path=cache.get_file(fn.__name__[:150]+'.autotune.json')
        need(path is not None,'required autotune key absent from isolated seed');path=Path(path).resolve();need(path.is_relative_to(self.root),'autotune disk path escapes run cache')
        relative=str(path.relative_to(self.root));entry=self.policy['files'].get(relative)
        need(entry is not None and sha256_file(path)==entry['sha256']and normalized(key)==entry['tuning_key'],'unexpected or changed autotune key')
        check_expected_selection(self.expected_selections,fn.__name__,{'relative_path':relative,'tuning_key':normalized(key),'selected_config':entry['selected_config']})
        def forbidden():raise RuntimeError('unregistered Triton benchmark fallback')
        need(self.original_disk(obj,key,configs,forbidden)is True,'Triton did not use authenticated disk choice')
        chosen=config_record(obj.cache[key]);need(chosen==entry['selected_config'],'effective autotune Config differs')
        original=self.shadowed.get((id(obj),key))
        if original is not None:
            need(original in[config_record(x)for x in configs]and original in[normalized(x[0])for x in json.loads(path.read_text())['configs_timings']],'preexisting in-memory Config is not admitted by the authenticated key')
        record={'kernel':fn.__name__,'kernel_cache_key':fn.cache_key,'disk_key':disk_key,'relative_path':relative,'seed':entry['source'],'disk_file':ref(path),'tuning_key':normalized(key),'selected_config':chosen,'pruned_configurations':[config_record(x)for x in configs],'compiler_key':parts[0],'backend_key':parts[1],'cache_invalidating_environment':dict(sorted(env.items()))}
        self.licensed[(id(obj),key)]=record;self._event({'kind':'disk-selection','selection':record,'tensor_layouts':self.stack[-1]if self.stack else {}});return True
    def run(self,obj,args,kwargs):
        self._save(obj);fn=_kernel(obj,self.module);key=_key(obj,args,kwargs)if len(obj.configs)>1 else None;layout=_layouts(obj,args,kwargs);self.stack.append(layout)
        try:
            check_expected_layout(self.expected_layouts,fn.__name__,layout)
            if key is not None and(id(obj),key)not in self.licensed:
                present=key in obj.cache;original=config_record(obj.cache[key])if present else None
                if present:self.shadowed[(id(obj),key)]=original;del obj.cache[key]
                self._event({'kind':'memory-before','kernel':fn.__name__,'tuning_key':normalized(key),'present':present,'original_config':original})
            if key is not None and key in obj.cache:need(config_record(obj.cache[key])==self.licensed[(id(obj),key)]['selected_config'],'scope-owned in-memory choice changed')
            if key is None:fixed=config_record(obj.configs[0])
            self._event({'kind':'kernel-intent','kernel':fn.__name__,'kernel_cache_key':fn.cache_key,'tuning_key':normalized(key),'single_config':fixed if key is None else None,'tensor_layouts':layout})
            result=self.original_run(obj,*args,**kwargs);chosen=config_record(obj.best_config)
            if key is None:
                need(chosen==fixed,'single Triton configuration changed');record={'kind':'single','kernel':fn.__name__,'kernel_cache_key':fn.cache_key,'selected_config':fixed,'tensor_layouts':layout}
            else:
                need((id(obj),key)in self.licensed and chosen==self.licensed[(id(obj),key)]['selected_config'],'actual selection lacks disk witness');selected=self.licensed[(id(obj),key)]
                record={'kind':'multi','kernel':selected['kernel'],'kernel_cache_key':selected['kernel_cache_key'],'relative_path':selected['relative_path'],'tuning_key':selected['tuning_key'],'selected_config':chosen,'tensor_layouts':layout}
            self.trace.append(record);self._event({'kind':'kernel-completed','trace':record});return result
        finally:self.stack.pop()
    def __exit__(self,typ,value,tb):
        from .engine import _write
        errors=[]
        try:
            for (oid,key),record in self.licensed.items():
                obj=self.saved[oid]['obj']
                if key not in obj.cache or config_record(obj.cache[key])!=record['selected_config']:errors.append('scope-owned Config changed before restoration')
            for entry in self.saved.values():
                obj=entry['obj']
                if obj.cache is not entry['cache']:errors.append('autotuner cache object was replaced')
                obj.cache=entry['cache'];obj.cache.clear();obj.cache.update(entry['entries'])
                for name,old in entry['attrs'].items():
                    if old is _MISSING:obj.__dict__.pop(name,None)
                    else:obj.__dict__[name]=old
                if obj.cache.keys()!=entry['entries'].keys()or not all(obj.cache[k]is v for k,v in entry['entries'].items()):errors.append('autotune memory restoration differs')
            for relative,entry in self.policy['files'].items():
                if sha256_file(self.root/relative)!=entry['sha256']:errors.append('seeded autotune file changed')
            for path in self.root.rglob('*'):
                if path.is_symlink():errors.append('isolated autotune cache contains a symlink')
                if path.name.endswith('.autotune.json')and str(path.relative_to(self.root))not in self.policy['files']:errors.append('unregistered autotune record generated')
        except BaseException as exc:errors.append(type(exc).__name__+': '+str(exc))
        finally:
            self.module.Autotuner.run=self.original_run;self.module.Autotuner.check_disk_cache=self.original_disk;self.module.Autotuner._bench=self.original_bench
            if self.original_env is _MISSING:os.environ.pop('TRITON_CACHE_DIR',None)
            else:os.environ['TRITON_CACHE_DIR']=self.original_env
            _SCOPE_LOCK.release()
        self.restoration={'objects':len(self.saved),'memory_restored':not errors,'methods_restored':True,'environment_restored':True,'errors':errors,'original_error_type':typ.__name__ if typ is not None else None}
        _write(self.journal.parent/'kernel_trace.json',{'trace':self.trace,'events':self.events,'restoration':self.restoration},immutable=True,private=True)
        if errors and typ is None:raise ValueError('; '.join(errors))

class Manager:
    def __init__(self,source,config,output,device):
        import torch
        self.bound=binding(source,config);need(self.bound is not None,'registered autotune manager needs explicit policy')
        value=self.bound['value'];need(torch.device(device).type=='cuda'and torch.cuda.get_device_name(device)==value['device']['gpu_model'],'registered autotune device differs')
        for name,expected in value['implementation']['module_sha256'].items():need(sha256_file(importlib.import_module(name).__file__)==expected,'registered kernel module differs: '+name)
        self.output=Path(output);self.policies={}
        for name,seed_ref in value['policies'].items():
            policy=seed_value(seed_ref);root=self.output/'private/autotune/seeds'/digest(seed_ref)
            if root.exists():
                need(root.is_dir()and not root.is_symlink()and not any(p.is_symlink()for p in root.rglob('*')),'invalid existing autotune seed directory')
                for relative,entry in policy['files'].items():need(sha256_file(root/relative)==entry['sha256'],'existing autotune seed differs')
            else:
                root.mkdir(parents=True,mode=0o700)
                for relative,entry in sorted(policy['files'].items()):
                    dest=root/relative;dest.parent.mkdir(parents=True,exist_ok=True);raw=check(entry['source']).read_bytes()
                    with dest.open('xb')as stream:stream.write(raw)
            self.policies[name]=(policy,root,seed_ref)
    def for_call(self,kind,override=None):
        if kind=='judge':
            need(override is None,'capture-only autotune override supplied for judge');return None
        need(kind in KINDS,'unknown physical target-call kind');phase=KINDS[kind]
        need(override is None or phase=='capture','registered Triton override is capture-only')
        name=override or self.bound['value']['phase_policies'][phase]
        if name is None:return None
        need(name in self.policies,'unregistered autotune policy override')
        return {'schema':'sparbliteration.autotune-call/v1','phase':phase,'policy':name,'binding':self.bound['binding'],'policy_sha256':self.bound['sha256'],'seed_policy':self.policies[name][2]}
    def execute(self,call,logical_identity,function):
        from .engine import _write
        name=call['policy'];policy,root,_=self.policies[name];journal=self.output/'private/autotune/calls'/digest(logical_identity)
        try:
            with Scope(policy,root,journal/'events',logical_identity.get('expected_autotune_selections'),logical_identity.get('expected_autotune_layouts'))as scope:value=function()
        except BaseException as exc:
            trace=journal/'kernel_trace.json'
            _write(journal/'failed_witness.json',{'schema':'sparbliteration.autotune-witness/v1','state':'failed','identity':logical_identity,'call':call,'error_type':type(exc).__name__,'trace':ref(trace)if trace.exists()else None},immutable=True,private=True)
            raise
        witness={'schema':'sparbliteration.autotune-witness/v1','state':'completed','identity':logical_identity,'call':call,'trace':ref(journal/'kernel_trace.json')}
        _write(journal/'completed.json',witness,immutable=True,private=True)
        return {'schema':'sparbliteration.autotune-value/v1','value':value,'witness':ref(journal/'completed.json')}
    def authenticate_witness(self,call,logical_identity,witness_ref,*,completed=True):
        witness=read(witness_ref)
        need(witness.get('schema')=='sparbliteration.autotune-witness/v1'and witness.get('state')==('completed'if completed else'failed')and witness['identity']==logical_identity and witness['call']==call,'autotune witness identity differs')
        if witness['trace']is None:
            need(not completed,'completed autotune witness lacks trace');return witness
        trace=read(witness['trace'])
        events=[read(event)for event in trace['events']]
        need([event['trace']for event in events if event['kind']=='kernel-completed']==trace['trace'],'autotune ordered trace differs from completed events')
        if completed:need(trace['restoration']['memory_restored']is True and trace['restoration']['methods_restored']is True and trace['restoration']['environment_restored']is True,'autotune scope did not restore runtime')
        return witness
    def record_failure(self,kind,call,logical_identity,error):
        from .engine import _write
        from ..toolkit import recovery
        journal=self.output/'private/autotune/calls'/digest(logical_identity);witness_path=journal/'failed_witness.json'
        key=recovery._hash({'kind':kind,'identity':logical_identity});directory=self.output/'private/calls'/key
        attempts=sorted((directory/'attempts').glob('*/failed.json'))
        if not attempts:
            # An interrupted receipt writer or pre-execution authentication
            # failure is not evidence of a closed physical model call.
            return None
        physical=attempts[-1];row=recovery._outcome(physical,key,kind,logical_identity)
        need(row['state']in('failed-oom','failed-error'),'autotune failure join lacks genuine physical failure')
        witness_ref=ref(witness_path)if witness_path.exists()else None
        if witness_ref is not None:self.authenticate_witness(call,logical_identity,witness_ref,completed=False)
        value={'schema':'sparbliteration.autotune-failure-join/v1','identity':logical_identity,'call':call,'physical_failure':ref(physical),'witness':witness_ref,'error_type':type(error).__name__}
        _write(journal/'failure.json',value,immutable=True,private=True);return ref(journal/'failure.json')
    def unwrap(self,call,logical_identity,value):
        need(isinstance(value,dict)and value.get('schema')=='sparbliteration.autotune-value/v1','registered autotune physical result lacks witness')
        self.authenticate_witness(call,logical_identity,value['witness'])
        return value['value']

def prepare(runtime,source,config,output):
    if settings(config)['autotune_profile']=='installed':return None
    need(not hasattr(runtime,'_registered_autotune'),'autotune manager already prepared')
    manager=Manager(source,config,output,runtime.device);runtime._registered_autotune=manager;return manager.bound
