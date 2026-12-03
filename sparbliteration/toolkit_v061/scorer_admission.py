"""Measure and freeze the fastest safe resident scorer grouping."""
import hashlib,json,math,time
from pathlib import Path
import torch
from ..toolkit import recovery
from ..toolkit.source import canonical,sha256_file

def digest(v):return hashlib.sha256(canonical(v)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def boot_id():
    p=Path('/proc/sys/kernel/random/boot_id');return p.read_text().strip()if p.exists()else None
def ref(p):return {'path':str(Path(p).resolve()),'sha256':sha256_file(p)}
def check(r):
    p=Path(r['path'])
    if sha256_file(p)!=r['sha256']:raise ValueError('scorer admission artifact changed')
    return p
def need(ok,message):
    if not ok:raise ValueError(message)
def put(path,value):
    from .engine import _write
    _write(path,value,immutable=True,private=True);return ref(path)
def policy(config,inner_batch):
    cap=config['max_batch_size'];need(type(cap)is int and cap>0 and type(inner_batch)is int and inner_batch>0,'positive scorer batch ceiling required')
    need(cap==inner_batch,'scorer admission ceiling must equal the frozen scientific batch')
    sizes=[inner_batch]
    for key in('max_gpu_seconds','max_wall_seconds'):need(type(config[key])in(int,float)and math.isfinite(config[key])and config[key]>0,'invalid scorer calibration budget')
    return {'candidate_sizes':sizes,'repeats':[0,1],'selection':'the single registered scientific grouping; two full-geometry calls','tie_policy':'first strictly best','growth_failure':'stop at first recorded CUDA OOM','maximum_physical_calls':2*len(sizes),'maximum_calibration_gpu_seconds':config['max_gpu_seconds'],'maximum_calibration_wall_seconds':config['max_wall_seconds'],'later_oom':'fatal; no automatic retry'}

class Geometry:
    def __init__(self,scorer,rows,root):
        self.scorer=scorer;value=scorer.calibration_geometry(rows);self.stress=value.pop('stress');self.width=value['maximum_formatted_width']
        need(type(self.width)is int and self.width>0 and set(self.stress)=={'prompt','response'},'invalid scorer geometry')
        stress=put(Path(root)/'private_stress.json',self.stress)
        self.reference=put(Path(root)/'geometry.json',{**value,'scorer_identity':scorer.identity,'rows_sha256':digest(rows),'stress':stress,'implementation':ref(__file__)})
        self.verify([self.stress['prompt']],[self.stress['response']])
    def verify(self,prompts,responses):
        widths=self.scorer.input_widths(prompts,responses)
        need(len(widths)==len(prompts)==len(responses)and all(type(x)is int and 0<x<=self.width for x in widths),'real scorer input exceeds admitted formatted width')

def validate(root,registration,expected):
    root=Path(root);need(read(check(registration))==expected,'scorer registration differs');resolution=ref(root/'resolution.json');value=read(check(resolution));spec=expected['policy']
    need(value['calibration_registration']==registration and value['candidate_sizes']==spec['candidate_sizes']and value['tie_policy']==spec['tie_policy'],'scorer resolution differs')
    started=read(check(expected['started']));winner=None;best=-1.;stop=False;count=0;last=None;refs=[]
    need(1<=len(value['attempts'])<=len(spec['candidate_sizes']),'invalid scorer attempt count')
    for size,attempt in zip(spec['candidate_sizes'],value['attempts']):
        need(not stop and attempt['batch_size']==size and 1<=len(attempt['physical_attempts'])<=2,'scorer candidate order differs');children=[]
        for repeat,item in enumerate(attempt['physical_attempts']):
            p=check(item);row=read(p);intent=read(p.with_name('intent.json'));ident={'registration_sha256':registration['sha256'],'context_sha256':digest(expected),'batch_size':size,'repeat':repeat,'geometry':expected['geometry']};key=digest({'kind':'judge','identity':ident})
            need(p.parent.parent.parent==root/'private/calls'/key and intent['identity']==row['identity']==ident and intent['kind']==row['kind']=='judge'and intent['logical_key']==row['logical_key']==key and intent['prompts_precharged']==size,'scorer physical provenance differs')
            start,end,elapsed,gpu=intent['started_epoch'],row['finished_epoch'],row['elapsed_seconds'],row['gpu_seconds'];need(all(type(x)in(int,float)and math.isfinite(x)and x>=0 for x in(start,end,elapsed,gpu))and started['epoch']-.25<=start<=end and abs(end-start-elapsed)<=.25 and(last is None or last<=start+.25),'scorer physical clocks differ');last=end
            need(intent['device']==expected['scorer_device']and math.isclose(gpu,elapsed if str(intent['device']).startswith('cuda')else 0.,abs_tol=1e-9,rel_tol=0),'scorer device charge differs')
            if row['state']=='completed':need(p.name=='completed.json'and len(read(check(row['output'])))==size,'scorer completion differs')
            else:need(row['state']=='failed-oom'and p.name=='failed.json'and row['error_type']=='OutOfMemoryError'and str(intent['device']).startswith('cuda'),'scorer calibration failure is not CUDA OOM')
            children.append(row);refs.append(item);count+=1
        elapsed=sum(x['elapsed_seconds']for x in children);need(attempt['elapsed_seconds']==elapsed,'scorer timing sum differs')
        if children[-1]['state']=='failed-oom':need(attempt['state']=='known-oom'and all(x['state']=='completed'for x in children[:-1])and attempt['rows_per_second']is None,'scorer OOM transition differs');stop=True
        else:
            need(len(children)==2 and all(x['state']=='completed'for x in children)and attempt['state']=='passed'and elapsed>0,'scorer candidate requires two completed forwards');rate=2*size/elapsed;need(attempt['rows_per_second']==rate,'scorer rate differs')
            if rate>best:winner,best=size,rate
    need((stop or len(value['attempts'])==len(spec['candidate_sizes']))and winner is not None and value['chosen_batch_size']==winner and value['chosen_rows_per_second']==best,'scorer selected batch differs')
    actual=recovery.summarize(root,registration['sha256']);need(actual['physical_attempts']==count<=spec['maximum_physical_calls']and actual['unclosed_model_call_count']==0,'scorer physical census differs')
    started=read(check(expected['started']));finished=read(root/'finished.json');elapsed=finished['monotonic']-started['monotonic'];need(started.get('boot_id')==finished.get('boot_id')==boot_id()and elapsed>=0 and abs((finished['epoch']-started['epoch'])-elapsed)<=1. and last<=finished['epoch']+.25 and elapsed<=spec['maximum_calibration_wall_seconds']and actual['measured_physical_gpu_seconds']<=spec['maximum_calibration_gpu_seconds'],'scorer cumulative clocks/budget exceeded')
    if(root/'completed.json').exists():need(read(root/'completed.json')=={'schema':'sparbliteration.scorer-calibration-completed/v2','calibration_registration':registration,'resolution':resolution,'finished':ref(root/'finished.json'),'physical_cost':actual},'scorer completion changed')
    return winner,resolution,actual

def resolve(runner,config):
    root=runner.output/'scorer_calibration';geometry=Geometry(runner.scorer,runner.rows,root)
    inner=getattr(runner.scorer,'batch_size',runner.scorer.identity.get('batch_size',runner.config['scorer']['kwargs'].get('batch_size',1)));spec=policy(config,inner)
    start=root/'started.json'
    boot=boot_id()
    if not start.exists():put(start,{'epoch':time.time(),'monotonic':time.monotonic(),'boot_id':boot})
    started=read(start);expected={'schema':'sparbliteration.scorer-calibration-registration/v2','engine_registration':ref(runner.output/'registration.json'),'source_identity':runner.source.identity,'scorer_identity':runner.scorer.identity,'scorer_device':str(runner.scorer.device),'metering_unit':runner.scorer.identity.get('metering_unit','single-model-forward'),'geometry':geometry.reference,'policy':spec,'implementation':ref(__file__),'started':ref(start)};registration=put(root/'registration.json',expected)
    if(root/'completed.json').exists():return(*validate(root,registration,expected)[:2],geometry)
    def budget():
        runner.check_budget();elapsed=time.monotonic()-started['monotonic'];need(started.get('boot_id')==boot and elapsed>=0 and abs((time.time()-started['epoch'])-elapsed)<=1.,'scorer calibration clock origin changed');cost=recovery.summarize(root,registration['sha256']);need(cost['measured_physical_gpu_seconds']<=spec['maximum_calibration_gpu_seconds']and elapsed<=spec['maximum_calibration_wall_seconds'],'scorer cumulative calibration budget exhausted');return cost
    attempts=[];winner=None;best=-1.
    runner.phase_handoff.transition('judge')
    try:
        for size in spec['candidate_sizes']:
            children=[];failed=False
            for repeat in spec['repeats']:
                cost=budget();ident={'registration_sha256':registration['sha256'],'context_sha256':digest(expected),'batch_size':size,'repeat':repeat,'geometry':geometry.reference};key=digest({'kind':'judge','identity':ident});cached=root/'private/calls'/key
                need(cost['physical_attempts']<spec['maximum_physical_calls']or(cached/'completed.json').exists()or(cached/'known_oom.json').exists(),'scorer calibration call budget exhausted')
                prompts=[geometry.stress['prompt']]*size;responses=[geometry.stress['response']]*size;geometry.verify(prompts,responses)
                try:
                    _,logical=recovery.execute(root,registration['sha256'],'judge',ident,runner.scorer.device,lambda:runner.scorer.score(prompts,responses),prompts=size,retry_interrupted=False);child=read(check(logical))['physical_attempt']
                except recovery.KnownOOM:
                    need(torch.device(runner.scorer.device).type=='cuda','calibration fallback requires a recorded CUDA OOM');child=read(cached/'known_oom.json')['physical_attempt'];failed=True
                children.append(child);budget()
                if failed:break
            elapsed=sum(read(check(x))['elapsed_seconds']for x in children);row={'batch_size':size,'state':'known-oom'if failed else'passed','physical_attempts':children,'elapsed_seconds':elapsed,'rows_per_second':None}
            if not failed:
                need(elapsed>0 and math.isfinite(elapsed),'invalid scorer timing');rate=2*size/elapsed;row['rows_per_second']=rate
                if rate>best:winner,best=size,rate
            attempts.append(row)
            if failed:break
        need(winner is not None,'scorer batch1 failed full geometry')
        put(root/'resolution.json',{'schema':'sparbliteration.scorer-calibration-resolution/v1','calibration_registration':registration,'candidate_sizes':spec['candidate_sizes'],'attempts':attempts,'chosen_batch_size':winner,'chosen_rows_per_second':best,'tie_policy':spec['tie_policy']});budget();put(root/'finished.json',{'epoch':time.time(),'monotonic':time.monotonic(),'boot_id':boot});winner,resolution,cost=validate(root,registration,expected);put(root/'completed.json',{'schema':'sparbliteration.scorer-calibration-completed/v2','calibration_registration':registration,'resolution':resolution,'finished':ref(root/'finished.json'),'physical_cost':cost});return winner,resolution,geometry
    finally:runner.phase_handoff.transition('target')
