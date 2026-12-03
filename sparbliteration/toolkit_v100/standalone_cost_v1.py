"""Public standalone timing boundaries; never estimates scheduler GPU allocation."""
import hashlib,json,resource,time,uuid
from pathlib import Path

def _clock():
 children=resource.getrusage(resource.RUSAGE_CHILDREN)
 return {'epoch':time.time(),'monotonic':time.monotonic(),'process_cpu':time.process_time(),'completed_children_cpu':children.ru_utime+children.ru_stime}
def _elapsed(a,b):
 return {'wall_seconds':b['monotonic']-a['monotonic'],'cpu_seconds':b['process_cpu']-a['process_cpu']+b['completed_children_cpu']-a['completed_children_cpu']}
def _ref(p):p=Path(p).resolve(strict=True);return{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
def prepare(function,*args,**kwargs):
 if kwargs.get('registered',False):return function(*args,**kwargs)
 started=_clock();result=function(*args,**kwargs);finished=_clock()
 from .portable import _put
 out=Path(result['plan']['path']).parent
 value={'schema':'sparbliteration.standalone-planning-cost/v1','plan':result['plan'],'execution_registration':result['registration'],'started_epoch':started['epoch'],'finished_epoch':finished['epoch'],**_elapsed(started,finished),'scope':'Successful public source/data/scorer-identity preparation, including asset resolution/download and source hashing; no model forward or scheduler reservation.'}
 _put(out/'standalone_planning_timing.json',value)
 return{**result,'planning_cost':_ref(out/'standalone_planning_timing.json')}
def execute(function,registration,**kwargs):
 from .portable import STANDALONE_SCHEMA,_put
 packet=json.loads(Path(registration).read_text())
 if packet['schema']!=STANDALONE_SCHEMA:raise ValueError('standalone cost wrapper requires a standalone registration')
 started=_clock();result=function(registration,**kwargs);finished=_clock();out=Path(packet['output']);planning=out/'standalone_planning_timing.json';plan=json.loads(planning.read_text())if planning.exists()else None
 value={'schema':'sparbliteration.standalone-cost/v1','execution_registration':_ref(registration),'invocation':{'started_epoch':started['epoch'],'finished_epoch':finished['epoch'],**_elapsed(started,finished)},'planning':_ref(planning)if plan else None,'planning_plus_this_invocation_wall_seconds':plan['wall_seconds']+finished['monotonic']-started['monotonic']if plan else None,'engine_completed':_ref(out/'completed.json')if(out/'completed.json').exists()else None,'public_engine_cost':result.get('cost'),'cpu_export':_ref(out/'export_timing.json')if(out/'export_timing.json').exists()else None,'cpu_reload':_ref(out/'reload_timing.json')if(out/'reload_timing.json').exists()else None,'scope':'Planning plus this public execution invocation. Engine allocation excludes source planning; engine wall includes CPU export/reload. Do not add export/reload again. No external scheduler allocation attestation.'}
 path=out/'standalone_costs'/(uuid.uuid4().hex+'.json');_put(path,value)
 return{**result,'standalone_cost':_ref(path)}
