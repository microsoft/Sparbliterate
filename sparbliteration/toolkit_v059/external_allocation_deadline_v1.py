"""Authenticate a scheduler-owned deadline that can only tighten public work."""
from __future__ import annotations
import hashlib,json,math,time
from pathlib import Path

SCHEMA='sparbliteration.external-allocation-deadline/v1'
MAX_CLOCK_ERROR_SECONDS=2.0
def need(ok,message):
 if not ok:raise ValueError(message)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ref(path):return {'path':str(Path(path).resolve(strict=True)),'sha256':sha(path)}
def read(item):
 need(isinstance(item,dict)and set(item)=={'path','sha256'}and ref(item['path'])==item,'external allocation reference changed')
 return json.loads(Path(item['path']).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def finite(value):return type(value)in(int,float)and math.isfinite(value)
def boot():return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def task_digest(task):return digest({k:v for k,v in task.items()if k!='task_identity_sha256'})
def derive_deadline(start,hold,budget,clock):
 need(abs(clock['offset_estimate_seconds'])+clock['uncertainty_seconds']<=MAX_CLOCK_ERROR_SECONDS and clock['uncertainty_seconds']>=0,'external allocation clock uncertainty exceeds admitted bound')
 end=min(hold['acquired_monotonic']+budget['max_requested_gpu_seconds'],start['monotonic']+budget['max_wall_seconds'])
 return end,start['epoch']+end-start['monotonic']+clock['offset_estimate_seconds']-clock['uncertainty_seconds']
def lease(task):
 value=json.loads(Path(task['lease_path']).read_text())
 need(value.get('registration_sha256')==task['registration']['sha256']and value.get('task_identity_sha256')==task['task_identity_sha256']and value.get('stop_new_atomic_units')is False,'external allocation lease identity differs')
 if not finite(value.get('valid_until_monotonic'))or time.monotonic()>=value['valid_until_monotonic']:raise TimeoutError('external allocation lease expired')
 return value
def original_deadline(task,allocation,assignment_ref,task_ref):
 cfg=read(allocation['controller_input']);review=read(allocation['scheduling_review']);hold=read(allocation['reservation']);clock=read(allocation['clock_observation']);ready=read(allocation['source_ready']);wrapper=read(task['registration']);science=read(task['execution_review']);assignment=read(assignment_ref)
 need(review.get('decision')=='APPROVE'and review.get('controller_input')==allocation['controller_input']and review.get('execution_review')==task['execution_review']and review.get('reviewer')not in(None,'',cfg.get('author')),'external allocation scheduling approval differs')
 need(science.get('decision')=='APPROVE'and science.get('registration')==task['registration']and science.get('reviewer')not in(None,'',wrapper.get('author')),'external allocation execution approval differs')
 need(cfg.get('registration')==task['registration']and cfg.get('execution_review')==task['execution_review']and cfg.get('stage_kind')=='public-creation'and cfg.get('target_boot_id')==task.get('host_boot_id')==allocation.get('host_boot_id')==boot(),'external allocation task/controller scope differs')
 need(task.get('gpu')==hold['row']['gpu']and task.get('gpu_uuid')==hold['gpu_uuid']and hold['row']['host']==cfg['host']and hold['gpu_model']==cfg['gpu_model'],'external allocation physical hold differs')
 need(ready.get('registration')==task['registration']and ready.get('checkpoint_identity')==wrapper['checkpoint_identity'],'external allocation source-ready scope differs')
 need(Path(assignment_ref['path'])==Path(cfg['controller_output'])/'assignment.json'and assignment.get('controller_input')==allocation['controller_input']and assignment.get('scheduling_review')==allocation['scheduling_review']and assignment.get('task')==task_ref and assignment.get('reservation')==allocation['reservation']and assignment.get('source_ready')==allocation['source_ready']and assignment.get('clock_observation')==allocation['clock_observation'],'external allocation assignment differs')
 need(all(finite(allocation.get(k))for k in('outer_gpu_seconds','inner_gpu_seconds','cleanup_slack_seconds','remote_deadline_epoch'))and allocation['cleanup_slack_seconds']>=0 and  allocation['inner_gpu_seconds']>0 and  allocation['outer_gpu_seconds']-allocation['cleanup_slack_seconds']==allocation['inner_gpu_seconds'],'external allocation budget arithmetic differs')
 need(cfg['budget']['max_requested_gpu_seconds']==wrapper['max_gpu_seconds']==allocation['outer_gpu_seconds']and wrapper['public_engine_max_gpu_seconds']==allocation['inner_gpu_seconds'],'external allocation wrapper cap differs')
 need(wrapper['public_registration']==allocation['public_registration']and wrapper['public_execution_review']==allocation['public_execution_review'],'external allocation public authority differs')
 end,epoch=derive_deadline(ready['stamp'],hold,cfg['budget'],clock)
 need(allocation['remote_deadline_epoch']==assignment['remote_deadline_epoch']==epoch and assignment['deadline_monotonic']==end,'external allocation changed the original deadline')
 return wrapper
def admit(path,expected_sha256,execution_registration,execution_review,packet):
 receipt={'path':str(Path(path).resolve(strict=True)),'sha256':expected_sha256};value=read(receipt)
 need(value.get('schema')==SCHEMA and  value.get('execution_registration')==execution_registration and  value.get('execution_review')==execution_review and  value.get('checkpoint_identity')==packet['source']['identity'],'external allocation public registration differs')
 need(packet['config']['search']['route']=='bounded-common-v1','external allocation hook requires the registered bounded common route')
 task=read(value['task']);need(task.get('task_identity_sha256')==task_digest(task)==value.get('task_identity_sha256')and task.get('allocation_budget')==value.get('allocation_budget'),'external allocation task digest differs')
 allocation=value['allocation_budget'];wrapper=original_deadline(task,allocation,value['assignment'],value['task'])
 need(allocation['public_registration']==execution_registration and  allocation['public_execution_review']==execution_review and  wrapper['checkpoint_identity']==packet['source']['identity']and packet['budget']['max_requested_gpu_seconds']==allocation['inner_gpu_seconds'],'external allocation source/inner budget differs')
 now_epoch=time.time();now_monotonic=time.monotonic();issued=value['issued_clock'];deadline=value['deadline_monotonic']
 need(value.get('host_boot_id')==boot()and all(finite(x)for x in(issued.get('epoch'),issued.get('monotonic'),deadline)),'external allocation target clock differs')
 need(deadline==issued['monotonic']+allocation['remote_deadline_epoch']-issued['epoch']-allocation['cleanup_slack_seconds'],'external allocation deadline arithmetic differs')
 # The original epoch deadline is already reduced by measured uncertainty.
 # Taking min only shortens the received monotonic deadline if wall time moved.
 deadline=min(deadline,now_monotonic+allocation['remote_deadline_epoch']-now_epoch-allocation['cleanup_slack_seconds'])
 admitted={'receipt':receipt,'deadline_monotonic':deadline,'host_boot_id':boot(),'task':value['task'],'task_identity_sha256':task['task_identity_sha256'],'execution_registration':execution_registration,'execution_review':execution_review,'registered_inner_gpu_seconds':allocation['inner_gpu_seconds']}
 check(admitted);return admitted
def check(contract):
 if contract is None:return
 need(contract['host_boot_id']==boot(),'external allocation boot changed')
 task=read(contract['task']);need(task.get('task_identity_sha256')==task_digest(task)==contract['task_identity_sha256'],'external allocation task changed');lease(task)
 if time.monotonic()>=contract['deadline_monotonic']:raise TimeoutError('external allocation cleanup deadline reached')
