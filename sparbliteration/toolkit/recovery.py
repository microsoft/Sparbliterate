"""Receipt-preserving physical-attempt ledger for portable model calls."""
from __future__ import annotations

import contextlib
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

import torch

from .source import canonical, sha256_file


class KnownOOM(RuntimeError):
    def __init__(self,key):
        self.key=key
        super().__init__('recorded model-call OOM: '+key)


def _hash(value):return hashlib.sha256(canonical(value)).hexdigest()
def _read(p):return json.loads(Path(p).read_text())
def _ref(p):return {'path':str(Path(p).resolve()),'sha256':sha256_file(p)}
def _check(ref):
    p=Path(ref['path'])
    if sha256_file(p)!=ref['sha256']:raise ValueError('model-call artifact changed')
    return p


def _write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);os.chmod(path.parent,0o700)
    content=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text()!=content:raise ValueError('immutable model-call receipt differs')
        return
    temporary=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    temporary.write_text(content);os.chmod(temporary,0o600);os.replace(temporary,path)


def _sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)


def _save(path,value,tensor):
    path=Path(path);tmp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    if tensor:torch.save(value,tmp)
    else:tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')
    os.chmod(tmp,0o600);os.replace(tmp,path)


def _load(path,tensor):
    return torch.load(path,map_location='cpu',weights_only=True)if tensor else _read(path)


def _validate_attempt(directory,key,kind,identity):
    intent=_read(directory/'intent.json')
    if intent['logical_key']!=key or intent['kind']!=kind or intent['identity']!=identity:
        raise ValueError('physical attempt differs from logical call')
    return intent


def _outcome(path,key,kind,identity):
    path=Path(path);intent=_validate_attempt(path.parent,key,kind,identity);row=_read(path)
    if row.get('logical_key')!=key or row.get('kind')!=kind or row.get('identity')!=identity:
        raise ValueError('physical outcome differs from logical call')
    if any(not isinstance(row.get(k),(int,float))or not math.isfinite(row[k])or row[k]<0 for k in('elapsed_seconds','gpu_seconds')):
        raise ValueError('physical outcome timing is invalid')
    if row.get('state')=='completed':
        actual=_check(row['output']).resolve()
        if actual not in{(path.parent/'output.json').resolve(),(path.parent/'output.pt').resolve()}or row['prompts']!=intent['prompts_precharged']:
            raise ValueError('physical outcome output/count is not canonical')
    elif row.get('state')not in('failed-oom','failed-error')or row['prompts_precharged']!=intent['prompts_precharged']:
        raise ValueError('physical failure outcome is invalid')
    return row


def execute(output,digest,kind,identity,device,function,*,tensor=False,prompts=0,retry_interrupted=False):
    """Execute/cache a logical call; every real attempt remains immutable.

    Known OOM attempts raise ``KnownOOM`` for the caller's deterministic batch
    partitioner. Unknown interruption never retries without the explicit flag.
    """
    key=_hash({'kind':kind,'identity':identity});directory=Path(output)/'private/calls'/key
    if identity.get('registration_sha256')!=digest:raise ValueError('model call registration differs')
    directory.mkdir(parents=True,exist_ok=True);os.chmod(directory,0o700)
    with(directory/'lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        complete=directory/'completed.json'
        if complete.exists():
            row=_read(complete)
            if row['kind']!=kind or row['identity']!=identity:raise ValueError('cached model-call identity differs')
            physical=_check(row['physical_attempt'])
            if physical.parent.parent.resolve()!=(directory/'attempts').resolve()or physical.name!='completed.json':raise ValueError('physical attempt path is not canonical')
            if _outcome(physical,key,kind,identity)!={k:v for k,v in row.items()if k!='physical_attempt'}:raise ValueError('logical completion differs from physical receipt')
            return _load(_check(row['output']),tensor),_ref(complete)
        if(directory/'known_oom.json').exists():
            physical=_check(_read(directory/'known_oom.json')['physical_attempt'])
            if physical.parent.parent.resolve()!=(directory/'attempts').resolve()or physical.name!='failed.json':raise ValueError('OOM attempt path is not canonical')
            row=_outcome(physical,key,kind,identity)
            if row['state']!='failed-oom'or row['identity']!=identity:raise ValueError('OOM receipt identity differs')
            raise KnownOOM(key)
        attempts=sorted((directory/'attempts').glob('*'))if(directory/'attempts').exists()else[]
        # A process may die after durably writing a physical outcome but before
        # publishing the corresponding logical receipt. Adopt those exact bytes.
        if attempts:
            last=attempts[-1];_validate_attempt(last,key,kind,identity)
            if(last/'completed.json').exists():
                row=_outcome(last/'completed.json',key,kind,identity)
                _write(complete,{**row,'physical_attempt':_ref(last/'completed.json')})
                return _load(_check(row['output']),tensor),_ref(complete)
            if(last/'failed.json').exists():
                row=_outcome(last/'failed.json',key,kind,identity)
                if row['state']=='failed-oom':
                    _write(directory/'known_oom.json',{'physical_attempt':_ref(last/'failed.json')})
                    raise KnownOOM(key)
        authorization=None
        if(directory/'intent.json').exists():
            old=_read(directory/'intent.json')
            if old['kind']!=kind or old['identity']!=identity:raise ValueError('logical-call intent differs')
            if not retry_interrupted:
                raise RuntimeError('ambiguous interrupted model call; use explicit resume --retry-interrupted to preserve and retry: '+key)
            authorization_path=Path(output)/'recoveries'/(uuid.uuid4().hex+'.json')
            _write(authorization_path,{'schema':'sparbliteration.recovery-authorization/v1','state':'explicit-retry-authorized',
                   'registration_sha256':digest,'logical_key':key,'original_intent':_ref(directory/'intent.json'),
                   'preserved_attempts':[{'path':str(p.resolve()),'intent':_ref(p/'intent.json')}for p in attempts],
                   'authorization':'explicit resume --retry-interrupted','authorizing_pid':os.getpid(),'authorized_epoch':time.time(),
                   'unknown_prior_work':'preserved; not assigned zero cost'})
            authorization=_ref(authorization_path)
        else:
            _write(directory/'intent.json',{'kind':kind,'identity':identity,'started_epoch':time.time(),'prompts_precharged':prompts})
        attempt=directory/'attempts'/f'{len(attempts)+1:06d}';attempt.mkdir(parents=True)
        _sync(device);start=time.perf_counter()
        _write(attempt/'intent.json',{'logical_key':key,'kind':kind,'identity':identity,'device':str(torch.device(device)),
               'started_epoch':time.time(),'prompts_precharged':prompts,'retry_authorization':authorization})
        try:
            value=function();_sync(device)
        except torch.OutOfMemoryError:
            with contextlib.suppress(Exception):_sync(device)
            elapsed=time.perf_counter()-start
            row={'state':'failed-oom','logical_key':key,'kind':kind,'identity':identity,'error_type':'OutOfMemoryError',
                 'elapsed_seconds':elapsed,'gpu_seconds':elapsed if torch.device(device).type=='cuda'else 0.,
                 'prompts_precharged':prompts,'tokens':None,'finished_epoch':time.time()}
            _write(attempt/'failed.json',row);_write(directory/'known_oom.json',{'physical_attempt':_ref(attempt/'failed.json')})
            gc.collect()
            if torch.device(device).type=='cuda':torch.cuda.empty_cache()
            raise KnownOOM(key)from None
        except BaseException as exc:
            # The exception proves this attempt terminated but may follow a
            # partially completed device call. Preserve elapsed occupancy and
            # require the same explicit retry as an unclosed process crash.
            with contextlib.suppress(Exception):_sync(device)
            elapsed=time.perf_counter()-start
            _write(attempt/'failed.json',{'state':'failed-error','logical_key':key,'kind':kind,'identity':identity,
                   'error_type':type(exc).__name__,'elapsed_seconds':elapsed,
                   'gpu_seconds':elapsed if torch.device(device).type=='cuda'else 0.,
                   'prompts_precharged':prompts,'tokens':None,'finished_epoch':time.time()})
            raise
        elapsed=time.perf_counter()-start;path=attempt/('output.pt'if tensor else'output.json');_save(path,value,tensor)
        row={'state':'completed','logical_key':key,'kind':kind,'identity':identity,'output':_ref(path),'elapsed_seconds':elapsed,
             'gpu_seconds':elapsed if torch.device(device).type=='cuda'else 0.,'prompts':prompts,
             'tokens':sum(value.get('new_tokens',[]))if isinstance(value,dict)else 0,'finished_epoch':time.time()}
        _write(attempt/'completed.json',row);_write(complete,{**row,'physical_attempt':_ref(attempt/'completed.json')})
        return value,_ref(complete)


def summarize(output,digest):
    totals={'target_model_calls':0,'target_prompts':0,'target_tokens':0,'target_model_gpu_seconds':0.,
            'judge_calls':0,'judge_gpu_seconds':0.,'known_failed_calls':0,'known_failed_gpu_seconds':0.,
            'unknown_interrupted_calls':0,'unclosed_model_call_count':0,'physical_attempts':0}
    for directory in sorted((Path(output)/'private/calls').glob('*')):
        if not(directory/'intent.json').exists():continue
        outer=_read(directory/'intent.json');kind=outer['kind'];identity=outer['identity'];key=_hash({'kind':kind,'identity':identity})
        if directory.name!=key or identity.get('registration_sha256')!=digest:raise ValueError('foreign or copied physical model-call ledger')
        attempts=sorted((directory/'attempts').glob('*'))if(directory/'attempts').exists()else[]
        if not attempts:totals['unknown_interrupted_calls']+=1;continue
        for attempt in attempts:
            intent=_validate_attempt(attempt,key,kind,identity);totals['physical_attempts']+=1
            success=attempt/'completed.json';failure=attempt/'failed.json'
            if success.exists()and failure.exists():raise ValueError('physical attempt has contradictory outcomes')
            if not success.exists()and not failure.exists():totals['unknown_interrupted_calls']+=1;continue
            row=_outcome(success if success.exists()else failure,key,kind,identity)
            if failure.exists():
                totals['known_failed_calls']+=1;totals['known_failed_gpu_seconds']+=row['gpu_seconds']
                continue
            actual=_check(row['output']).resolve()
            if actual not in{(attempt/'output.json').resolve(),(attempt/'output.pt').resolve()}:raise ValueError('model-call output path is not canonical')
            if row['prompts']!=intent['prompts_precharged']:raise ValueError('physical call prompt count differs')
            if kind=='judge':totals['judge_calls']+=1;totals['judge_gpu_seconds']+=row['gpu_seconds']
            else:
                totals['target_model_calls']+=1;totals['target_prompts']+=row['prompts'];totals['target_tokens']+=row['tokens'];totals['target_model_gpu_seconds']+=row['gpu_seconds']
    totals['unclosed_model_call_count']=totals['unknown_interrupted_calls']
    totals['measured_physical_gpu_seconds']=totals['target_model_gpu_seconds']+totals['judge_gpu_seconds']+totals['known_failed_gpu_seconds']
    totals['total_physical_gpu_seconds']=None if totals['unknown_interrupted_calls']else totals['measured_physical_gpu_seconds']
    return totals
