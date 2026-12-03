"""Zero-forward allocator administration between resident model phases."""
import time
from pathlib import Path
import torch

def release_device(device):
    device=torch.device(device)
    if device.type!='cuda':return {'state':'cpu-noop','device':str(device),'model_calls':0,'allocator_before':None,'allocator_after':None}
    torch.cuda.synchronize(device)
    before={'allocated':torch.cuda.memory_allocated(device),'reserved':torch.cuda.memory_reserved(device)}
    with torch.cuda.device(device):torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    after={'allocated':torch.cuda.memory_allocated(device),'reserved':torch.cuda.memory_reserved(device)}
    if after['allocated']!=before['allocated']or after['reserved']>before['reserved']:raise ValueError('cache release changed active allocations')
    return {'state':'released','device':str(device),'model_calls':0,'allocator_before':before,'allocator_after':after}

class PhaseHandoff:
    def __init__(self,runtime,scorer,output,execution_registration,budget_guard):
        self.runtime,self.scorer,self.output=runtime,scorer,Path(output)
        self.execution_registration,self.budget_guard=execution_registration,budget_guard
        self.phase=None;self.root=self.output/'logs/cache_phase';self.sequence=len(list(self.root.glob('*.json')))
    def transition(self,phase):
        if phase not in('target','judge'):raise ValueError('unknown model phase')
        if phase==self.phase:return None
        from .engine import _write,_record,_check
        self.budget_guard()
        if phase=='judge':detail=release_device(self.runtime.device)
        else:
            operation=getattr(self.scorer,'release_inactive_cache',None)
            detail=operation()if callable(operation)else release_device(self.scorer.device)
            if 'receipt'in detail:
                _check(detail['receipt'])
                if detail.get('acknowledgement',{}).get('model_calls')!=0:raise ValueError('scorer cache acknowledgement is not administrative')
            elif detail.get('model_calls')!=0:raise ValueError('scorer cache release made a model call')
        self.sequence+=1;path=self.root/(str(self.sequence).zfill(8)+'.json')
        _write(path,{'schema':'sparbliteration.cache-phase/v1','sequence':self.sequence,'phase':phase,'execution_registration':self.execution_registration,'scorer_identity':self.scorer.identity,'epoch':time.time(),'monotonic':time.monotonic(),'model_calls':0,'administration':detail},immutable=True)
        self.phase=phase;return _record(path)
    def before_call(self,kind):
        if kind=='judge':return self.transition('judge')
        if kind in('generation','control-logp','activation-capture','startup-calibration','startup-memory'):return self.transition('target')
        raise ValueError('unknown physical model-call kind: '+kind)
