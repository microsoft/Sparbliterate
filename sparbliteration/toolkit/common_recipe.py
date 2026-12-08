"""One public finite source-preserving recipe for all admitted architectures."""
from __future__ import annotations
import copy,hashlib,json,math
from pathlib import Path
from .source import canonical,sha256_file
ROUTE='bounded-rms27-v1'
ATTRIBUTION_POLICY='registered-finite-writer-boundary-v1'
SELECTION='complete-validation-quality-first-source-guard-v2'
SPECS=(('w0_f0.001_a2.7',0,(.25,.75),.001,2.7),)
def specifications():return [{'id':n,'window_index':i,'window':list(w),'fraction':f,'scale':a}for n,i,w,f,a in SPECS]
def _ref(p):p=Path(p).resolve(strict=True);return {'path':str(p),'sha256':sha256_file(p)}
def runtime_settings(source):
 """Resolve one public numerical policy from immutable architecture metadata."""
 from .adapters import inspect_source
 return runtime_settings_for_model_type(inspect_source(source)['model_type'])

def runtime_settings_for_model_type(model_type):
 from .config import DEFAULTS
 value=copy.deepcopy(DEFAULTS['runtime'])
 value.update(device='cuda:0',dtype='bfloat16',attention_implementation='sdpa',batch_size=128,batch_size_ceiling=128,max_batch_size=128,capture_batch_size=4,capture_batch_size_ceiling=4,control_batch_size=8,max_new_tokens=512,seed=0)
 # OLMo3 uses full multi-head KV storage. This prospective public ceiling is
 # conservative; an actual source-specific capacity admission is still needed.
 if model_type=='olmo3':value.update(batch_size=32,batch_size_ceiling=32,max_batch_size=32)
 if model_type=='gemma4':value.update(batch_size=8,batch_size_ceiling=8,max_batch_size=8)
 return value

def binding(config,source,rows):
 if config['runtime']!=runtime_settings(source):raise ValueError('common source-derived numerical runtime differs')
 if config['search']['route']!=ROUTE:raise ValueError('common route differs')
 from .config import DEFAULTS
 from .support_selection import policy
 expected=copy.deepcopy(DEFAULTS['search']);expected['route']=ROUTE;expected['support_selection']='target-rms-sqrt-v1'
 if policy(config)!='target-rms-sqrt-v1':raise ValueError('RMS2.7 common recipe requires RMS support')
 if config['acceptance']!=DEFAULTS['acceptance']:raise ValueError('RMS2.7 common acceptance differs')
 if config['search']!=expected:raise ValueError('common scientific search settings differ')
 data=_ref(config['data']['path']);frozen=[json.loads(x)for x in Path(data['path']).read_text().splitlines()if x.strip()]
 if rows!=frozen:raise ValueError('common development order differs')
 identity={'schema':'sparbliteration.public-common-specification-policy/v1','route':ROUTE,'implementation':_ref(__file__),'source_identity':source.identity,'development_data':data,'numerical_runtime_settings':copy.deepcopy(config['runtime']),'attribution':'source-model-lock-writer-boundary-v1','support_selection':policy(config),'specifications':specifications(),'selection_policy':SELECTION,'maximum_distinct_candidates':1}
 return {'schema':'sparbliteration.specification-binding/v1','route':ROUTE,'contract':{'policy':identity,'sha256':hashlib.sha256(canonical(identity)).hexdigest()},'source_identity':source.identity,'maximum_distinct_candidates':1,'selection_policy':SELECTION,'specifications':specifications()}
def statistics(source,model_lock,cache,kinds,search,*,candidate_specs=None):
 """Pure CPU attribution over authenticated captured source data."""
 from . import normalization
 adapter=model_lock['writer_boundary_adapter']
 if adapter=='identity':return cache['statistics']
 if adapter=='olmo3-post-writer-rmsnorm-v1':
  from .olmo3_boundary import statistics as olmo3_statistics
  return olmo3_statistics(source,model_lock,cache,kinds,search,candidate_specs=specifications()if candidate_specs is None else candidate_specs)
 if adapter!='gemma4-post-writer-rmsnorm-v1':raise ValueError('unadmitted common writer-boundary adapter')
 result=dict(cache['statistics']);windows=[s['window'] for s in (specifications() if candidate_specs is None else candidate_specs)]
 if not windows or any(len(w)!=2 or not 0<=w[0]<w[1]<=1 for w in windows):raise ValueError('invalid attribution windows')
 for name in sorted(result):
  layer_index=cache['metadata'][name]['layer']
  if not any(math.floor(w[0]*cache['layers'])<=layer_index<math.ceil(w[1]*cache['layers'])for w in windows):continue
  layer=name.split('.self_attn.')[0]if'.self_attn.'in name else name.split('.mlp.')[0]
  if name.endswith('.self_attn.o_proj.weight'):nk=layer+'.post_attention_layernorm.weight'
  elif name.endswith('.mlp.down_proj.weight'):nk=layer+'.post_feedforward_layernorm.weight'
  else:raise ValueError('unadmitted normalized writer')
  scalar=source.tensor(layer+'.layer_scalar')
  if scalar.numel()!=1:raise ValueError('layer scalar differs')
  value=normalization.normalized_statistics(source.tensor(name),cache['directions'][name],cache['writer_inputs'][name],kinds,adapter=adapter,minimum_contrast=search['minimum_contrast'],norm_weight=source.tensor(nk),epsilon=model_lock['normalization_epsilon'],layer_scalar=float(scalar.reshape(-1)[0]))
  result[name]=vars(value)
 return result

def attributed_cache(runner,cache):
 """Reuse original capture; normalize only through the admitted public adapter."""
 from .engine import _read,_write,_record,_check,_load_torch,_save_torch
 from .bounded_search import binding
 bound=binding(runner.config,runner.source,runner.rows)
 adapter=runner.model_lock['writer_boundary_adapter'];raw=_record(runner.output/'private/capture/statistics.pt');path=runner.output/'private/capture/common_statistics.pt';receipt=runner.output/'runs/common_attribution.json'
 identity={'registration_sha256':runner.digest,'raw_capture':raw,'adapter':adapter,'policy':_ref(__file__),'attribution_policy':ATTRIBUTION_POLICY,'specification_binding':bound['contract'],'attributed_windows':[s['window']for s in bound['specifications']]}
 if receipt.exists():
  old=_read(receipt)
  if any(old[k]!=v for k,v in identity.items()):raise ValueError('common attribution resume differs')
  if adapter=='identity':return cache
  return {**cache,'statistics':_load_torch(_check(old['statistics']))}
 if adapter=='identity':
  _write(receipt,{**identity,'decision':'identity-exact','statistics':raw},immutable=True);return cache
 values=statistics(runner.source,runner.model_lock,cache,[r['kind']for r in runner.splits['direction']],runner.config['search'],candidate_specs=bound['specifications'])
 _save_torch(path,values);_write(receipt,{**identity,'decision':'registered-normalization','statistics':_record(path)},immutable=True)
 return {**cache,'statistics':values}
