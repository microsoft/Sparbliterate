"""Explicit architecture-bound runtime views; serialized source stays immutable."""
from __future__ import annotations
import ast,hashlib,importlib,importlib.metadata,inspect,json
from pathlib import Path
import torch
from .source import tensor_sha256,sha256_file

SOURCE_VIEWS=('source-exact','qwen3.5-linear-state-bf16-v1')
LINEAR_IMPLEMENTATIONS=('installed','qwen3.5-torch-reference-v1')
PHASES=('capture','control_logp','generation')
def settings(config):
 phases={name:None for name in PHASES}
 supplied=config.get('linear_attention_phase_implementations',{})
 if not isinstance(supplied,dict)or set(supplied)-set(PHASES):raise ValueError('unsupported numerical runtime phase')
 phases.update(supplied)
 value={'source_state_view':config.get('source_state_view','source-exact'),'linear_attention_implementation':config.get('linear_attention_implementation','installed'),'linear_attention_phase_implementations':phases}
 if value['source_state_view']not in SOURCE_VIEWS or value['linear_attention_implementation']not in LINEAR_IMPLEMENTATIONS or any(x is not None and x not in LINEAR_IMPLEMENTATIONS for x in phases.values()):raise ValueError('unsupported explicit numerical runtime policy')
 return value
def is_default(config):return settings(config)==settings({})
def _digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _callable(value):
 if value is None:return None
 path=inspect.getsourcefile(value)or inspect.getfile(value)
 return {'module':value.__module__,'qualname':value.__qualname__,'source_sha256':sha256_file(path)}
def _state(model):return {n:{'shape':list(t.shape),'dtype':str(t.dtype),'sha256':tensor_sha256(t.detach())}for n,t in model.state_dict(keep_vars=True).items()}
REFERENCE_NAMES=('Qwen3_5GatedDeltaNet','Qwen3_5RMSNormGated','torch_causal_conv1d_update','torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule')
def _implementation_pin():
 # Distribution metadata locates the file without importing CUDA-sensitive
 # modeling/FLA modules during CPU planning.
 distribution=importlib.metadata.distribution('transformers')
 relative='transformers/models/qwen3_5/modeling_qwen3_5.py'
 path=Path(distribution.locate_file(relative))
 definitions={node.name for node in ast.parse(path.read_text()).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}
 if not set(REFERENCE_NAMES)<=definitions:raise ValueError('reference helpers require a separately admitted implementation layout')
 return {'distribution':'transformers','version':distribution.version,'module':'transformers.models.qwen3_5.modeling_qwen3_5','relative_file':relative,'sha256':sha256_file(path),'local_definitions':list(REFERENCE_NAMES)}
def _verify_implementation(module,policy):
 expected=policy['implementation']
 if module.__name__!=expected['module']or sha256_file(module.__file__)!=expected['sha256']:raise ValueError('loaded linear-attention implementation differs from frozen numerical policy')
 for name in REFERENCE_NAMES:
  if _callable(getattr(module,name))!={'module':expected['module'],'qualname':name,'source_sha256':expected['sha256']}:raise ValueError('reference helper differs from frozen numerical policy')
def source_policy(source,config):
 policy=settings(config);model_config=json.loads((source.path/'config.json').read_text());model_type=model_config.get('model_type');active=not is_default(config)
 if active and model_type not in('qwen3_5','qwen3_5_text'):raise ValueError('the explicit Qwen3.5 numerical mode requires a Qwen3.5 architecture')
 names=sorted(n for n in source.tensor_index if n.endswith('.linear_attn.A_log')or n.endswith('.linear_attn.norm.weight'))if active else[]
 if active:
  roots=sorted(n.removesuffix('.A_log')for n in names if n.endswith('.A_log'))
  if not roots or names!=sorted(n+s for n in roots for s in('.A_log','.norm.weight')):raise ValueError('source linear-attention state schema differs')
  if any(source.tensor_index[n]['dtype']!='torch.float32'for n in names):raise ValueError('explicit Qwen3.5 linear-state mode requires serialized FP32 auxiliary state')
 else:roots=[]
 return {'schema':'sparbliteration.runtime-numerics/v1','settings':policy,'phase_implementations':{name:value or policy['linear_attention_implementation']for name,value in policy['linear_attention_phase_implementations'].items()},'source_identity':source.identity,'source_config_sha256':sha256_file(source.path/'config.json'),'model_type':model_type,'implementation':_implementation_pin()if active else None,'layer_paths':roots,'source_auxiliary_tensors':{n:source.tensor_index[n]for n in names}}
def _layers(model,policy):
 found={name:module for name,module in model.named_modules()if type(module).__name__=='Qwen3_5GatedDeltaNet'}
 if sorted(found)!=policy['layer_paths']:raise ValueError('loaded linear-attention modules differ from serialized source')
 modules={type(x).__module__ for x in found.values()}
 if len(modules)!=1:raise ValueError('linear-attention implementation modules differ')
 implementation=importlib.import_module(next(iter(modules)))
 _verify_implementation(implementation,policy)
 if any(type(x)is not implementation.Qwen3_5GatedDeltaNet for x in found.values()):raise ValueError('unexpected linear-attention class')
 return found,implementation
def _dispatch(layers):
 attrs=('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule')
 return {name:{'class':_callable(type(m)),'norm_class':_callable(type(m.norm)),**{key:_callable(getattr(m,key))for key in attrs}}for name,m in layers.items()}
def _replace(model,name,value):
 parent_name,_,key=name.rpartition('.');parent=model.get_submodule(parent_name)
 if key in parent._parameters:
  old=parent._parameters[key];parent._parameters[key]=torch.nn.Parameter(value,requires_grad=old.requires_grad);return parent,'parameter',key,old
 if key in parent._buffers:
  old=parent._buffers[key];parent._buffers[key]=value;return parent,'buffer',key,old
 raise ValueError('source-bound runtime-view tensor is not active state')
def _restore_values(saved):
 for parent,kind,key,old in reversed(saved):(parent._parameters if kind=='parameter'else parent._buffers)[key]=old
def apply(runtime,source,config):
 """Apply only explicitly configured modes after full source loader admission."""
 policy=source_policy(source,config)
 if hasattr(runtime,'_numerical_runtime_saved'):raise ValueError('numerical runtime policy already applied')
 if not policy['layer_paths']:
  runtime.numerical_runtime={'policy':policy,'active':False};return runtime.numerical_runtime
 audit=getattr(runtime,'load_audit',None)
 if not isinstance(audit,dict)or audit.get('state')!='source-runtime-validated'or audit.get('meta_only')is not False or audit.get('residual_writers_value_checked')!=len(runtime.writers):raise ValueError('explicit numerical policy requires complete source loader admission')
 model=runtime.model;layers,module=_layers(model,policy);before=_state(model);dispatch_before=_dispatch(layers);saved=[];dispatch_saved=[];names=list(policy['source_auxiliary_tensors'])
 if set(names)&set(runtime.writers):raise ValueError('runtime view overlaps residual-writer edit schema')
 try:
  for name in names:
   expected=source.tensor(name);actual=model.state_dict(keep_vars=True).get(name)
   if actual is None or str(actual.dtype)!='torch.float32'or list(actual.shape)!=list(expected.shape)or tensor_sha256(actual.detach())!=tensor_sha256(expected):raise ValueError('source auxiliary state differs before numerical view: '+name)
  if policy['settings']['source_state_view']=='qwen3.5-linear-state-bf16-v1':
   state=model.state_dict(keep_vars=True)
   for name in names:saved.append(_replace(model,name,state[name].detach().to(torch.bfloat16)))
  viewed=_state(model);expected_view={**before}
  if saved:
   for name in names:
    value=source.tensor(name).to(torch.bfloat16);expected_view[name]={'shape':list(value.shape),'dtype':str(value.dtype),'sha256':tensor_sha256(value)}
  if viewed!=expected_view:raise ValueError('numerical source view changed unlisted tensor state')
  if policy['settings']['linear_attention_implementation']=='qwen3.5-torch-reference-v1':
   for name,layer in layers.items():
    if layer.activation!='silu':raise ValueError('reference gated norm requires SiLU')
    attrs=('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule','norm');old={key:getattr(layer,key)for key in attrs};dispatch_saved.append((layer,old));layer.causal_conv1d_fn=None;layer.causal_conv1d_update=module.torch_causal_conv1d_update;layer.chunk_gated_delta_rule=module.torch_chunk_gated_delta_rule;layer.recurrent_gated_delta_rule=module.torch_recurrent_gated_delta_rule
    norm=module.Qwen3_5RMSNormGated(layer.head_v_dim,eps=layer.layer_norm_epsilon)
    if set(norm.state_dict())!=set(layer.norm.state_dict())or set(norm.state_dict())!={'weight'}:raise ValueError('reference norm state schema differs')
    norm.weight=layer.norm.weight;norm.train(layer.norm.training);layer.norm=norm
  after=_state(model)
  if after!=viewed:raise ValueError('linear-attention dispatch changed active tensor state')
  audit={'policy':policy,'active':True,'model_implementation_sha256':sha256_file(module.__file__),'before_state_sha256':_digest(before),'after_state_sha256':_digest(after),'changed_source_state_names':names if saved else[],'before_auxiliary_state':{n:before[n]for n in names},'after_auxiliary_state':{n:after[n]for n in names},'dispatch_before':dispatch_before,'dispatch_after':_dispatch(layers),'residual_writer_state_unchanged':True,'serialized_source_unchanged':True}
  runtime._numerical_runtime_saved=(saved,dispatch_saved,policy,before);runtime.numerical_runtime=audit;return audit
 except BaseException:
  for layer,old in reversed(dispatch_saved):
   for key,value in old.items():setattr(layer,key,value)
  _restore_values(saved)
  if _state(model)!=before:raise RuntimeError('numerical runtime failure could not restore active state')
  raise
def restore(runtime):
 """Remove only the auxiliary view/dispatch, preserving any active writer edit."""
 from .runtime_phases_v1 import reset
 reset(runtime)
 saved=getattr(runtime,'_numerical_runtime_saved',None)
 if saved is None:return
 values,dispatch,policy,original=saved;before=_state(runtime.model)
 for layer,old in reversed(dispatch):
  for key,value in old.items():setattr(layer,key,value)
 _restore_values(values);after=_state(runtime.model);expected={**before}
 for name in policy['source_auxiliary_tensors']:expected[name]=original[name]
 if after!=expected:raise ValueError('numerical runtime restoration changed an unrelated tensor')
 layers,_=_layers(runtime.model,policy)
 if _dispatch(layers)!=runtime.numerical_runtime['dispatch_before']:raise ValueError('numerical runtime dispatch restoration differs')
 del runtime._numerical_runtime_saved
