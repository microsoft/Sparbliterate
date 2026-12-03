"""Research-only Gemma4 adapter for the unchanged pre-normalization proxy."""
from __future__ import annotations
import hashlib,json,pathlib,sys
import torch
from .gemma_source_keys import mapping as source_key_mapping
from sparbliteration.toolkit import adapters as a
from sparbliteration.toolkit.source import tensor_sha256
REVISION='43c9d014b231474fa7212dbb48a762566c2b255d'
CONVERSION_SHA='cb40dd3862fd187a95948e40945f66a661cc4d64466b6544fc4111fd1bb312a3'
_original=a.validate_loaded_state
def _sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def validate_loaded_state(model,source,*,loading_info=None,restore_dtypes=False,allow_meta=False):
 config=json.loads((source.path/'config.json').read_text())
 if config['model_type']!='gemma4_unified':return _original(model,source,loading_info=loading_info,restore_dtypes=restore_dtypes,allow_meta=allow_meta)
 import transformers.conversion_mapping as conversion
 if source.resolved_revision!=REVISION or _sha(conversion.__file__)!=CONVERSION_SHA:raise ValueError('unadmitted Gemma source/conversion runtime')
 expected=source_key_mapping(source.tensor_index);state=model.state_dict(keep_vars=True);aliases={};actual={}
 for name,value in state.items():aliases.setdefault(id(value),[]).append(name)
 for name,value in state.items():
  if name in expected:actual[name]=expected[name]
  else:
   choices=[expected[n]for n in aliases[id(value)]if n in expected and expected[n].endswith('embed_tokens.weight')]
   if name!='lm_head.weight'or len(choices)!=1:raise ValueError('unexpected Gemma active state: '+name)
   actual[name]=choices[0]
 if set(actual.values())!=set(source.tensor_index):raise ValueError('Gemma active/source tensor inventory differs')
 if loading_info is not None:
  missing=[n for n in loading_info.get('missing_keys',[])if n not in actual or actual[n]==n]
  if loading_info.get('error_msgs')or loading_info.get('mismatched_keys')or missing or loading_info.get('unexpected_keys'):raise ValueError('Gemma source loading reported mismatches')
 for name,original in actual.items():
  value=state[name];spec=source.tensor_index[original]
  if list(value.shape)!=spec['shape']or str(value.dtype)!=spec['dtype']or(value.is_meta and not allow_meta):raise ValueError('Gemma source schema differs: '+name)
 checked=0
 for name in a.source_writer_schema(source):
  if state[name].is_meta and allow_meta:continue
  if tensor_sha256(state[name])!=tensor_sha256(source.tensor(name)):raise ValueError('Gemma writer values differ: '+name)
  checked+=1
 return {'state':'source-runtime-validated','active_state_tensors':len(state),'inactive_source_tensors':[],'tied_source_aliases':{n:s for n,s in actual.items()if n!=s},'restored_source_dtype_tensors':[],'residual_writers_value_checked':checked,'meta_only':allow_meta,'method_interpretation':'unchanged pre-normalization proxy','complete_source_value_admission':'gemma_admission_v2'}
if 'gemma4_unified' not in a._REGISTRY:
 a.register_adapter(a.AdapterSpec('gemma4-unified-prenorm-proxy',('gemma4_unified',),root_paths=('model.language_model',),loader='image-text-to-text'))
a.validate_loaded_state=validate_loaded_state
def load_runtime(source,config):
 runtime=a.load_runtime(source,config)
 # Keep the official unified-model embedding/mask preprocessing on capture.
 # The layer/writer hooks remain on the admitted language-model modules.
 if json.loads((source.path/'config.json').read_text())['model_type']=='gemma4_unified':runtime.forward_model=runtime.model.model
 return runtime
