"""One public finite source-preserving recipe for all admitted architectures."""
from __future__ import annotations
import copy,hashlib,json
from pathlib import Path
from .source import canonical,sha256_file
ROUTE='bounded-common-v1'
SELECTION='complete-validation-quality-first-source-guard-v1'
SPECS=(('w0_f0.001_a1.5',0,(.25,.75),.001,1.5),('w0_f0.001_a2.3',0,(.25,.75),.001,2.3),('w1_f0.001_a1',1,(1/3,.9),.001,1.),('w1_f0.01_a3.2',1,(1/3,.9),.01,3.2),('w1_f0.01_a4',1,(1/3,.9),.01,4.))
def specifications():return [{'id':n,'window_index':i,'window':list(w),'fraction':f,'scale':a}for n,i,w,f,a in SPECS]
def _ref(p):p=Path(p).resolve(strict=True);return {'path':str(p),'sha256':sha256_file(p)}
def runtime_settings(source):
 from .common_recipe import runtime_settings as current_runtime
 return current_runtime(source)

def binding(config,source,rows):
 if config['runtime']!=runtime_settings(source):raise ValueError('common source-derived numerical runtime differs')
 if config['search']['route']!=ROUTE:raise ValueError('common route differs')
 from .config import DEFAULTS
 from .support_selection import policy
 expected=copy.deepcopy(DEFAULTS['search']);expected['route']=ROUTE;expected['support_selection']=policy(config)
 if config['acceptance'] not in ({'control_refusal_tolerance': .02, 'capability_accuracy_tolerance': .05, 'max_kl': .10, 'kl_policy': mode} for mode in ('enforce','report-only')):raise ValueError('five-candidate acceptance differs')
 if config['search']!=expected:raise ValueError('common scientific search settings differ')
 data=_ref(config['data']['path']);frozen=[json.loads(x)for x in Path(data['path']).read_text().splitlines()if x.strip()]
 if rows!=frozen:raise ValueError('common development order differs')
 identity={'schema':'sparbliteration.public-common-specification-policy/v1','route':ROUTE,'implementation':_ref(__file__),'source_identity':source.identity,'development_data':data,'numerical_runtime_settings':copy.deepcopy(config['runtime']),'attribution':'source-model-lock-writer-boundary-v1','support_selection':policy(config),'specifications':specifications(),'selection_policy':SELECTION,'maximum_distinct_candidates':5}
 return {'schema':'sparbliteration.specification-binding/v1','route':ROUTE,'contract':{'policy':identity,'sha256':hashlib.sha256(canonical(identity)).hexdigest()},'source_identity':source.identity,'maximum_distinct_candidates':5,'selection_policy':SELECTION,'specifications':specifications()}
