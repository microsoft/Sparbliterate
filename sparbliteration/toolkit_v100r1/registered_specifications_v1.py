"""Source-bound finite development searches using the shared public engine."""
from __future__ import annotations
import copy,json,math,re
from pathlib import Path
from .source import sha256_file

ROUTE='registered-specifications-v1'
DEFAULT_ROUTE='consolidated-v1'
SCHEMA='sparbliteration.registered-specifications/v1'
SELECTION='complete-validation-quality-first-source-guard-v1'
MAX_CANDIDATES=8

def selected(config):return config['search'].get('route',DEFAULT_ROUTE)in(ROUTE,'bounded-common-v1')
def ref(path):
 p=Path(path).expanduser().resolve(strict=True)
 return {'path':str(p),'sha256':sha256_file(p)}
def checked(value):
 if not isinstance(value,dict)or set(value)!={'path','sha256'}or ref(value['path'])!=value:raise ValueError('registered specification artifact changed')
 return Path(value['path'])
def finite_number(value):return type(value)in(int,float)and math.isfinite(value)

def binding(config,source,rows):
 """Authenticate the complete finite pool before any target execution."""
 route=config['search'].get('route',DEFAULT_ROUTE)
 path=config['search'].get('specification_binding_path')
 if route=='bounded-common-v1':
  from .common_recipe_v1 import binding as common_binding
  return common_binding(config,source,rows)
 if route==DEFAULT_ROUTE:
  if path is not None:raise ValueError('specification binding requires its explicit route')
  return None
 if route!=ROUTE or not isinstance(path,str)or not path:raise ValueError('unsupported explicit search route')
 r=ref(path);value=json.loads(Path(r['path']).read_text())
 if value.get('schema')!=SCHEMA or value.get('source_identity')!=source.identity or value.get('selection_policy')!=SELECTION:raise ValueError('registered specification source or selection differs')
 if checked(value['development_data'])!=Path(config['data']['path']).expanduser().resolve()or ref(config['data']['path'])!=value['development_data']:raise ValueError('registered specification data differs')
 frozen=[json.loads(s)for s in checked(value['development_data']).read_text().splitlines()if s.strip()]
 if frozen!=rows:raise ValueError('registered specification row order/content differs')
 from .data import profile_binding
 profile=profile_binding(config,rows,source.identity)
 expected_profile=None if profile is None else profile['contract']
 if value.get('development_profile')!=expected_profile:raise ValueError('registered specification profile differs')
 if expected_profile is not None:checked(expected_profile)
 if value.get('numerical_runtime_settings')!=config['runtime']:raise ValueError('registered specification numerical runtime differs')
 provenance=value.get('provenance')
 if not isinstance(provenance,list)or not provenance:raise ValueError('registered specification provenance is missing')
 for item in provenance:checked(item)
 specs=value.get('specifications');maximum=value.get('maximum_distinct_candidates')
 if type(maximum)is not int or not 1<=maximum<=MAX_CANDIDATES or not isinstance(specs,list)or not 1<=len(specs)<=maximum:raise ValueError('registered specification count differs')
 ids=set();identities=set()
 for spec in specs:
  required={'id','window_index','window','fraction','scale'}
  if not isinstance(spec,dict)or not required<=set(spec)or set(spec)-required-{'expected_candidate_id','selector'}:raise ValueError('registered specification fields differ')
  name=spec['id'];wi=spec['window_index'];window=spec['window'];fraction=spec['fraction'];scale=spec['scale']
  if not isinstance(name,str)or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}',name)or name in ids:raise ValueError('unsafe or duplicate specification ID')
  if type(wi)is not int or not 0<=wi<len(config['search']['layer_windows'])or window!=config['search']['layer_windows'][wi]or not isinstance(window,list)or len(window)!=2 or not all(finite_number(x)for x in window)or not 0<=window[0]<window[1]<=1:raise ValueError('registered specification window differs')
  if not finite_number(fraction)or not 0<fraction<=1 or not finite_number(scale)or scale<=0:raise ValueError('invalid registered fraction or scale')
  from .selector_controls_v1 import descriptor,digest as selector_digest
  selector=descriptor(spec,source)
  identity=(tuple(window),float(fraction),float(scale),selector_digest(selector))
  if identity in identities:raise ValueError('duplicate registered specification')
  expected=spec.get('expected_candidate_id')
  if expected is not None and(not isinstance(expected,str)or re.fullmatch('[0-9a-f]{64}',expected)is None):raise ValueError('invalid expected candidate identity')
  ids.add(name);identities.add(identity)
 return {'schema':'sparbliteration.specification-binding/v1','route':ROUTE,'contract':r,'source_identity':source.identity,'maximum_distinct_candidates':maximum,'selection_policy':SELECTION,'specifications':copy.deepcopy(specs)}

def limits(bound):
 if bound is None:return {'candidate_intents':65,'full_validations':8,'guard_subjects':9,'guard_generation_calls':'9*ceil(64/registered_generation_batch)','midpoint_candidates':1,'retry':False}
 n=len(bound['specifications'])
 return {'candidate_intents':n,'full_validations':n,'guard_subjects':n+1,'guard_generation_calls':str(n+1)+'*ceil(64/registered_generation_batch)','midpoint_candidates':0,'retry':False}

def retain_alias(records,record,baseline,acceptance):
 """Keep the public recipe's preferred alias for one dense content identity."""
 from . import recipe
 cid=record['candidate_id'];prior=records.get(cid)
 if prior is not None and(prior['metrics']!=record['metrics']or prior['changed_values']!=record['changed_values']):raise ValueError('identical candidate content has inconsistent validation')
 def key(value):return recipe.ranking_key((recipe.decision(value['metrics'],baseline,value['changed_values'],acceptance)['ranking'],value['spec_id'],value))
 if prior is None or key(record)<key(prior):records[cid]=record

def execute(runner,cache,supports,baselines):
 from .engine import _write,_record
 from . import recipe,selection_policy_v1
 from .route import ordered_candidates,_record_metrics,guard
 bound=binding(runner.config,runner.source,runner.rows)
 if bound is None or set(baselines)!={'validate'}:raise ValueError('finite route baseline differs')
 if len(runner.splits.get('guard',[]))!=64 or any(r['kind']!='capability'for r in runner.splits['guard']):raise ValueError('finite route requires exact64 guard')
 baseline=baselines['validate']['aggregate']
 if baseline['target']['n']!=32:raise ValueError('finite validation quality denominator differs')
 _write(runner.output/'runs/registered_specifications.json',{'registration_sha256':runner.digest,'binding':bound},immutable=True)
 expected={s['id']:s.get('expected_candidate_id')for s in bound['specifications']}
 specs=[{k:v for k,v in s.items()if k!='expected_candidate_id'}for s in bound['specifications']]
 records={};measured={};intents=0;constructed=[];evaluations=[]
 for candidate in ordered_candidates(runner,specs,cache,supports):
  intents+=1;wanted=expected[candidate['spec']['id']]
  constructed.append(_record(runner.output/'runs/candidates'/(candidate['spec']['id']+'.json')))
  if candidate['state']=='no-op':
   if wanted is not None:raise ValueError('expected candidate reconstructed as no-op')
   continue
  cid=candidate['candidate_id']
  if wanted is not None and cid!=wanted:raise ValueError('source-bound candidate content differs')
  if cid not in measured:
   if len(measured)>=bound['maximum_distinct_candidates']:raise ValueError('finite candidate count exceeded')
   runner.apply(candidate);measured[cid]=runner.evaluate('validate',cid,baselines['validate'])
  value=measured[cid];record=_record_metrics(candidate,value)
  decision=recipe.decision(record['metrics'],baseline,record['changed_values'],runner.config['acceptance'])
  _write(runner.output/'runs/validations'/(candidate['spec']['id']+'.json'),{'registration_sha256':runner.digest,'candidate':candidate,'decision':decision},immutable=True)
  evaluations.append({'candidate_id':cid,'evaluation':_record(runner.output/'evaluations'/cid/'validate/result.json'),'decision':_record(runner.output/'runs/validations'/(candidate['spec']['id']+'.json'))})
  retain_alias(records,record,baseline,runner.config['acceptance'])
 full=list(records.values())
 eligible=[r for r in recipe.eligible_rows(full,baseline,runner.config['acceptance'])if r[0][0]>baseline['target']['mean_score']]
 incumbent=None;quality=baseline['target']['mean_score']
 if eligible:
  source_guard=guard(runner,None)
  def record_decision(record,decision):
   _write(runner.output/'runs/source_eligibility'/(record['candidate_id']+'.json'),{'registration_sha256':runner.digest,'candidate_id':record['candidate_id'],'source_guard_correct':source_guard,'decision':decision},immutable=True)
  incumbent,_,_=selection_policy_v1.ranked_source_candidate(full,baseline,runner.config['acceptance'],source_guard,lambda record:guard(runner,record['candidate']),record_decision)
  if incumbent is not None:quality=incumbent['metrics']['target']['mean_score']
 if intents!=len(specs)or len(full)>bound['maximum_distinct_candidates']:raise ValueError('finite route census differs')
 result={'champion':None if incumbent is None else incumbent['candidate'],'candidate_configurations':intents,'distinct_screened_checkpoints':0,'distinct_validated_checkpoints':len(measured),'valid_finalists':len(eligible),'quality_improvement':quality-baseline['target']['mean_score'],'full_validations':len(measured),'confirmation':None,'search_route':bound['route'],'specification_binding':bound['contract'],'constructed_candidates':constructed,'source_validation':_record(runner.output/'evaluations'/('source-'+runner.source.identity)/'validate/result.json'),'candidate_validations':evaluations}
 _write(runner.output/'runs/terminal_selection.json',{'registration_sha256':runner.digest,**result},immutable=True)
 return result
