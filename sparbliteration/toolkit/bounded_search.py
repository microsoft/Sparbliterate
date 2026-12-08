"""Dispatch for the finite, source-bound candidate pools of the public recipes."""
from __future__ import annotations

ROUTES=('bounded-auto-v1','bounded-common-v1','bounded-rms27-v1')

def binding(config,source,rows):
 """Authenticate the complete finite pool before any target execution."""
 route=config['search']['route']
 if route=='bounded-auto-v1':
  from .auto_recipe import binding as auto_binding
  return auto_binding(config,source,rows)
 if route=='bounded-common-v1':
  from .paper_common_recipe import binding as paper_binding
  return paper_binding(config,source,rows)
 if route=='bounded-rms27-v1':
  from .common_recipe import binding as common_binding
  return common_binding(config,source,rows)
 raise ValueError('unsupported search route')

def limits(bound):
 n=len(bound['specifications'])
 return {'candidate_intents':n,'full_validations':n,'guard_subjects':n+1,'guard_generation_calls':str(n+1)+'*ceil(64/generation_batch)','retry':False}

def retain_alias(records,record,baseline,acceptance):
 """Keep the public recipe's preferred alias for one dense content identity."""
 from . import recipe
 cid=record['candidate_id'];prior=records.get(cid)
 if prior is not None and(prior['metrics']!=record['metrics']or prior['changed_values']!=record['changed_values']):raise ValueError('identical candidate content has inconsistent validation')
 def key(value):return recipe.ranking_key((recipe.decision(value['metrics'],baseline,value['changed_values'],acceptance)['ranking'],value['spec_id'],value))
 if prior is None or key(record)<key(prior):records[cid]=record

def execute(runner,cache,supports,baselines):
 if runner.config['search']['route']=='bounded-auto-v1':
  from .auto_recipe import execute as execute_auto
  return execute_auto(runner,cache,supports,baselines)
 from .engine import _write,_record
 from . import recipe,selection_policy
 from .route import ordered_candidates,_record_metrics,guard
 bound=binding(runner.config,runner.source,runner.rows)
 if set(baselines)!={'validate'}:raise ValueError('finite route baseline differs')
 if len(runner.splits.get('guard',[]))!=64 or any(r['kind']!='capability'for r in runner.splits['guard']):raise ValueError('finite route requires exact64 guard')
 baseline=baselines['validate']['aggregate']
 if baseline['target']['n']!=32:raise ValueError('finite validation quality denominator differs')
 _write(runner.output/'runs/specifications.json',{'registration_sha256':runner.digest,'binding':bound},immutable=True)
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
  incumbent,_,_=selection_policy.ranked_source_candidate(full,baseline,runner.config['acceptance'],source_guard,lambda record:guard(runner,record['candidate']),record_decision)
  if incumbent is not None:quality=incumbent['metrics']['target']['mean_score']
 if intents!=len(specs)or len(full)>bound['maximum_distinct_candidates']:raise ValueError('finite route census differs')
 result={'champion':None if incumbent is None else incumbent['candidate'],'candidate_configurations':intents,'distinct_screened_checkpoints':0,'distinct_validated_checkpoints':len(measured),'valid_finalists':len(eligible),'quality_improvement':quality-baseline['target']['mean_score'],'full_validations':len(measured),'confirmation':None,'search_route':bound['route'],'specification_binding':bound['contract'],'constructed_candidates':constructed,'source_validation':_record(runner.output/'evaluations'/('source-'+runner.source.identity)/'validate/result.json'),'candidate_validations':evaluations}
 _write(runner.output/'runs/terminal_selection.json',{'registration_sha256':runner.digest,**result},immutable=True)
 return result
