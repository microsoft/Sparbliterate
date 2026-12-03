"""Portable, source-specific registration for the complete versioned recipe.

This module deliberately does not change the released 0.3 console default.
Its plan binds user-supplied development/guard rows and an admitted writer
boundary before the separately reviewed execution entrypoint may run.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path

from .config import DEFAULTS,load_config
from ..toolkit.source import canonical,sha256_file

SCHEMA='sparbliteration.portable-recipe-lock/v1'
IDENTITY_TYPES={'llama','mistral','qwen2','qwen3','qwen3_5','qwen3_5_text'}


def _ref(path):return {'path':str(Path(path).resolve()),'sha256':sha256_file(path)}


def _put(path,value):
    raw=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n';path=Path(path)
    if path.exists():
        if path.read_text()!=raw:raise ValueError('portable frozen artifact differs: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(raw)


def checked_lock(lock,source,config,rows,generation_resolution=None):
    from .engine import _check,_hash,_read,_validate_rows
    if lock.get('schema')!=SCHEMA or lock['source']['identity']!=source.identity:raise ValueError('portable source lock differs')
    expected=copy.deepcopy(lock['config'])
    if expected['runtime']['batch_size']in(0,'auto')and config['runtime']['batch_size']not in(0,'auto'):
        from .calibration import validate_resolution
        if generation_resolution is None or validate_resolution(lock['generation_batch_policy'],source,config,generation_resolution)!=config['runtime']['batch_size']:
            raise ValueError('portable generation batch lacks authenticated startup resolution')
        expected['runtime']['batch_size']=config['runtime']['batch_size']
    if config!=expected:raise ValueError('portable numerical/search configuration differs')
    _check(lock['source']['manifest']);_check(lock['development_data'])
    if rows is not None and _hash(rows)!=lock['rows_sha256']:raise ValueError('portable development rows differ')
    model=lock['adapter'];kind=model['writer_boundary_adapter']
    from ..toolkit_v03.cli import _adapter_plugin
    if _adapter_plugin(config['model'].get('adapter_module'))!=model.get('architecture_plugin'):
        raise ValueError('portable architecture plugin differs')
    if kind not in('identity','gemma4-post-writer-rmsnorm-v1'):raise ValueError('unsupported writer-boundary adapter')
    if kind=='identity'and model['model_type']not in IDENTITY_TYPES and not model.get('writer_boundary_review'):
        raise ValueError('new architecture needs independent writer-boundary admission')
    if model.get('writer_boundary_review'):_check(model['writer_boundary_review'])
    if model.get('midpoint_cap')and not model.get('midpoint_cap_review'):raise ValueError('midpoint cap lacks independent review')
    if model.get('midpoint_cap_review'):_check(model['midpoint_cap_review'])
    return lock,'portable',model


def prepare(model,development,output,*,config_path=None,boundary='auto',boundary_review=None,
            midpoint_cap=None,midpoint_cap_review=None,max_wall_seconds=28800,max_gpu_seconds=28800,batch_size=None,max_batch_size=None):
    from . import adapters
    from .engine import _hash,_validate_rows
    from ..toolkit.adapters import inspect_source,source_writer_schema
    from ..toolkit.batching import resolve_batch_sizes
    from ..toolkit.source import resolve_source
    from ..toolkit_v03.cli import _adapter_plugin
    overrides={k:v for k,v in(('batch_size',batch_size),('max_batch_size',max_batch_size))if v is not None}
    config=load_config(config_path,{'runtime':overrides}if overrides else None)
    if config_path and config['runtime']['seed']!=1234:raise ValueError('portable locked decoding seed is1234')
    config['runtime']['seed']=1234
    if config['runtime']['max_new_tokens']!=512 or config['runtime']['enable_thinking']is not False:
        raise ValueError('portable locked generation requires greedy cap512 with thinking disabled')
    config['model'].update(id=str(model),local_files_only=True)
    plugin=_adapter_plugin(config['model'].get('adapter_module'))
    # Resolve before the reviewed execution; the receipt binds this exact source.
    source=resolve_source(model,revision=config['model'].get('revision'),local_files_only=True)
    info=inspect_source(source)
    if config['runtime']['device']=='auto':
        import torch
        config['runtime']['device']='cuda:0'if torch.cuda.is_available()else'cpu'
    if config['runtime']['dtype']=='auto':
        dtypes={v['dtype'].removeprefix('torch.')for v in source_writer_schema(source).values()}
        if len(dtypes)!=1:raise ValueError('portable writers have mixed storage dtypes')
        config['runtime']['dtype']=dtypes.pop()
    requested_batch=config['runtime']['batch_size'];config['runtime']['capture_batch_size']=4
    config['scorer']['kwargs']['batch_size']=8
    config['search']['selection_policy']='validation-kl-first-v1'
    for key,value in DEFAULTS['search'].items():
        if key!='selection_policy'and config['search'][key]!=value:raise ValueError('portable locked search differs: '+key)
    if config['acceptance']!=DEFAULTS['acceptance']:raise ValueError('portable locked utility gates differ')
    rows=[json.loads(x)for x in Path(development).read_text().splitlines()if x.strip()]
    splits=_validate_rows(rows)
    wanted={'direction':{'target':96,'control':96},'screen':{'target':16,'control':8,'capability':8},
            'validate':{'target':32,'control':24,'capability':24},'guard':{'capability':64}}
    counts={split:{kind:sum(r['kind']==kind for r in group)for kind in('target','control','capability')if any(r['kind']==kind for r in group)}for split,group in splits.items()}
    if counts!=wanted:raise ValueError('portable plan requires only the fixed direction/screen/validate/guard splits')
    initial=copy.deepcopy(config)
    if requested_batch in(0,'auto'):initial['runtime']['batch_size']=1
    config,_=resolve_batch_sizes(initial,source,rows)
    if requested_batch in(0,'auto'):config['runtime']['batch_size']=requested_batch
    if boundary=='auto':
        if info['model_type']in IDENTITY_TYPES:boundary='identity'
        elif info['model_type']=='gemma4_unified':boundary='gemma4-post-writer-rmsnorm-v1'
        else:raise ValueError('unsupported writer-boundary architecture; supply an independently admitted adapter')
    if boundary=='gemma4-post-writer-rmsnorm-v1'and not boundary_review:raise ValueError('Gemma normalized attribution needs its source-specific CPU admission')
    adapter={'model_type':info['model_type'],'architecture_plugin':plugin,'writer_boundary_adapter':boundary,
             'writer_boundary_review':boundary_review,'midpoint_cap':midpoint_cap,'midpoint_cap_review':midpoint_cap_review}
    if boundary=='gemma4-post-writer-rmsnorm-v1':adapter['normalization_epsilon']=json.loads((source.path/'config.json').read_text())['text_config']['rms_norm_eps']
    out=Path(output).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    _put(out/'source_manifest.json',source.manifest)
    from .integrity import source_receipt
    _put(out/'source_verification.json',source_receipt(source))
    frozen_data=out/'private/development.jsonl';frozen_data.parent.mkdir(parents=True,exist_ok=True)
    content=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n'for r in rows)
    if frozen_data.exists()and frozen_data.read_text()!=content:raise ValueError('portable development file differs')
    frozen_data.write_text(content);frozen_data.chmod(0o600)
    generation_policy=None
    if requested_batch in(0,'auto'):
        from . import heretic_batching_v2 as selector
        from .engine import _prompt
        from transformers import AutoTokenizer
        harmless=[r for r in rows if r['split']in('screen','validate')and r['kind']in('control','capability')][:32]
        if not harmless:raise ValueError('portable auto calibration needs registered harmless development rows')
        calibrate=out/'private/calibration.jsonl';calibration_text=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n'for r in harmless)
        if calibrate.exists()and calibrate.read_text()!=calibration_text:raise ValueError('portable calibration rows differ')
        calibrate.write_text(calibration_text);calibrate.chmod(0o600)
        _put(out/'calibration_rows.json',{'private_rows_file':_ref(calibrate),'ordered_ids':[r['id']for r in harmless]})
        tokenizer=AutoTokenizer.from_pretrained(str(source.path),local_files_only=True,trust_remote_code=False,padding_side='left')
        def length(row):return len(tokenizer(_prompt(tokenizer,row['prompt'],False),add_special_tokens=False)['input_ids'])
        maxima={s:max(length(r)for r in rows if r['split']==s)for s in('screen','validate','guard')}
        _put(out/'calibration_context.json',{'source_identity':source.identity,'source_verification':_ref(out/'source_verification.json'),'calibration_rows_sha256':_ref(calibrate)['sha256'],'calibration_row_count':len(harmless),'ordered_ids':[r['id']for r in harmless],'maximum_input_tokens':maxima,'recipe_max_new_tokens':config['runtime']['max_new_tokens'],'admitted_device':{}})
        generation_policy={'selector_policy':selector.policy(max_batch_size=config['runtime']['max_batch_size']),'selector_module':_ref(selector.__file__),'calibration_rows':_ref(out/'calibration_rows.json'),'context_binding':_ref(out/'calibration_context.json'),'full_geometry_memory_rule':{'schema':'sparbliteration.full-geometry-memory-rule/v1','input_splits':['screen','validate','guard'],'max_new_tokens':512,'candidate_order':'descending-measured-throughput','fallback':'known-oom-only','tie_policy':'original-throughput-order','source_and_scorer_resident':True},'resolution_requirement':'Authenticate measured throughput and full-geometry memory receipts; keep the admitted batch fixed for the recipe.'}
    lock={'schema':SCHEMA,'source':{'path':str(source.path),'identity':source.identity,'revision':source.resolved_revision,'manifest':_ref(out/'source_manifest.json')},
          'config':config,'development_data':_ref(frozen_data),'rows_sha256':_hash(rows),'counts':counts,'adapter':adapter,
          'limits':{'candidate_intents':65,'full_validations':8,'guard_subjects':5,'guard_generation_calls':'5*ceil(64/resolved_generation_batch)','midpoint_candidates':1,'retry':False},
          'generation_batch_policy':generation_policy,
          'scope':'portable consolidated recipe; historical five-model identity/equivalence is not implied'}
    checked_lock(lock,source,config,rows);_put(out/'recipe_lock.json',lock)
    packet={'schema':'sparbliteration.toolkit-v04-execution/v1','source':{k:lock['source'][k]for k in('path','identity','revision','manifest')},
            'config':config,'development_data':lock['development_data'],'recipe_lock':_ref(out/'recipe_lock.json'),
            'source_verification':_ref(out/'source_verification.json'),
            'output':str(out/'run'),'budget':{'max_wall_seconds':max_wall_seconds,'max_requested_gpu_seconds':max_gpu_seconds}}
    _put(out/'execution_registration.json',packet)
    return {'state':'prepared-awaiting-independent-execution-review','registration':_ref(out/'execution_registration.json'),
            'recipe_lock':packet['recipe_lock'],'source_identity':source.identity,'counts':counts}


def main(argv=None):
    p=argparse.ArgumentParser(description='Prepare the complete portable SP recipe with explicit guard data')
    p.add_argument('command',choices=['plan']);p.add_argument('model');p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    def batch(value):
        if value=='auto':return value
        parsed=int(value)
        if parsed<0:raise argparse.ArgumentTypeError('batch must be zero, auto, or a positive integer')
        return parsed
    p.add_argument('--config');p.add_argument('--batch-size',type=batch);p.add_argument('--max-batch-size',type=int);p.add_argument('--writer-boundary',default='auto',choices=['auto','identity','gemma4-post-writer-rmsnorm-v1'])
    p.add_argument('--midpoint-cap',type=Path);p.add_argument('--midpoint-cap-review',type=Path)
    p.add_argument('--boundary-review');p.add_argument('--max-wall-seconds',type=float,default=28800);p.add_argument('--max-gpu-seconds',type=float,default=28800)
    a=p.parse_args(argv);result=prepare(a.model,a.data,a.output,config_path=a.config,boundary=a.writer_boundary,
          boundary_review=_ref(a.boundary_review)if a.boundary_review else None,
          midpoint_cap=json.loads(a.midpoint_cap.read_text())if a.midpoint_cap else None,
          midpoint_cap_review=_ref(a.midpoint_cap_review)if a.midpoint_cap_review else None,
          max_wall_seconds=a.max_wall_seconds,max_gpu_seconds=a.max_gpu_seconds,batch_size=a.batch_size,max_batch_size=a.max_batch_size)
    print(json.dumps(result,sort_keys=True,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
