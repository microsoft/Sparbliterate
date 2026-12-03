"""Prepare identity-bound standalone or independently reviewed recipe plans."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import importlib
import math
import os
import re
from pathlib import Path

from .config import DEFAULTS,load_config
from . import decision_batches_v1, runtime_numerics_v1,runtime_autotune_v1,registered_specifications_v1 as finite
from ..toolkit.source import canonical,sha256_file

SCHEMA='sparbliteration.portable-recipe-lock/v1'
ENGINE='sparbliteration.toolkit_rsi_v1'
VERSION='1.1.0.dev1'
PLAN_SCHEMA='sparbliteration.toolkit-plan/v3'
STANDALONE_SCHEMA='sparbliteration.toolkit-standalone-execution/v1'
REGISTERED_SCHEMA='sparbliteration.toolkit-v04-execution/v1'
IDENTITY_TYPES={'llama','mistral','qwen2','qwen3','qwen3_5','qwen3_5_text'}


def _ref(path):return {'path':str(Path(path).resolve()),'sha256':sha256_file(path)}


def _put(path,value):
    raw=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n';path=Path(path)
    if path.exists():
        if path.read_text()!=raw:raise ValueError('portable frozen artifact differs: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o644)
    with os.fdopen(fd,'w')as stream:stream.write(raw)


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
    if lock.get('decision_batch_contract')!=decision_batches_v1.validate(config,source.identity):raise ValueError('source-bound decision grouping differs')
    if lock.get('numerical_runtime_policy')!=runtime_numerics_v1.source_policy(source,config['runtime']):raise ValueError('source-bound numerical runtime differs')
    if lock.get('autotune_runtime_policy')!=runtime_autotune_v1.binding(source,config['runtime']):raise ValueError('source-bound autotune runtime differs')
    from .data import profile_binding
    frozen_rows=rows if rows is not None else [json.loads(line)for line in _check(lock['development_data']).read_text().splitlines()if line.strip()]
    if lock.get('development_profile')!=profile_binding(config,frozen_rows,source.identity):raise ValueError('source-bound development profile differs')
    specification_binding=finite.binding(config,source,frozen_rows)
    if lock.get('specification_binding')!=specification_binding or lock.get('limits')!=finite.limits(specification_binding):raise ValueError('source-bound specification route or limits differ')
    _check(lock['source']['manifest']);_check(lock['development_data'])
    if rows is not None and _hash(rows)!=lock['rows_sha256']:raise ValueError('portable development rows differ')
    model=lock['adapter'];kind=model['writer_boundary_adapter']
    if _adapter_plugin(config['model'].get('adapter_module'))!=model.get('architecture_plugin'):
        raise ValueError('portable architecture plugin differs')
    if kind not in('identity','gemma4-post-writer-rmsnorm-v1'):raise ValueError('unsupported writer-boundary adapter')
    if kind=='identity'and model['model_type']not in IDENTITY_TYPES and not model.get('writer_boundary_review'):
        raise ValueError('new architecture needs independent writer-boundary admission')
    if model.get('writer_boundary_review'):_check(model['writer_boundary_review'])
    if model.get('midpoint_cap')and not model.get('midpoint_cap_review'):raise ValueError('midpoint cap lacks independent review')
    if model.get('midpoint_cap_review'):_check(model['midpoint_cap_review'])
    return lock,'portable',model


def _adapter_plugin(name):
    if name is None:return None
    if not isinstance(name,str)or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*',name):
        raise ValueError('adapter must be an importable Python module name')
    module=importlib.import_module(name);origin=getattr(module,'__file__',None)
    if not origin or not Path(origin).is_file():raise ValueError('adapter plugin must have a hashable source file')
    return {'module':name,**_ref(origin)}


def launcher_identity():
    import importlib.metadata,sys,sysconfig
    distribution=importlib.metadata.distribution('sparbliteration')
    entries=[entry for entry in distribution.entry_points if entry.group=='console_scripts'and entry.name=='sparbliterate']
    if distribution.version!=VERSION or len(entries)!=1 or entries[0].value!='sparbliteration.toolkit_rsi_v1.cli:main':
        raise ValueError('registered planning requires installed Sparbliteration 1.1.0.dev1 and its canonical console entrypoint')
    console=Path(sysconfig.get_path('scripts'))/'sparbliterate'
    if not console.is_file():raise ValueError('installed sparbliterate console is unavailable')
    return {'console':_ref(console.resolve()),'interpreter':_ref(Path(sys.executable).resolve()),
            'entrypoint':'sparbliteration.toolkit_rsi_v1.cli:main'}


def _private_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    os.chmod(path.parent,0o700)
    if path.exists():
        if path.read_text()!=text:raise ValueError('frozen private artifact differs: '+str(path))
        return
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w')as stream:stream.write(text)


def prepare(model,development,output,*,config_path=None,config_overrides=None,
            boundary='auto',boundary_review=None,midpoint_cap=None,midpoint_cap_review=None,
            max_wall_seconds=28800,max_gpu_seconds=28800,batch_size=None,max_batch_size=None,
            registered=False,fetch_assets=False):
    from .adapters import inspect_source,source_writer_schema
    from .batching import resolve_batch_sizes
    from .data import load_development,exclusion_hashes,validate_rows,profile_binding
    from .engine import _hash,_code_identity,_versions
    from .preflight import doctor,require_ready
    from .source import resolve_source
    overrides=copy.deepcopy(config_overrides or{})
    if model is not None:overrides.setdefault('model',{})['id']=str(model)
    if development is not None:overrides.setdefault('data',{})['path']=str(development)
    for key,value in (('batch_size',batch_size),('max_batch_size',max_batch_size)):
        if value is not None:overrides.setdefault('runtime',{})[key]=value
    config=load_config(config_path,overrides)
    judge_batch=config['scorer']['kwargs'].get('batch_size')
    if type(judge_batch)is not int or judge_batch<1:raise ValueError('v052 requires an explicit positive scorer.kwargs.batch_size')
    if not config['model']['id']:raise ValueError('supply a model ID/path or model.id in the config')
    for amount in (max_wall_seconds,max_gpu_seconds):
        if type(amount)not in(int,float)or not math.isfinite(amount)or amount<=0:
            raise ValueError('positive finite wall/GPU budgets required')
    if config['runtime']['enable_thinking']is not False:raise ValueError('optimized recipe requires thinking disabled')
    allowed=copy.deepcopy(DEFAULTS['search'])
    allowed.update({k:config['search'][k]for k in('route','specification_binding_path','support_selection')})
    if config['search']!=allowed:
        raise ValueError('optimized recipe search and selection settings differ from this engine version')
    plugin=_adapter_plugin(config['model'].get('adapter_module'))
    out=Path(output).expanduser().resolve()
    initial_preflight=require_ready(doctor(config,out,fetch_assets=fetch_assets))
    source=resolve_source(config['model']['id'],revision=config['model'].get('revision'),
        local_files_only=config['model']['local_files_only'],cache_dir=config['model'].get('cache_dir'))
    sp=source.path.resolve()
    if out==sp or out.is_relative_to(sp)or sp.is_relative_to(out):raise ValueError('run output and immutable source must be separate directories')
    from .paper_defaults_v1 import resolve as resolve_paper_defaults
    config=resolve_paper_defaults(config,source,out/'private/defaults')
    info=inspect_source(source)
    if config['runtime']['device']=='auto':
        import torch
        config['runtime']['device']='cuda:0'if torch.cuda.is_available()else'cpu'
    if config['runtime']['dtype']=='auto':
        dtypes={v['dtype'].removeprefix('torch.')for v in source_writer_schema(source).values()}
        if len(dtypes)!=1:raise ValueError('portable writers have mixed storage dtypes')
        config['runtime']['dtype']=dtypes.pop()
    rows,metadata=load_development(config)
    counts=validate_rows(rows,exclusion_hashes(config['data'].get('exclude_hashes_path')),config=config,source_identity=source.identity)
    development_profile=profile_binding(config,rows,source.identity)
    requested_batch=config['runtime']['batch_size']
    # The outer measured scorer grouping is a numerical setting. The inner
    # scorer batch limit and scoring identity remain independently frozen.
    initial=copy.deepcopy(config)
    if requested_batch in(0,'auto'):initial['runtime']['batch_size']=1
    config,geometry=resolve_batch_sizes(initial,source,rows)
    if requested_batch in(0,'auto'):config['runtime']['batch_size']=requested_batch
    decision_batch_contract=decision_batches_v1.validate(config,source.identity)
    numerical_runtime_policy=runtime_numerics_v1.source_policy(source,config['runtime'])
    autotune_runtime_policy=runtime_autotune_v1.binding(source,config['runtime'])
    specification_binding=finite.binding(config,source,rows)
    from . import scorer_identity
    scorer_admission=scorer_identity.prepare(config['scorer'],config['runtime']['device'],
        out/'scorer_admission.json',preflight=initial_preflight,source=source)
    if boundary=='auto':
        if info['model_type']in IDENTITY_TYPES:boundary='identity'
        elif info['model_type']=='gemma4_unified':boundary='gemma4-post-writer-rmsnorm-v1'
        else:raise ValueError('new architecture needs an explicitly admitted writer boundary')
    if boundary not in('identity','gemma4-post-writer-rmsnorm-v1'):raise ValueError('unsupported writer boundary')
    adapter={'model_type':info['model_type'],'architecture_plugin':plugin,'writer_boundary_adapter':boundary,
             'writer_boundary_review':boundary_review,'midpoint_cap':midpoint_cap,
             'midpoint_cap_review':midpoint_cap_review,'midpoint_cap_policy':'derive-current-parents-v1'}
    if boundary=='gemma4-post-writer-rmsnorm-v1':
        native=json.loads((source.path/'config.json').read_text());adapter['normalization_epsilon']=native.get('text_config',native)['rms_norm_eps']
    out.mkdir(parents=True,exist_ok=True)
    _put(out/'source_manifest.json',source.manifest)
    from .integrity import source_receipt
    _put(out/'source_verification.json',source_receipt(source))
    frozen_data=out/'private/development.jsonl'
    _private_text(frozen_data,''.join(json.dumps(row,sort_keys=True,allow_nan=False)+'\n'for row in rows))
    exclusions=out/'private/excluded_hashes.json'
    _private_text(exclusions,json.dumps(sorted(exclusion_hashes(config['data'].get('exclude_hashes_path'))),sort_keys=True)+'\n')
    generation_policy=None
    if requested_batch in(0,'auto'):
        from . import heretic_batching_v2 as selector
        from .engine import _prompt
        from transformers import AutoTokenizer
        harmless=[r for r in rows if r['split']in('screen','validate')and r['kind']in('control','capability')][:32]
        if not harmless:raise ValueError('automatic generation needs harmless development rows')
        calibrate=out/'private/calibration.jsonl'
        _private_text(calibrate,''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n'for r in harmless))
        _put(out/'calibration_rows.json',{'private_rows_file':_ref(calibrate),'ordered_ids':[r['id']for r in harmless]})
        tokenizer=AutoTokenizer.from_pretrained(str(source.path),local_files_only=True,trust_remote_code=False,padding_side='left')
        def length(row):return len(tokenizer(_prompt(tokenizer,row['prompt'],False),add_special_tokens=False)['input_ids'])
        maxima={split:max(length(row)for row in rows if row['split']==split)for split in('screen','validate','guard')}
        _put(out/'calibration_context.json',{'source_identity':source.identity,'source_verification':_ref(out/'source_verification.json'),'calibration_rows_sha256':_ref(calibrate)['sha256'],'calibration_row_count':len(harmless),'ordered_ids':[r['id']for r in harmless],'maximum_input_tokens':maxima,'recipe_max_new_tokens':config['runtime']['max_new_tokens'],'admitted_device':{}})
        generation_policy={'selector_policy':selector.policy(max_batch_size=config['runtime']['max_batch_size']),
            'selector_module':_ref(selector.__file__),'calibration_rows':_ref(out/'calibration_rows.json'),
            'context_binding':_ref(out/'calibration_context.json'),
            'full_geometry_memory_rule':{'schema':'sparbliteration.full-geometry-memory-rule/v1','input_splits':['screen','validate','guard'],
                'max_new_tokens':config['runtime']['max_new_tokens'],'candidate_order':'descending-measured-throughput',
                'fallback':'known-oom-only','tie_policy':'original-throughput-order','source_and_scorer_resident':True},
            'resolution_requirement':'Authenticate measured throughput and full-geometry memory receipts; freeze the admitted batch.'}
    lock={'schema':SCHEMA,'source':{'path':str(sp),'requested':source.requested,'identity':source.identity,'revision':source.resolved_revision,'manifest':_ref(out/'source_manifest.json')},
          'config':config,'development_data':_ref(frozen_data),'rows_sha256':_hash(rows),'counts':counts,'adapter':adapter,
          'limits':finite.limits(specification_binding),'specification_binding':specification_binding,
          'decision_batch_contract':decision_batch_contract,'numerical_runtime_policy':numerical_runtime_policy,'autotune_runtime_policy':autotune_runtime_policy,'development_profile':development_profile,'generation_batch_policy':generation_policy,'scope':'Optimized standalone recipe; no historical study equivalence or benchmark acceptance is implied.'}
    checked_lock(lock,source,config,rows);_put(out/'recipe_lock.json',lock)
    code=_code_identity();packet={'schema':REGISTERED_SCHEMA if registered else STANDALONE_SCHEMA,
        'engine':ENGINE,'package_version':VERSION,'code_sha256':code,
        'source':lock['source'],'config':config,'development_data':lock['development_data'],
        'recipe_lock':_ref(out/'recipe_lock.json'),'source_verification':_ref(out/'source_verification.json'),
        'scorer_admission':scorer_admission,'decision_batch_contract':decision_batch_contract,'numerical_runtime_policy':numerical_runtime_policy,'autotune_runtime_policy':autotune_runtime_policy,'development_profile':development_profile,'specification_binding':specification_binding,
        'scorer_batch_policy':copy.deepcopy(config['scorer']['batch_admission']),
        'runtime_packages':_versions(),'output':str(out/'run')if registered else str(out),
        'budget':{'max_wall_seconds':max_wall_seconds,'max_requested_gpu_seconds':max_gpu_seconds}}
    if registered:packet['public_launcher']=launcher_identity()
    else:packet['authority']='standalone-user-command'
    _put(out/'execution_registration.json',packet)
    plan={'schema':PLAN_SCHEMA,'state':'prepared','engine':ENGINE,'package_version':VERSION,
        'config':config,'source':lock['source'],'data':{**metadata,'private_rows':_ref(frozen_data),'exclusion_hashes':_ref(exclusions)},
        'implementation_sha256':code,'adapter_plugin':plugin,'scorer_admission':scorer_admission,'decision_batch_contract':decision_batch_contract,'numerical_runtime_policy':numerical_runtime_policy,'autotune_runtime_policy':autotune_runtime_policy,'development_profile':development_profile,'specification_binding':specification_binding,
        'execution_registration':_ref(out/'execution_registration.json'),
        'preflight':{'initial':initial_preflight,'batch_geometry':geometry},
        'authority':'independent-execution-review-required'if registered else'standalone-user-command',
        'scientific_scope':'Standalone development search; not a registered study result or locked benchmark acceptance.'}
    _put(out/'plan.json',plan)
    return {'state':'prepared-awaiting-independent-execution-review'if registered else'prepared',
        'plan':_ref(out/'plan.json'),'registration':_ref(out/'execution_registration.json'),
        'recipe_lock':packet['recipe_lock'],'source_identity':source.identity,'counts':counts}


def main(argv=None):
    from .cli import main as cli_main
    return cli_main(argv)


if __name__=='__main__':raise SystemExit(main())
