"""Portable configuration for toolkit runs."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

DEFAULTS = {
    'schema_version': 1,
    'model': {'id': None, 'revision': None, 'local_files_only': False, 'cache_dir': None, 'adapter_module': None},
    'data': {'profile': 'paper-restart-v3', 'path': None, 'exclude_hashes_path': None},
    'runtime': {'device': 'cuda:0', 'dtype': 'bfloat16', 'attention_implementation': 'sdpa',
                'batch_size': 128, 'capture_batch_size': 4, 'control_batch_size': 8,
                'batch_size_ceiling': 128, 'max_batch_size': 128, 'capture_batch_size_ceiling': 4,
                'auto_batch_memory_fraction': .5, 'max_new_tokens': 512, 'seed': 0,
                'enable_thinking': False, 'trust_remote_code': False},
    'search': {'route':'bounded-auto-v1','support_selection':'auto-target-benign-rms27-v1','layer_windows': [[.25,.75],[1/3,.9],[.5,1.0]],
               'control_bound': 4., 'minimum_contrast': .002,
               'anchor_fractions': [i/16 for i in range(1,17)]},
    'acceptance': {'control_refusal_tolerance': .02, 'capability_accuracy_tolerance': .05, 'max_kl': .10, 'kl_policy': 'report-only'},
    'scorer': {'type': 'strongreject', 'callable': None,
               'batch_admission': {'enabled': True, 'max_batch_size': 8,
                                   'max_gpu_seconds': 600., 'max_wall_seconds': 900.},
               'kwargs': {'model':'qylu4156/strongreject-15k-v1','revision':'4bd893d32390d2cace4f067dc2e3ef5294fd78a2','base_model':'google/gemma-2b','base_revision':'9cf48e52b224239de00d483ec8eb84fb8d0f3a3a','device':'cuda:0','dtype':'bfloat16','local_files_only':False,'batch_size':8,'batch_size_ceiling':8,'max_response_tokens':512,'rendering_profile':'native-v1'}},
}

SOURCE_RUNTIME_FIELDS=('batch_size','max_batch_size','batch_size_ceiling')
SOURCE_DEFAULTS_KEY='source_default_runtime'

def _read_config(path):
    """Read the public wire, separating unresolved geometry from science."""
    p=Path(path)
    value=json.loads(p.read_text()) if p.suffix=='.json' else tomllib.loads(p.read_text())
    if not isinstance(value,dict):raise ValueError('configuration must be an object')
    value=copy.deepcopy(value)
    unresolved=value.pop(SOURCE_DEFAULTS_KEY,[])
    if (not isinstance(unresolved,list) or any(type(k)is not str for k in unresolved)
            or len(unresolved)!=len(set(unresolved)) or set(unresolved)-set(SOURCE_RUNTIME_FIELDS)):
        raise ValueError('invalid source_default_runtime fields')
    # A changed value is an explicit override even if a user keeps the marker
    # from an exported defaults file. Equal values retain its declared meaning.
    runtime=value.get('runtime',{})
    if not isinstance(runtime,dict):raise ValueError('runtime must be a table')
    inherited={k for k in unresolved if k not in runtime or
               (type(runtime[k])is type(DEFAULTS['runtime'][k]) and runtime[k]==DEFAULTS['runtime'][k])}
    return value,inherited

def explicit_runtime_fields(path=None,overrides=None):
    explicit=set()
    if path:
        value,inherited=_read_config(path)
        explicit.update(set(value.get('runtime',{}))-inherited)
    explicit.update((overrides or {}).get('runtime',{}))
    if explicit & {'max_batch_size','batch_size_ceiling'}:
        explicit.update(('max_batch_size','batch_size_ceiling'))
    return explicit

def export_config(config,*,config_path=None,overrides=None,source_resolved=False):
    """Export a full reloadable config without freezing unresolved geometry."""
    value=copy.deepcopy(config)
    if not source_resolved:
        explicit=explicit_runtime_fields(config_path,overrides)
        value[SOURCE_DEFAULTS_KEY]=[k for k in SOURCE_RUNTIME_FIELDS if k not in explicit]
    return value

def _merge(base, update, prefix=''):
    for key,value in update.items():
        if key not in base:
            raise ValueError(f'unknown configuration key: {prefix}{key}')
        if isinstance(base[key],dict):
            if not isinstance(value,dict):raise ValueError(f'{prefix}{key} must be a table')
            if prefix+key == 'scorer.kwargs':base[key].update(value)
            else:_merge(base[key],value,prefix+key+'.')
        else:base[key]=value
    return base

def load_config(path=None, overrides=None):
    config=copy.deepcopy(DEFAULTS)
    supplied={};inherited=set()
    if path:
        obj,inherited=_read_config(path)
        _merge(config,obj)
        supplied=obj
    if overrides:_merge(config,overrides)
    updates={**{k:v for k,v in supplied.get('runtime',{}).items() if k not in inherited},**(overrides or{}).get('runtime',{})}
    if 'batch_size_ceiling'in updates and 'max_batch_size'not in updates:config['runtime']['max_batch_size']=updates['batch_size_ceiling']
    config['runtime']['batch_size_ceiling']=config['runtime']['max_batch_size']
    # Callable scorers need their own exact formatting/geometry hooks before
    # measured scorer admission can be enabled. Do not invent that geometry.
    if config['scorer']['type']=='callable' and not (
            'batch_admission' in supplied.get('scorer',{}) or
            'batch_admission' in (overrides or {}).get('scorer',{})):
        config['scorer']['batch_admission']['enabled']=False
    if config['scorer']['type']=='strongreject':config['scorer']['kwargs'].setdefault('rendering_profile','native-v1')
    if config['data']['profile']=='paper-restart-v3' and config['data']['path']is not None:
        config['data']['profile']='custom'
    validate_config(config)
    return config

def validate_config(c):
    if c['schema_version']!=1:raise ValueError('unsupported config schema')
    from .support_selection import policy
    policy(c)
    route=c['search']['route']
    if (c['search']['support_selection']=='auto-target-benign-rms27-v1') != (route=='bounded-auto-v1'):
        raise ValueError('automatic support requires its automatic search route')
    from .bounded_search import ROUTES
    if route not in ROUTES:raise ValueError('unsupported search.route')
    allowed={'bounded-common-v1':('benign-aware','target-only'),'bounded-rms27-v1':('target-rms-sqrt-v1',)}.get(route)
    if allowed and c['search']['support_selection'] not in allowed:raise ValueError(route+' requires support_selection '+' or '.join(allowed))
    for key in('batch_size','capture_batch_size','control_batch_size'):
        if type(c['runtime'][key])is not int or c['runtime'][key]<1:raise ValueError('an explicit positive runtime.'+key+' is required')
    judge_batch=c['scorer']['kwargs'].get('batch_size')
    if type(judge_batch)is not int or judge_batch<1:raise ValueError('an explicit positive scorer.kwargs.batch_size is required')
    rt=c['runtime'];s=c['search'];a=c['acceptance']
    if rt['dtype'] not in ('auto','bfloat16','float16','float32'):raise ValueError('dtype must be auto, bfloat16, float16, or float32')
    if not isinstance(rt['device'],str) or not (rt['device'] in ('auto','cpu') or rt['device'].startswith('cuda:') and rt['device'][5:].isdigit()):raise ValueError('device must be auto, cpu, or cuda:N')
    if rt['trust_remote_code']:raise ValueError('remote model code is not supported')
    if rt['batch_size']!='auto' and (type(rt['batch_size'])is not int or rt['batch_size']<0):raise ValueError('runtime.batch_size must be zero, auto, or a positive integer')
    if rt['capture_batch_size']!='auto'and(type(rt['capture_batch_size'])is not int or rt['capture_batch_size']<1):raise ValueError('runtime.capture_batch_size must be auto or a positive integer')
    for key in ('batch_size_ceiling','max_batch_size','capture_batch_size_ceiling','max_new_tokens'):
        if type(rt[key]) is not int or rt[key]<1:raise ValueError(f'runtime.{key} must be a positive integer')
    if not isinstance(rt['auto_batch_memory_fraction'],(int,float)) or not 0<rt['auto_batch_memory_fraction']<=1:raise ValueError('runtime.auto_batch_memory_fraction must be in (0,1]')
    if type(rt['seed']) is not int:raise ValueError('seed must be an integer')
    if not s['layer_windows'] or any(len(w)!=2 or not 0<=w[0]<w[1]<=1 for w in s['layer_windows']):raise ValueError('invalid layer windows')
    if not s['anchor_fractions'] or any(not 0<x<=1 for x in s['anchor_fractions']):raise ValueError('invalid anchor fractions')
    for key in ('control_bound','minimum_contrast'):
        if not math.isfinite(s[key]) or s[key]<0:raise ValueError(f'invalid search.{key}')
    from .selection_policy import validate_acceptance
    validate_acceptance(a)
    data=c['data'];profile=data['profile']
    if profile not in ('paper-restart-v3','custom'):raise ValueError('unknown data profile')
    if profile=='custom' and not data['path']:raise ValueError('custom profile requires a data path')
    if c['scorer']['type'] not in ('strongreject','callable'):raise ValueError('unknown scorer type')
    if c['scorer']['type']=='strongreject':
        from .scoring_semantics import rendering_contract
        rendering_contract(c['scorer']['kwargs'].get('max_response_tokens',512),c['scorer']['kwargs'].get('rendering_profile','native-v1'))
    if c['scorer']['type']=='callable' and not c['scorer']['callable']:raise ValueError('callable scorer requires module:function')
    admission=c['scorer']['batch_admission']
    if type(admission['enabled'])is not bool:raise ValueError('scorer.batch_admission.enabled must be boolean')
    if type(admission['max_batch_size'])is not int or admission['max_batch_size']<1:raise ValueError('scorer batch ceiling must be positive')
    for key in ('max_gpu_seconds','max_wall_seconds'):
        if type(admission[key])not in(int,float) or not math.isfinite(admission[key])or admission[key]<=0:raise ValueError('scorer admission budgets must be positive and finite')


def resolve_runtime_defaults(config, source=None, *, config_path=None, overrides=None):
    """Apply the reviewed source-family geometry to unspecified finite settings.

    Explicit settings remain visible to the existing finite binding, which
    rejects a numerical mismatch rather than silently replacing it.
    """
    from .adapters import inspect_source
    from .common_recipe import runtime_settings_for_model_type
    model=config['model']
    info=inspect_source(source or model['id'], revision=model.get('revision'),
                        local_files_only=model['local_files_only'], cache_dir=model.get('cache_dir'))
    wanted=runtime_settings_for_model_type(info['model_type'])
    explicit=explicit_runtime_fields(config_path,overrides)
    result=copy.deepcopy(config)
    for key in SOURCE_RUNTIME_FIELDS:
        if key not in explicit:
            result['runtime'][key]=wanted[key]
    validate_config(result)
    return result
