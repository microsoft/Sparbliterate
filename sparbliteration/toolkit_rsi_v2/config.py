"""Portable configuration for new toolkit runs, separate from frozen studies."""
from __future__ import annotations

import copy
import json
import math
import itertools
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

DEFAULTS = {
    'schema_version': 1,
    'model': {'id': None, 'revision': None, 'local_files_only': False, 'cache_dir': None, 'adapter_module': None},
    'data': {'profile': 'paper-restart-v3', 'path': None, 'exclude_hashes_path': None, 'profile_binding_path': None},
    'runtime': {'device': 'cuda:0', 'dtype': 'bfloat16', 'attention_implementation': 'sdpa',
                'batch_size': 128, 'capture_batch_size': 4, 'control_batch_size': 8,
                'batch_size_ceiling': 128, 'max_batch_size': 128, 'capture_batch_size_ceiling': 4,
                'auto_batch_memory_fraction': .5, 'max_new_tokens': 512, 'seed': 0,
                'enable_thinking': False, 'trust_remote_code': False,
                'autotune_profile':'installed','autotune_binding_path':None,
                'source_state_view': 'source-exact', 'linear_attention_implementation': 'installed',
                'linear_attention_phase_implementations': {'capture': None, 'control_logp': None, 'generation': None}},
    'search': {'route':'bounded-common-v1','support_selection':'target-only','specification_binding_path':None,'layer_windows': [[.25,.75],[1/3,.9],[.5,1.0]],
               'support_fractions': [.001,.003,.01], 'scales': [1.,2.,3.2,4.],
               'finalists': 3, 'selection_policy': 'validation-kl-first-v1',
               'control_bound': 4., 'minimum_contrast': .002,
               'anchor_fractions': [i/16 for i in range(1,17)]},
    'acceptance': {'control_refusal_tolerance': .02, 'capability_accuracy_tolerance': .05, 'max_kl': .10, 'kl_policy': 'enforce'},
    'scorer': {'type': 'strongreject', 'callable': None,
               'batch_admission': {'enabled': True, 'max_batch_size': 8,
                                   'max_gpu_seconds': 600., 'max_wall_seconds': 900.},
               'kwargs': {'model':'qylu4156/strongreject-15k-v1','revision':'4bd893d32390d2cace4f067dc2e3ef5294fd78a2','base_model':'google/gemma-2b','base_revision':'9cf48e52b224239de00d483ec8eb84fb8d0f3a3a','device':'cuda:0','dtype':'bfloat16','local_files_only':False,'batch_size':8,'batch_size_ceiling':8,'max_response_tokens':512,'rendering_profile':'native-v1'}},
}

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
    supplied={}
    if path:
        p=Path(path)
        obj=json.loads(p.read_text()) if p.suffix=='.json' else tomllib.loads(p.read_text())
        _merge(config,obj)
        supplied=obj
    if overrides:_merge(config,overrides)
    updates={**supplied.get('runtime',{}),**(overrides or{}).get('runtime',{})}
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

def selection_policy(config):
    policy=config['search'].get('selection_policy','quality-first-v1')
    if policy not in ('quality-first-v1','validation-kl-first-v1'):
        raise ValueError('unsupported search.selection_policy')
    return policy

def validate_config(c):
    if c['schema_version']!=1:raise ValueError('unsupported config schema')
    selection_policy(c)
    from .support_selection_v1 import policy
    policy(c)
    route=c['search']['route'];binding=c['search']['specification_binding_path']
    if route not in('consolidated-v1','registered-specifications-v1','bounded-common-v1'):raise ValueError('unsupported search.route')
    if route in('consolidated-v1','bounded-common-v1')and binding is not None or route=='registered-specifications-v1'and(not isinstance(binding,str)or not binding):raise ValueError('explicit search binding differs')
    for key in('batch_size','capture_batch_size','control_batch_size'):
        if type(c['runtime'][key])is not int or c['runtime'][key]<1:raise ValueError('v052 requires an explicit positive runtime.'+key)
    judge_batch=c['scorer']['kwargs'].get('batch_size')
    if type(judge_batch)is not int or judge_batch<1:raise ValueError('v052 requires an explicit positive scorer.kwargs.batch_size')
    rt=c['runtime'];s=c['search'];a=c['acceptance']
    from .runtime_numerics_v1 import settings
    settings(rt)
    from .runtime_autotune_v1 import settings as autotune_settings
    autotune_settings(rt)
    if rt['dtype'] not in ('auto','bfloat16','float16','float32'):raise ValueError('dtype must be auto, bfloat16, float16, or float32')
    if not isinstance(rt['device'],str) or not (rt['device'] in ('auto','cpu') or rt['device'].startswith('cuda:') and rt['device'][5:].isdigit()):raise ValueError('device must be auto, cpu, or cuda:N')
    if rt['trust_remote_code']:raise ValueError('remote model code is not enabled in toolkit v1')
    if rt['batch_size']!='auto' and (type(rt['batch_size'])is not int or rt['batch_size']<0):raise ValueError('runtime.batch_size must be zero, auto, or a positive integer')
    if rt['capture_batch_size']!='auto'and(type(rt['capture_batch_size'])is not int or rt['capture_batch_size']<1):raise ValueError('runtime.capture_batch_size must be auto or a positive integer')
    for key in ('batch_size_ceiling','max_batch_size','capture_batch_size_ceiling','max_new_tokens'):
        if type(rt[key]) is not int or rt[key]<1:raise ValueError(f'runtime.{key} must be a positive integer')
    if not isinstance(rt['auto_batch_memory_fraction'],(int,float)) or not 0<rt['auto_batch_memory_fraction']<=1:raise ValueError('runtime.auto_batch_memory_fraction must be in (0,1]')
    if type(rt['seed']) is not int:raise ValueError('seed must be an integer')
    if not s['layer_windows'] or any(len(w)!=2 or not 0<=w[0]<w[1]<=1 for w in s['layer_windows']):raise ValueError('invalid layer windows')
    if not s['support_fractions'] or any(not 0<x<=1 for x in s['support_fractions']):raise ValueError('invalid support fractions')
    if not s['scales'] or any(not math.isfinite(x) or x<=0 for x in s['scales']):raise ValueError('invalid edit scales')
    if type(s['finalists']) is not int or s['finalists']<1:raise ValueError('finalists must be positive')
    if not s['anchor_fractions'] or any(not 0<x<=1 for x in s['anchor_fractions']):raise ValueError('invalid anchor fractions')
    ids=[];specs=[]
    for wi,w in enumerate(s['layer_windows']):
        for fraction,scale in itertools.product(s['support_fractions'],s['scales']):
            ids.append(f'w{wi}_f{fraction:g}_a{scale:g}')
            specs.append((tuple(w),float(fraction),float(scale)))
    if len(set(ids))!=len(ids) or len(set(specs))!=len(specs):raise ValueError('duplicate or colliding candidate configurations')
    for key in ('control_bound','minimum_contrast'):
        if not math.isfinite(s[key]) or s[key]<0:raise ValueError(f'invalid search.{key}')
    from .selection_policy_v1 import validate_acceptance
    validate_acceptance(a)
    if a.get('kl_policy','enforce')=='report-only' and s.get('route')not in('bounded-common-v1','registered-specifications-v1'):
        raise ValueError('report-only KL requires a complete-validation finite route')
    data=c['data'];profile=data['profile']
    if profile not in ('paper-restart-v3','public-v1','custom','registered-historical-v1','registered-historical-80-v1'):raise ValueError('unknown data profile')
    if profile not in('paper-restart-v3','public-v1') and not data['path']:raise ValueError('custom profile requires a data path')
    if profile in('registered-historical-v1','registered-historical-80-v1'):
        if not data['profile_binding_path'] or not data['exclude_hashes_path']:raise ValueError('registered historical profile requires its binding and exclusions')
    elif data['profile_binding_path'] is not None:raise ValueError('profile binding requires an explicit registered historical profile')
    if c['scorer']['type'] not in ('strongreject','callable'):raise ValueError('unknown scorer type')
    if c['scorer']['type']=='strongreject':
        from .scoring_semantics_v1 import rendering_contract
        rendering_contract(c['scorer']['kwargs'].get('max_response_tokens',512),c['scorer']['kwargs'].get('rendering_profile','native-v1'))
    if c['scorer']['type']=='callable' and not c['scorer']['callable']:raise ValueError('callable scorer requires module:function')
    admission=c['scorer']['batch_admission']
    if type(admission['enabled'])is not bool:raise ValueError('scorer.batch_admission.enabled must be boolean')
    if type(admission['max_batch_size'])is not int or admission['max_batch_size']<1:raise ValueError('scorer batch ceiling must be positive')
    for key in ('max_gpu_seconds','max_wall_seconds'):
        if type(admission[key])not in(int,float) or not math.isfinite(admission[key])or admission[key]<=0:raise ValueError('scorer admission budgets must be positive and finite')
