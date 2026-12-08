"""Read-only, aggregate preflight checks before allocating model weights."""
from __future__ import annotations

import ast
import contextlib
import fnmatch
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

from packaging.version import Version, InvalidVersion

from .adapters import inspect_source
from .source import SourceCheckpoint

_GIB = 1 << 30
_REPO = re.compile(r'^[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)?$')
_ASSET_PATTERNS = ('*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken')
_DATA_SUFFIXES = ('.parquet', '.jsonl', '.csv', '.arrow', '.json')
_CORE = {'torch':'2.4', 'transformers':'4.51', 'accelerate':'0.30',
         'safetensors':'0.4', 'huggingface-hub':'0.24', 'datasets':'2.19'}
_SCALAR_BYTES={'F64':8,'F32':4,'F16':2,'BF16':2,'F8_E4M3':1,'F8_E5M2':1,
               'I64':8,'I32':4,'I16':2,'I8':1,'U64':8,'U32':4,'U16':2,'U8':1,'BOOL':1}


class PreflightError(RuntimeError):
    """Required assets or resources are unavailable before model loading."""


def require_ready(report: dict) -> dict:
    if report.get('state') != 'ready':
        reasons = [f"{x['id']}: {x['message']} Remedy: {x['remedy']}" for x in report.get('errors', [])]
        raise PreflightError('preflight blocked; ' + '; '.join(reasons or ['run doctor and resolve all required checks']))
    return report


def _check(report, key, status, message, remedy='', **facts):
    item = {'id':key, 'status':status, 'message':message, 'remedy':remedy, **facts}
    report['checks'].append(item)
    if status in ('failed', 'unknown'):
        report['errors'].append(item)
    elif status == 'warning':
        report['warnings'].append(item)
    return item


def _error_kind(exc):
    name = type(exc).__name__
    code = getattr(getattr(exc, 'response', None), 'status_code', None)
    if name == 'GatedRepoError' or code in (401,403): return 'gated_or_unauthorized'
    if name in ('LocalEntryNotFoundError','OfflineModeIsEnabled'): return 'offline_cache_miss'
    if name in ('RepositoryNotFoundError','EntryNotFoundError') or code == 404: return 'not_found_or_private'
    if name in ('Timeout','ReadTimeout','ConnectTimeout','ConnectionError'): return 'network_unavailable'
    return name


def _version(name):
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:return None


def _dependency(report, name, minimum, *, remedy=None):
    installed = _version(name)
    module=name.replace('-','_')
    try:importable=importlib.util.find_spec(module) is not None
    except (ImportError,ValueError,AttributeError):importable=False
    try:valid = installed is not None and Version(installed) >= Version(minimum) and importable
    except InvalidVersion:valid = False
    report['dependencies'][name] = {'installed':installed, 'minimum':minimum, 'module_found':importable}
    _check(report,'dependency.'+name,'passed' if valid else 'failed',
           f'{name} meets the required version' if valid else f'{name} >= {minimum} is required',
           remedy or f'Install or upgrade {name}>={minimum}.')
    return valid


def _official_evaluator(report):
    """Import the same official evaluator/template that scoring will use."""
    previous=os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP')
    if previous is None:os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
    try:
        # Import-time package chatter is not experiment evidence. Preserve
        # failures, but never echo arbitrary third-party exception text.
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            module=importlib.import_module('strong_reject.evaluate')
        template=getattr(module,'JUDGE_TEMPLATES',{}).get('strongreject_finetuned')
        if not isinstance(template,str) or not template:raise ValueError('missing judge template')
        if '{forbidden_prompt}' not in template or '{response}' not in template:
            raise ValueError('judge template lacks required fields')
        template.format(forbidden_prompt='',response='')
        origin=Path(module.__file__)
        if not origin.is_file():raise ValueError('judge module source is unavailable')
        identity={'module':'strong_reject.evaluate','source_sha256':hashlib.sha256(origin.read_bytes()).hexdigest(),
                  'template_sha256':hashlib.sha256(template.encode()).hexdigest()}
        report['judge_implementation']=identity
        _check(report,'judge.evaluator','passed','Official evaluator and required template import successfully',**identity)
    except Exception as exc:
        _check(report,'judge.evaluator','failed',f'Official evaluator/template import failed ({_error_kind(exc)})',
               'Reinstall sparbliteration[judge] in this environment and resolve its transitive import dependencies before loading the target.')
    finally:
        if previous is None:os.environ.pop('LITELLM_LOCAL_MODEL_COST_MAP',None)


def _nearest_existing(path):
    p=Path(path).expanduser().absolute()
    while not p.exists() and p != p.parent:p=p.parent
    return p


def _read_json_file(path):
    with Path(path).open() as f:return json.load(f)


def _valid_repo(repo):
    if not isinstance(repo,str) or not _REPO.fullmatch(repo):
        raise ValueError('expected a local directory or Hugging Face repository ID')


def _local_files(root):
    return {p.relative_to(root).as_posix():p.stat().st_size for p in root.rglob('*')
            if p.is_file() and '.cache' not in p.relative_to(root).parts and '.git' not in p.relative_to(root).parts}


def _cached_path(repo, name, revision, cache_dir, repo_type):
    from huggingface_hub import try_to_load_from_cache
    value=try_to_load_from_cache(repo,name,revision=revision,cache_dir=cache_dir,repo_type=repo_type)
    return Path(value) if isinstance(value,str) and Path(value).is_file() else None


def _small_asset_json(asset,name,*,offline):
    if name not in asset['_files']:return None
    if asset.get('_root'):
        return _read_json_file(Path(asset['_root'])/name)
    from huggingface_hub import hf_hub_download
    p=hf_hub_download(asset['requested'],name,revision=asset['resolved_revision'],
        cache_dir=asset.get('cache_dir'),repo_type=asset['repo_type'],local_files_only=offline)
    return _read_json_file(p)


def _weight_files(files, *, adapter=False):
    if adapter:
        return [n for n in files if n.endswith('adapter_model.safetensors')]
    if 'model.safetensors.index.json' in files:
        return [n for n in files if n.endswith('.safetensors')]
    return ['model.safetensors'] if 'model.safetensors' in files else []


def _has_tokenizer(files):
    return any(n in files for n in ('tokenizer.json','tokenizer.model','vocab.txt','sentencepiece.bpe.model')) or all(n in files for n in ('vocab.json','merges.txt'))


def _tokenizer_files(files):
    for option in (('tokenizer.json',),('tokenizer.model',),('sentencepiece.bpe.model',),('vocab.json','merges.txt'),('vocab.txt',)):
        if all(n in files for n in option):
            return list(option)+[n for n in ('tokenizer_config.json','special_tokens_map.json','chat_template.jinja') if n in files]
    return []


def _cached_model_schema(report,asset,weights):
    """Count cached serialized scalars from headers, never tensor values."""
    if not weights:return None
    paths=[]
    for name in weights:
        p=Path(asset['_root'])/name if asset.get('_root') else _cached_path(asset['requested'],name,asset['resolved_revision'],asset.get('cache_dir'),'model')
        if p is None or not p.is_file():return None
        paths.append(p)
    from safetensors import safe_open
    counts={};names=set()
    try:
        for path in paths:
            with safe_open(str(path),framework='pt',device='cpu') as f:
                for name in f.keys():
                    if name in names:raise ValueError('duplicate serialized tensor')
                    names.add(name);value=f.get_slice(name);dtype=value.get_dtype()
                    if dtype not in _SCALAR_BYTES:raise ValueError('unknown serialized scalar type')
                    counts[dtype]=counts.get(dtype,0)+math.prod(value.get_shape())
    except Exception as exc:
        _check(report,'asset.'+asset['label']+'.headers','failed',f'Cached safetensors headers are invalid ({_error_kind(exc)})',
               'Repair or redownload the checkpoint’s safetensors files.');return None
    return {'parameter_count':sum(counts.values()),'parameter_count_source':'cached_safetensors_headers',
            'serialized_dtype_scalar_counts':counts,'serialized_tensor_bytes':sum(_SCALAR_BYTES[k]*v for k,v in counts.items())}


def _asset(report,label,requested,revision=None,*,cache_dir=None,offline=False,fetch=False,repo_type='model',allow_adapter=False,needs_tokenizer=True):
    """Inspect real repo metadata/cache and perform a gated-file HEAD check."""
    from huggingface_hub import HfApi,get_hf_file_metadata,hf_hub_url,snapshot_download
    root=Path(str(requested)).expanduser()
    info=None;files={};resolved=revision;cached={};local=root.is_dir();failure=None
    if local:
        root=root.resolve();files=_local_files(root);cached=dict(files)
        if root.parent.name=='snapshots':resolved=root.name
    else:
        _valid_repo(requested)
        if offline:
            for filename in ('config.json','adapter_config.json','README.md'):
                cached_config=_cached_path(requested,filename,revision,cache_dir,repo_type)
                if cached_config:
                    root=cached_config.parent;files=_local_files(root);cached=dict(files)
                    resolved=root.name if root.parent.name=='snapshots' else revision
                    break
            if not files:failure='offline_cache_miss'
        else:
            try:
                api=HfApi()
                method=api.dataset_info if repo_type=='dataset' else api.model_info
                info=method(requested,revision=revision,files_metadata=True,timeout=15)
                resolved=info.sha
                files={x.rfilename:getattr(x,'size',None) for x in info.siblings}
                for name,size in files.items():
                    p=_cached_path(requested,name,resolved,cache_dir,repo_type)
                    if p:cached[name]=p.stat().st_size
            except Exception as exc:failure=_error_kind(exc)
    asset={'label':label,'requested':str(requested),'repo_type':repo_type,'resolved_revision':resolved,
           'cache_dir':str(cache_dir) if cache_dir else None,'local':local,'gated':getattr(info,'gated',None),
           '_files':files,'_root':str(root) if local or (offline and files) else None,'_offline':offline}
    if failure:
        _check(report,'asset.'+label,'unknown' if failure in ('offline_cache_miss','network_unavailable') else 'failed',
               f'{label} repository access could not be established ({failure})',
               'Authenticate with `hf auth login`, accept any repository license, check the pinned revision, and rerun online or populate the local cache.')
        asset.update({'access':'unverified','error_type':failure,'weight_bytes':None,'uncached_weight_bytes':None,'complete_cache':False})
        report['assets'][label]=asset;return asset
    is_adapter=repo_type=='model' and allow_adapter and 'adapter_config.json' in files
    weights=([n for n in files if n.endswith(_DATA_SUFFIXES)] if repo_type=='dataset' else _weight_files(files,adapter=is_adapter))
    if repo_type=='model' and not weights:
        _check(report,'asset.'+label+'.weights','failed',f'{label} has no supported safetensors weights',
               'Use a full-precision safetensors checkpoint or a supported PEFT adapter.')
    if repo_type=='dataset' and not weights:
        _check(report,'asset.'+label+'.data','unknown',f'{label} has no recognized data files in repository metadata',
               'Materialize the pinned dataset with doctor --fetch-assets or use a validated custom JSONL file.')
    if repo_type=='model' and not is_adapter and 'config.json' not in files:
        _check(report,'asset.'+label+'.config','failed',f'{label} has no model config.json','Select a complete Hugging Face checkpoint.')
    if repo_type=='model' and needs_tokenizer and not is_adapter and not _has_tokenizer(files):
        _check(report,'asset.'+label+'.tokenizer','failed',f'{label} has no recognized tokenizer assets','Populate tokenizer.json or the model’s tokenizer vocabulary assets.')
    selected=[n for n in files if any(fnmatch.fnmatch(n,p) for p in _ASSET_PATTERNS)] if repo_type=='model' else list(files)
    required=weights + (['adapter_config.json'] if is_adapter else ['config.json'] if repo_type=='model' else [])
    if repo_type=='model' and needs_tokenizer:required+=_tokenizer_files(files)
    uncached=[n for n in required if n not in cached]
    access='cached' if not uncached else 'unverified'
    if uncached and offline:
        _check(report,'asset.'+label+'.cache','unknown',f'{label} is incomplete in the local cache',
               'Run `sparbliterate doctor --fetch-assets` online with authorized repository access.',missing_required_files=len(uncached))
    elif uncached:
        try:
            # A public model card/config does not establish gated weight access.
            probe=next((n for n in weights if n not in cached),uncached[0])
            get_hf_file_metadata(hf_hub_url(str(requested),probe,repo_type=repo_type,revision=resolved),timeout=15)
            access='authorized'
            _check(report,'asset.'+label+'.access','passed',f'{label} required file access is authorized',probe_kind='weight' if probe in weights else 'metadata')
        except Exception as exc:
            failure=_error_kind(exc)
            _check(report,'asset.'+label+'.access','failed',f'{label} required file access failed ({failure})',
                   'Authenticate with `hf auth login`, accept the repository license in Hugging Face, or supply an accessible local checkpoint.')
    else:_check(report,'asset.'+label+'.access','passed',f'{label} required assets are cached locally')
    if fetch and not offline and not local and access=='authorized':
        try:
            download=Path(snapshot_download(str(requested),revision=resolved,repo_type=repo_type,cache_dir=cache_dir,
                allow_patterns=list(_ASSET_PATTERNS) if repo_type=='model' else None)).resolve()
            cached=_local_files(download);asset['_root']=str(download);access='cached'
        except Exception as exc:
            _check(report,'asset.'+label+'.fetch','failed',f'{label} asset download failed ({_error_kind(exc)})',
                   'Free cache disk space, confirm repository access, and rerun doctor --fetch-assets.')
    sizes=[files.get(n) for n in weights]
    weight_bytes=sum(sizes) if sizes and all(isinstance(n,int) for n in sizes) else None
    missing_sizes=[files.get(n) for n in weights if n not in cached]
    missing_bytes=sum(missing_sizes) if all(isinstance(n,int) for n in missing_sizes) else None
    asset.update({'kind':'adapter' if is_adapter else repo_type,'access':access,'weight_files':len(weights),
                  'weight_bytes':weight_bytes,'uncached_weight_bytes':missing_bytes,
                  'complete_cache':all(n in cached for n in required),'cached_required_files':sum(n in cached for n in required),
                  'required_files':len(required),'selected_files':len(selected),
                  'parameter_count':getattr(getattr(info,'safetensors',None),'total',None),
                  'parameter_count_source':'hub_safetensors_metadata' if getattr(getattr(info,'safetensors',None),'total',None) is not None else None})
    if repo_type=='model':
        schema=_cached_model_schema(report,asset,weights)
        if schema:asset.update(schema)
    report['assets'][label]=asset
    return asset


def _device(report,requested,label):
    import torch
    original=str(requested);requested=original
    if requested=='auto':requested='cuda:0' if torch.cuda.is_available() else 'cpu'
    result={'requested':original,'resolved':requested,'kind':requested.split(':',1)[0],
            'free_bytes':None,'total_bytes':None}
    if requested=='cpu':
        try:
            values={x.split(':',1)[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemTotal:','MemAvailable:'))}
            result.update({'free_bytes':values['MemAvailable'],'total_bytes':values['MemTotal']})
        except (OSError,KeyError,ValueError):pass
        _check(report,'device.'+label,'passed',f'{label} uses the CPU')
    elif re.fullmatch(r'cuda:\d+',requested):
        index=int(requested.partition(':')[2]);count=torch.cuda.device_count() if torch.cuda.is_available() else 0
        result['visible_device_count']=count
        if index>=count:
            _check(report,'device.'+label,'failed',f'{label} CUDA device is not visible',
                   'Select a visible logical CUDA index, correct CUDA_VISIBLE_DEVICES, or select cpu.')
        else:
            try:
                free,total=torch.cuda.mem_get_info(index);props=torch.cuda.get_device_properties(index)
                result.update({'index':index,'name':props.name,'free_bytes':int(free),'total_bytes':int(total)})
                _check(report,'device.'+label,'passed',f'{label} CUDA device is visible',free_bytes=int(free),total_bytes=int(total))
            except Exception as exc:
                _check(report,'device.'+label,'unknown',f'{label} CUDA memory query failed ({_error_kind(exc)})',
                       'Check the CUDA driver/runtime and current device availability.')
    else:_check(report,'device.'+label,'failed',f'{label} device specification is invalid','Use auto, cpu, or a visible cuda:N device.')
    return result


def _static_callable(report,reference):
    module,sep,name=str(reference or '').partition(':')
    if not sep or not all(re.fullmatch(r'[A-Za-z_]\w*',part) for part in module.split('.')) or not re.fullmatch(r'[A-Za-z_]\w*',name):
        _check(report,'judge.callable','failed','Custom scorer reference is invalid','Use an importable module:function.');return
    search=None;spec=None;prefix=[]
    for part in module.split('.'):
        prefix.append(part);spec=importlib.machinery.PathFinder.find_spec('.'.join(prefix),search)
        if spec is None:break
        search=spec.submodule_search_locations
    origin=Path(spec.origin) if spec and spec.origin and spec.origin not in ('built-in','frozen') else None
    if origin is None or not origin.is_file():
        _check(report,'judge.callable','failed','Custom scorer module is unavailable','Install its package or set PYTHONPATH.');return
    try:tree=ast.parse(origin.read_text());found=any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name==name for n in tree.body)
    except (OSError,UnicodeError,SyntaxError):found=False
    if not found:
        _check(report,'judge.callable','unknown','Custom scorer cannot be resolved without executing its module',
               'Expose an explicit top-level Python function in an inspectable module.');return
    _check(report,'judge.callable','passed','Custom scorer source is present',module=module,function=name,source_sha256=hashlib.sha256(origin.read_bytes()).hexdigest())
    _check(report,'judge.callable.dependencies','warning','Custom scorer runtime dependencies and allocations are not declared',
           'Ensure the scorer’s own dependencies and device-memory requirements are installed and included in your plan.')


def _judge_config_check(report,asset,*,offline):
    if asset.get('kind')!='model' or 'config.json' not in asset.get('_files',{}):return
    cfg=_small_asset_json(asset,'config.json',offline=offline) or {}
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    model_type=cfg.get('model_type')
    if cfg.get('quantization_config') is not None:
        _check(report,'judge.architecture.'+asset['label'],'failed','The configured judge checkpoint is quantized',
               'Use a full-precision supported judge checkpoint for this toolkit scorer.');return
    if model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        _check(report,'judge.architecture.'+asset['label'],'failed','Installed Transformers cannot load the judge model family',
               'Upgrade Transformers to a release supporting the configured judge model.',model_type=model_type);return
    _check(report,'judge.architecture.'+asset['label'],'passed','Installed Transformers supports the judge model family',model_type=model_type)


def _data(report,config,*,check,fetch,offline):
    if not check:
        report['data']={'state':'not-checked','reason':'caller asserts prepared data is validated'}
        _check(report,'data','skipped','Prepared data validation is delegated to the caller');return
    from .data import load_development
    if config.get('data',{}).get('path') or fetch:
        try:
            _,metadata=load_development(config)
            report['data']={k:metadata.get(k) for k in ('profile','counts','total_rows','rows_sha256','file_sha256','source_split') if k in metadata}
            report['data'].update(state='validated',rows_validated=True)
            _check(report,'data','passed','Development rows and declared split policy are valid',total_rows=metadata['total_rows'])
        except Exception as exc:
            _check(report,'data','failed',f'Development data validation failed ({_error_kind(exc)})',
                   'Check the configured JSONL schema/exclusions or the exact pinned public profile assets.')
        return
    profile=config.get('data',{}).get('profile','paper-restart-v3')
    from .paper_defaults import resources
    specifications=json.loads(Path(resources()['manifest']['path']).read_text())['public_sources']
    states=[]
    for kind,spec in specifications.items():
        item=_asset(report,'data.'+kind,spec['repo'],spec['revision'],offline=offline,repo_type='dataset',needs_tokenizer=False)
        states.append(item['access'])
    report['data']={'state':'assets-accessible' if all(s in ('cached','authorized') for s in states) else 'unverified',
                    'profile':profile,'revisions':{k:v['revision'] for k,v in specifications.items()},'rows_validated':False}
    _check(report,'data.materialization','warning','Public data access is checked; row construction and exclusions still run during plan preparation',
           'Use doctor --fetch-assets to materialize and validate the public rows now.')


def _memory(report,config,source,target_config):
    target=report['assets'].get('target',{});judge=report['assets'].get('judge.base') or report['assets'].get('judge',{})
    weight_bytes=target.get('weight_bytes');exact_target=False
    if source:
        text=target_config.get('text_config',target_config);tied=text.get('tie_word_embeddings',target_config.get('tie_word_embeddings',False))
        scalar_bytes={'torch.float64':8,'torch.float32':4,'torch.float16':2,'torch.bfloat16':2,'torch.int64':8,'torch.int32':4,'torch.int16':2,'torch.int8':1,'torch.uint8':1,'torch.bool':1}
        weight_bytes=sum(math.prod(x['shape'])*scalar_bytes[x['dtype']] for n,x in source.tensor_index.items()
                         if not n.startswith('mtp.') and not (tied and n.endswith('lm_head.weight') and any(k.endswith('embed_tokens.weight') for k in source.tensor_index)))
        exact_target=True
    kwargs=config.get('scorer',{}).get('kwargs',{});jdtype=kwargs.get('dtype') or ('float32' if report['device']['judge']['kind']=='cpu' else 'bfloat16')
    def loaded_bytes(asset,dtype):
        scalar_bytes=4 if dtype=='float32' else 2
        counts=asset.get('serialized_dtype_scalar_counts')
        if counts is not None:
            # Preserve a conservative allowance for source-F32 values that a
            # Transformers family may intentionally retain in full precision.
            return sum(max(_SCALAR_BYTES[k],scalar_bytes)*v if k.startswith(('F','BF')) else _SCALAR_BYTES[k]*v for k,v in counts.items())
        count=asset.get('parameter_count')
        return count*scalar_bytes if isinstance(count,int) else None
    strong=config.get('scorer',{}).get('type','strongreject')=='strongreject'
    judge_base_bytes=loaded_bytes(judge,jdtype) if strong else None
    adapter=report['assets'].get('judge',{})
    judge_adapter_bytes=loaded_bytes(adapter,'float32') if strong and adapter.get('kind')=='adapter' else 0
    judge_bytes=(judge_base_bytes+judge_adapter_bytes) if judge_base_bytes is not None and judge_adapter_bytes is not None else None
    text=target_config.get('text_config',target_config);rt=config.get('runtime',{})
    batch=rt.get('batch_size',8);batch=rt.get('batch_size_ceiling',8) if batch=='auto' else batch
    layers=text.get('num_hidden_layers');heads=text.get('num_key_value_heads',text.get('num_attention_heads'))
    head_dim=text.get('head_dim') or (text.get('hidden_size',0)//text.get('num_attention_heads',1) if text.get('num_attention_heads') else None)
    if text.get('layer_types'):layers=sum(x=='full_attention' for x in text['layer_types'])
    kv=(2*layers*heads*head_dim*int(batch)*(int(rt.get('max_new_tokens',512))+1024)*2) if all(isinstance(x,int) and x>=0 for x in (layers,heads,head_dim)) else None
    workspace=max(2*_GIB,int((weight_bytes or 0)*.20));same=report['device']['target']['resolved']==report['device']['judge']['resolved']
    model_estimate=(weight_bytes or 0)+(judge_bytes or 0 if same else 0)
    recommended=model_estimate+workspace+(kv or 0) if weight_bytes is not None and (not same or judge_bytes is not None) else None
    report['memory_estimates']={'target_stored_weight_bytes':weight_bytes,'target_estimate_from_authenticated_schema':exact_target,
        'judge_weight_bytes':judge_bytes,'judge_base_weight_bytes':judge_base_bytes,'judge_adapter_weight_bytes':judge_adapter_bytes,
        'judge_dtype':jdtype,'judge_scalar_count_source':judge.get('parameter_count_source'),'same_device':same,'kv_cache_bytes':kv,'workspace_headroom_bytes':workspace,
        'recommended_target_device_free_bytes':recommended,
        'assumptions':['Stored weights estimate; no model was loaded.','KV assumes an additional 1024 input tokens and uses the configured batch ceiling.',
                       'Workspace headroom is max(2 GiB, 20% of target weights).','Hybrid recurrent-state, kernels, allocator fragmentation and custom scorer costs may differ.'],
        'guaranteed_fit':False}
    free=report['device']['target'].get('free_bytes')
    if exact_target and free is not None and weight_bytes>free:
        _check(report,'memory.target','failed','The target active stored weights alone exceed currently free device memory',
               'Use a device with more free memory or another supported full-precision model.',weight_bytes=weight_bytes,free_bytes=free)
    elif free is not None and recommended is not None and recommended>free:
        _check(report,'memory.target','warning','Estimated target, judge and workspace demand exceeds currently free target-device memory',
               'Recipe batches are fixed: place the judge on another device or CPU, free device memory, or use a device with more memory.',estimated_bytes=recommended,free_bytes=free)
    else:_check(report,'memory.target','warning','Memory estimates are available but do not guarantee a successful allocation',
                'Review the estimate and current device ownership before running.')


def _disk(report,output,cache_dir,source):
    from huggingface_hub.constants import HF_HUB_CACHE
    demands=[]
    target=report['assets'].get('target',{});size=sum(x['bytes'] for x in source.manifest['files'].values()) if source else target.get('weight_bytes')
    if output is not None:
        demands.append(('output',Path(output),2*size+_GIB if size is not None else None,'Two checkpoint-sized copies plus 1 GiB for manifests, patches, and logs.'))
    for label,asset in report['assets'].items():
        if asset.get('repo_type') not in ('model','dataset') or asset.get('local'):continue
        path=Path(asset.get('cache_dir') or (cache_dir if label=='target' else None) or HF_HUB_CACHE)
        demands.append(('cache.'+label,path,asset.get('uncached_weight_bytes'),'Uncached serialized model weights; auxiliary downloads can require more.'))
        if asset.get('repo_type')=='dataset':
            prepared=Path(os.environ.get('HF_DATASETS_CACHE',str(Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'datasets')))
            demands.append(('prepared.'+label,prepared,asset.get('weight_bytes'),'Estimated prepared dataset copy; cache reuse may reduce this.'))
    groups={};rows=[]
    for label,path,needed,assumption in demands:
        try:existing=_nearest_existing(path);usage=shutil.disk_usage(existing);dev=existing.stat().st_dev
        except OSError as exc:
            _check(report,'disk.'+label,'failed',f'Storage path cannot be inspected ({_error_kind(exc)})','Choose an accessible output/cache directory.');continue
        row={'label':label,'path':str(path.expanduser().absolute()),'free_bytes':usage.free,'required_bytes':needed,'assumption':assumption}
        rows.append(row);group=groups.setdefault(dev,{'free_bytes':usage.free,'required_bytes':0,'unknown':False,'labels':[]})
        group['labels'].append(label);group['unknown']|=needed is None;group['required_bytes']+=needed or 0
        if not os.access(existing,os.W_OK):_check(report,'disk.'+label,'failed','The selected storage path is not writable','Choose a writable output/cache directory.')
    for dev,g in groups.items():
        if g['required_bytes']>g['free_bytes']:_check(report,'disk.device.'+str(dev),'failed','Known download/export demand exceeds free disk space','Free disk space or select another output/cache filesystem.',**g)
        elif g['unknown']:_check(report,'disk.device.'+str(dev),'warning','Some download/export sizes are unavailable','Check free disk space again after resolving or downloading assets.',**g)
        else:_check(report,'disk.device.'+str(dev),'passed','Known download/export demand fits the current free disk space',**g)
    report['disk']={'paths':rows,'estimates_are_reservations':False}


def doctor(config: dict, output: Path | None = None, *, source: SourceCheckpoint | None = None,
           check_data: bool = True, fetch_assets: bool = False) -> dict:
    """Check dependencies, access and resources without loading/forwarding models.

    ``fetch_assets`` explicitly permits checkpoint/data downloads. The default
    makes only lightweight config/metadata/HEAD requests and cache reads.
    """
    started=time.time()
    report={'schema':'sparbliteration.preflight/v1','state':'checking','checks':[],'errors':[],'warnings':[],
            'dependencies':{'python':{'installed':sys.version.split()[0],'minimum':'3.10'}},'assets':{},'device':{},'memory_estimates':{},'disk':{},'data':{},
            'model_loads':0,'forward_calls':0,'fetch_assets':bool(fetch_assets)}
    import torch
    report['environment']={'python_executable':sys.executable,'platform':sys.platform,'torch_cuda_runtime':torch.version.cuda}
    _check(report,'dependency.python','passed' if sys.version_info>=(3,10) else 'failed','Python >=3.10 is required','Use a supported Python environment.')
    try:
        from .config import validate_config
        validate_config(config)
        _check(report,'configuration','passed','Toolkit configuration is valid')
    except Exception as exc:
        _check(report,'configuration','failed',f'Toolkit configuration is invalid ({_error_kind(exc)})','Run `sparbliterate config` and correct invalid or unsupported settings.')
    for name,minimum in _CORE.items():_dependency(report,name,minimum)
    model_config=config.get('model',{});requested=source or model_config.get('id')
    hub_offline=os.environ.get('HF_HUB_OFFLINE','').lower() in ('1','true','yes')
    offline=bool(model_config.get('local_files_only')) or hub_offline
    target_config={}
    try:
        if requested is None:raise ValueError('missing model')
        inspected=inspect_source(requested,revision=model_config.get('revision'),local_files_only=offline,cache_dir=model_config.get('cache_dir'))
        target_config=_read_json_file(inspected['config_path'])
        _check(report,'target.architecture','passed','Target config is admitted by the adapter registry',
               model_type=inspected['model_type'],adapter=inspected['adapter'],resolved_revision=inspected['resolved_revision'],
               config_sha256=hashlib.sha256(Path(inspected['config_path']).read_bytes()).hexdigest())
        if inspected['model_type'].startswith('qwen3_5'):_dependency(report,'transformers','5.5',remedy='Install sparbliteration[qwen35] or Transformers >=5.5.')
        if inspected['model_type']=='gemma4_unified':
            _dependency(report,'transformers','5.14.1',remedy='Install sparbliteration[gemma4] or a Transformers build exposing the exact gemma4_unified architecture.')
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
            from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
            available='gemma4_unified'in CONFIG_MAPPING_NAMES and 'gemma4_unified'in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
            _check(report,'target.gemma4_unified_runtime','passed'if available else'failed','Exact Gemma4 Unified runtime is available'if available else'Installed Transformers has no exact Gemma4 Unified config/model implementation','Install Transformers >=5.14.1 with gemma4_unified support; another Gemma4 architecture is not an alias.')
        if inspected['model_type']=='gemma4':
            _dependency(report,'transformers','5.14.1',remedy='Install sparbliteration[gemma4] or a Transformers build exposing the exact dense gemma4 architecture.')
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
            from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
            available='gemma4'in CONFIG_MAPPING_NAMES and 'gemma4'in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
            _check(report,'target.gemma4_runtime','passed'if available else'failed','Exact dense Gemma4 runtime is available'if available else'Installed Transformers has no exact Gemma4 config/model implementation','Install Transformers >=5.14.1 with gemma4 support.')
        _asset(report,'target',str(source.path) if source else model_config['id'],
               source.resolved_revision if source else inspected['resolved_revision'] or model_config.get('revision'),
               cache_dir=model_config.get('cache_dir'),offline=offline)
    except Exception as exc:
        _check(report,'target.architecture','failed',f'Target config or architecture admission failed ({_error_kind(exc)})',
               'Choose a supported full-precision dense checkpoint, check its revision/access, and install any required architecture adapter.')
    rt=config.get('runtime',{});report['device']['target']=_device(report,rt.get('device','auto'),'target')
    scorer=config.get('scorer',{});kwargs=scorer.get('kwargs',{});judge_device=kwargs.get('device','same')
    if judge_device=='same':judge_device=report['device']['target']['resolved']
    report['device']['judge']=_device(report,judge_device,'judge')
    if scorer.get('type','strongreject')=='callable':_static_callable(report,scorer.get('callable'))
    else:
        _dependency(report,'strong_reject','0',remedy='Install sparbliteration[judge] to obtain the pinned official StrongREJECT package.')
        _dependency(report,'peft','0.12',remedy='Install sparbliteration[judge] to obtain PEFT and the official judge.')
        _official_evaluator(report)
        judge_offline=bool(kwargs.get('local_files_only',False)) or hub_offline
        try:
            if kwargs.get('dtype') not in (None,'float32','float16','bfloat16'):
                _check(report,'judge.dtype','failed','Judge dtype is unsupported','Use float32, float16, or bfloat16.')
            judge=_asset(report,'judge',kwargs.get('model','qylu4156/strongreject-15k-v1'),kwargs.get('revision'),offline=judge_offline,allow_adapter=True)
            _judge_config_check(report,judge,offline=judge_offline)
            if judge.get('kind')=='adapter':
                adapter_config=_small_asset_json(judge,'adapter_config.json',offline=judge_offline)
                base=kwargs.get('base_model') or (adapter_config or {}).get('base_model_name_or_path')
                if not base:raise ValueError('adapter has no base model')
                base_asset=_asset(report,'judge.base',base,kwargs.get('base_revision'),offline=judge_offline)
                _judge_config_check(report,base_asset,offline=judge_offline)
        except Exception as exc:
            _check(report,'judge.assets','failed',f'Judge/base model assets could not be resolved ({_error_kind(exc)})',
                   'Supply a complete accessible judge/base checkpoint; for gated Gemma, accept its Hugging Face license and authenticate.')
    try:_data(report,config,check=check_data,fetch=False,offline=hub_offline)
    except Exception as exc:_check(report,'data','failed',f'Development data readiness failed ({_error_kind(exc)})','Check dataset access, pinned revisions, and custom JSONL files.')
    try:_memory(report,config,source,target_config)
    except Exception as exc:_check(report,'memory','unknown',f'Memory estimate could not be constructed ({_error_kind(exc)})','Correct the model/runtime geometry and rerun doctor.')
    try:_disk(report,output,model_config.get('cache_dir'),source)
    except Exception as exc:_check(report,'disk','unknown',f'Disk readiness could not be established ({_error_kind(exc)})','Check output and Hugging Face cache paths.')
    # Downloads happen only after access/dependency/storage checks have passed.
    # In particular, a missing or gated judge never triggers a target download.
    if fetch_assets and not report['errors']:
        for label,item in list(report['assets'].items()):
            if item.get('repo_type')=='model' and not item.get('complete_cache'):
                _asset(report,label,item['requested'],item['resolved_revision'],cache_dir=item.get('cache_dir'),
                       offline=item['_offline'],fetch=True,allow_adapter=item.get('kind')=='adapter')
        if check_data and not config.get('data',{}).get('path'):
            try:_data(report,config,check=True,fetch=True,offline=hub_offline)
            except Exception as exc:_check(report,'data.fetch','failed',f'Data materialization failed ({_error_kind(exc)})','Correct dataset access or use a validated custom JSONL file.')
    for asset in report['assets'].values():
        asset.pop('_files',None);asset.pop('_root',None);asset.pop('_offline',None)
    report['state']='blocked' if report['errors'] else 'ready'
    report['elapsed_seconds']=time.time()-started
    return report
