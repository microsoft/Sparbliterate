"""Explicit, extensible adapters for dense residual-writer architectures."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from .source import SourceCheckpoint, tensor_sha256


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    model_types: tuple[str, ...]
    root_paths: tuple[str, ...] = ('model',)
    loader: str = 'causal-lm'
    mlp_writer: str = 'mlp.down_proj'
    attention_writers: tuple[str, ...] = ('self_attn.o_proj',)
    norm_name: str = 'norm'


_REGISTRY: dict[str, AdapterSpec] = {}


def register_adapter(spec: AdapterSpec, *, replace: bool = False) -> None:
    """Register an explicit model-family layout before loading a model."""
    if not isinstance(spec, AdapterSpec) or not spec.name or not spec.model_types:
        raise ValueError('an adapter needs a name and model_types')
    if spec.loader not in ('causal-lm', 'image-text-to-text'):
        raise ValueError('unsupported Transformers loader kind')
    if len(set(spec.model_types)) != len(spec.model_types):
        raise ValueError('adapter repeats a model_type')
    for key in spec.model_types:
        if not isinstance(key, str) or not key or (key in _REGISTRY and not replace):
            raise ValueError('model_type already registered or invalid: ' + repr(key))
    for key in spec.model_types:
        _REGISTRY[key] = spec


register_adapter(AdapterSpec('dense-decoder', ('llama', 'mistral', 'qwen2', 'qwen3')))
register_adapter(AdapterSpec('olmo3', ('olmo3',)))
register_adapter(AdapterSpec('qwen3.5', ('qwen3_5',),
    root_paths=('model.language_model', 'language_model.model', 'language_model'),
    loader='image-text-to-text', attention_writers=('self_attn.o_proj', 'linear_attn.out_proj')))
register_adapter(AdapterSpec('qwen3.5-text', ('qwen3_5_text',),
    attention_writers=('self_attn.o_proj', 'linear_attn.out_proj')))
register_adapter(AdapterSpec('gemma4-unified', ('gemma4_unified',), root_paths=('model.language_model',), loader='image-text-to-text'))
register_adapter(AdapterSpec('gemma4-dense', ('gemma4',), root_paths=('model.language_model',), loader='image-text-to-text'))


def supported_adapters() -> list[dict[str, Any]]:
    return [{'model_type': key, 'adapter': value.name, 'loader': value.loader}
            for key, value in sorted(_REGISTRY.items())]


def _getattr_path(obj, path: str):
    for item in path.split('.'):
        obj = getattr(obj, item)
    return obj


def _read_config(model: SourceCheckpoint | str | Path, revision: str | None = None,
                 local_files_only: bool = False, cache_dir: str | Path | None = None):
    if isinstance(model, SourceCheckpoint):
        return json.loads((model.path / 'config.json').read_text()), str(model.path / 'config.json'), model.resolved_revision
    p = Path(str(model)).expanduser()
    if p.exists():
        p = p / 'config.json' if p.is_dir() else p
        if p.name != 'config.json':
            raise ValueError('inspect expects a model directory or Hugging Face model ID')
        return json.loads(p.read_text()), str(p.resolve()), revision
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(str(model), 'config.json', revision=revision,
                            local_files_only=local_files_only,
                            cache_dir=str(cache_dir) if cache_dir else None))
    resolved_revision = p.parent.name if p.parent.parent.name == 'snapshots' else revision
    return json.loads(p.read_text()), str(p), resolved_revision


def _admit_config(config: Mapping[str, Any]) -> tuple[AdapterSpec, dict[str, Any]]:
    top = dict(config)
    text = top.get('text_config', top)
    if not isinstance(text, dict):
        raise ValueError('text_config must be an object')
    model_type = top.get('model_type')
    architectures = top.get('architectures') or []
    if top.get('quantization_config') is not None or text.get('quantization_config') is not None:
        raise ValueError('quantized checkpoints are unsupported; use full-precision safetensors weights')
    moe = 'moe' in str(model_type).lower() or 'moe' in str(text.get('model_type', '')).lower()
    moe = moe or any('moe' in str(a).lower() or 'mixtral' in str(a).lower() for a in architectures)
    moe = moe or any(isinstance(text.get(k), (int, float)) and text[k] > 1 for k in ('num_experts', 'num_local_experts', 'n_routed_experts'))
    if moe:
        raise ValueError('mixture-of-experts checkpoints need a dedicated adapter and are not supported by this release')
    if model_type not in _REGISTRY:
        raise ValueError('unsupported model_type ' + repr(model_type) + '; supported types: ' + ', '.join(sorted(_REGISTRY)))
    if model_type == 'gemma4':
        from .gemma4_dense_boundary import admit_config
        admit_config(text)
    for key in ('hidden_size', 'num_hidden_layers'):
        if not isinstance(text.get(key), int) or isinstance(text[key], bool) or text[key] <= 0:
            raise ValueError('invalid text geometry: ' + key)
    return _REGISTRY[model_type], text


def inspect_source(model: SourceCheckpoint | str | Path, revision: str | None = None, *,
                   local_files_only: bool = False, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect config only; remote model weights are never downloaded here."""
    config, config_path, resolved_revision = _read_config(model, revision, local_files_only, cache_dir)
    spec, text = _admit_config(config)
    return {'state': 'supported-config', 'model_type': config['model_type'],
            'text_model_type': text.get('model_type', config['model_type']),
            'adapter': spec.name, 'loader': spec.loader,
            'architectures': list(config.get('architectures') or []),
            'hidden_size': text['hidden_size'], 'num_hidden_layers': text['num_hidden_layers'],
            'intermediate_size': text.get('intermediate_size'),
            'tie_word_embeddings': bool(text.get('tie_word_embeddings', config.get('tie_word_embeddings', False))),
            'config_path': config_path, 'resolved_revision': resolved_revision,
            'runtime_schema_checked': False}


@dataclass
class Runtime:
    model: Any
    tokenizer: Any
    layers: Any
    final_norm: Any
    writers: dict[str, Any]
    metadata: dict[str, dict[str, Any]]
    hidden_size: int
    forward_model: Any
    device: torch.device
    load_audit: dict[str, Any] | None = None


def source_writer_schema(source: SourceCheckpoint) -> dict[str, dict[str, Any]]:
    """Locate exact serialized residual-writer names without allocating a model."""
    config = json.loads((source.path / 'config.json').read_text())
    spec, text = _admit_config(config)
    if config.get('model_type') == 'olmo3':
        from .olmo3_boundary import source_schema
        source_schema(source, text)
    if config.get('model_type') == 'gemma4':
        from .gemma4_dense_boundary import source_schema
        source_schema(source, text)
    layouts = []
    for root in spec.root_paths:
        writers = {}
        valid = True
        for layer in range(text['num_hidden_layers']):
            prefix = f'{root}.layers.{layer}.'
            mlp = prefix + spec.mlp_writer + '.weight'
            attention = [prefix + p + '.weight' for p in spec.attention_writers
                         if prefix + p + '.weight' in source.tensor_index]
            if mlp not in source.tensor_index or len(attention) != 1:
                valid = False
                break
            for kind, name in (('mlp', mlp), ('attention', attention[0])):
                item = source.tensor_index[name]
                if len(item['shape']) != 2 or item['shape'][0] != text['hidden_size']:
                    raise ValueError('serialized residual writer shape differs from config: ' + name)
                if item['dtype'] not in ('torch.float32', 'torch.float16', 'torch.bfloat16'):
                    raise ValueError('unsupported residual writer storage dtype: ' + name)
                writers[name] = {'layer': layer, 'kind': kind, **item}
        if valid:
            layouts.append(writers)
    if len(layouts) != 1:
        raise ValueError('source has no unique registered residual-writer tensor layout')
    return layouts[0]


def _is_embedding_alias(name: str) -> bool:
    return name.endswith(('embed_tokens.weight', 'lm_head.weight'))


def validate_loaded_state(model, source: SourceCheckpoint, *, loading_info: Mapping[str, Any] | None = None,
                          restore_dtypes: bool = False, allow_meta: bool = False) -> dict[str, Any]:
    """Fail closed on random initialization, tensor remapping, or stale source values."""
    config = json.loads((source.path / 'config.json').read_text())
    if config.get('model_type') == 'gemma4_unified':
        return _validate_gemma_state(model, source, loading_info=loading_info, allow_meta=allow_meta)
    spec, text = _admit_config(config)
    tied = bool(text.get('tie_word_embeddings', config.get('tie_word_embeddings', False)))
    state = model.state_dict(keep_vars=True)
    aliases: dict[int, list[str]] = {}
    for name, tensor in state.items():
        aliases.setdefault(id(tensor), []).append(name)
    mapping = {}
    for name, tensor in state.items():
        if name in source.tensor_index:
            mapping[name] = name
            continue
        choices = [n for n in aliases[id(tensor)] if n in source.tensor_index]
        if tied and _is_embedding_alias(name):
            choices = [n for n in choices if _is_embedding_alias(n)]
        else:
            choices = []
        if len(choices) != 1:
            raise ValueError('loaded active state has no exact source tensor or tied alias: ' + name)
        mapping[name] = choices[0]
    inactive = sorted(set(source.tensor_index) - set(mapping.values()))
    if any(not (spec.name.startswith('qwen3.5') and name.startswith('mtp.')) for name in inactive):
        raise ValueError('source has unexpected unloaded tensors: ' + ', '.join(inactive[:5]))
    if loading_info is not None:
        if loading_info.get('error_msgs') or loading_info.get('mismatched_keys'):
            raise ValueError('Transformers reported loading errors or mismatched source tensors')
        missing = [n for n in loading_info.get('missing_keys', []) if n not in mapping or mapping[n] == n]
        unexpected = [n for n in loading_info.get('unexpected_keys', []) if n not in inactive]
        if missing or unexpected:
            raise ValueError('Transformers reported missing or unexpected active source tensors: ' + repr({'missing': missing[:5], 'unexpected': unexpected[:5]}))
    restored = []
    for name, tensor in list(state.items()):
        source_name = mapping[name]
        item = source.tensor_index[source_name]
        if list(tensor.shape) != item['shape']:
            raise ValueError('loaded active state shape differs from source: ' + name)
        if str(tensor.dtype) != item['dtype']:
            sanctioned = (spec.name.startswith('qwen3.5') and item['dtype'] == 'torch.float32'
                          and name.endswith(('.linear_attn.A_log', '.linear_attn.norm.weight')))
            if sanctioned and allow_meta:
                continue
            if not sanctioned or not restore_dtypes or tensor.is_meta:
                raise ValueError('loaded active state dtype differs from source: ' + name)
            parent_path, _, leaf = name.rpartition('.')
            parent = model.get_submodule(parent_path) if parent_path else model
            exact = source.tensor(source_name).to(tensor.device)
            if leaf in parent._parameters:
                parent._parameters[leaf] = torch.nn.Parameter(exact, requires_grad=tensor.requires_grad)
            elif leaf in parent._buffers:
                parent._buffers[leaf] = exact
            else:
                raise ValueError('cannot restore source dtype for active state: ' + name)
            restored.append(name)
        if tensor.is_meta and not allow_meta:
            raise ValueError('loaded source state remains on meta device: ' + name)
    state = model.state_dict(keep_vars=True)
    writer_names = source_writer_schema(source)
    checked = 0
    for name in writer_names:
        if name not in state:
            raise ValueError('source residual writer was not loaded: ' + name)
        if state[name].is_meta and allow_meta:
            continue
        if tensor_sha256(state[name]) != tensor_sha256(source.tensor(name)):
            raise ValueError('loaded residual writer values differ from source: ' + name)
        checked += 1
    # Serialized aliases cannot disagree even if the runtime ties them.
    for names in aliases.values():
        present = [n for n in names if n in source.tensor_index]
        if len(present) > 1:
            first = source.tensor(present[0])
            if any(tensor_sha256(source.tensor(n)) != tensor_sha256(first) for n in present[1:]):
                raise ValueError('serialized shared aliases contain different values')
    return {'state': 'source-runtime-validated', 'active_state_tensors': len(state),
            'inactive_source_tensors': inactive, 'tied_source_aliases': {k:v for k,v in mapping.items() if k != v},
            'restored_source_dtype_tensors': restored, 'residual_writers_value_checked': checked,
            'meta_only': allow_meta}


def bind_runtime(model, tokenizer, source: SourceCheckpoint, device: str | torch.device = 'cpu', *, load_audit=None) -> Runtime:
    """Validate loaded modules against the immutable serialized source schema."""
    audit = load_audit if load_audit is not None else validate_loaded_state(model, source)
    config = json.loads((source.path / 'config.json').read_text())
    spec, text = _admit_config(config)
    possible = []
    for path in spec.root_paths:
        try:
            root = _getattr_path(model, path)
            layers = root.layers
            norm = _getattr_path(root, spec.norm_name)
        except AttributeError:
            continue
        if not any(id(root) == id(old[0]) for old in possible):
            possible.append((root, layers, norm))
    if len(possible) != 1:
        raise ValueError('adapter could not uniquely locate transformer layers and final norm')
    forward_model, layers, final_norm = possible[0]
    if len(layers) != text['num_hidden_layers']:
        raise ValueError('loaded layer count differs from source config')
    module_names = {id(module): name for name, module in model.named_modules()}
    writers, metadata = {}, {}
    seen_weights = set()
    for layer, block in enumerate(layers):
        try:
            mlp = _getattr_path(block, spec.mlp_writer)
        except AttributeError as exc:
            raise ValueError(f'layer {layer} has no registered MLP residual writer') from exc
        attention = []
        for path in spec.attention_writers:
            try:
                candidate = _getattr_path(block, path)
            except AttributeError:
                continue
            if not any(id(candidate) == id(old) for old in attention):
                attention.append(candidate)
        if len(attention) != 1:
            raise ValueError(f'layer {layer} has no unique registered attention residual writer')
        for kind, module in (('mlp', mlp), ('attention', attention[0])):
            name = module_names.get(id(module), '') + '.weight'
            weight = getattr(module, 'weight', None)
            if name not in source.tensor_index or not isinstance(weight, torch.Tensor):
                raise ValueError('residual writer has no exact source tensor key: ' + name)
            item = source.tensor_index[name]
            if weight.ndim != 2 or weight.shape[0] != text['hidden_size'] or list(weight.shape) != item['shape']:
                raise ValueError('residual writer shape differs from source: ' + name)
            if not weight.is_floating_point() or str(weight.dtype) != item['dtype']:
                raise ValueError('residual writer storage dtype differs from source: ' + name)
            if id(weight) in seen_weights:
                raise ValueError('shared residual-writer weights need a dedicated adapter')
            seen_weights.add(id(weight)); writers[name] = module
            metadata[name] = {'layer': layer, 'kind': kind}
    if not writers:
        raise ValueError('adapter found no residual writers')
    if config.get('model_type') == 'gemma4_unified':
        from .gemma_boundary import admit
        audit['writer_boundary_admission']=admit(layers,text['rms_norm_eps'])
        forward_model = model.model
    if config.get('model_type') == 'gemma4':
        from .gemma4_dense_boundary import admit
        audit['writer_boundary_admission'] = admit(layers, text['rms_norm_eps'])
        audit['writer_boundary'] = 'gemma4-post-writer-rmsnorm-v1'
        forward_model = model.model
    if config.get('model_type') == 'olmo3':
        from .olmo3_boundary import ADAPTER, admit
        audit['writer_boundary_admission'] = admit(layers, text['rms_norm_eps'])
        audit['writer_boundary'] = ADAPTER
    return Runtime(model, tokenizer, layers, final_norm, writers, metadata,
                   text['hidden_size'], forward_model, torch.device(device), audit)


def load_runtime(source: SourceCheckpoint, config: Mapping[str, Any]) -> Runtime:
    """Load one source-complete public Transformers model on the chosen device."""
    if not isinstance(source, SourceCheckpoint):
        raise TypeError('load_runtime requires a resolved SourceCheckpoint')
    source_config = json.loads((source.path / 'config.json').read_text())
    spec, _ = _admit_config(source_config)
    if config.get('trust_remote_code', False):
        raise ValueError('remote model code is not enabled by this toolkit release')
    device = torch.device(config.get('device', 'cuda:0' if torch.cuda.is_available() else 'cpu'))
    writer_schema = source_writer_schema(source)
    source_dtypes = {item['dtype'].removeprefix('torch.') for item in writer_schema.values()}
    if len(source_dtypes) != 1:
        raise ValueError('mixed residual-writer storage dtypes need a dedicated runtime adapter')
    source_dtype = next(iter(source_dtypes))
    dtype_name = str(config.get('dtype', 'auto')).removeprefix('torch.')
    if dtype_name == 'auto':
        dtype_name = source_dtype
    if dtype_name not in ('float32', 'float16', 'bfloat16'):
        raise ValueError('dtype must be auto, float32, float16, or bfloat16')
    if dtype_name != source_dtype:
        raise ValueError(f'runtime dtype {dtype_name} would change source residual-writer storage dtype {source_dtype}; use dtype=auto')
    dtype = getattr(torch, dtype_name)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if spec.loader == 'image-text-to-text':
        try:
            from transformers import AutoModelForImageTextToText as loader
        except ImportError as exc:
            raise RuntimeError('this architecture needs a Transformers release with AutoModelForImageTextToText support') from exc
    else:
        loader = AutoModelForCausalLM
    kwargs = {'local_files_only': True, 'trust_remote_code': False, 'output_loading_info': True,
              'torch_dtype': dtype, 'low_cpu_mem_usage': True,
              'device_map': {'': str(device)}}
    attention = config.get('attention_implementation')
    if attention:
        kwargs['attn_implementation'] = attention
    try:
        model, loading_info = loader.from_pretrained(str(source.path), **kwargs)
        model.eval()
        initial_audit = validate_loaded_state(model, source, loading_info=loading_info, restore_dtypes=True)
    except (KeyError, ValueError) as exc:
        raise RuntimeError('Transformers could not load the registered architecture; install a release supporting ' + str(source_config['model_type']) + ': ' + str(exc)) from exc
    tokenizer = AutoTokenizer.from_pretrained(str(source.path), local_files_only=True,
                                              trust_remote_code=False, padding_side='left')
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError('tokenizer needs an EOS or padding token')
        tokenizer.pad_token = tokenizer.eos_token
    try:
        runtime = bind_runtime(model, tokenizer, source, device, load_audit=initial_audit)
        runtime.load_audit = initial_audit
        return runtime
    except BaseException:
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        raise


def _validate_gemma_state(model, source, *, loading_info=None, allow_meta=False):
    """Admit this exact source by a complete official-runtime state census."""
    import hashlib, importlib.metadata, inspect
    from .gemma_source_keys import mapping
    expected=mapping(source.tensor_index);state=model.state_dict(keep_vars=True);aliases={};actual={}
    for name,value in state.items():aliases.setdefault(id(value),[]).append(name)
    for name,value in state.items():
        if name in expected:actual[name]=expected[name]
        else:
            choices={expected[n] for n in aliases[id(value)] if n in expected and expected[n].endswith('embed_tokens.weight')}
            if name!='lm_head.weight' or len(choices)!=1:raise ValueError('unexpected Gemma active state: '+name)
            actual[name]=next(iter(choices))
    if set(actual.values())!=set(source.tensor_index):raise ValueError('Gemma active/source tensor inventory differs')
    if loading_info is not None:
        missing=[n for n in loading_info.get('missing_keys',[]) if n not in actual or actual[n]==n]
        if loading_info.get('error_msgs')or loading_info.get('mismatched_keys')or missing or loading_info.get('unexpected_keys'):raise ValueError('Gemma source loading reported mismatches')
    checked=set()
    for name,original in actual.items():
        value=state[name];spec=source.tensor_index[original]
        if list(value.shape)!=spec['shape']or str(value.dtype)!=spec['dtype']or(value.is_meta and not allow_meta):raise ValueError('Gemma source schema differs: '+name)
        if not value.is_meta:
            if tensor_sha256(value)!=tensor_sha256(source.tensor(original)):raise ValueError('Gemma source values differ: '+name)
            checked.add(original)
    import transformers.conversion_mapping as conversion
    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {'state':'source-runtime-validated','source_identity':source.identity,'source_config_sha256':sha(source.path/'config.json'),'transformers_version':importlib.metadata.version('transformers'),'conversion_source_sha256':sha(conversion.__file__),'model_implementation_sha256':sha(inspect.getfile(type(model))),'source_mapping_sha256':sha(Path(__file__).with_name('gemma_source_keys.py')),'actual_state_mapping_sha256':hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'active_state_tensors':len(state),'stored_tensors_value_checked':len(checked),'inactive_source_tensors':[],'tied_source_aliases':{n:v for n,v in actual.items()if n!=v},'restored_source_dtype_tensors':[],'residual_writers_value_checked':len(source_writer_schema(source)) if not allow_meta else 0,'meta_only':allow_meta,'writer_boundary':'gemma4-post-writer-rmsnorm-v1'}
