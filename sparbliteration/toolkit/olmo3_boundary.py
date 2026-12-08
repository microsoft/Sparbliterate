"""Forward-free admission of OLMo3's direct-gamma post-writer RMS boundary."""
import ast
import hashlib
import inspect
import math
import textwrap

ADAPTER = 'olmo3-post-writer-rmsnorm-v1'


def _body(function):
    return ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(function)))).body[0].body


def _dump(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def _parsed(source):
    return ast.parse(source).body


def source_schema(source, text):
    """Require the exact serialized norms and a bias-free residual writer."""
    if text.get('attention_bias', False) is not False:
        raise ValueError('OLMo3 residual-writer bias is not admitted')
    epsilon = text.get('rms_norm_eps')
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('invalid OLMo3 normalization epsilon')
    for layer in range(text['num_hidden_layers']):
        prefix = f'model.layers.{layer}.'
        for field in ('post_attention_layernorm', 'post_feedforward_layernorm'):
            item = source.tensor_index.get(prefix + field + '.weight')
            if item is None or item['shape'] != [text['hidden_size']] or item['dtype'] not in ('torch.float32', 'torch.float16', 'torch.bfloat16'):
                raise ValueError('OLMo3 stored post-writer normalization differs: ' + prefix + field)
        if any(prefix + suffix in source.tensor_index for suffix in ('layer_scalar', 'self_attn.o_proj.bias', 'mlp.down_proj.bias')):
            raise ValueError('OLMo3 has an unadmitted residual scalar or writer bias')


def admit(layers, epsilon):
    """Inspect actual installed decoder/norm code; never run a model forward."""
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('invalid OLMo3 normalization epsilon')
    expected = _dump(_parsed('input_dtype = hidden_states.dtype\nhidden_states = hidden_states.to(torch.float32)\nvariance = hidden_states.pow(2).mean(-1, keepdim=True)\nhidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)\nreturn (self.weight * hidden_states).to(input_dtype)'))
    add = ast.dump(_parsed('hidden_states = residual + hidden_states')[0], include_attributes=False)
    hashes = set()
    for layer in layers:
        statements = _body(type(layer).forward)
        dumps = [ast.dump(x, include_attributes=False) for x in statements]
        if hasattr(layer, 'layer_scalar') or getattr(layer.self_attn.o_proj, 'bias', None) is not None or getattr(layer.mlp.down_proj, 'bias', None) is not None:
            raise ValueError('OLMo3 residual scalar or writer bias differs')
        for field, producer in (('post_attention_layernorm', 'self_attn'), ('post_feedforward_layernorm', 'mlp')):
            norm = getattr(layer, field, None)
            if norm is None or getattr(norm, 'variance_epsilon', None) != epsilon or tuple(norm.weight.shape) != (layer.hidden_size,):
                raise ValueError('OLMo3 post-writer normalization geometry differs')
            if _dump(_body(type(norm).forward)) != expected:
                raise ValueError('OLMo3 direct-gamma RMS semantics differ')
            wanted = ast.dump(_parsed('hidden_states = self.' + field + '(hidden_states)')[0], include_attributes=False)
            if dumps.count(wanted) != 1:
                raise ValueError('OLMo3 writer normalization is not unique')
            i = dumps.index(wanted)
            previous = statements[i - 1] if i else None
            if not isinstance(previous, ast.Assign) or not isinstance(previous.value, ast.Call) or not isinstance(previous.value.func, ast.Attribute) or not isinstance(previous.value.func.value, ast.Name) or previous.value.func.value.id != 'self' or previous.value.func.attr != producer or i + 1 >= len(dumps) or dumps[i + 1] != add:
                raise ValueError('OLMo3 writer/residual dataflow differs')
        if dumps[-1:] != [ast.dump(_parsed('return hidden_states')[0], include_attributes=False)] or sum(x == add for x in dumps) != 2:
            raise ValueError('OLMo3 residual return boundary differs')
        hashes.add(hashlib.sha256(_dump(statements).encode()).hexdigest())
    if len(hashes) != 1:
        raise ValueError('OLMo3 decoder-layer implementations differ')
    return {'adapter': ADAPTER, 'normalization_epsilon': epsilon, 'gamma': 'stored-weight-direct', 'layer_scalar': None,
            'decoder_forward_ast_sha256': next(iter(hashes)), 'norm_ast_sha256': hashlib.sha256(expected.encode()).hexdigest(),
            'decoder_implementation_sha256': hashlib.sha256(inspect.getsource(inspect.unwrap(type(layers[0]).forward)).encode()).hexdigest(),
            'layers': len(layers), 'model_calls': 0}


def statistics(source, model_lock, cache, kinds, search, *, candidate_specs):
    """Attribute the stored writers through their direct-gamma RMS Jacobian."""
    from .normalization import normalized_statistics
    result = dict(cache['statistics'])
    windows = [spec['window'] for spec in candidate_specs]
    if not windows or any(len(w) != 2 or not 0 <= w[0] < w[1] <= 1 for w in windows):
        raise ValueError('invalid attribution windows')
    for name in sorted(result):
        index = cache['metadata'][name]['layer']
        if not any(math.floor(w[0] * cache['layers']) <= index < math.ceil(w[1] * cache['layers']) for w in windows):
            continue
        if name.endswith('.self_attn.o_proj.weight'):
            norm = name.removesuffix('.self_attn.o_proj.weight') + '.post_attention_layernorm.weight'
        elif name.endswith('.mlp.down_proj.weight'):
            norm = name.removesuffix('.mlp.down_proj.weight') + '.post_feedforward_layernorm.weight'
        else:
            raise ValueError('unadmitted OLMo3 normalized writer')
        value = normalized_statistics(source.tensor(name), cache['directions'][name], cache['writer_inputs'][name], kinds,
            adapter=ADAPTER, minimum_contrast=search['minimum_contrast'], norm_weight=source.tensor(norm),
            epsilon=model_lock['normalization_epsilon'])
        result[name] = vars(value)
    return result
