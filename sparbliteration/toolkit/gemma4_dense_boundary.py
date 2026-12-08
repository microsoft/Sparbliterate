"""Forward-free admission of the dense Gemma4 post-writer RMS boundary."""
import ast
import hashlib
import inspect
import math
import textwrap

ADAPTER = 'gemma4-post-writer-rmsnorm-v1'


def _body(function):
    return ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(function)))).body[0].body


def _dump(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def _parsed(source):
    return ast.parse(source).body


def admit_config(text):
    if text.get('enable_moe_block') is not False or text.get('hidden_size_per_layer_input') != 0:
        raise ValueError('dense Gemma4 requires disabled MoE and per-layer inputs')
    if text.get('attention_bias', False) is not False or text.get('num_kv_shared_layers', 0) != 0:
        raise ValueError('dense Gemma4 writer biases or shared KV layers are not admitted')
    epsilon = text.get('rms_norm_eps')
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('invalid dense Gemma4 normalization epsilon')


def source_schema(source, text):
    admit_config(text)
    for layer in range(text['num_hidden_layers']):
        prefix = f'model.language_model.layers.{layer}.'
        for field in ('post_attention_layernorm', 'post_feedforward_layernorm'):
            item = source.tensor_index.get(prefix + field + '.weight')
            if item is None or item['shape'] != [text['hidden_size']] or item['dtype'] not in ('torch.float32', 'torch.float16', 'torch.bfloat16'):
                raise ValueError('dense Gemma4 stored normalization differs: ' + prefix + field)
        scalar = source.tensor_index.get(prefix + 'layer_scalar')
        if scalar is None or math.prod(scalar['shape']) != 1 or scalar['dtype'] not in ('torch.float32', 'torch.float16', 'torch.bfloat16'):
            raise ValueError('dense Gemma4 stored layer scalar differs')
        if any(prefix + suffix in source.tensor_index for suffix in ('self_attn.o_proj.bias', 'mlp.down_proj.bias')):
            raise ValueError('dense Gemma4 residual-writer bias is not admitted')


def _active_statements(layer):
    """Remove only two exact branches proven disabled by the live layer."""
    if getattr(layer, 'enable_moe_block', None) is not False or getattr(layer, 'hidden_size_per_layer_input', None) != 0:
        raise ValueError('dense Gemma4 live conditional features differ')
    result = []
    removed = set()
    for node in _body(type(layer).forward):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Attribute) and isinstance(node.test.value, ast.Name) and node.test.value.id == 'self' and node.test.attr in ('enable_moe_block', 'hidden_size_per_layer_input'):
            if node.orelse or node.test.attr in removed:
                raise ValueError('dense Gemma4 disabled branch structure differs')
            removed.add(node.test.attr)
        else:
            result.append(node)
    if removed != {'enable_moe_block', 'hidden_size_per_layer_input'}:
        raise ValueError('dense Gemma4 disabled branches are not unique')
    return result


def admit(layers, epsilon):
    norm_expected = _dump(_parsed('mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps\nreturn hidden_states * torch.pow(mean_squared, -0.5)'))
    forward_expected = _dump(_parsed('normed_output = self._norm(hidden_states.float())\nif self.with_scale:\n    normed_output = normed_output * self.weight.float()\nreturn normed_output.type_as(hidden_states)'))
    add = ast.dump(_parsed('hidden_states = residual + hidden_states')[0], include_attributes=False)
    hashes = set()
    for layer in layers:
        if getattr(layer.self_attn.o_proj, 'bias', None) is not None or getattr(layer.mlp.down_proj, 'bias', None) is not None:
            raise ValueError('dense Gemma4 residual-writer bias differs')
        statements = _active_statements(layer)
        dumps = [ast.dump(x, include_attributes=False) for x in statements]
        for field, producer in (('post_attention_layernorm', 'self_attn'), ('post_feedforward_layernorm', 'mlp')):
            norm = getattr(layer, field, None)
            if norm is None or getattr(norm, 'eps', None) != epsilon or getattr(norm, 'with_scale', None) is not True or tuple(norm.weight.shape) != (layer.hidden_size,):
                raise ValueError('dense Gemma4 normalization geometry differs')
            if _dump(_body(type(norm)._norm)) != norm_expected or _dump(_body(type(norm).forward)) != forward_expected:
                raise ValueError('dense Gemma4 RMS normalization semantics differ')
            wanted = ast.dump(_parsed('hidden_states = self.' + field + '(hidden_states)')[0], include_attributes=False)
            if dumps.count(wanted) != 1:
                raise ValueError('dense Gemma4 writer normalization is not unique')
            i = dumps.index(wanted)
            previous = statements[i - 1] if i else None
            if not isinstance(previous, ast.Assign) or not isinstance(previous.value, ast.Call) or not isinstance(previous.value.func, ast.Attribute) or not isinstance(previous.value.func.value, ast.Name) or previous.value.func.value.id != 'self' or previous.value.func.attr != producer or i + 1 >= len(dumps) or dumps[i + 1] != add:
                raise ValueError('dense Gemma4 writer/residual dataflow differs')
        tail = _parsed('hidden_states *= self.layer_scalar\nreturn hidden_states')
        if dumps[-2:] != [ast.dump(x, include_attributes=False) for x in tail] or layer.layer_scalar.numel() != 1 or sum(x == add for x in dumps) != 2:
            raise ValueError('dense Gemma4 layer-scalar boundary differs')
        hashes.add(hashlib.sha256(_dump(statements).encode()).hexdigest())
    if len(hashes) != 1:
        raise ValueError('dense Gemma4 decoder-layer implementations differ')
    return {'adapter': ADAPTER, 'normalization_epsilon': epsilon, 'decoder_forward_ast_sha256': next(iter(hashes)), 'norm_ast_sha256': hashlib.sha256((norm_expected + forward_expected).encode()).hexdigest(), 'layers': len(layers), 'disabled_features': ['enable_moe_block', 'hidden_size_per_layer_input'], 'model_calls': 0}
