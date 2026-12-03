"""Forward-free admission of the official Gemma4 writer boundary."""
import ast,hashlib,inspect,textwrap

def _body(function):return ast.parse(textwrap.dedent(inspect.getsource(function))).body[0].body
def _dump(nodes):return ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)
def _parsed(source):return ast.parse(source).body
def admit(layers,epsilon):
    norm_expected=_dump(_parsed('mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps\nreturn hidden_states * torch.pow(mean_squared, -0.5)'))
    forward_expected=_dump(_parsed('normed_output = self._norm(hidden_states.float())\nif self.with_scale:\n    normed_output = normed_output * self.weight.float()\nreturn normed_output.type_as(hidden_states)'))
    add=ast.dump(_parsed('hidden_states = residual + hidden_states')[0],include_attributes=False)
    hashes=set()
    for layer in layers:
        statements=_body(type(layer).forward);dumps=[ast.dump(x,include_attributes=False)for x in statements]
        for field,producer in(('post_attention_layernorm','self_attn'),('post_feedforward_layernorm','mlp')):
            norm=getattr(layer,field,None)
            if norm is None or getattr(norm,'eps',None)!=epsilon or getattr(norm,'with_scale',None)is not True:raise ValueError('Gemma post-writer normalization geometry differs')
            if _dump(_body(type(norm)._norm))!=norm_expected or _dump(_body(type(norm).forward))!=forward_expected:raise ValueError('Gemma RMS normalization semantics differ')
            wanted=ast.dump(_parsed('hidden_states = self.'+field+'(hidden_states)')[0],include_attributes=False)
            if dumps.count(wanted)!=1:raise ValueError('Gemma writer normalization is not unique')
            i=dumps.index(wanted)
            previous=statements[i-1]if i else None
            if not isinstance(previous,ast.Assign)or not isinstance(previous.value,ast.Call)or not isinstance(previous.value.func,ast.Attribute)or not isinstance(previous.value.func.value,ast.Name)or previous.value.func.value.id!='self'or previous.value.func.attr!=producer or i+1>=len(dumps)or dumps[i+1]!=add:raise ValueError('Gemma writer/residual dataflow differs')
        tail=_parsed('hidden_states *= self.layer_scalar\nreturn hidden_states')
        if dumps[-2:]!=[ast.dump(x,include_attributes=False)for x in tail]or layer.layer_scalar.numel()!=1:raise ValueError('Gemma layer-scalar boundary differs')
        hashes.add(hashlib.sha256(_dump(statements).encode()).hexdigest())
    if len(hashes)!=1:raise ValueError('Gemma decoder-layer implementations differ')
    return {'adapter':'gemma4-post-writer-rmsnorm-v1','normalization_epsilon':epsilon,'decoder_forward_ast_sha256':next(iter(hashes)),'norm_ast_sha256':hashlib.sha256((norm_expected+forward_expected).encode()).hexdigest(),'layers':len(layers),'model_calls':0}
