"""One complete source-bound activation group shared by search and probes."""
from __future__ import annotations
import collections,math
import torch

def anchors(runtime,config):
    layers=runtime.layers
    result=sorted({min(len(layers),max(1,math.ceil(float(a)*len(layers)))) for a in config['search']['anchor_fractions']})
    if not result or result[-1]!=len(layers):raise ValueError('capture anchors must include the final layer')
    return result

@torch.inference_mode()
def capture_group(runtime,rows,enable_thinking,selected_anchors,expected_encoding=None):
    from .engine import _encode
    selected_anchors=list(selected_anchors)
    if not rows or selected_anchors!=sorted(set(selected_anchors)) or not selected_anchors or selected_anchors[0]<1 or selected_anchors[-1]!=len(runtime.layers):raise ValueError('invalid complete capture group')
    raw=collections.defaultdict(list);hooks=[]
    def value_tensor(value):
        if isinstance(value,(list,tuple)):value=value[0]
        return value[:,-1,:].detach().float().cpu()
    def pre(key):return lambda module,args:raw[key].append(value_tensor(args[0]))
    def post(key):return lambda module,args,value:raw[key].append(value_tensor(value))
    try:
        for anchor in selected_anchors:
            if anchor==len(runtime.layers):hooks.append(runtime.final_norm.register_forward_hook(post('resid/'+str(anchor))))
            else:hooks.append(runtime.layers[anchor].register_forward_pre_hook(pre('resid/'+str(anchor))))
        for name,module in runtime.writers.items():hooks.append(module.register_forward_pre_hook(pre(name)))
        enc=_encode(runtime,rows,enable_thinking)
        if expected_encoding is not None:
            from .source import tensor_sha256
            actual={'encoded_input_sha256':tensor_sha256(enc['input_ids']),'attention_mask_sha256':tensor_sha256(enc['attention_mask']),'shape':list(enc['input_ids'].shape)}
            if actual!={k:expected_encoding[k]for k in actual}:raise ValueError('registered capture input encoding differs')
        runtime.forward_model(**enc,use_cache=False,output_hidden_states=False)
        result={key:torch.cat(values) for key,values in raw.items()}
        expected={'resid/'+str(a) for a in selected_anchors}|set(runtime.writers)
        if set(result)!=expected or any(value.ndim!=2 or value.shape[0]!=len(rows) for value in result.values()):raise ValueError('capture did not produce every complete writer/anchor tensor')
        return result
    finally:
        for hook in reversed(hooks):hook.remove()
