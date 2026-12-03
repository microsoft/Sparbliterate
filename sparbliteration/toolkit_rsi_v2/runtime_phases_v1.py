"""Source-bound dispatch by physical target-call kind, without tensor edits."""
from __future__ import annotations
from . import runtime_numerics_v1 as n

ATTRS=('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule','norm')
KINDS={'activation-capture':'capture','control-logp':'control_logp','generation':'generation','startup-calibration':'generation','startup-memory':'generation'}

def _get(layer):return {key:getattr(layer,key)for key in ATTRS}
def _put(layer,attrs):
    for key,value in attrs.items():setattr(layer,key,value)
def _same_state(before,after):
    return before.keys()==after.keys()and all(before[key]is after[key]for key in before)
def _dispatch_record(layers,values):
    return {name:{'class':n._callable(type(layer)),'norm_class':n._callable(type(values[name]['norm'])),**{key:n._callable(values[name][key])for key in ATTRS if key!='norm'}}for name,layer in layers.items()}
def _reference(layer,module):
    if layer.activation!='silu':raise ValueError('reference gated norm requires SiLU')
    norm=module.Qwen3_5RMSNormGated(layer.head_v_dim,eps=layer.layer_norm_epsilon)
    if set(norm.state_dict())!={'weight'}or set(layer.norm.state_dict())!={'weight'}:raise ValueError('reference norm state schema differs')
    norm.weight=layer.norm.weight;norm.train(layer.norm.training)
    return {'causal_conv1d_fn':None,'causal_conv1d_update':module.torch_causal_conv1d_update,'chunk_gated_delta_rule':module.torch_chunk_gated_delta_rule,'recurrent_gated_delta_rule':module.torch_recurrent_gated_delta_rule,'norm':norm}

def prepare(runtime):
    """Freeze both dispatch object sets after complete source-view admission."""
    if hasattr(runtime,'_numerical_phase_dispatch'):raise ValueError('numerical phases already prepared')
    audit=getattr(runtime,'numerical_runtime',None)
    if not isinstance(audit,dict):raise ValueError('numerical runtime was not admitted')
    if not audit['active']:return None
    policy=audit['policy'];layers,module=n._layers(runtime.model,policy)
    initial=policy['settings']['linear_attention_implementation']
    current={name:_get(layer)for name,layer in layers.items()}
    saved=runtime._numerical_runtime_saved[1]
    original={id(layer):attrs for layer,attrs in saved}
    if initial=='qwen3.5-torch-reference-v1'and set(original)!={id(layer)for layer in layers.values()}:raise ValueError('original installed dispatch was not fully preserved')
    if initial=='installed'and original:raise ValueError('unexpected saved dispatch for installed initial mode')
    installed={name:original.get(id(layer),current[name])for name,layer in layers.items()}
    if initial=='qwen3.5-torch-reference-v1':reference=current
    elif 'qwen3.5-torch-reference-v1'in policy['phase_implementations'].values():reference={name:_reference(layer,module)for name,layer in layers.items()}
    else:reference=None
    choices={'installed':installed}
    if reference is not None:choices['qwen3.5-torch-reference-v1']=reference
    if not set(policy['phase_implementations'].values())<=set(choices):raise ValueError('requested phase dispatch unavailable')
    records={name:_dispatch_record(layers,value)for name,value in choices.items()}
    if records[initial]!=audit['dispatch_after']or records['installed']!=audit['dispatch_before']:raise ValueError('initial phase dispatch differs from source-view admission')
    runtime._numerical_phase_dispatch={'layers':layers,'choices':choices,'current':initial,'initial':initial,'policy':policy,'digests':{name:n._digest(value)for name,value in records.items()}}
    audit['physical_phase_dispatch']={'effective':policy['phase_implementations'],'available':records,'policy_sha256':n._digest(policy)}
    return audit['physical_phase_dispatch']

def _select(runtime,implementation):
    state=runtime._numerical_phase_dispatch;layers=state['layers'];current=state['choices'][state['current']]
    for name,layer in layers.items():
        if any(getattr(layer,key)is not current[name][key]for key in ATTRS):raise ValueError('active numerical dispatch changed outside the registered phase policy')
    if implementation not in state['choices']:raise ValueError('unadmitted numerical dispatch')
    if implementation!=state['current']:
        before=runtime.model.state_dict(keep_vars=True);target=state['choices'][implementation]
        try:
            for name,layer in layers.items():_put(layer,target[name])
            if not _same_state(before,runtime.model.state_dict(keep_vars=True)):raise ValueError('numerical phase transition changed active tensor identities')
        except BaseException:
            for name,layer in layers.items():_put(layer,current[name])
            if not _same_state(before,runtime.model.state_dict(keep_vars=True)):raise RuntimeError('failed numerical phase transition could not restore active tensor identities')
            raise
        state['current']=implementation
    return state

def select(runtime,phase):
    if phase not in n.PHASES:raise ValueError('unknown numerical target phase')
    if not getattr(runtime,'numerical_runtime',{}).get('active',False):return None
    if not hasattr(runtime,'_numerical_phase_dispatch'):raise ValueError('active numerical phases were not prepared')
    policy=runtime._numerical_phase_dispatch['policy'];implementation=policy['phase_implementations'][phase];state=_select(runtime,implementation)
    return {'schema':'sparbliteration.numerical-call/v1','phase':phase,'implementation':implementation,'policy_sha256':n._digest(policy),'dispatch_sha256':state['digests'][implementation]}

def for_call(runtime,kind):
    if kind=='judge':return None
    if kind not in KINDS:raise ValueError('unknown physical target-call kind')
    return select(runtime,KINDS[kind])

def reset(runtime):
    state=getattr(runtime,'_numerical_phase_dispatch',None)
    if state is None:return
    _select(runtime,state['initial']);del runtime._numerical_phase_dispatch
