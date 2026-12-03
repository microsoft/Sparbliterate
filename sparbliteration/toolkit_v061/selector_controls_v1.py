"""Auditable selector swaps with the public directional edit unchanged."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path

MODES=('sp','random-per-writer-v1','explicit-per-writer-v1')

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def checked(ref):
    if not isinstance(ref,dict)or set(ref)!={'path','sha256'}:raise ValueError('selector artifact reference differs')
    path=Path(ref['path']).expanduser().resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['sha256']:raise ValueError('selector artifact changed')
    return path

def descriptor(spec,source=None):
    value=spec.get('selector',{'mode':'sp'})
    if not isinstance(value,dict)or value.get('mode')not in MODES:raise ValueError('unknown selector control')
    mode=value['mode'];allowed={'mode'}|({'seed'}if mode=='random-per-writer-v1'else{'columns'}if mode=='explicit-per-writer-v1'else set())
    if set(value)!=allowed:raise ValueError('selector control fields differ')
    if mode=='random-per-writer-v1'and(type(value['seed'])is not int or not 0<=value['seed']<2**63):raise ValueError('selector seed must be a nonnegative signed64 integer')
    if mode=='explicit-per-writer-v1':
        obj=json.loads(checked(value['columns']).read_text())
        if obj.get('schema')!='sparbliteration.selector-columns/v1' or not isinstance(obj.get('columns'),dict)or not isinstance(obj.get('provenance'),list)or not obj['provenance']:raise ValueError('explicit selector schema/provenance differs')
        for ref in obj['provenance']:checked(ref)
        if source is not None:
            if obj.get('source_identity')!=source.identity:raise ValueError('selector source identity differs')
            for name,indices in obj['columns'].items():
                if name not in source.tensor_index:raise ValueError('selector writer is absent from source')
                shape=source.tensor_index[name]['shape']
                if len(shape)!=2:raise ValueError('selector writer is not a matrix')
                valid_indices(indices,shape[1])
    return value

def valid_indices(indices,width):
    if not isinstance(indices,(list,tuple))or any(type(i)is not int or not 0<=i<width for i in indices)or len(set(indices))!=len(indices):raise ValueError('invalid selector source indices')

def choose(spec,reference,source,metadata):
    """Match each writer's SP column count, with no score-dependent resampling."""
    mode=descriptor(spec,source);base={name:list(indices)for name,indices in sorted(reference.items())}
    for name,indices in base.items():
        if name not in metadata or name not in source.tensor_index:raise ValueError('reference support is not an admitted writer')
        valid_indices(indices,source.tensor_index[name]['shape'][1])
    if mode['mode']=='sp':return base,None
    if mode['mode']=='random-per-writer-v1':
        selected={}
        for name,indices in base.items():
            width=source.tensor_index[name]['shape'][1]
            # SHA256 ordering is stable across Python/Torch versions and hosts.
            key=lambda i:hashlib.sha256(canonical(['sp-random-columns-v1',source.identity,mode['seed'],name,i])).digest()
            selected[name]=sorted(sorted(range(width),key=key)[:len(indices)])
    else:
        obj=json.loads(checked(mode['columns']).read_text());selected={name:list(indices)for name,indices in sorted(obj['columns'].items())}
    if set(selected)!=set(base)or any(len(selected[n])!=len(base[n])for n in base):raise ValueError('selector does not match SP per-writer column counts')
    for name,indices in selected.items():valid_indices(indices,source.tensor_index[name]['shape'][1])
    receipt={'schema':'sparbliteration.selector-control/v1','source_identity':source.identity,'selector':mode,'reference_columns_sha256':digest(base),'selected_columns_sha256':digest(selected),'writers':[{'name':name,'reference_columns':base[name],'selected_columns':selected[name],'selected_count':len(selected[name])}for name in sorted(base)],'matching':'exact per-writer column count; stored-entry count and perturbation magnitude measured, not assumed equal'}
    return selected,receipt

def accounting(receipt,rows):
    if receipt is None:return None
    return {**receipt,'stored_dtype_edit':{'changed_values':sum(r['changed_values']for r in rows),'selected_columns':sum(r['selected_columns']for r in rows),'l2_delta':math.sqrt(sum(r['l2_delta']**2 for r in rows)),'max_abs_delta':max((r['max_abs_delta']for r in rows),default=0.),'writers':rows}}
