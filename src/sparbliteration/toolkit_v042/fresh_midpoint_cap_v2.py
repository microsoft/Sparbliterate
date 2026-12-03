"""Score-independent CPU support audit for two source-relative parents.

This admits no search or model execution. A separately reviewed method must
authorize using the resulting cap before constructing its one fixed midpoint.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _check(ref):
    path = Path(ref['path'])
    if _sha(path) != ref['sha256']:
        raise ValueError('midpoint parent artifact differs')
    return path


def _parent(ref, source_identity):
    from safetensors.torch import load_file
    value = json.loads(_check(ref).read_text())
    if (value.get('format') != 'sparbliteration.toolkit.columns/v1'
            or value.get('source_identity') != source_identity
            or value.get('candidate_id') != _digest(value.get('content'))
            or value['content'].get('source_identity') != source_identity):
        raise ValueError('midpoint parent identity differs')
    entries = value['entries']
    if (not isinstance(entries, list) or not entries
            or any(not isinstance(x, dict) or type(x.get('changed_values')) is not int
                   or x['changed_values'] <= 0 for x in entries)
            or type(value.get('changed_weights')) is not int or value['changed_weights'] <= 0
            or type(value.get('changed_tensors')) is not int or value['changed_tensors'] != len(entries)
            or len({x['name'] for x in entries}) != len(entries)):
        raise ValueError('empty or repeated parent tensor')
    content = {'source_identity': source_identity, 'tensors': [
        {k: v for k, v in x.items() if k not in ('indices_key', 'values_key')}
        for x in entries]}
    if content != value['content']:
        raise ValueError('midpoint parent content differs')
    tensors = load_file(str(_check(value['payload'])), device='cpu')
    expected_keys = [x[k] for x in entries for k in ('indices_key', 'values_key')]
    if len(expected_keys) != len(set(expected_keys)) or set(tensors) != set(expected_keys):
        raise ValueError('midpoint parent payload keys differ')
    if sum(x['changed_values'] for x in entries) != value['changed_weights']:
        raise ValueError('midpoint parent changed-value total differs')
    return value, {x['name']: x for x in entries}, tensors


def derive(source, boundary_manifest, normalized_manifest):
    """Authenticate both sparse parents and derive their exact union cap."""
    import torch
    from . import adapters as _registered_adapters  # Register admitted source layouts.
    from ..toolkit.adapters import source_writer_schema
    from ..toolkit.source import changed_stored_values, tensor_sha256

    writer_schema = source_writer_schema(source)
    left, lm, lp = _parent(boundary_manifest, source.identity)
    right, rm, rp = _parent(normalized_manifest, source.identity)
    if left['candidate_id'] == right['candidate_id']:
        raise ValueError('midpoint parents are identical')

    def parent_columns(stored, entry, payload):
        if entry is None:
            return torch.empty(0, dtype=torch.int64), stored[:, :0].clone()
        indices, values = payload[entry['indices_key']], payload[entry['values_key']]
        if (stored.device.type != 'cpu' or stored.ndim != 2 or not stored.is_floating_point()
                or indices.device.type != 'cpu' or indices.dtype != torch.int64 or indices.ndim != 1
                or values.device.type != 'cpu' or values.dtype != stored.dtype
                or list(stored.shape) != entry['shape'] or str(stored.dtype) != entry['dtype']
                or tuple(values.shape) != (stored.shape[0], len(indices))
                or not len(indices) or len(indices) != len(set(indices.tolist()))
                or (len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= stored.shape[1]))
                or not bool(torch.isfinite(values).all())):
            raise ValueError('midpoint parent columns have invalid shape, dtype or indices')
        if tensor_sha256(stored) != entry['sha_before']:
            raise ValueError('midpoint parent source tensor differs')
        after = stored.clone()
        after[:, indices] = values
        if (tensor_sha256(after) != entry['sha_after']
                or changed_stored_values(stored, after) != entry['changed_values']):
            raise ValueError('midpoint parent dense content differs')
        return indices, values

    def same_bits(a, b):
        def bits(t):
            return t.contiguous().view(torch.uint8).reshape(*t.shape, t.element_size())
        return (bits(a) == bits(b)).all(-1)

    census = []
    for name in sorted(set(lm) | set(rm)):
        if name not in writer_schema:
            raise ValueError('parent names a tensor outside the admitted source writer layout')
        stored = source.tensor(name)
        li, lv = parent_columns(stored, lm.get(name), lp)
        ri, rv = parent_columns(stored, rm.get(name), rp)
        union = sorted(set(li.tolist()) | set(ri.tolist()))
        indices = torch.tensor(union, dtype=torch.int64)
        original = stored.index_select(1, indices).contiguous()
        a, b = original.clone(), original.clone()
        positions = {col: i for i, col in enumerate(union)}
        if len(li):
            a[:, [positions[int(col)] for col in li]] = lv
        if len(ri):
            b[:, [positions[int(col)] for col in ri]] = rv
        changed = int((~same_bits(a, original) | ~same_bits(b, original)).sum().item())
        census.append({'name': name, 'union_columns': len(union),
                       'union_changed_positions': changed,
                       'boundary_changed_values': lm.get(name, {}).get('changed_values', 0),
                       'normalized_changed_values': rm.get(name, {}).get('changed_values', 0)})
    names = sorted(source.tensor_index)
    cap = {'columns': sum(x['union_columns'] for x in census),
           'changed_values': sum(x['union_changed_positions'] for x in census)}
    if cap['columns'] <= 0 or cap['changed_values'] <= 0:
        raise ValueError('midpoint parents have no changed source support')
    return {'schema': 'sparbliteration.fresh-midpoint-cap/v1',
            'source_identity': source.identity,
            'source_stored_names': {'count': len(names), 'sha256': _digest(names)},
            'source_writer_schema_sha256': _digest(writer_schema),
            'boundary': {'manifest': boundary_manifest, 'candidate_id': left['candidate_id']},
            'normalized': {'manifest': normalized_manifest, 'candidate_id': right['candidate_id']},
            'cap': cap, 'tensor_census': census,
            'support_rule': 'exact parent column union and union of bitwise changed stored positions',
            'model_calls': 0, 'execution_authority': False}
