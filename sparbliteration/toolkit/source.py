"""Immutable Hugging Face source snapshots and source-complete tensor export."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_DTYPES = {'F64': torch.float64, 'F32': torch.float32, 'F16': torch.float16,
           'BF16': torch.bfloat16, 'I64': torch.int64, 'I32': torch.int32,
           'I16': torch.int16, 'I8': torch.int8, 'U8': torch.uint8,
           'BOOL': torch.bool}
_CONTROL_FILES = {'MANIFEST.json', 'FROZEN'}


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def changed_stored_values(before: torch.Tensor, after: torch.Tensor) -> int:
    if before.shape != after.shape or before.dtype != after.dtype:
        raise ValueError('stored-value count requires identical tensor schemas')
    a = before.detach().cpu().contiguous().reshape(-1).view(torch.uint8).reshape(-1, before.element_size())
    b = after.detach().cpu().contiguous().reshape(-1).view(torch.uint8).reshape(-1, after.element_size())
    return sum(int(a[i:i+4_000_000].ne(b[i:i+4_000_000]).any(1).sum())
               for i in range(0, len(a), 4_000_000))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def _relative_file(name: str) -> Path:
    p = Path(name)
    if not name or p.is_absolute() or '..' in p.parts or p.as_posix() != name:
        raise ValueError('invalid relative checkpoint path: ' + repr(name))
    return p


def _files(root: Path) -> dict[str, dict[str, Any]]:
    answer = {}
    for p in sorted(root.rglob('*')):
        relative = p.relative_to(root)
        if '.git' in relative.parts or '.cache' in relative.parts:
            continue
        if p.is_symlink() and p.is_dir():
            raise ValueError('checkpoint contains a directory symlink: ' + str(relative))
        if not p.is_file():
            continue
        answer[relative.as_posix()] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
    return answer


def _tensor_inventory(root: Path) -> dict[str, dict[str, Any]]:
    index_path = root / 'model.safetensors.index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
        weight_map = index.get('weight_map')
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError('safetensors index has no weight_map')
        shard_names = sorted(set(weight_map.values()))
        for n in shard_names:
            if not isinstance(n, str) or _relative_file(n).suffix != '.safetensors':
                raise ValueError('invalid safetensors shard name')
    elif (root / 'model.safetensors').is_file():
        weight_map = None
        shard_names = ['model.safetensors']
    else:
        raise ValueError('source must have model.safetensors or model.safetensors.index.json; pickle and quantized formats are unsupported')
    # Preserve independently serialized auxiliary tensors (for example MTP)
    # even when a Transformers runtime does not instantiate them.
    primary_shards = set(shard_names)
    auxiliary = sorted(p.relative_to(root).as_posix() for p in root.rglob('*.safetensors')
                       if '.git' not in p.parts and '.cache' not in p.parts
                       and '.sparbliteration' not in p.parts
                       and p.relative_to(root).as_posix() not in primary_shards)
    shard_names += auxiliary
    tensors = {}
    for filename in shard_names:
        p = root / _relative_file(filename)
        if not p.is_file():
            raise ValueError('missing source shard: ' + filename)
        with safe_open(str(p), framework='pt', device='cpu') as f:
            for name in f.keys():
                if name in tensors:
                    raise ValueError('tensor appears in multiple source shards: ' + name)
                info = f.get_slice(name)
                dtype = info.get_dtype()
                if dtype not in _DTYPES:
                    raise ValueError('unsupported serialized dtype: ' + dtype)
                tensors[name] = {'file': filename, 'shape': list(info.get_shape()), 'dtype': str(_DTYPES[dtype]), 'safetensors_dtype': dtype}
    primary_tensors = {n: item for n, item in tensors.items() if item['file'] in primary_shards}
    if weight_map is not None and (set(primary_tensors) != set(weight_map) or any(primary_tensors[n]['file'] != weight_map[n] for n in primary_tensors)):
        raise ValueError('safetensors index does not exactly describe its shards')
    if not tensors:
        raise ValueError('empty source checkpoint')
    return tensors


def source_manifest(path: str | Path) -> dict[str, Any]:
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir() or not (root / 'config.json').is_file():
        raise ValueError('source must be a checkpoint directory with config.json')
    if (root / 'pytorch_model.bin').exists() or (root / 'pytorch_model.bin.index.json').exists():
        raise ValueError('source contains an alternate pickle weight format; use a safetensors-only snapshot')
    files = _files(root)
    tensors = _tensor_inventory(root)
    return {'format': 'sparbliteration.source/v1', 'files': files,
            'tensors': tensors, 'stored_values': sum(math.prod(x['shape']) for x in tensors.values())}


@dataclass(frozen=True)
class SourceCheckpoint:
    path: Path
    requested: str
    resolved_revision: str | None
    identity: str
    manifest: dict[str, Any]
    tensor_index: dict[str, dict[str, Any]]
    stored_values: int

    def tensor(self, name: str) -> torch.Tensor:
        item = self.tensor_index.get(name)
        if item is None:
            raise ValueError('unknown source tensor: ' + name)
        with safe_open(str(self.path / item['file']), framework='pt', device='cpu') as f:
            value = f.get_tensor(name)
        if list(value.shape) != item['shape'] or str(value.dtype) != item['dtype']:
            raise ValueError('source tensor schema changed: ' + name)
        return value

    def authenticate(self) -> None:
        if _files(self.path) != self.manifest['files']:
            raise ValueError('source file inventory changed')
        if _tensor_inventory(self.path) != self.tensor_index:
            raise ValueError('source tensor inventory changed')

    def export_checkpoint(self, destination: str | Path,
                          replacements: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        return export_checkpoint(self, destination, replacements)


def effective_local_files_only(value: bool) -> bool:
    from huggingface_hub.constants import HF_HUB_OFFLINE
    return bool(value or HF_HUB_OFFLINE)


def resolve_source(model: str | Path, revision: str | None = None, *,
                   local_files_only: bool = False, cache_dir: str | Path | None = None) -> SourceCheckpoint:
    local_files_only = effective_local_files_only(local_files_only)
    # Admit the lightweight config before downloading any model shards.
    from .adapters import inspect_source
    inspection = inspect_source(model, revision, local_files_only=local_files_only, cache_dir=cache_dir)
    requested = str(model)
    p = Path(requested).expanduser()
    if p.exists():
        root = p.resolve(strict=True)
        resolved_revision = (root.name if root.parent.name == 'snapshots' and
                             re.fullmatch(r'[0-9a-f]{40,64}', root.name) else revision)
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(repo_id=requested, revision=inspection['resolved_revision'] or revision,
                    local_files_only=local_files_only,
                    cache_dir=str(cache_dir) if cache_dir else None,
                    ignore_patterns=['*.bin', '*.pt', '*.pth', '*.gguf', '*.onnx', '*.h5', '*.msgpack', '*.tflite', '*.ot'])).resolve(strict=True)
        resolved_revision = root.name if re.fullmatch(r'[0-9a-f]{40,64}', root.name) else revision
        if not resolved_revision:
            raise ValueError('could not resolve an immutable repository revision')
    manifest = source_manifest(root)
    identity = hashlib.sha256(canonical(manifest)).hexdigest()
    return SourceCheckpoint(root, requested, resolved_revision, identity, manifest,
                            manifest['tensors'], manifest['stored_values'])


def _recognized_control_manifest(source: SourceCheckpoint) -> dict | None:
    p = source.path / 'MANIFEST.json'
    if not p.exists():
        if (source.path / 'FROZEN').exists():
            raise ValueError('FROZEN without a recognized MANIFEST.json cannot be exported safely')
        return None
    m = json.loads(p.read_text())
    if not isinstance(m, dict) or not m or any(not isinstance(v, dict) or set(v) != {'bytes', 'sha256'} for v in m.values()):
        raise ValueError('unsupported source MANIFEST.json schema; use the original Hugging Face snapshot')
    if any(name in _CONTROL_FILES for name in m):
        raise ValueError('recursive or self-referential source control manifest')
    for name, item in m.items():
        if name not in source.manifest['files'] or source.manifest['files'][name] != item:
            raise ValueError('source control manifest differs: ' + name)
    return m


def export_checkpoint(source: SourceCheckpoint | str | Path, destination: str | Path,
                      replacements: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Write a complete HF checkpoint and audit exact stored-value differences.

    Only shards containing replacement tensors are serialized again. Every
    other source file is copied byte-for-byte. All tensor names, shapes and
    storage dtypes remain unchanged, including tensors the runtime never loads.
    """
    if not isinstance(source, SourceCheckpoint):
        source = resolve_source(source, local_files_only=True)
    source.authenticate()
    destination = Path(destination).expanduser().absolute()
    resolved_destination = destination.resolve()
    if resolved_destination == source.path or resolved_destination.is_relative_to(source.path) or source.path.is_relative_to(resolved_destination):
        raise ValueError('export destination must be separate from its source')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('export destination already exists: ' + str(destination))
    control_manifest = _recognized_control_manifest(source)
    config = json.loads((source.path / 'config.json').read_text())
    text_config = config.get('text_config', config)
    if text_config.get('tie_word_embeddings', config.get('tie_word_embeddings', False)):
        embedding_names = [n for n in source.tensor_index if n.endswith('embed_tokens.weight')]
        head_names = [n for n in source.tensor_index if n.endswith('lm_head.weight')]
        if any(n in replacements for n in embedding_names + head_names) and embedding_names and head_names:
            if len(embedding_names) != 1 or len(head_names) != 1:
                raise ValueError('ambiguous tied embedding aliases need a dedicated exporter')
            left, right = embedding_names[0], head_names[0]
            a = replacements.get(left, source.tensor(left)); b = replacements.get(right, source.tensor(right))
            if a.shape != b.shape or a.dtype != b.dtype or tensor_sha256(a) != tensor_sha256(b):
                raise ValueError('replacement would separate tied embedding and lm_head aliases')
    normalized = {}
    entries = []
    for name, replacement in sorted(replacements.items()):
        if name not in source.tensor_index:
            raise ValueError('unknown replacement tensor: ' + name)
        before = source.tensor(name)
        after = replacement.detach().cpu().contiguous()
        if not after.is_floating_point() or after.shape != before.shape or after.dtype != before.dtype or not bool(torch.isfinite(after).all()):
            raise ValueError('replacement schema or values differ: ' + name)
        count = changed_stored_values(before, after)
        if count:
            # Safetensors requires independently stored serialized aliases.
            # Cloning the selected replacements also prevents a caller from
            # mutating a view while its export is being serialized.
            normalized[name] = after.clone()
            entries.append({'name': name, 'shape': list(after.shape), 'dtype': str(after.dtype),
                            'changed_values': count, 'sha_before': tensor_sha256(before), 'sha_after': tensor_sha256(after)})
    if not normalized:
        raise ValueError('export requires at least one changed stored value')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.' + destination.name + '.staging-', dir=destination.parent))
    started = time.time()
    changed_shards = {source.tensor_index[n]['file'] for n in normalized}
    try:
        for name, item in source.manifest['files'].items():
            if name in changed_shards or name == 'sparbliteration_export.json' or (control_manifest is not None and name in _CONTROL_FILES):
                continue
            target = temp / _relative_file(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source.path / name, target)
            if sha256_file(target) != item['sha256']:
                raise ValueError('copied source file differs: ' + name)
        for shard in sorted(changed_shards):
            if sha256_file(source.path / shard) != source.manifest['files'][shard]['sha256']:
                raise ValueError('source shard changed before serialization: ' + shard)
            with safe_open(str(source.path / shard), framework='pt', device='cpu') as f:
                tensors = {name: normalized[name] if name in normalized else f.get_tensor(name) for name in f.keys()}
                metadata = f.metadata()
            target = temp / shard
            target.parent.mkdir(parents=True, exist_ok=True)
            save_file(tensors, str(target), metadata=metadata)
            del tensors
            with safe_open(str(source.path / shard), framework='pt', device='cpu') as before_file, safe_open(str(target), framework='pt', device='cpu') as after_file:
                if set(before_file.keys()) != set(after_file.keys()):
                    raise ValueError('exported shard tensor names differ')
                for name in before_file.keys():
                    expected = normalized[name] if name in normalized else before_file.get_tensor(name)
                    actual = after_file.get_tensor(name)
                    if actual.shape != expected.shape or actual.dtype != expected.dtype or tensor_sha256(actual) != tensor_sha256(expected):
                        raise ValueError('exported tensor differs: ' + name)
            if sha256_file(source.path / shard) != source.manifest['files'][shard]['sha256']:
                raise ValueError('source shard changed during serialization: ' + shard)
        if _tensor_inventory(temp) != source.tensor_index:
            raise ValueError('exported serialized tensor schema differs from source')
        if control_manifest is not None or (source.path / 'sparbliteration_export.json').exists():
            provenance = temp / '.sparbliteration' / 'source_provenance'
            provenance.mkdir(parents=True, exist_ok=True)
            for n in _CONTROL_FILES | {'sparbliteration_export.json'}:
                if (source.path / n).exists():
                    target = provenance / (source.identity + '.' + n)
                    if target.exists():
                        if sha256_file(target) != sha256_file(source.path / n):
                            raise ValueError('source provenance archive collision')
                    else:
                        shutil.copy2(source.path / n, target)
        if control_manifest is not None:
            updated = {name: {'bytes': (temp/name).stat().st_size, 'sha256': sha256_file(temp/name)} for name in control_manifest}
            _write_json(temp / 'MANIFEST.json', updated)
            (temp / 'FROZEN').write_text('Sparbliteration source-preserving export; source identity ' + source.identity + '\n')
        output_files = _files(temp)
        audit = {'format': 'sparbliteration.export/v1', 'state': 'export-audit-passed',
                 'source_identity': source.identity, 'source_revision': source.resolved_revision,
                 'source': str(source.path), 'destination': str(resolved_destination),
                 'source_stored_values': source.stored_values, 'source_tensor_count': len(source.tensor_index),
                 'changed_values': sum(x['changed_values'] for x in entries),
                 'changed_tensors': len(entries), 'changes': entries, 'output_files': output_files,
                 'schema_preserved': True, 'unmodified_tensors_preserved': True,
                 'source_control_records_archived': control_manifest is not None,
                 'elapsed_seconds': time.time() - started}
        _write_json(temp / 'sparbliteration_export.json', audit)
        os.rename(temp, destination)
        return audit
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
