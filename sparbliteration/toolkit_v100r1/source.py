"""Source resolution through the isolated public1.0.0 architecture registry."""
import hashlib,re
from pathlib import Path
from ..toolkit.source import (SourceCheckpoint,canonical,source_manifest,sha256_file,
    tensor_sha256,changed_stored_values)
from ..toolkit.source import export_checkpoint as _export_checkpoint

def effective_local_files_only(value):
    from huggingface_hub.constants import HF_HUB_OFFLINE
    return bool(value or HF_HUB_OFFLINE)

def resolve_source(model,revision=None,*,local_files_only=False,cache_dir=None):
    local_files_only=effective_local_files_only(local_files_only)
    from .adapters import inspect_source
    inspection=inspect_source(model,revision,local_files_only=local_files_only,cache_dir=cache_dir)
    requested=str(model);path=Path(requested).expanduser()
    if path.exists():
        root=path.resolve(strict=True)
        resolved_revision=root.name if root.parent.name=='snapshots'and re.fullmatch(r'[0-9a-f]{40,64}',root.name)else revision
    else:
        from huggingface_hub import snapshot_download
        root=Path(snapshot_download(repo_id=requested,revision=inspection['resolved_revision']or revision,
            local_files_only=local_files_only,cache_dir=str(cache_dir)if cache_dir else None,
            ignore_patterns=['*.bin','*.pt','*.pth','*.gguf','*.onnx','*.h5','*.msgpack','*.tflite','*.ot'])).resolve(strict=True)
        resolved_revision=root.name if re.fullmatch(r'[0-9a-f]{40,64}',root.name)else revision
        if not resolved_revision:raise ValueError('could not resolve an immutable repository revision')
    manifest=source_manifest(root);identity=hashlib.sha256(canonical(manifest)).hexdigest()
    return SourceCheckpoint(root,requested,resolved_revision,identity,manifest,manifest['tensors'],manifest['stored_values'])

def export_checkpoint(source,destination,replacements):
    if not isinstance(source,SourceCheckpoint):source=resolve_source(source,local_files_only=True)
    return _export_checkpoint(source,destination,replacements)
