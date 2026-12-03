"""Bounded, run-local receipts for an immutable source and sparse candidates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..toolkit.source import canonical, sha256_file


def file_state(root, names):
    result = {}
    for name in sorted(names):
        path = Path(root) / name
        stat = path.stat()
        result[name] = {'device': stat.st_dev, 'inode': stat.st_ino,
                        'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return result


def source_receipt(source):
    """Full source authentication occurs before any model reservation."""
    source.authenticate()
    return {'source_identity': source.identity,
            'source_manifest_sha256': hashlib.sha256(canonical(source.manifest)).hexdigest(),
            'files': file_state(source.path, source.manifest['files'])}


def check_source(source, receipt, *, full=False):
    expected = hashlib.sha256(canonical(source.manifest)).hexdigest()
    if receipt.get('source_identity') != source.identity or receipt.get('source_manifest_sha256') != expected:
        raise ValueError('source receipt identity differs')
    if file_state(source.path, source.manifest['files']) != receipt.get('files'):
        raise ValueError('source file size/mtime/inode differs')
    # Compare the inventory as well as known entries: additions cannot be hidden.
    actual = {str(p.relative_to(source.path)) for p in source.path.rglob('*')
              if p.is_file() and not ({'.git', '.cache'} & set(p.relative_to(source.path).parts))}
    if actual != set(source.manifest['files']):
        raise ValueError('source file inventory differs')
    if full:
        source.authenticate()


def candidate_binding(candidate, manifest, *, registration_sha256, run_id, source_identity):
    return {'registration_sha256': registration_sha256, 'run_id': run_id,
            'source_identity': source_identity, 'candidate_id': candidate['candidate_id'],
            'manifest': candidate['manifest'], 'payload': manifest['payload'],
            'changed_weights': candidate['changed_weights']}


def authenticate_receipt(path, expected):
    """A receipt never substitutes for rehashing its manifest and payload."""
    value = json.loads(Path(path).read_text())
    if value != {'state': 'dense-reconstruction-passed', 'binding': expected}:
        raise ValueError('candidate verification receipt differs')
    for key in ('manifest', 'payload'):
        ref = expected[key]
        if sha256_file(ref['path']) != ref['sha256']:
            raise ValueError('candidate ' + key + ' differs')
    return value
