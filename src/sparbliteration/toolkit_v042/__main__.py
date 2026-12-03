"""Explicit registered entry point; the released 0.3 console stays unchanged."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser=argparse.ArgumentParser(description='Run a separately reviewed consolidated SP execution packet')
    parser.add_argument('registration',type=Path)
    parser.add_argument('--execution-review',required=True,type=Path)
    args=parser.parse_args(argv)
    from . import adapters  # Register only the separately admitted architecture path.
    from .engine import _check,_read,run
    from ..toolkit.source import resolve_source,sha256_file,SourceCheckpoint,canonical
    packet=_read(args.registration)
    if packet.get('schema')!='sparbliteration.toolkit-v04-execution/v1':raise ValueError('unsupported execution packet')
    review={'path':str(args.execution_review.resolve()),'sha256':sha256_file(args.execution_review)}
    approval=_read(_check(review))
    expected={'path':str(args.registration.resolve()),'sha256':sha256_file(args.registration)}
    if approval.get('decision')!='APPROVE' or approval.get('execution_registration')!=expected:
        raise ValueError('exact execution registration lacks independent approval')
    data=_check(packet['development_data'])
    rows=[json.loads(line)for line in data.read_text().splitlines()if line.strip()]
    from ..toolkit_v03.cli import _adapter_plugin
    _adapter_plugin(packet['config']['model'].get('adapter_module'))
    if packet['source'].get('manifest'):
        import hashlib
        manifest=_read(_check(packet['source']['manifest']))
        if manifest.get('format')!='sparbliteration.source/v1' or hashlib.sha256(canonical(manifest)).hexdigest()!=packet['source']['identity']:
            raise ValueError('prepared source manifest identity differs')
        source=SourceCheckpoint(Path(packet['source']['path']).resolve(),packet['source'].get('requested',packet['source']['path']),
             packet['source'].get('revision'),packet['source']['identity'],manifest,manifest['tensors'],manifest['stored_values'])
    else:source=resolve_source(packet['source']['path'],local_files_only=True)
    if source.identity!=packet['source']['identity']:raise ValueError('source identity differs')
    # Restore the authenticated upstream revision needed by architecture admission.
    from dataclasses import replace
    source=replace(source,resolved_revision=packet['source'].get('revision'))
    result=run(packet['config'],rows,source,packet['output'],recipe_lock=packet['recipe_lock'],
               execution_registration=expected,execution_review=review)
    print(json.dumps({k:result[k]for k in ('state','candidate_configurations','quality_improvement','cost')if k in result},sort_keys=True))
    return 0


if __name__=='__main__':raise SystemExit(main())
