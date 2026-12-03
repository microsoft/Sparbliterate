"""Authenticated experiment-specific bridges to frozen numerical evaluators."""
from __future__ import annotations
import importlib.util
from pathlib import Path
from ..toolkit.source import sha256_file


def load(ref, *, kind='evaluator'):
    if ref is None:return None
    path=Path(ref['path']).resolve()
    if sha256_file(path)!=ref['sha256']:raise ValueError('evaluator adapter source differs')
    science=ref['scientific_registration']
    if sha256_file(science['path'])!=science['sha256']:raise ValueError('evaluator scientific registration differs')
    spec=importlib.util.spec_from_file_location('_sp_v04_evaluator_'+ref['sha256'],path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    required=('bind',)if kind=='evaluator'else('load_runtime','make_scorer')
    if any(not callable(getattr(module,name,None))for name in required):raise ValueError(kind+' adapter lacks required entrypoints')
    configure=getattr(module,'configure',None)
    if configure is not None:
        if not callable(configure):raise ValueError('adapter configure is not callable')
        configure(ref)
    return module
