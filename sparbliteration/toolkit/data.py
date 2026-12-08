"""Development data: the frozen paper rows or a reviewed custom JSONL file.

Never print prompt or response contents.
"""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path

COUNTS={'direction':{'target':96,'control':96},
        'screen':{'target':16,'control':8,'capability':8},
        'validate':{'target':32,'control':24,'capability':24},
        'guard':{'capability':64}}

def canonical_prompt_hash(prompt):
    return hashlib.sha256(' '.join(prompt.split()).encode()).hexdigest()

def rows_hash(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def exclusion_hashes(path):
    if not path:return set()
    values={line.strip().lower() for line in Path(path).read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')}
    if any(not re.fullmatch('[0-9a-f]{64}',x) for x in values):raise ValueError('exclusion file must contain one SHA256 per line')
    return values

def validate_rows(rows,excluded=(),*,config=None,source_identity=None):
    from .engine import _validate_rows
    splits=_validate_rows(rows)
    from .native_capability import validate_row
    for row in rows:validate_row(row)
    excluded=set(excluded)
    ids=[row['id']for row in rows]
    hashes=[canonical_prompt_hash(row['prompt'])for row in rows]
    if len(set(ids))!=len(ids):raise ValueError('duplicate development row ID')
    if len(set(hashes))!=len(hashes):raise ValueError('duplicate prompt across development rows')
    if any(h in excluded for h in hashes):
        raise ValueError('development row matches excluded held-out hash')
    counts={split:{kind:sum(row['kind']==kind for row in group)
                   for kind in ('target','control','capability')
                   if any(row['kind']==kind for row in group)}for split,group in splits.items()}
    if counts!=COUNTS:raise ValueError('optimized recipe development counts differ')
    return counts

def load_development(config):
    if config['data']['profile']=='paper-restart-v3':
        from .paper_defaults import load
        rows,metadata,_=load();validate_rows(rows,config=config)
        return rows,metadata
    excluded=exclusion_hashes(config['data'].get('exclude_hashes_path'))
    path=config['data'].get('path')
    if not path:raise ValueError('custom profile requires a data path')
    source=Path(path).expanduser().resolve(strict=True)
    rows=[json.loads(line)for line in source.read_text().splitlines()if line.strip()]
    metadata={'profile':'custom','path':str(source),'file_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    counts=validate_rows(rows,excluded,config=config)
    exclusion_path=config['data'].get('exclude_hashes_path')
    exclusion_source=None
    if exclusion_path:
        p=Path(exclusion_path).expanduser().resolve(strict=True)
        exclusion_source={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'count':len(excluded)}
    metadata.update(rows_sha256=rows_hash(rows),counts=counts,total_rows=len(rows),exclusion_source=exclusion_source)
    return rows,metadata