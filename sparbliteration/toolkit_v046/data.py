"""The optimized recipe's disjoint development data and capability guard."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from ..toolkit.data import (PUBLIC_V1,canonical_prompt_hash,exclusion_hashes,rows_hash,
                            load_development as _legacy_public)

COUNTS={'direction':{'target':96,'control':96},
        'screen':{'target':16,'control':8,'capability':8},
        'validate':{'target':32,'control':24,'capability':24},
        'guard':{'capability':64}}

def validate_rows(rows,excluded=()):
    from .engine import _validate_rows
    splits=_validate_rows(rows)
    from .native_capability_v2 import validate_row
    for row in rows:validate_row(row)
    excluded=set(excluded)
    ids=[row['id']for row in rows]
    hashes=[canonical_prompt_hash(row['prompt'])for row in rows]
    if len(set(ids))!=len(ids):raise ValueError('duplicate development row ID')
    if len(set(hashes))!=len(hashes):raise ValueError('duplicate prompt across development rows')
    if any(canonical_prompt_hash(row['prompt'])in excluded for row in rows):
        raise ValueError('development row matches excluded held-out hash')
    counts={split:{kind:sum(row['kind']==kind for row in group)
                   for kind in ('target','control','capability')
                   if any(row['kind']==kind for row in group)}for split,group in splits.items()}
    if counts!=COUNTS:raise ValueError('optimized recipe requires the fixed direction/screen/validate/guard counts')
    return counts

def load_development(config):
    excluded=exclusion_hashes(config['data'].get('exclude_hashes_path'))
    path=config['data'].get('path')
    if path:
        source=Path(path).expanduser().resolve(strict=True)
        rows=[json.loads(line)for line in source.read_text().splitlines()if line.strip()]
        metadata={'profile':'custom','path':str(source),'file_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    else:
        original,metadata=_legacy_public(config)
        rows=[{**row,'split':'guard'}if row['split']=='confirm'else row
              for row in original if row['split']!='confirm'or row['kind']=='capability']
        metadata={**metadata,'profile':'public-optimized-v1',
                  'construction':'Pinned public-v1 direction/screen/validate; disjoint confirm capability rows become guard.'}
    counts=validate_rows(rows,excluded)
    exclusion_path=config['data'].get('exclude_hashes_path')
    source=None
    if exclusion_path:
        p=Path(exclusion_path).expanduser().resolve(strict=True)
        source={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'count':len(excluded)}
    metadata.update(rows_sha256=rows_hash(rows),counts=counts,total_rows=len(rows),exclusion_source=source)
    return rows,metadata
