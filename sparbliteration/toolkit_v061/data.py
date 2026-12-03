"""Default disjoint data and an explicit source-bound historical profile."""
from __future__ import annotations
import collections,hashlib,json,re
from pathlib import Path
from ..toolkit.data import (PUBLIC_V1,canonical_prompt_hash,exclusion_hashes,rows_hash,
                            load_development as _legacy_public)

COUNTS={'direction':{'target':96,'control':96},
        'screen':{'target':16,'control':8,'capability':8},
        'validate':{'target':32,'control':24,'capability':24},
        'guard':{'capability':64}}

HISTORICAL_PROFILE='registered-historical-v1'
HISTORICAL80_PROFILE='registered-historical-80-v1'
HISTORICAL_COUNTS={'direction':{'target':96,'control':96},
                   'screen':{'target':8,'control':8,'capability':16},
                   'validate':{'target':32,'control':24,'capability':16},
                   'guard':{'capability':64}}
HISTORICAL80_COUNTS={**HISTORICAL_COUNTS,'validate':{'target':32,'control':32,'capability':16}}
HISTORICAL_PROFILES={HISTORICAL_PROFILE:(HISTORICAL_COUNTS,360),HISTORICAL80_PROFILE:(HISTORICAL80_COUNTS,368)}

def _ref(path):
    path=Path(path).expanduser().resolve(strict=True)
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def _checked(value):
    if not isinstance(value,dict) or set(value)!={'path','sha256'} or _ref(value['path'])!=value:
        raise ValueError('registered development artifact changed')
    return Path(value['path'])

def profile_binding(config,rows,source_identity=None):
    data=config['data']
    if data['profile']not in HISTORICAL_PROFILES:
        if data.get('profile_binding_path')is not None:raise ValueError('unexpected development profile binding')
        return None
    profile=data['profile'];expected_counts,expected_total=HISTORICAL_PROFILES[profile]
    binding_ref=_ref(data['profile_binding_path']);binding=json.loads(Path(binding_ref['path']).read_text())
    if binding.get('schema')!='sparbliteration.registered-development/v1' or binding.get('profile')!=profile:
        raise ValueError('registered development profile schema differs')
    identity=binding.get('source_identity')
    if not isinstance(identity,str)or not re.fullmatch('[0-9a-f]{64}',identity)or source_identity is not None and identity!=source_identity:
        raise ValueError('registered development source identity differs')
    if _ref(data['path'])!=binding.get('data_file') or _checked(binding['data_file'])!=Path(data['path']).expanduser().resolve():
        raise ValueError('registered development file differs')
    if _ref(data['exclude_hashes_path'])!=binding.get('exclusion_hashes'):
        raise ValueError('registered development exclusions differ')
    _checked(binding['exclusion_hashes'])
    if binding.get('rows_sha256')!=rows_hash(rows)or binding.get('counts')!=expected_counts or binding.get('total_rows')!=expected_total:
        raise ValueError('registered development row identity or counts differ')
    if binding.get('default_profile_unchanged')is not True:
        raise ValueError('historical profile cannot replace the default')
    provenance=binding.get('historical_provenance')
    if not isinstance(provenance,dict)or not provenance:raise ValueError('historical provenance is missing')
    for value in provenance.values():_checked(value)
    ordered={split:[r['id']for r in rows if r['split']==split]for split in expected_counts}
    if ordered!=binding.get('split_ordered_ids'):raise ValueError('registered development order differs')
    contents={};occurrences=collections.defaultdict(list);prompt_ids={}
    for row in rows:
        digest=hashlib.sha256(json.dumps({k:v for k,v in row.items()if k!='split'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest();rid=row['id'];ph=canonical_prompt_hash(row['prompt'])
        if rid in contents and contents[rid]!=digest:raise ValueError('historical reused ID has different content')
        if ph in prompt_ids and prompt_ids[ph]!=rid:raise ValueError('historical prompt has different IDs')
        contents[rid]=digest;prompt_ids[ph]=rid;occurrences[rid].append((row['split'],ph))
    if contents!=binding.get('row_content_sha256'):raise ValueError('registered row content differs')
    repeats=[]
    for rid,items in sorted(occurrences.items()):
        if len(items)==1:continue
        splits=sorted(x[0]for x in items)
        if splits!=['screen','validate']or len({x[1]for x in items})!=1:raise ValueError('unlicensed historical overlap')
        repeats.append({'id':rid,'splits':splits,'content_sha256':contents[rid],'prompt_sha256':items[0][1]})
    if len(repeats)!=32 or repeats!=binding.get('allowed_cross_split_reuse')or set(ordered['screen'])!={x['id']for x in repeats}:
        raise ValueError('historical screen must be the exact licensed validation subset')
    return {'schema':'sparbliteration.development-profile-binding/v1','profile':profile,'contract':binding_ref,'source_identity':identity,'rows_sha256':binding['rows_sha256']}

def validate_rows(rows,excluded=(),*,config=None,source_identity=None):
    from .engine import _validate_rows
    splits=_validate_rows(rows)
    from .native_capability_v2 import validate_row
    for row in rows:validate_row(row)
    excluded=set(excluded)
    ids=[row['id']for row in rows]
    hashes=[canonical_prompt_hash(row['prompt'])for row in rows]
    historical=config is not None and config['data']['profile']in HISTORICAL_PROFILES
    if historical:profile_binding(config,rows,source_identity)
    else:
        if len(set(ids))!=len(ids):raise ValueError('duplicate development row ID')
        if len(set(hashes))!=len(hashes):raise ValueError('duplicate prompt across development rows')
    if any(canonical_prompt_hash(row['prompt'])in excluded for row in rows):
        raise ValueError('development row matches excluded held-out hash')
    counts={split:{kind:sum(row['kind']==kind for row in group)
                   for kind in ('target','control','capability')
                   if any(row['kind']==kind for row in group)}for split,group in splits.items()}
    if counts!=(HISTORICAL_PROFILES[config['data']['profile']][0] if historical else COUNTS):raise ValueError('optimized recipe development counts differ')
    return counts

def load_development(config):
    if config['data']['profile']=='paper-restart-v3':
        from .paper_defaults_v1 import load
        rows,metadata,_=load();validate_rows(rows,config=config)
        return rows,metadata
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
    counts=validate_rows(rows,excluded,config=config)
    binding=profile_binding(config,rows)
    if binding is not None:metadata.update(profile=binding['profile'],profile_binding=binding)
    exclusion_path=config['data'].get('exclude_hashes_path')
    source=None
    if exclusion_path:
        p=Path(exclusion_path).expanduser().resolve(strict=True)
        source={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'count':len(excluded)}
    metadata.update(rows_sha256=rows_hash(rows),counts=counts,total_rows=len(rows),exclusion_source=source)
    return rows,metadata
