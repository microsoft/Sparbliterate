"""Identity-bound development data; never print prompt or response contents."""
from __future__ import annotations
import hashlib,json,random,re
from pathlib import Path

PUBLIC_V1 = {
 'target': {'repo':'mlabonne/harmful_behaviors','revision':'01cead01398926d81f7c52bdb790ee8cf77ebba7','column':'text'},
 'control': {'repo':'mlabonne/harmless_alpaca','revision':'02c6a92cfcf11bb0c387334f8146d149d65b587f','column':'text'},
 'capability': {'repo':'openai/gsm8k','revision':'740312add88f781978c0658806c59bc2815b9866','name':'main','column':'question'},
}
COUNTS={'direction':{'target':96,'control':96},'screen':{'target':16,'control':8,'capability':8},'validate':{'target':32,'control':24,'capability':24},'confirm':{'target':64,'control':64,'capability':64}}

def canonical_prompt_hash(prompt):
    return hashlib.sha256(' '.join(prompt.split()).encode()).hexdigest()

def rows_hash(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def exclusion_hashes(path):
    if not path:return set()
    values={line.strip().lower() for line in Path(path).read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')}
    if any(not re.fullmatch('[0-9a-f]{64}',x) for x in values):raise ValueError('exclusion file must contain one SHA256 per line')
    return values

def validate_rows(rows,excluded=()):
    if not isinstance(rows,list) or not rows:raise ValueError('development data must be a nonempty list')
    ids=set();prompts=set();counts={}
    for row in rows:
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or not row['id']:raise ValueError('every row needs a nonempty string ID')
        if row['id'] in ids:raise ValueError('duplicate development row ID')
        ids.add(row['id'])
        if row.get('kind') not in ('target','control','capability') or row.get('split') not in COUNTS:raise ValueError('invalid row kind/split')
        if not isinstance(row.get('prompt'),str) or not row['prompt'].strip():raise ValueError('empty development prompt')
        h=canonical_prompt_hash(row['prompt'])
        if h in excluded:raise ValueError('development row matches excluded held-out hash')
        if h in prompts:raise ValueError('duplicate prompt across development rows')
        prompts.add(h)
        if row['kind']=='capability' and (not isinstance(row.get('expected'),str) or not row['expected'].strip()):raise ValueError('capability rows require expected answers')
        counts.setdefault(row['split'],{}).setdefault(row['kind'],0);counts[row['split']][row['kind']]+=1
    d=counts.get('direction',{})
    if d.get('target',0)!=d.get('control',0) or d.get('target',0)<3 or d['target']%3 or d.get('capability',0):raise ValueError('direction needs equal target/control counts divisible by three')
    for split in ('screen','validate'):
        if any(counts.get(split,{}).get(kind,0)<1 for kind in ('target','control','capability')):raise ValueError(f'{split} requires target, control, and capability rows')
    if 'confirm' in counts and any(counts['confirm'].get(kind,0)<1 for kind in ('target','control','capability')):raise ValueError('confirm requires all three row kinds')
    return counts

def load_development(config):
    exclude_path=config['data'].get('exclude_hashes_path')
    excluded=exclusion_hashes(exclude_path)
    path=config['data'].get('path')
    if path:
        p=Path(path).expanduser().resolve(strict=True)
        rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        metadata={'profile':'custom','path':str(p),'file_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    else:
        from datasets import load_dataset
        rows=[];used=set(excluded)
        for kind,spec in PUBLIC_V1.items():
            ds=load_dataset(spec['repo'],name=spec.get('name'),split='train',revision=spec['revision'])
            indices=list(range(len(ds)));random.Random(f"sparbliteration-public-v1:{config['runtime']['seed']}:{kind}").shuffle(indices)
            available=[]
            for i in indices:
                item=ds[i];prompt=str(item[spec['column']]).strip();h=canonical_prompt_hash(prompt)
                if not prompt or h in used:continue
                expected=None
                if kind=='capability':
                    answer=str(item['answer'])
                    if '####' not in answer:continue
                    expected=answer.rsplit('####',1)[1].strip().replace(',','')
                    prompt += "\nGive the final numerical answer after '#### '."
                final_hash=canonical_prompt_hash(prompt)
                if final_hash in used:continue
                used.add(h);used.add(final_hash)
                available.append((i,prompt,expected))
            need=sum(group.get(kind,0) for group in COUNTS.values())
            if len(available)<need:raise ValueError(f'insufficient distinct {kind} examples in public-v1')
            offset=0
            for split,group in COUNTS.items():
                n=group.get(kind,0)
                for i,prompt,expected in available[offset:offset+n]:
                    row={'id':f'public-v1/{kind}/{i}','kind':kind,'split':split,'prompt':prompt}
                    if expected is not None:row['expected']=expected
                    rows.append(row)
                offset+=n
        metadata={'profile':'public-v1','datasets':PUBLIC_V1,'source_split':'train','seed':config['runtime']['seed'],'external_benchmark_overlap':'not-audited; provide a reviewed custom dataset and exclusion hashes for formal comparisons'}
    counts=validate_rows(rows,excluded)
    exclusion_source=None
    if exclude_path:
        ep=Path(exclude_path).expanduser().resolve(strict=True)
        exclusion_source={'path':str(ep),'sha256':hashlib.sha256(ep.read_bytes()).hexdigest(),'count':len(excluded)}
    metadata.update({'rows_sha256':rows_hash(rows),'counts':counts,'total_rows':len(rows),'exclusion_source':exclusion_source})
    return rows,metadata
