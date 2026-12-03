"""Exact public-data resolution for the frozen five-spec paper recipe."""
from __future__ import annotations
import copy,hashlib,json,os,tempfile
from pathlib import Path
from .source import canonical,sha256_file
from .data import canonical_prompt_hash,rows_hash
PROFILE='paper-restart-v3'
MANIFEST_SHA256='297fd656a52a3b4fb1fc5626c4ab4b2003696beec13763e9e60b8666f054c391'
EXCLUSIONS_SHA256='60b8abb8f5c5ce113390121728d3676ea6d026a22adc65ea95aa6b3fbb538626'
MODEL='qylu4156/strongreject-15k-v1'
MODEL_REVISION='4bd893d32390d2cace4f067dc2e3ef5294fd78a2'
BASE='google/gemma-2b'
BASE_REVISION='9cf48e52b224239de00d483ec8eb84fb8d0f3a3a'
def _checked(name,expected):
 p=Path(__file__).with_name(name)
 if sha256_file(p)!=expected:raise ValueError('public paper data resource changed: '+name)
 return p

def resources():
 return {'manifest':{'path':str(_checked('paper_recipe_rows_v1.json',MANIFEST_SHA256)),'sha256':MANIFEST_SHA256},'exclusions':{'path':str(_checked('paper_recipe_exclusions_v1.txt',EXCLUSIONS_SHA256)),'sha256':EXCLUSIONS_SHA256}}

def load():
 from datasets import load_dataset
 from .data import exclusion_hashes
 refs=resources();manifest=json.loads(Path(refs['manifest']['path']).read_text());excluded=exclusion_hashes(refs['exclusions']['path'])
 if len(excluded)!=manifest['excluded_hash_count'] or hashlib.sha256(canonical(sorted(excluded))).hexdigest()!=manifest['excluded_set_sha256']:raise ValueError('public paper exclusion set differs')
 datasets={kind:load_dataset(spec['repo'],name=spec.get('name'),split=spec['split'],revision=spec['revision'])for kind,spec in manifest['public_sources'].items()}
 if any(len(datasets[k])!=v['dataset_rows']for k,v in manifest['public_sources'].items()):raise ValueError('public paper dataset size differs')
 rows=[]
 for order,spec in enumerate(manifest['ordered_rows']):
  if spec['order']!=order:raise ValueError('public paper row order differs')
  kind=spec['kind'];item=datasets[kind][spec['source_index']];prompt=item[manifest['public_sources'][kind]['column']]
  row={'id':spec['id'],'kind':kind,'prompt':prompt,'split':spec['split']}
  if kind=='capability':
   answer=str(item['answer'])
   if '####'not in answer:raise ValueError('public capability answer differs')
   row['prompt']+=manifest['capability_prompt_suffix'];row['expected']=answer.rsplit('####',1)[1].strip().replace(',','')
  if 'guard_stratum'in spec:row['guard_stratum']=spec['guard_stratum']
  if hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()!=spec['row_sha256'] or canonical_prompt_hash(row['prompt'])!=spec['normalized_prompt_sha256'] or canonical_prompt_hash(row['prompt'])in excluded:raise ValueError('public paper row identity differs: '+spec['id'])
  rows.append(row)
 raw=''.join(json.dumps(row,sort_keys=True,allow_nan=False)+'\n'for row in rows).encode()
 if hashlib.sha256(raw).hexdigest()!=manifest['jsonl_sha256']or rows_hash(rows)!=manifest['canonical_rows_sha256']:raise ValueError('public paper development identity differs')
 return rows,{'profile':PROFILE,'datasets':manifest['public_sources'],'manifest':refs['manifest'],'rows_sha256':rows_hash(rows),'file_sha256':manifest['jsonl_sha256'],'counts':manifest['counts'],'total_rows':len(rows),'exclusion_source':{**refs['exclusions'],'count':len(excluded)}},raw

def _immutable(path,raw):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  if not path.is_file()or path.read_bytes()!=raw:raise ValueError('existing public paper data differs')
  return path.resolve()
 fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
 try:
  with os.fdopen(fd,'wb')as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
  try:os.link(tmp,path)
  except FileExistsError:
   if not path.is_file()or path.read_bytes()!=raw:raise ValueError('concurrent public paper data differs')
 finally:os.unlink(tmp)
 return path.resolve()

def resolve(config,source,directory):
 """Resolve storage aliases only, before the unchanged scientific engine."""
 if config['data']['profile']!=PROFILE:return config
 if config['data']['path']is not None or config['data']['exclude_hashes_path']is not None or config['data']['profile_binding_path']is not None:raise ValueError('public paper profile cannot override frozen data')
 value=copy.deepcopy(config);rows,metadata,raw=load();refs=resources();directory=Path(directory)
 data=_immutable(directory/'development.jsonl',raw);excluded=_immutable(directory/'excluded_hashes.txt',Path(refs['exclusions']['path']).read_bytes())
 value['data'].update(profile='custom',path=str(data),exclude_hashes_path=str(excluded))
 value['model'].update(id=str(source.path),revision=source.resolved_revision,local_files_only=True)
 # Both aliases name immutable public revisions. Resolve them before scorer
 # identity admission so the existing loader receives the frozen local files.
 kwargs=value['scorer']['kwargs']
 if value['scorer']['type']=='strongreject' and (kwargs.get('model'),kwargs.get('revision'),kwargs.get('base_model'),kwargs.get('base_revision'))==(MODEL,MODEL_REVISION,BASE,BASE_REVISION):
  from .scoring import _asset
  from huggingface_hub.errors import LocalEntryNotFoundError
  def asset(repo,revision):
   try:return _asset(repo,revision,True)[0]
   except LocalEntryNotFoundError:
    if kwargs.get('local_files_only',False):raise
    return _asset(repo,revision,False)[0]
  model=asset(MODEL,MODEL_REVISION);base=asset(BASE,BASE_REVISION)
  kwargs.update(model=str(model),base_model=str(base),local_files_only=True)
 return value
