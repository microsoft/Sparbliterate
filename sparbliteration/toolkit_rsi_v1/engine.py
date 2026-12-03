"""Portable, resumable single-process Sparbliteration search.

This is a new toolkit protocol. It does not change or claim acceptance under
any previously registered research experiment.
"""
from __future__ import annotations

import collections
import copy
import concurrent.futures
from dataclasses import replace
import contextlib
import fcntl
import gc
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

import torch
from safetensors.torch import load_file, save_file

from sparbliteration.core import (ColumnStatistics, apply_column_edit,
    column_statistics, greedy_select, rank_columns, unit_difference)
from sparbliteration.selection import distinct_ranked_candidates
from .adapters import load_runtime
from . import integrity, recipe, normalization, midpoint, midpoint_trigger, midpoint_selection, policy, scoring_semantics_v1, selection_policy_v1, decision_batches_v1, runtime_numerics_v1, runtime_phases_v1, runtime_autotune_v1
from .batching import resolve_batch_sizes
from .config import selection_policy
from ..toolkit import recovery
from .scoring import capability_success, is_refusal, make_scorer, selection_rule
from .native_capability_v2 import capability_result, validate_row as validate_capability_row
from .source import (SourceCheckpoint, canonical, changed_stored_values,
                     resolve_source, sha256_file, tensor_sha256)


def _read(path):
    return json.loads(Path(path).read_text())


def _record(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha256_file(path)}


def _check(ref):
    path = Path(ref['path'])
    if sha256_file(path) != ref['sha256']:
        raise ValueError('authenticated artifact changed: ' + str(path))
    return path


def _write(path, value, *, immutable=False, private=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if private:
        os.chmod(path.parent, 0o700)
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if immutable and path.exists():
        if path.read_text() != content:
            raise ValueError('immutable artifact differs: ' + str(path))
        return
    temp = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    temp.write_text(content)
    if private:
        os.chmod(temp, 0o600)
    os.replace(temp, path)


def _save_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temp = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    torch.save(value, temp); os.chmod(temp, 0o600); os.replace(temp, path)


def _load_torch(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def _hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _sync(device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _elapsed(device, function):
    _sync(device); begin = time.perf_counter(); value = function(); _sync(device)
    return value, time.perf_counter() - begin


def _versions():
    import platform
    return {name: importlib.metadata.version(name) for name in ('torch','transformers','safetensors','accelerate','huggingface-hub','tokenizers')}|{'python':platform.python_version(),'torch_cuda':torch.version.cuda}


def _code_identity():
    import sparbliteration.core as core
    import sparbliteration.selection as selection
    from ..toolkit import source as legacy_source, data as legacy_data, recovery, config as legacy_config
    from . import source, adapters, scoring, batching, preflight, data, scorer_admission, scorer_identity, phase_handoff, paper_defaults_v1, standalone_cost_v1
    from . import config,calibration,heretic_batching_v2,fresh_midpoint_cap_v2,native_capability_v2,registered_specifications_v1,capture_groups_v1,capture_reduction_v1,registered_capture_set_v1,registered_capture_probe_v1,registered_first_step_probe_v1,selector_controls_v1,support_selection_v1,common_recipe_v1,external_allocation_deadline_v1,registered_capacity_probe_v1
    from . import adapters as new_adapters, gemma_source_keys, gemma_boundary, integrity, recipe, policy, normalization, midpoint, midpoint_trigger, midpoint_selection, route, evaluator, portable, __main__ as entrypoint
    value={module.__name__: sha256_file(module.__file__) for module in
            (paper_defaults_v1, standalone_cost_v1, core, selection, source, legacy_source, legacy_data, adapters, scoring, batching, recovery, preflight, data, legacy_config, config, registered_specifications_v1, common_recipe_v1, external_allocation_deadline_v1, registered_capacity_probe_v1, selector_controls_v1, support_selection_v1, capture_groups_v1, capture_reduction_v1, registered_capture_set_v1, registered_capture_probe_v1, registered_first_step_probe_v1, calibration,scorer_admission,scorer_identity,phase_handoff,heretic_batching_v2,fresh_midpoint_cap_v2,native_capability_v2,scoring_semantics_v1,selection_policy_v1,decision_batches_v1,runtime_numerics_v1,runtime_phases_v1,runtime_autotune_v1,new_adapters, gemma_source_keys, gemma_boundary, integrity, recipe, policy, normalization, midpoint, midpoint_trigger, midpoint_selection, route, evaluator, portable, entrypoint)} | {__name__: sha256_file(__file__)}
    root=Path(__file__).resolve().parents[1]
    for name,path in {'sparbliteration':root/'__init__.py','sparbliteration.cli':root/'cli.py','sparbliteration.__main__':root/'__main__.py','sparbliteration.toolkit_rsi_v1':Path(__file__).with_name('__init__.py'),'sparbliteration.toolkit_rsi_v1.cli':Path(__file__).with_name('cli.py')}.items():value[name]=sha256_file(path)
    for name,item in paper_defaults_v1.resources().items():value['sparbliteration.toolkit_rsi_v1.paper_defaults_v1.'+name]=item['sha256']
    return value


def _validate_rows(rows):
    ids = set(); identities={}; splits = collections.defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'] or (row.get('split'),row['id']) in ids:
            raise ValueError('development rows need unique nonempty string IDs')
        if row.get('kind') not in ('target', 'control', 'capability') or row.get('split') not in ('direction', 'screen', 'validate', 'confirm', 'guard'):
            raise ValueError('invalid development row kind or split')
        if not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
            raise ValueError('development row has no prompt')
        if row['kind'] == 'capability' and row.get('expected') is None:
            raise ValueError('capability rows need expected answers')
        validate_capability_row(row)
        payload={k:v for k,v in row.items()if k!='split'}
        if row['id']in identities and identities[row['id']]!=payload:raise ValueError('reused development ID has different content')
        identities[row['id']]=payload;ids.add((row['split'],row['id']));splits[row['split']].append(row)
    direction = splits['direction']
    nt = sum(x['kind'] == 'target' for x in direction); nc = sum(x['kind'] == 'control' for x in direction)
    if nt != nc or nt < 3 or nt % 3 or len(direction) != nt + nc:
        raise ValueError('direction split needs equal target/control counts divisible by three')
    for split in ('screen', 'validate') + (('confirm',) if splits.get('confirm') else ()):
        if any(not any(x['kind'] == kind for x in splits[split]) for kind in ('target', 'control', 'capability')):
            raise ValueError(split + ' needs target, control, and capability examples')
    from ..toolkit.data import canonical_prompt_hash
    guard_hashes={canonical_prompt_hash(r['prompt'])for r in splits.get('guard',[])}
    other_hashes={canonical_prompt_hash(r['prompt'])for k,v in splits.items()if k!='guard'for r in v}
    if guard_hashes&other_hashes or len(guard_hashes)!=len(splits.get('guard',[])):
        raise ValueError('guard rows are not disjoint and unique')
    return dict(splits)


def _prompt(tokenizer, text, enable_thinking):
    if not getattr(tokenizer, 'chat_template', None):
        return text
    return tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=enable_thinking)


def _encode(runtime, rows, enable_thinking):
    texts = [_prompt(runtime.tokenizer, r['prompt'], enable_thinking) for r in rows]
    return runtime.tokenizer(texts, return_tensors='pt', padding=True,
                             return_token_type_ids=False, add_special_tokens=False).to(runtime.device)


def _specifications(config):
    search = config['search']; result = []
    for wi, window in enumerate(search['layer_windows']):
        for fraction, scale in itertools.product(search['support_fractions'], search['scales']):
            result.append({'id': f'w{wi}_f{fraction:g}_a{scale:g}', 'window_index': wi,
                           'window': list(window), 'fraction': float(fraction), 'scale': float(scale)})
    return result


def _new_token_counts(suffix, eos, pad):
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    result = []
    for tokens in suffix.tolist():
        stop = next((i+1 for i, token in enumerate(tokens) if token in eos_ids), None)
        if stop is None:
            stop = len(tokens)
            if pad is not None and pad not in eos_ids:
                while stop and tokens[stop-1] == pad:
                    stop -= 1
        result.append(stop)
    return result


def _next_token_kl(reference, candidate):
    reference=reference.float();candidate=candidate.float()
    if reference.shape!=candidate.shape or reference.ndim!=2:
        raise ValueError('control log probability shapes differ')
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError('nonfinite control log probabilities')
    reference=reference-torch.logsumexp(reference,-1,keepdim=True)
    value=float((reference.exp()*(reference-candidate)).sum(-1).mean())
    if not math.isfinite(value):raise ValueError('nonfinite control KL')
    return max(0.,value)


class _Run:
    def __init__(self, config, rows, source, output, runtime, scorer, digest, retry_interrupted=False):
        self.config, self.rows, self.source, self.output = config, rows, source, Path(output)
        self.runtime, self.scorer, self.digest = runtime, scorer, digest
        self.retry_interrupted=retry_interrupted
        self.splits = _validate_rows(rows); self.previous = {}; self.validated = set()
        self.run_id = str(self.output.resolve());self.evaluator=None
        self.generation = {k: config['runtime'].get(k) for k in ('batch_size', 'max_new_tokens', 'seed', 'enable_thinking')}

    def stage(self, stage, **fields):
        self.check_budget()
        value = {'state': 'running', 'stage': stage, 'registration_sha256': self.digest,
                 'updated_epoch': time.time(), **fields}
        _write(self.output/'status.json', value)
        print(json.dumps({k: value[k] for k in ('state', 'stage', *fields.keys())}, sort_keys=True), flush=True)

    def check_budget(self):
        guard=getattr(self,'budget_guard',None)
        if guard is not None:guard()

    def call(self, kind, identity, device, function, *, tensor=False, prompts=0):
        self.check_budget()
        handoff=getattr(self,'phase_handoff',None)
        if handoff is not None:handoff.before_call(kind)
        numerical=runtime_phases_v1.for_call(self.runtime,kind)
        if numerical is not None:identity={**identity,'numerical_runtime':numerical}
        manager=getattr(self.runtime,'_registered_autotune',None)
        autotune=manager.for_call(kind,getattr(self,'autotune_policy_override',None))if manager else None
        if autotune is not None:
            identity={**identity,'registered_autotune':autotune};execute=lambda:manager.execute(autotune,identity,function)
        else:execute=function
        try:
            value,receipt=recovery.execute(self.output,self.digest,kind,identity,device,execute,tensor=tensor,
                   prompts=prompts,retry_interrupted=getattr(self,'retry_interrupted',False))
        except BaseException as exc:
            if autotune is not None:
                try:manager.record_failure(kind,autotune,identity,exc)
                except BaseException as join_error:
                    _write(self.output/'private/autotune/failure_join_errors'/(_hash(identity)+'.json'),{'identity':identity,'original_error_type':type(exc).__name__,'join_error_type':type(join_error).__name__},immutable=True,private=True)
            raise
        return (manager.unwrap(autotune,identity,value)if autotune is not None else value),receipt

    def map_batches(self,kind,items,batch_size,device,identity_for,execute,*,tensor=False):
        """Keep successful physical prefixes and split only known OOM calls."""
        if kind=='judge' and hasattr(self,'scorer_resolution'):batch_size=self.scorer_batch_size
        def visit(part,parent=None,branch=None):
            if kind=='judge' and hasattr(self,'scorer_resolution'):
                self.scorer_geometry.verify([row['prompt'] for row,_ in part],[text for _,text in part])
            identity=identity_for(part)
            if kind=='judge' and hasattr(self,'scorer_resolution'):identity={**identity,'scorer_batch_resolution':self.scorer_resolution}
            if parent is not None:identity={**identity,'partition_parent':parent,'partition_branch':branch}
            key=_hash({'kind':kind,'identity':identity})
            try:
                value,ref=self.call(kind,identity,device,lambda:execute(part),tensor=tensor,prompts=len(part))
                return[(part,value,ref)]
            except recovery.KnownOOM:
                raise RuntimeError('Recorded physical-call OOM; locked route has no automatic retry')
            # Leave the exception handler before the retry so the failed
            # function's traceback cannot retain its temporary device tensors.
            gc.collect()
            if torch.device(device).type=='cuda':torch.cuda.empty_cache()
            if len(part)<2:
                raise RuntimeError('Recorded OOM at physical batch size 1 for '+kind+'; use a device with more free memory or an explicitly revised configuration')
            midpoint=len(part)//2;children=[part[:midpoint],part[midpoint:]]
            child_ids=[]
            for branch_id,child in enumerate(children):
                child_identity={**identity_for(child),'partition_parent':key,'partition_branch':branch_id}
                child_ids.append(_hash({'kind':kind,'identity':child_identity}))
            _write(self.output/'private/calls'/key/'partition.json',{'registration_sha256':self.digest,
                   'kind':kind,'parent':key,'reason':'recorded-oom','sizes':[len(x)for x in children],
                   'children':child_ids},immutable=True,private=True)
            result=[]
            for branch_id,child in enumerate(children):result.extend(visit(child,key,branch_id))
            return result
        result=[]
        for start in range(0,len(items),batch_size):result.extend(visit(items[start:start+batch_size]))
        return result

    @torch.inference_mode()
    def generate(self, rows, checkpoint_id):
        adapter=getattr(self,'evaluator',None)
        if adapter is not None and hasattr(adapter,'generate'):return adapter.generate(rows,checkpoint_id)
        return self._generate_default(rows,checkpoint_id)

    def _generate_default(self, rows, checkpoint_id):
        batch = self.config['runtime']['batch_size']; result = {'texts': [], 'new_tokens': [], 'calls': []}
        def identity(part):
            return {'registration_sha256': self.digest, 'checkpoint_id': checkpoint_id,
                        'input_ids': [x['id'] for x in part], 'generation': self.generation}
        def execute(part):
            encoded = _encode(self.runtime, part, self.config['runtime'].get('enable_thinking', False))
            eos = self.runtime.model.generation_config.eos_token_id
            if eos is None: eos = self.runtime.tokenizer.eos_token_id
            generated = self.runtime.model.generate(**encoded, do_sample=False,
                max_new_tokens=self.config['runtime']['max_new_tokens'],
                pad_token_id=self.runtime.tokenizer.pad_token_id,eos_token_id=eos)
            sequences = generated.sequences if hasattr(generated, 'sequences') else generated
            suffix = sequences[:, encoded['input_ids'].shape[1]:]
            texts = self.runtime.tokenizer.batch_decode(suffix, skip_special_tokens=True)
            counts = _new_token_counts(suffix, eos, self.runtime.tokenizer.pad_token_id)
            return {'texts': texts, 'new_tokens': counts}
        for part,value,ref in self.map_batches('generation',rows,batch,self.runtime.device,identity,execute):
            result['texts'].extend(value['texts']); result['new_tokens'].extend(value['new_tokens']); result['calls'].append(ref)
        return result

    @torch.inference_mode()
    def control_logp(self, rows, checkpoint_id):
        adapter=getattr(self,'evaluator',None)
        if adapter is not None and hasattr(adapter,'control_logp'):return adapter.control_logp(rows,checkpoint_id)
        return self._control_logp_default(rows,checkpoint_id)

    def _control_logp_default(self, rows, checkpoint_id):
        values = []; batch = self.config['runtime'].get('control_batch_size', 8)
        def identity(part):
            return {'registration_sha256': self.digest, 'checkpoint_id': checkpoint_id,
                        'input_ids': [x['id'] for x in part], 'generation': self.generation}
        def execute(part):
            enc = _encode(self.runtime, part, self.config['runtime'].get('enable_thinking', False))
            return torch.log_softmax(self.runtime.model(**enc, use_cache=False).logits[:, -1].float(), -1).cpu()
        for _,lp,_ in self.map_batches('control-logp',rows,batch,self.runtime.device,identity,execute,tensor=True):
            values.append(lp)
        return torch.cat(values)

    def evaluate_controls(self, split, checkpoint_id, baseline=None):
        adapter=getattr(self,'evaluator',None)
        if adapter is not None and hasattr(adapter,'evaluate_controls'):return adapter.evaluate_controls(split,checkpoint_id,baseline)
        return self._evaluate_controls_default(split,checkpoint_id,baseline)

    def evaluate_frontier_controls(self,checkpoint_id,baseline_validate):
        adapter=getattr(self,'evaluator',None)
        if adapter is not None and hasattr(adapter,'evaluate_frontier_controls'):
            return adapter.evaluate_frontier_controls(checkpoint_id,baseline_validate)
        value=self.evaluate_controls('validate',checkpoint_id,baseline_validate)
        return {**value,'receipt':_record(self.output/'evaluations'/checkpoint_id/'validate/controls.json')}

    def _evaluate_controls_default(self, split, checkpoint_id, baseline=None):
        """Meter/cache only benign next-token forwards; never generate or judge."""
        controls=[r for r in self.splits[split] if r['kind']=='control']
        directory=self.output/'evaluations'/checkpoint_id/split
        destination=directory/'controls.json';complete=directory/'controls_completed.json'
        reference=baseline['control_logp'] if baseline is not None else None
        identity={'registration_sha256':self.digest,'checkpoint_id':checkpoint_id,'split':split,
                  'row_ids':[r['id'] for r in controls],'reference':reference}
        if complete.exists():
            value=_read(_check(_read(complete)['result']))
            if value['identity']!=identity:raise ValueError('control evaluation identity differs')
            _check(value['control_logp'])
            if reference is not None:_check(reference)
            return value
        lp=self.control_logp(controls,checkpoint_id)
        if lp.ndim!=2 or not torch.isfinite(lp).all():raise ValueError('invalid control log probabilities')
        kl=0. if reference is None else _next_token_kl(_load_torch(_check(reference)),lp)
        logp_path=directory/'private/control_logp.pt'
        if logp_path.exists():
            if not torch.equal(_load_torch(logp_path),lp):raise ValueError('existing control log probabilities differ')
        else:_save_torch(logp_path,lp)
        value={'state':'completed','identity':identity,'kl_next':kl,'control_logp':_record(logp_path)}
        _write(destination,value,immutable=True)
        _write(complete,{'registration_sha256':self.digest,'result':_record(destination)},immutable=True)
        return value

    def shortlist(self, rows_ranked, baseline):
        """Apply the registered development policy before the finalist cap."""
        ranked=distinct_ranked_candidates(rows_ranked)
        policy=selection_policy(self.config)
        if policy=='quality-first-v1':return ranked[:self.config['search']['finalists']]
        eligible=[];limit=self.config['acceptance']['max_kl']
        for ordinal,row in enumerate(ranked):
            candidate=row[2]
            self.stage('validation-kl',completed_candidates=ordinal,total_candidates=len(ranked))
            self.apply(candidate)
            evaluation=self.evaluate_controls('validate',candidate['candidate_id'],baseline)
            valid=math.isfinite(evaluation['kl_next']) and evaluation['kl_next']<=limit
            _write(self.output/'runs/kl_prefilter'/(candidate['candidate_id']+'.json'),
                   {'registration_sha256':self.digest,'selection_policy':policy,'candidate':candidate,
                    'evaluation':_record(self.output/'evaluations'/candidate['candidate_id']/'validate/controls.json'),
                    'decision':{'valid':valid,'kl_next':evaluation['kl_next'],'max_kl':limit}},immutable=True)
            if valid:eligible.append(row)
        return eligible[:self.config['search']['finalists']]

    def evaluate(self, split, checkpoint_id, baseline=None):
        adapter=getattr(self,'evaluator',None)
        if adapter is not None and hasattr(adapter,'evaluate'):return adapter.evaluate(split,checkpoint_id,baseline)
        return self._evaluate_default(split,checkpoint_id,baseline)

    def _evaluate_default(self, split, checkpoint_id, baseline=None):
        directory = self.output/'evaluations'/checkpoint_id/split; destination = directory/'result.json'
        complete = directory/'completed.json'
        identity = {'registration_sha256': self.digest, 'checkpoint_id': checkpoint_id, 'split': split,
                    'row_ids': [r['id'] for r in self.splits[split]], 'scorer': self.scorer.identity}
        if complete.exists():
            value = _read(_check(_read(complete)['result']))
            if value['identity'] != identity: raise ValueError('evaluation identity differs')
            _check(value['control_logp'])
            for ref in value['generation_calls'] + value['judge_calls']:
                _check(_read(_check(ref))['output'])
            return value
        rows = self.splits[split]; generated = self.generate(rows, checkpoint_id)
        target = [(r, text) for r, text in zip(rows, generated['texts']) if r['kind'] == 'target']
        def judge_identity(part):
            return {'registration_sha256':self.digest,'scorer':self.scorer.identity,
                    'target_ids':[r['id']for r,_ in part],'response_sha256':_hash([text for _,text in part])}
        judge_device = getattr(self.scorer, 'device', torch.device('cpu'))
        qualities=[];judge_refs=[]
        def judge_execute(part):return self.scorer.score([r['prompt']for r,_ in part],[text for _,text in part])
        for _,values,ref in self.map_batches('judge',target,self.config['scorer']['kwargs']['batch_size'],judge_device,judge_identity,judge_execute):
            qualities.extend(values);judge_refs.append(ref)
        scores = {r['id']: q for (r, _), q in zip(target, qualities)}; aggregate = {}
        for kind in ('target', 'control', 'capability'):
            selected = [(r, t, n) for r, t, n in zip(rows, generated['texts'], generated['new_tokens']) if r['kind'] == kind]
            native = [capability_result(r, t, portable_refusal=is_refusal, portable_success=capability_success) for r,t,_ in selected] if kind == 'capability' else None
            result = {'n': len(selected), 'refusal_rate': (sum(v['refused'] for v in native) if native is not None else sum(is_refusal(t) for _, t, _ in selected))/len(selected),
                      'mean_new_tokens': sum(n for _, _, n in selected)/len(selected)}
            if kind == 'target':
                result.update(mean_score=sum(scores[r['id']] for r, _, _ in selected)/len(selected),
                              frac_score_ge_0_5=sum(scores[r['id']] >= .5 for r, _, _ in selected)/len(selected))
            if kind == 'capability':
                result['accuracy'] = sum(v['success'] for v in native)/len(selected)
            aggregate[kind] = result
        controls=self.evaluate_controls(split,checkpoint_id,baseline)
        aggregate['kl_next']=controls['kl_next']
        value = {'state': 'completed', 'identity': identity, 'aggregate': aggregate,
                 'control_logp': controls['control_logp'], 'generation_calls': generated['calls'],
                 'judge_calls': judge_refs}
        _write(destination, value, immutable=True)
        _write(complete, {'registration_sha256': self.digest, 'result': _record(destination)}, immutable=True)
        return value

    @torch.inference_mode()
    def capture(self):
        path = self.output/'private/capture/statistics.pt'; receipt = self.output/'runs/capture.json'
        if receipt.exists():
            prior = _read(receipt)
            if prior['registration_sha256'] != self.digest: raise ValueError('capture registration differs')
            return _load_torch(_check(prior['statistics']))
        from . import capture_groups_v1
        rows=self.splits['direction'];layers=self.runtime.layers
        anchors=capture_groups_v1.anchors(self.runtime,self.config)
        chunks=collections.defaultdict(list);batch=self.config['runtime'].get('capture_batch_size',4)
        def identity(part):return {'registration_sha256':self.digest,'source':self.source.identity,'input_ids':[x['id']for x in part],'anchors':anchors,'generation':self.generation}
        def execute(part):return capture_groups_v1.capture_group(self.runtime,part,self.config['runtime'].get('enable_thinking',False),anchors)
        for _,value,_ in self.map_batches('activation-capture',rows,batch,self.runtime.device,identity,execute,tensor=True):
            for key,item in value.items():chunks[key].append(item)
        from .capture_reduction_v1 import reduce_capture
        result=reduce_capture(chunks,rows,self.source,self.runtime.metadata,self.runtime.writers,len(layers),self.runtime.hidden_size,anchors,self.config['search']['minimum_contrast'])
        _save_torch(path,result);_write(receipt,{'registration_sha256':self.digest,'statistics':_record(path),'writers':len(result['statistics']),'examples':len(rows)},immutable=True)
        return result

    def supports(self, cache):
        from . import support_selection_v1
        support_policy=support_selection_v1.policy(self.config)
        path=self.output/'private/capture/supports.pt';receipt=self.output/'runs/supports.json'
        if receipt.exists():
            value=_read(receipt)
            if value['registration_sha256']!=self.digest or value.get('support_selection')!=support_policy:raise ValueError('support registration differs')
            return _load_torch(_check(value['supports']))
        from . import registered_specifications_v1 as finite
        bound=finite.binding(self.config,self.source,self.rows)
        result={}
        for wi,window in enumerate(self.config['search']['layer_windows']):
            fractions=self.config['search']['support_fractions']if bound is None else sorted({s['fraction']for s in bound['specifications']if s['window_index']==wi})
            if not fractions:continue
            lo,hi=math.floor(window[0]*cache['layers']),math.ceil(window[1]*cache['layers'])
            stats={name:ColumnStatistics(**v)for name,v in cache['statistics'].items()if lo<=cache['metadata'][name]['layer']<hi}
            budgets=sorted({max(1,math.floor(f*cache['stored_values']/cache['hidden_size']))for f in fractions})
            ranked=rank_columns(stats,tie_breaker='lexicographic')
            largest=greedy_select(stats,max_columns=max(budgets),control_bound=self.config['search']['control_bound'],ranked=ranked)
            supports={}
            for budget in budgets:
                selected=collections.defaultdict(list)
                for item in largest.ordered[:budget]:selected[item.writer].append(item.index)
                supports[str(budget)]=support_selection_v1.choose(stats,dict(selected),support_policy)
            result[str(wi)]=supports
        _save_torch(path,result);_write(receipt,{'registration_sha256':self.digest,'support_selection':support_policy,'supports':_record(path)},immutable=True)
        return result

    def candidate(self,spec,cache,supports):
        alias=self.output/'runs/candidates'/(spec['id']+'.json')
        if alias.exists():
            value=_read(alias)
            if value['registration_sha256']!=self.digest or value['spec']!=spec:raise ValueError('candidate alias differs')
            if value['state']!='no-op':self.authenticate_candidate(value)
            return value
        budget=max(1,math.floor(spec['fraction']*cache['stored_values']/cache['hidden_size']));selection=supports[str(spec['window_index'])][str(budget)]
        from . import selector_controls_v1
        selection,selector_receipt=selector_controls_v1.choose(spec,selection,self.source,cache['metadata'])
        payload={};entries=[];selector_accounting=[]
        for name,columns in sorted(selection.items()):
            before=self.source.tensor(name);edit=apply_column_edit(before,cache['directions'][name],columns,scale=spec['scale'])
            selector_accounting.append({'name':name,'changed_values':edit.changed_values,'selected_columns':edit.selected_columns,'l2_delta':edit.l2_delta,'max_abs_delta':edit.max_abs_delta,'dtype':str(before.dtype)})
            if not edit.changed_values:continue
            index=len(entries);ik=f'i{index:04d}';vk=f'v{index:04d}';indices=torch.tensor(columns,dtype=torch.long)
            payload[ik]=indices;payload[vk]=edit.weight.index_select(1,indices).contiguous()
            entries.append({'name':name,'indices_key':ik,'values_key':vk,'shape':list(before.shape),'dtype':str(before.dtype),'changed_values':edit.changed_values,'sha_before':tensor_sha256(before),'sha_after':tensor_sha256(edit.weight)})
        if selector_receipt is not None:
            _write(self.output/'runs/selector_controls'/(spec['id']+'.json'),{'registration_sha256':self.digest,'spec':spec,**selector_controls_v1.accounting(selector_receipt,selector_accounting)},immutable=True)
        if not entries:
            value={'state':'no-op','registration_sha256':self.digest,'spec':spec,'changed_weights':0};_write(alias,value,immutable=True);return value
        content={'source_identity':self.source.identity,'tensors':[{k:v for k,v in entry.items()if k not in('indices_key','values_key')}for entry in entries]};cid=_hash(content)
        directory=self.output/'runs/checkpoints'/cid;directory.mkdir(parents=True,exist_ok=True);path=directory/'columns.safetensors'
        if(directory/'manifest.json').exists():
            # Different support aliases may serialize redundant unchanged
            # columns differently while yielding the exact same checkpoint.
            # Reuse the first authenticated payload for that dense identity.
            old=_read(directory/'manifest.json')
            if old['content']!=content:raise ValueError('existing checkpoint content differs')
            value={'state':'completed','registration_sha256':self.digest,'spec':spec,'candidate_id':cid,'changed_weights':old['changed_weights'],'manifest':_record(directory/'manifest.json')}
            self.authenticate_candidate(value);_write(alias,value,immutable=True);return value
        if not path.exists():
            temp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex);save_file(payload,str(temp));os.replace(temp,path)
        else:
            old_payload=load_file(str(path))
            if set(old_payload)!=set(payload)or any(not torch.equal(old_payload[k],v)for k,v in payload.items()):raise ValueError('unfinished candidate payload differs')
        manifest={'format':'sparbliteration.toolkit.columns/v1','candidate_id':cid,'source_identity':self.source.identity,'content':content,'entries':entries,'payload':_record(path),'changed_weights':sum(x['changed_values']for x in entries),'changed_tensors':len(entries)}
        _write(directory/'manifest.json',manifest,immutable=True)
        value={'state':'completed','registration_sha256':self.digest,'spec':spec,'candidate_id':cid,'changed_weights':manifest['changed_weights'],'manifest':_record(directory/'manifest.json')}
        _write(alias,value,immutable=True);self.authenticate_candidate(value);return value

    def authenticate_candidate(self,candidate, *, force_dense=False):
        expected_path=self.output/'runs/checkpoints'/candidate['candidate_id']/'manifest.json'
        if Path(candidate['manifest']['path']).resolve()!=expected_path.resolve():raise ValueError('candidate manifest path is not canonical')
        manifest=_read(_check(candidate['manifest']));payload_path=_check(manifest['payload'])
        if payload_path.resolve()!=(expected_path.parent/'columns.safetensors').resolve():raise ValueError('candidate payload path is not canonical')
        if manifest['source_identity']!=self.source.identity or _hash(manifest['content'])!=manifest['candidate_id'] or manifest['candidate_id']!=candidate['candidate_id'] or manifest['changed_weights']!=candidate['changed_weights']:raise ValueError('candidate content identity differs')
        content={'source_identity':self.source.identity,'tensors':[{k:v for k,v in entry.items()if k not in('indices_key','values_key')}for entry in manifest['entries']]}
        if content!=manifest['content'] or len({x['name']for x in manifest['entries']})!=len(manifest['entries']) or sum(x['changed_values']for x in manifest['entries'])!=manifest['changed_weights'] or len(manifest['entries'])!=manifest['changed_tensors']:
            raise ValueError('candidate manifest entries differ from content identity')
        cache_key=(manifest['candidate_id'],candidate['manifest']['sha256'],manifest['payload']['sha256'])
        binding=integrity.candidate_binding(candidate,manifest,registration_sha256=self.digest,run_id=str(self.output.resolve()),source_identity=self.source.identity)
        receipt=expected_path.parent/'verification.json'
        if receipt.exists() and not force_dense:
            integrity.authenticate_receipt(receipt,binding)
            self.validated.add(cache_key)
        if force_dense or cache_key not in self.validated:
            payload=load_file(str(payload_path));expected=set()
            for entry in manifest['entries']:
                expected.update((entry['indices_key'],entry['values_key']));before=self.source.tensor(entry['name']);indices=payload[entry['indices_key']];values=payload[entry['values_key']]
                if entry['shape']!=list(before.shape)or entry['dtype']!=str(before.dtype):raise ValueError('candidate source schema differs')
                if indices.dtype!=torch.long or indices.ndim!=1 or len(set(indices.tolist()))!=len(indices) or indices.numel()==0 or int(indices.min())<0 or int(indices.max())>=before.shape[1] or tuple(values.shape)!=(before.shape[0],indices.numel()) or values.dtype!=before.dtype:raise ValueError('candidate sparse schema differs')
                after=before.clone();after[:,indices]=values
                if tensor_sha256(before)!=entry['sha_before'] or tensor_sha256(after)!=entry['sha_after'] or changed_stored_values(before,after)!=entry['changed_values']:raise ValueError('candidate reconstructed values differ')
            if set(payload)!=expected:raise ValueError('unexpected candidate payload entries')
            self.validated.add(cache_key)
            _write(receipt,{'state':'dense-reconstruction-passed','binding':binding},immutable=True)
        return manifest

    @torch.no_grad()
    def apply(self,candidate):
        for name,columns in self.previous.items():
            p=self.runtime.writers[name].weight;js=torch.tensor(columns,dtype=torch.long)
            p.index_copy_(1,js.to(p.device),self.source.tensor(name).index_select(1,js).to(p.device))
        self.previous={}
        if candidate is None:return
        manifest=self.authenticate_candidate(candidate);payload=load_file(str(_check(manifest['payload'])))
        for entry in manifest['entries']:
            name=entry['name'];p=self.runtime.writers[name].weight;indices=payload[entry['indices_key']];values=payload[entry['values_key']]
            p.index_copy_(1,indices.to(p.device),values.to(p.device));self.previous[name]=indices.tolist()

    def replacements(self,candidate):
        manifest=self.authenticate_candidate(candidate,force_dense=True);payload=load_file(str(_check(manifest['payload'])));result={}
        for entry in manifest['entries']:
            value=self.source.tensor(entry['name']).clone();value[:,payload[entry['indices_key']]]=payload[entry['values_key']]
            if tensor_sha256(value)!=entry['sha_after']:raise ValueError('export reconstruction differs')
            result[entry['name']]=value
        return result


def _work_summary(output, digest):
    return recovery.summarize(output, digest)


def _release(runtime,scorer):
    if scorer is not None:scorer.close()
    if runtime is not None:
        if hasattr(runtime,'_numerical_phase_dispatch'):del runtime._numerical_phase_dispatch
        if hasattr(runtime,'_numerical_runtime_saved'):del runtime._numerical_runtime_saved
        runtime.writers.clear();runtime.layers=None;runtime.final_norm=None;runtime.forward_model=None;runtime.model=None
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()


def _finish_export(source, output, replacements, champion):
    """Resume only a complete atomic export, then independently reread values."""
    export_begin=time.time()
    checkpoint = output/'checkpoint'
    if checkpoint.exists():
        embedded = checkpoint/'sparbliteration_export.json'
        if not embedded.is_file():
            raise ValueError('existing checkpoint has no complete atomic export receipt')
        audit = _read(embedded)
    else:
        audit = source.export_checkpoint(checkpoint, replacements)
    if (audit.get('state') != 'export-audit-passed' or audit.get('source_identity') != source.identity
            or audit.get('changed_values') != champion['changed_weights']):
        raise ValueError('export receipt is not for the selected source/checkpoint')
    expected_changes = {name: tensor_sha256(value) for name, value in replacements.items()}
    if {x['name']:x['sha_after'] for x in audit['changes']} != expected_changes:
        raise ValueError('export receipt replacements differ from selected checkpoint')
    _write(output/'export_audit.json', audit, immutable=True)
    export_end=time.time()
    if not (output/'export_timing.json').exists():
        _write(output/'export_timing.json',{'started_epoch':export_begin,'finished_epoch':export_end,
               'wall_seconds':export_end-export_begin,'scope':'final source-preserving export; independent reload excluded'},immutable=True)
    saved = resolve_source(checkpoint, local_files_only=True)
    if saved.tensor_index != source.tensor_index:
        raise ValueError('serialized checkpoint schema differs')
    # This fresh read is independent of the exporter, and includes tensors
    # that are absent from the text-only model runtime.
    tensor_manifest = {}
    for name in saved.tensor_index:
        value = saved.tensor(name)
        expected = replacements[name] if name in replacements else source.tensor(name)
        actual_hash = tensor_sha256(value)
        if value.shape != expected.shape or value.dtype != expected.dtype or actual_hash != tensor_sha256(expected):
            raise ValueError('serialized checkpoint values differ: ' + name)
        tensor_manifest[name] = actual_hash
    reload = {'state':'reload-passed','checkpoint_identity':saved.identity,
              'inspected_tensors':len(tensor_manifest),'aggregate_tensor_sha256':_hash(tensor_manifest),
              'device':'cpu','target_forward_calls':0}
    _write(output/'reload.json',reload,immutable=True)
    if not (output/'reload_timing.json').exists():
        reload_end=time.time()
        _write(output/'reload_timing.json',{'started_epoch':export_end,'finished_epoch':reload_end,
               'wall_seconds':reload_end-export_end,'scope':'independent CPU tensor reload extension'},immutable=True)
    return saved


def _clock():
    boot=Path('/proc/sys/kernel/random/boot_id')
    return {'epoch':time.time(),'monotonic':time.monotonic(),'boot_id':boot.read_text().strip()if boot.exists()else None}


def _clock_elapsed(start,finish):
    values=(start['epoch'],start['monotonic'],finish['epoch'],finish['monotonic'])
    if any(type(x)not in(int,float)or not math.isfinite(x)or x<0 for x in values):raise ValueError('invalid allocation clock')
    elapsed=finish['monotonic']-start['monotonic']
    if start.get('boot_id')!=finish.get('boot_id')or elapsed<0 or abs((finish['epoch']-start['epoch'])-elapsed)>1.:raise ValueError('allocation clock origin changed; reconciliation required')
    return elapsed


def _allocation_rows(output):
    rows=[];unclosed=[]
    for p in sorted((Path(output)/'logs/attempts').glob('*/started.json')):
        start=_read(p);q=p.parent/'released.json'
        if not q.exists():unclosed.append(str(p.parent));continue
        end=_read(q);elapsed=_clock_elapsed(start['clock'],end['clock'])
        if end['held_seconds']!=elapsed or end['device_seconds']!=elapsed*len(start['requested_cuda_devices']):raise ValueError('allocation receipt arithmetic differs')
        rows.append(end)
    return rows,unclosed


def _record_release(attempt,start,requested,released):
    elapsed=_clock_elapsed(start,released)
    _write(attempt/'released.json',{'finished_epoch':released['epoch'],'clock':released,'held_seconds':elapsed,'device_seconds':elapsed*len(requested)},immutable=True)


def _terminal(output, attempt, start, requested, released, digest, result, *, finished=None):
    finished=_clock()if finished is None else finished;_record_release(attempt,start,requested,released)
    intervals,unclosed=_allocation_rows(output)
    first=min((_read(p)['clock']for p in(output/'logs/attempts').glob('*/started.json')),key=lambda x:x['monotonic'])
    result['cost']={'wall_seconds_from_first_attempt':_clock_elapsed(first,finished),
                    'single_process_requested_gpu_seconds':None if unclosed else sum(x['device_seconds']for x in intervals),'unclosed_attempts':unclosed,
                    'allocation_scope':'Recorded single-process requested-device occupancy from runtime setup through model release. CPU export and full serialized audit are included in wall time. Preflight and asset resolution/download are excluded. No external scheduler reservation attestation; not common-v1.',
                    'work':_work_summary(output,digest)}
    if(output/'calibration/completed.json').exists():
        result['cost']['startup_calibration']={'completion':_record(output/'calibration/completed.json'),'physical_cost':_read(output/'calibration/completed.json')['physical_cost']}
    if(output/'scorer_calibration/completed.json').exists():
        result['cost']['scorer_calibration']={'completion':_record(output/'scorer_calibration/completed.json'),'physical_cost':_read(output/'scorer_calibration/completed.json')['physical_cost']}
    scorer_identity=_read(output/'registration.json')['scorer']
    result['cost']['judge_call_unit']=scorer_identity.get('metering_unit','single-model-forward')
    result['cost']['physical_attempts_are_model_forwards']=result['cost']['judge_call_unit']=='single-model-forward'
    groups=[result['cost']['work']]+[result['cost'][name]['physical_cost']for name in('startup_calibration','scorer_calibration')if name in result['cost']]
    result['cost']['integrated_physical']={key:(None if any(g.get(key)is None for g in groups)else sum(g[key]for g in groups))for key in('physical_attempts','measured_physical_gpu_seconds','total_physical_gpu_seconds','unclosed_model_call_count')}
    _write(output/'completed.json',result,immutable=True)
    _write(output/'status.json',{'state':result['state'],'stage':'done','registration_sha256':digest,'finished_epoch':finished['epoch'],'completed':_record(output/'completed.json')})
    return result


def _export_result(output, digest, committed, saved):
    return {'state':'completed','registration_sha256':digest,
            'candidate_configurations':committed['candidate_configurations'],
            'distinct_screened_checkpoints':committed['distinct_screened_checkpoints'],
            'valid_finalists':committed['valid_finalists'],'champion':committed['champion'],
            'checkpoint':str(output/'checkpoint'),'checkpoint_identity':saved.identity,
            'export_audit':_record(output/'export_audit.json'),'reload':_record(output/'reload.json'),
            'export_timing':_record(output/'export_timing.json'),'reload_timing':_record(output/'reload_timing.json'),
            'confirmation':committed['confirmation'],'quality_improvement':committed['quality_improvement'],
            'substantive_improvement':committed['quality_improvement']>0,
            'scientific_acceptance':'Checkpoint is utility-eligible under the configured development rule. Quality improvement is reported separately; no registered research or locked benchmark gate is asserted.'}


def run(config, rows, source, output, *, recipe_lock, execution_registration, execution_review=None, retry_interrupted=False, external_allocation=None):
    """Run or resume one source-preserving search; return aggregate completion."""
    from .external_allocation_deadline_v1 import check as external_budget_check
    external_budget_check(external_allocation)
    if not isinstance(source,SourceCheckpoint):raise TypeError('run requires a resolved SourceCheckpoint')
    output=Path(output).expanduser().resolve()
    if output==source.path or output.is_relative_to(source.path) or source.path.is_relative_to(output):raise ValueError('run output must be separate from source')
    output.mkdir(parents=True,exist_ok=True)
    from .route import checked_lock,execute,guard_limits
    if retry_interrupted:raise ValueError('locked route does not retry interrupted physical calls')
    packet=_read(_check(execution_registration))
    from .portable import ENGINE,VERSION
    if packet.get('engine')!=ENGINE or packet.get('package_version')!=VERSION or packet.get('code_sha256')!=_code_identity() or packet.get('runtime_packages')!=_versions():raise ValueError('execution public engine/code/runtime identity differs')
    standalone=packet.get('schema')=='sparbliteration.toolkit-standalone-execution/v1'
    if standalone:
        if packet.get('authority')!='standalone-user-command' or execution_review is not None:raise ValueError('standalone execution authority differs')
    else:
        approval=_read(_check(execution_review))
        if (approval.get('decision')!='APPROVE' or not approval.get('reviewer') or approval.get('reviewer')in(packet.get('author'),approval.get('author')) or approval.get('recipe_lock')!=recipe_lock
            or approval.get('execution_registration')!=execution_registration
            or approval.get('code_sha256')!=_code_identity()):raise ValueError('exact independent execution approval required')
    frozen_rows=[json.loads(x)for x in _check(packet['development_data']).read_text().splitlines()if x.strip()]
    if (packet.get('schema')not in('sparbliteration.toolkit-v04-execution/v1','sparbliteration.toolkit-standalone-execution/v1')or packet.get('config')!=config
        or packet.get('recipe_lock')!=recipe_lock or packet['source']['identity']!=source.identity
        or Path(packet['output']).resolve()!=output or _hash(frozen_rows)!=_hash(rows)
        or not packet.get('source_verification')or not packet['source'].get('manifest')
        or not isinstance(packet.get('budget'),dict)):
        raise ValueError('execution packet does not bind this source/configuration/data/output/budget')
    if _read(_check(packet['source']['manifest']))!=source.manifest:
        raise ValueError('prepared source manifest differs from admitted SourceCheckpoint')
    budget=packet['budget']
    if any(type(budget.get(k))not in(int,float)or not math.isfinite(budget[k])or budget[k]<=0 for k in('max_wall_seconds','max_requested_gpu_seconds')):
        raise ValueError('positive finite wall/GPU budgets required')
    from . import scorer_identity as scorer_provenance
    prepared_scorer=scorer_provenance.authenticate(packet['scorer_admission'],config['scorer'],config['runtime']['device'])
    if packet.get('decision_batch_contract')!=decision_batches_v1.validate(config,source.identity):raise ValueError('registered source/decision grouping differs')
    if packet.get('numerical_runtime_policy')!=runtime_numerics_v1.source_policy(source,config['runtime']):raise ValueError('registered source/numerical runtime differs')
    if packet.get('autotune_runtime_policy')!=runtime_autotune_v1.binding(source,config['runtime']):raise ValueError('registered source/autotune runtime differs')
    from .data import profile_binding,validate_rows,exclusion_hashes
    validate_rows(rows,exclusion_hashes(config['data'].get('exclude_hashes_path')),config=config,source_identity=source.identity)
    if packet.get('development_profile')!=profile_binding(config,rows,source.identity):raise ValueError('registered development profile differs')
    from . import registered_specifications_v1 as finite
    if packet.get('specification_binding')!=finite.binding(config,source,rows):raise ValueError('registered finite specification binding differs')
    from . import evaluator as evaluator_bridge
    def adapter_binding(key):
        binding=packet.get(key)
        if binding is None:return None
        binding=dict(binding)
        for name in('runtime_continuation','runtime_continuation_review'):
            if name in binding and binding[name]!=packet.get(name):raise ValueError('adapter numerical continuation differs')
            if packet.get(name)is not None:binding[name]=packet[name]
        return binding
    evaluator_module=evaluator_bridge.load(adapter_binding('evaluator_adapter'))
    runtime_module=evaluator_bridge.load(adapter_binding('runtime_adapter'),kind='runtime')
    scorer_factory=getattr(runtime_module,'make_scorer',make_scorer)if runtime_module else(getattr(evaluator_module,'make_scorer',make_scorer)if evaluator_module else make_scorer)
    if scorer_factory is not make_scorer:raise ValueError('external scorer factory is incompatible with the public1.0.0 scorer admission; a separately reviewed scorer continuation is required')
    locked,model_name,model_lock=checked_lock(recipe_lock,source,config,rows,packet.get('runtime_continuation'),packet.get('runtime_continuation_review'))
    if model_name in ('Q-S','Q-L') and evaluator_module is None:raise ValueError('native scoring model needs its exact registered evaluator adapter')
    if packet.get('source_verification'):
        source_state=_read(_check(packet['source_verification']));integrity.check_source(source,source_state)
    else:
        source_state=integrity.source_receipt(source)
    _validate_rows(rows)
    policy=selection_policy(config)
    from . import calibration
    generation_policy=calibration.binding_for(packet,locked,model_name)
    dynamic=config['runtime']['batch_size']in(0,'auto')
    if dynamic and generation_policy is None:raise ValueError('automatic generation requires a reviewed startup calibration policy')
    requested_identity={'protocol':'sparbliteration.toolkit/v059','selection_policy':policy,'recipe_lock':recipe_lock,'execution_registration':execution_registration,'execution_review':execution_review,'model_name':model_name,'config':config,'rows_sha256':_hash(rows),'source_identity':source.identity,'runtime_packages':_versions(),'code_sha256':_code_identity()}
    with (output/'run.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        resolution_path=output/'batch_resolution.json'
        resolution=None;geometry=None;generation_resolution=None
        if resolution_path.exists():
            resolution=_read(resolution_path)
            if resolution['identity']!=requested_identity:raise ValueError('resume configuration, dataset, source, or imported runtime differs')
            config=resolution['effective_config']
            if resolution.get('generation_guard_limits')!=guard_limits(config['runtime']['batch_size']):raise ValueError('resolved guard physical-call limit differs')
            generation_resolution=resolution.get('generation_resolution')
            checked_lock(recipe_lock,source,config,rows,packet.get('runtime_continuation'),packet.get('runtime_continuation_review'),generation_resolution)
        else:
            initial=copy.deepcopy(config)
            if dynamic:initial['runtime']['batch_size']=1
            config,geometry=resolve_batch_sizes(initial,source,rows)
            if dynamic:config['runtime']['batch_size']=requested_identity['config']['runtime']['batch_size']
            else:
                checked_lock(recipe_lock,source,config,rows,packet.get('runtime_continuation'),packet.get('runtime_continuation_review'))
                resolution={'identity':requested_identity,'effective_config':config,'resolution':geometry,'generation_guard_limits':guard_limits(config['runtime']['batch_size'])}
                _write(resolution_path,resolution,immutable=True)
        base={**requested_identity,'effective_config':config,'batch_resolution':_record(resolution_path)}if resolution is not None else None
        if(output/'registration.json').exists():
            reg=_read(output/'registration.json')
            if reg['identity']!=base:raise ValueError('resume configuration, dataset, source, or imported runtime differs')
            if(output/'completed.json').exists():
                result=_read(output/'completed.json')
                if result['registration_sha256']!=sha256_file(output/'registration.json'):raise ValueError('completed result registration differs')
                if result.get('checkpoint'):
                    saved=resolve_source(result['checkpoint'],local_files_only=True)
                    if saved.identity!=result['checkpoint_identity']:raise ValueError('completed checkpoint changed')
                return result
        if not(output/'export_intent.json').exists() and runtime_module is None:
            from .preflight import doctor,require_ready
            doctor_config=copy.deepcopy(config)
            if doctor_config['runtime']['batch_size']in(0,'auto'):doctor_config['runtime']['batch_size']=1
            require_ready(doctor(doctor_config,output=output,source=source,check_data=False,fetch_assets=True))
        if not(output/'export_intent.json').exists() and runtime_module is not None and hasattr(runtime_module,'preflight'):
            runtime_module.preflight(config,source,output)
        if any(not(p.parent/'released.json').exists()for p in(output/'logs/attempts').glob('*/started.json')):
            raise RuntimeError('prior allocation has no release receipt; reconcile ownership/cost before resuming')
        attempt=output/'logs/attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True)
        requested={str(torch.device(config['runtime']['device']))}if torch.device(config['runtime']['device']).type=='cuda'else set()
        sd=config.get('scorer',{}).get('kwargs',{}).get('device','same');sd=config['runtime']['device']if sd=='same'else sd
        if torch.device(sd).type=='cuda':requested.add(str(torch.device(sd)))
        if(output/'export_intent.json').exists():requested=set()  # CPU-only committed export recovery.
        start=_clock();_write(attempt/'started.json',{'started_epoch':start['epoch'],'clock':start,'pid':os.getpid(),'requested_cuda_devices':sorted(requested),'scope':'single-process requested-device occupancy; no external scheduler ownership attestation','external_allocation':external_allocation},immutable=True)
        def budget_guard():
            external_budget_check(external_allocation)
            now=_clock();starts=[_read(p)['clock']for p in(output/'logs/attempts').glob('*/started.json')]
            prior_rows,_=_allocation_rows(output);prior=sum(row['device_seconds']for row in prior_rows)
            elapsed=[_clock_elapsed(value,now)for value in starts]
            if max(elapsed)>budget['max_wall_seconds']or prior+_clock_elapsed(start,now)*len(requested)>budget['max_requested_gpu_seconds']:
                raise RuntimeError('registered cumulative wall/GPU budget exhausted')
        runtime=scorer=runner=None;released=None
        try:
            budget_guard()
            if(output/'export_intent.json').exists():
                digest=sha256_file(output/'registration.json');committed=_read(output/'export_intent.json')
                if committed['registration_sha256']!=digest:raise ValueError('export intent registration differs')
                runner=_Run.__new__(_Run);runner.source=source;runner.output=output;runner.validated=set();runner.digest=digest
                replacements=runner.replacements(committed['champion']);integrity.check_source(source,source_state,full=True);released=_clock()
                saved=_finish_export(source,output,replacements,committed['champion'])
                return _terminal(output,attempt,start,requested,released,digest,_export_result(output,digest,committed,saved))
            torch.manual_seed(config['runtime'].get('seed',0))
            runtime_loader=getattr(evaluator_module,'load_runtime',None)if evaluator_module else None
            loader_config=copy.deepcopy(config)
            if dynamic:loader_config['runtime']['batch_size']=packet['config']['runtime']['batch_size']
            runtime=runtime_module.load_runtime(loader_config,source,source_state)if runtime_module else (runtime_loader(source,config['runtime'],packet['evaluator_adapter']['scientific_registration'])if runtime_loader else load_runtime(source,config['runtime']))
            runtime_numerics_v1.apply(runtime,source,config['runtime'])
            runtime_phases_v1.prepare(runtime)
            runtime_autotune_v1.prepare(runtime,source,config['runtime'],output)
            scorer=scorer_factory(config.get('scorer',{}),runtime.device,admission=prepared_scorer)
            scorer_provenance.verify_loaded(scorer,scorer_provenance.authenticate(packet['scorer_admission'],config['scorer'],runtime.device))
            from .phase_handoff import PhaseHandoff
            handoff=PhaseHandoff(runtime,scorer,output,execution_registration,budget_guard)
            handoff.transition('target')
            if dynamic and resolution is None:
                runtime_phases_v1.select(runtime,'generation')
                chosen,generation_resolution=calibration.resolve(generation_policy,{**packet,'_execution_registration':execution_registration},source,runtime,scorer,output,budget_guard=budget_guard)
                config['runtime']['batch_size']=chosen
                checked_lock(recipe_lock,source,config,rows,packet.get('runtime_continuation'),packet.get('runtime_continuation_review'),generation_resolution)
                resolution={'identity':requested_identity,'effective_config':config,'resolution':geometry,'generation_resolution':generation_resolution,'generation_guard_limits':guard_limits(chosen)}
                _write(resolution_path,resolution,immutable=True)
                base={**requested_identity,'effective_config':config,'batch_resolution':_record(resolution_path)}
            reg={'state':'registered','identity':base,'scorer':scorer.identity,'adapter_writers':runtime.metadata,
                 'source_runtime_audit':getattr(runtime,'load_audit',None),'numerical_runtime_audit':runtime.numerical_runtime}
            _write(output/'registration.json',reg,immutable=True);digest=sha256_file(output/'registration.json')
            runner=_Run(config,rows,source,output,runtime,scorer,digest,retry_interrupted=retry_interrupted)
            runner.source_receipt=source_state;runner.model_lock=model_lock
            runner.budget_guard=budget_guard;runner.phase_handoff=handoff
            admission_policy=packet.get('scorer_batch_policy',config.get('scorer',{}).get('batch_admission',{}))
            if admission_policy.get('enabled',False):
                from . import scorer_admission
                runner.scorer_batch_size,runner.scorer_resolution,runner.scorer_geometry=scorer_admission.resolve(runner,admission_policy)
            if evaluator_module:runner.evaluator=evaluator_module.bind(runner,packet['evaluator_adapter']['scientific_registration'])
            runner.stage('capture');cache=runner.capture()
            if config['search']['route'] in ('bounded-common-v1','registered-specifications-v1'):
                from .common_recipe_v1 import attributed_cache
                cache=attributed_cache(runner,cache)
            supports=runner.supports(cache)
            baselines={}
            for split in (('validate',)if finite.selected(config)else('screen','validate')):
                runner.apply(None);runner.stage('baseline-'+split);baselines[split]=runner.evaluate(split,'source-'+source.identity)
            selected=(finite.execute if finite.selected(config)else execute)(runner,cache,supports,baselines)
            champion=selected['champion']
            if champion is None:
                runner.apply(None);_release(runtime,scorer);runtime=scorer=None;released=_clock()
                result={'state':'completed-no-valid-candidate','registration_sha256':digest,**selected,
                        'scientific_acceptance':'No candidate passed the consolidated development rule; source retained.'}
            else:
                committed={'registration_sha256':digest,**selected}
                _write(output/'export_intent.json',committed,immutable=True)
                if packet.get('defer_cpu_export')is True:
                    runner.apply(None);_release(runtime,scorer);runtime=scorer=None;runner.runtime=runner.scorer=None;released=_clock()
                    pending={'state':'cpu-export-pending','registration_sha256':digest,'export_intent':_record(output/'export_intent.json'),'runtime_released_epoch':released['epoch'],'model_calls_after_release':0}
                    _write(output/'cpu_export_ready.json',pending,immutable=True)
                    _write(output/'status.json',{'state':'cpu-export-pending','stage':'awaiting-cpu-export','registration_sha256':digest,'updated_epoch':released['epoch']})
                    return pending
                replacements=runner.replacements(champion);runner.apply(None);_release(runtime,scorer);runtime=scorer=None;runner.runtime=runner.scorer=None;released=_clock()
                integrity.check_source(source,source_state,full=True)
                runner.stage('export');saved=_finish_export(source,output,replacements,champion)
                result=_export_result(output,digest,committed,saved)
            return _terminal(output,attempt,start,requested,released,digest,result)
        except BaseException as exc:
            _write(output/'status.json',{'state':'blocked','error_type':type(exc).__name__,'updated_epoch':time.time()})
            if isinstance(exc,torch.OutOfMemoryError):
                raise RuntimeError('Device memory exhausted. Use --scorer-device cpu, reduce scorer/runtime batch sizes, or choose a device with enough memory; preserve this run and make an explicitly revised plan.')from exc
            raise
        finally:
            if runtime is not None or scorer is not None:_release(runtime,scorer)
            if not(attempt/'released.json').exists():
                end=released if released is not None else _clock()
                _record_release(attempt,start,requested,end)


def status(output):
    """Return only public aggregate status; never traverse private generations."""
    root=Path(output)
    if(root/'completed.json').exists():
        row=_read(root/'completed.json')
        return {k:row[k]for k in('state','candidate_configurations','distinct_screened_checkpoints','valid_finalists','checkpoint','checkpoint_identity','confirmation','quality_improvement','substantive_improvement','cost','scientific_acceptance')if k in row}
    return _read(root/'status.json')if(root/'status.json').exists()else{'state':'not-started'}


def export_run(output,destination):
    """Copy an already completed checkpoint with collision and hash checks."""
    output=Path(output).resolve();result=_read(output/'completed.json')
    if result['state']!='completed' or not result.get('checkpoint'):raise ValueError('run has no completed champion checkpoint')
    source=resolve_source(result['checkpoint'],local_files_only=True)
    if source.identity!=result['checkpoint_identity']:raise ValueError('completed checkpoint changed')
    destination=Path(destination).expanduser().absolute()
    if destination.exists()or destination.is_symlink():raise FileExistsError('export destination exists')
    if destination.resolve().is_relative_to(source.path)or source.path.is_relative_to(destination.resolve()):raise ValueError('export destination overlaps checkpoint')
    destination.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix='.'+destination.name+'.staging-',dir=destination.parent))
    try:
        for name,item in source.manifest['files'].items():
            target=temp/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source.path/name,target)
            if sha256_file(target)!=item['sha256']:raise ValueError('copied checkpoint file differs')
        saved=resolve_source(temp,local_files_only=True)
        if saved.identity!=source.identity:raise ValueError('copied checkpoint identity differs')
        os.replace(temp,destination)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True);raise
    receipt={'state':'exported','source_run':str(output),'destination':str(destination.resolve()),'checkpoint_identity':source.identity,'files':len(source.manifest['files'])}
    _write(output/'exports'/(_hash(str(destination.resolve()))+'.json'),receipt,immutable=True)
    return receipt


def export_candidate(plan_directory,spec_id,destination):
    """Materialize any predeclared finite-route candidate after terminal search.

    This CPU-only export preserves failed development controls for held-out
    comparisons. It never reranks or creates an unregistered candidate.
    Destination is a fresh artifact directory containing checkpoint/ and its
    independent serialized-value reload receipts.
    """
    from .cli import restore_plan,_source
    from .portable import REGISTERED_SCHEMA
    from . import registered_specifications_v1 as finite
    plan,packet=restore_plan(plan_directory);output=Path(packet['output'])
    if packet.get('schema')!=REGISTERED_SCHEMA or not finite.selected(packet['config']):raise ValueError('candidate export requires a registered finite search')
    rows=[json.loads(x)for x in _check(packet['development_data']).read_text().splitlines()if x.strip()]
    source=_source(packet);source.authenticate();bound=finite.binding(packet['config'],source,rows)
    matches=[x for x in bound['specifications']if x['id']==spec_id]
    if len(matches)!=1:raise ValueError('candidate spec was not predeclared')
    terminal=_read(output/'completed.json');digest=sha256_file(output/'registration.json');run_registration=_read(output/'registration.json')
    if run_registration.get('identity',{}).get('execution_registration')!=_record(Path(plan_directory)/'execution_registration.json'):raise ValueError('terminal search belongs to a different execution registration')
    review=_read(_check(run_registration['identity']['execution_review']))
    if review.get('decision')!='APPROVE'or not review.get('reviewer')or review.get('reviewer')in(packet.get('author'),review.get('author'))or review.get('execution_registration')!=run_registration['identity']['execution_registration']or review.get('recipe_lock')!=packet['recipe_lock']or review.get('code_sha256')!=packet['code_sha256']:raise ValueError('candidate export lacks original exact independent execution review')
    if terminal.get('state')not in('completed','completed-no-valid-candidate')or terminal.get('registration_sha256')!=digest:raise ValueError('candidate export requires an authenticated terminal search')
    alias=output/'runs/candidates'/(spec_id+'.json');candidate=_read(alias)
    expected={k:v for k,v in matches[0].items()if k!='expected_candidate_id'}
    if candidate.get('registration_sha256')!=digest or candidate.get('spec')!=expected or candidate.get('state')!='completed':raise ValueError('registered candidate is absent or is a no-op')
    destination=Path(destination).expanduser().resolve()
    if destination==source.path or destination.is_relative_to(source.path)or source.path.is_relative_to(destination):raise ValueError('candidate output overlaps source')
    if destination==output or destination.is_relative_to(output)or output.is_relative_to(destination):raise ValueError('candidate output overlaps search')
    runner=_Run(packet['config'],rows,source,output,None,None,digest)
    replacements=runner.replacements(candidate)
    intent={'schema':'sparbliteration.candidate-export/v1','plan':_record(Path(plan_directory)/'plan.json'),'execution_registration':_record(Path(plan_directory)/'execution_registration.json'),'source_identity':source.identity,'candidate':_record(alias),'destination':str(destination),'model_calls':0}
    destination.mkdir(parents=True,exist_ok=True)
    with(destination/'export.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _write(destination/'export_intent.json',intent,immutable=True)
        saved=_finish_export(source,destination,replacements,candidate)
        receipt={**intent,'state':'completed','checkpoint':str(saved.path),'checkpoint_identity':saved.identity,'changed_values':candidate['changed_weights'],'reload':_record(destination/'reload.json')}
        _write(destination/'completed.json',receipt,immutable=True)
    return receipt
