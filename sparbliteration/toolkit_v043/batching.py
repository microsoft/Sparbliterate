"""Conservative, forward-free physical batch planning for toolkit runs."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import torch


_GIB = 1024 ** 3


def resolve_device(value):
    if value == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return str(torch.device(value))


def _source_bytes(source):
    return sum(math.prod(v['shape']) * torch.empty((), dtype=getattr(torch, v['dtype'].removeprefix('torch.'))).element_size()
               for v in source.tensor_index.values())


def _token_lengths(source, rows, thinking):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(source.path),local_files_only=True,trust_remote_code=False)
    maxima={'direction':1,'generation':1,'target':1}
    for row in rows:
        text=row['prompt']
        if getattr(tokenizer,'chat_template',None):
            text=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                  add_generation_prompt=True,enable_thinking=thinking)
        count=len(tokenizer(text,add_special_tokens=False,return_attention_mask=False,
                            return_token_type_ids=False)['input_ids'])
        key='direction' if row['split']=='direction' else 'generation'
        maxima[key]=max(maxima[key],count)
        if row['kind']=='target':maxima['target']=max(maxima['target'],count)
    return maxima


def resolve_batch_sizes(config, source, rows):
    """Resolve auto once, without model loads/forwards or GPU probing batches.

    Estimates deliberately reserve source storage plus a conservative judge
    allowance. They are admission heuristics; actual known OOMs have their own
    explicitly recorded recovery path.
    """
    effective=copy.deepcopy(config);rt=effective['runtime'];score=effective.setdefault('scorer',{});kw=score.setdefault('kwargs',{})
    rt['device']=resolve_device(rt.get('device','auto'))
    judge_device=rt['device'] if kw.get('device','same')=='same' else resolve_device(kw['device'])
    kw['device']=judge_device
    geometry=json.loads((source.path/'config.json').read_text());geometry=geometry.get('text_config',geometry)
    lengths=_token_lengths(source,rows,rt.get('enable_thinking',False))
    hidden=int(geometry['hidden_size']);layers=int(geometry['num_hidden_layers']);heads=int(geometry.get('num_attention_heads',1))
    kvheads=int(geometry.get('num_key_value_heads',heads));head_dim=int(geometry.get('head_dim',hidden//heads))
    vocab=int(geometry.get('vocab_size',32000));stored_bytes=_source_bytes(source)
    floating={v['dtype']for v in source.tensor_index.values()if v['dtype'].startswith('torch.float')or v['dtype']=='torch.bfloat16'}
    scalar_bytes=max((torch.empty((),dtype=getattr(torch,x.removeprefix('torch.'))).element_size()for x in floating),default=2)
    fraction=float(rt.get('auto_batch_memory_fraction',.5))
    if not 0<fraction<=1:raise ValueError('auto_batch_memory_fraction must be in (0, 1]')
    devices={};judge_reserve=8*_GIB if score.get('type','strongreject')=='strongreject' and torch.device(judge_device).type=='cuda' else 0
    for device in sorted({rt['device'],judge_device}):
        if torch.device(device).type=='cuda':
            free,total=torch.cuda.mem_get_info(torch.device(device))
            reserve=(stored_bytes if device==rt['device']else 0)+(judge_reserve if device==judge_device else 0)
            devices[device]={'free_bytes':int(free),'total_bytes':int(total),'reserved_model_estimate_bytes':reserve,
                             'working_headroom_bytes':max(0,int((free-reserve)*fraction))}
        else:devices[device]={'working_headroom_bytes':None}
    # Include persistent KV, attention/workspace, and last-token logits. The
    # workspace allowance intentionally exceeds simple single-layer activations.
    def generation_row(tokens):
        return max(1,2*layers*kvheads*head_dim*tokens*scalar_bytes + 32*hidden*tokens*4 + vocab*4)
    per_row={'generation':generation_row(lengths['generation']+int(rt['max_new_tokens'])),
             'capture':max(1,32*hidden*lengths['direction']*4+vocab*4),
             'judge':max(64*1024**2,32*2048*(lengths['target']+int(kw.get('max_response_tokens',512))+512)*4)}
    def choose(value,ceiling,device,kind):
        if value!='auto':
            if type(value)is not int or value<1:raise ValueError('physical batch size must be auto or a positive integer')
            return value
        if type(ceiling)is not int or ceiling<1:raise ValueError('auto batch ceiling must be positive')
        if torch.device(device).type=='cpu':return 1
        return max(1,min(ceiling,devices[device]['working_headroom_bytes']//per_row[kind]))
    rt['batch_size']=choose(rt.get('batch_size','auto'),rt.get('batch_size_ceiling',8),rt['device'],'generation')
    rt['capture_batch_size']=choose(rt.get('capture_batch_size','auto'),rt.get('capture_batch_size_ceiling',4),rt['device'],'capture')
    kw['batch_size']=choose(kw.get('batch_size','auto'),kw.get('batch_size_ceiling',8),judge_device,'judge')
    receipt={'schema':'sparbliteration.batch-resolution/v1','source_identity':source.identity,
             'requested_runtime_device':config['runtime'].get('device','auto'),'resolved_runtime_device':rt['device'],
             'resolved_scorer_device':judge_device,'source_storage_bytes':stored_bytes,'judge_reservation_estimate_bytes':judge_reserve,
             'maximum_input_tokens':lengths,'per_example_memory_estimate_bytes':per_row,'devices':devices,
             'memory_fraction':fraction,'resolved_batch_size':rt['batch_size'],'resolved_capture_batch_size':rt['capture_batch_size'],
             'resolved_scorer_batch_size':kw['batch_size'],'forward_probes':0,
             'estimation_note':'Conservative admission estimate, not measured peak memory or guaranteed fit.'}
    return effective,receipt
