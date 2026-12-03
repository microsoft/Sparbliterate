"""Fail-closed fixed scientific grouping, separate from throughput policy."""
from __future__ import annotations

DEFAULTS={'target_generation':8,'guard_generation':8,'control_logp':8,'judge_inner':8,'judge_outer':8}
POLICY={'schema':'sparbliteration.decision-batches/v1',
    'row_order':'registered-contiguous','short_final_batch':'allowed',
    'automatic_regrouping':False,'oom':'record-and-fail-closed',
    'throughput_equivalence':'requires-separate-reviewed-scientific-continuation'}

def validate(config,source_identity):
    rt=config['runtime'];sc=config['scorer'];kw=sc['kwargs'];ad=sc['batch_admission']
    sizes={'target_generation':rt['batch_size'],'guard_generation':rt['batch_size'],
        'control_logp':rt.get('control_batch_size',8),'capture':rt['capture_batch_size'],
        'judge_inner':kw.get('batch_size'),'judge_outer':kw.get('batch_size')}
    if any(type(v)is not int or v<1 for v in sizes.values()):raise ValueError('decision grouping must be an explicitly frozen positive integer')
    if type(ad.get('enabled'))is not bool or ad.get('max_batch_size')!=sizes['judge_outer']or(ad['enabled']is False and sc.get('type','strongreject')!='callable'):
        raise ValueError('scorer admission must test exactly the frozen scientific grouping')
    if not isinstance(source_identity,str)or len(source_identity)!=64 or any(x not in'0123456789abcdef'for x in source_identity):raise ValueError('decision grouping requires the immutable source identity')
    return {**POLICY,**sizes,'source_identity':source_identity,'scorer_memory_admission':'fixed-group-two-probe'if ad['enabled']else'explicit-callable-unprobed'}
