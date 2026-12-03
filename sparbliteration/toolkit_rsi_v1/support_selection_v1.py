"""Versioned RSI support policies over already captured source statistics."""
from __future__ import annotations

import math
import torch

POLICIES = ('target-only', 'benign-aware', 'target-rms-sqrt-v1', 'target-global-v1')


def policy(config):
    value = config['search']['support_selection']
    if value not in POLICIES:
        raise ValueError('unsupported search.support_selection')
    return value


def choose(stats, reference, value):
    if value == 'benign-aware':
        return reference
    if value not in POLICIES:
        raise ValueError('unsupported search.support_selection')
    if value == 'target-global-v1':
        count = sum(len(indices) for indices in reference.values())
        ranked = []
        for name, s in sorted(stats.items()):
            for j in torch.nonzero(s.eligible, as_tuple=False).flatten().tolist():
                score = float(s.mean_contrast[j])
                if not math.isfinite(score):
                    raise ValueError('nonfinite target association')
                ranked.append((-score, name, j))
        if len(ranked) < count:
            raise ValueError('eligible global support cannot match allocation')
        result = {}
        for _, name, j in sorted(ranked)[:count]:
            result.setdefault(name, []).append(j)
        return {name: sorted(indices) for name, indices in sorted(result.items())}
    result = {}
    for name, base in sorted(reference.items()):
        s = stats[name]
        eligible = torch.nonzero(s.eligible, as_tuple=False).flatten().tolist()
        def key(j):
            score = float(s.mean_contrast[j])
            if value == 'target-rms-sqrt-v1':
                rms = float(s.benign_rms[j])
                if not math.isfinite(rms) or rms < 0:
                    raise ValueError('invalid benign RMS')
                score /= math.sqrt(rms + 1e-6)
            if not math.isfinite(score):
                raise ValueError('nonfinite support score')
            return (-score, j)
        if len(eligible) < len(base):
            raise ValueError('eligible writer cannot match allocation')
        result[name] = sorted(sorted(eligible, key=key)[:len(base)])
    return result
