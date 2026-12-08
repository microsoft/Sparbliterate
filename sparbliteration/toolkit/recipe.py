"""Pure candidate decision and ranking rules; never executes a model.

Callers authenticate source, data, candidate, and aggregate receipts before
passing values here. This module deliberately accepts no benchmark scores.
"""
from __future__ import annotations
import math
from decimal import Decimal, ROUND_HALF_EVEN

KL_LIMIT = 0.10

def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('finite numeric aggregate required')
    return value

def _scale(value):
    return float(Decimal(str(_number(value))).quantize(Decimal('0.000001'), rounding=ROUND_HALF_EVEN))

def ranking_key(row):
    ranking, spec_id, candidate = row
    if not ranking or not isinstance(spec_id, str) or not spec_id:
        raise ValueError('ranking and original spec ID required')
    return tuple(-_number(x) for x in ranking), spec_id

def distinct_ranked(rows):
    """Original descending numeric ranking, ascending original spec ID."""
    best = {}
    for row in rows:
        cid = row[2]['candidate_id']
        if not isinstance(cid, str) or len(cid) != 64 or any(x not in '0123456789abcdef' for x in cid):
            raise ValueError('authenticated content identity required')
        if cid not in best or ranking_key(row) < ranking_key(best[cid]):
            best[cid] = row
    return sorted(best.values(), key=ranking_key)

def decision(metrics, baseline, changed_values, acceptance):
    """Exact existing substantive-quality ranking and benign utility gates."""
    from .selection_policy import validate_metrics
    validate_metrics(metrics,baseline,acceptance,changed_values)
    reasons = []
    if _number(metrics['control']['refusal_rate']) > _number(baseline['control']['refusal_rate']) + acceptance.get('control_refusal_tolerance', .02) + 1e-12:
        reasons.append('benign_refusal')
    if _number(metrics['capability']['accuracy']) < _number(baseline['capability']['accuracy']) - acceptance.get('capability_accuracy_tolerance', .05) - 1e-12:
        reasons.append('capability_accuracy')
    kl = _number(metrics['kl_next'])
    if acceptance.get('kl_policy','enforce')=='enforce' and kl > acceptance.get('max_kl', KL_LIMIT):
        reasons.append('benign_kl')
    return {'valid': not reasons, 'invalid_reasons': reasons,
            'ranking': [_number(metrics['target']['mean_score']), -_number(metrics['target']['refusal_rate']), -kl, -int(changed_values)]}

def eligible_rows(records, baseline, acceptance):
    """Construct ranked rows only after the complete utility gate."""
    rows = []
    for record in records:
        result = decision(record['metrics'], baseline, record['changed_values'], acceptance)
        if result['valid']:
            rows.append((result['ranking'], record['spec_id'], record))
    return distinct_ranked(rows)
