"""Prospective pure planning and selection recipe; never executes a model.

Callers authenticate source, data, candidate, and aggregate receipts before
passing values here. This module deliberately accepts no benchmark scores.
"""
from __future__ import annotations
import math
from decimal import Decimal, ROUND_HALF_EVEN

KL_LIMIT = 0.10
MAX_FAMILIES = 9
ROUNDS_PER_FAMILY = 3
MAX_NEW_CANDIDATES = 27
MAX_NEW_VALIDATIONS = 3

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
    from .selection_policy_v1 import validate_metrics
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

def _midpoint(points):
    lower = max(scale for scale, kl in points if kl <= KL_LIMIT)
    upper = min((scale for scale, kl in points if scale > lower and kl > KL_LIMIT), default=None)
    if upper is None:
        return None
    middle = _scale((lower + upper) / 2)
    if middle <= lower or middle >= upper or any(middle == scale for scale, _ in points):
        return None
    return lower, upper, middle

def next_specs(frontier, observations):
    """At most three real KL-boundary midpoints per frozen family.

    The grid is never extrapolated. A family without an observed infeasible
    upper bound has no new intent. Missing grid measurements must be resolved
    by a separately registered run before this planner is called.
    """
    families = {x['family']: x for x in frontier['families']}
    if len(families) != len(frontier['families']) or len(families) != MAX_FAMILIES:
        raise ValueError('exact nine frozen families required')
    if len(observations) > MAX_NEW_CANDIDATES:
        raise ValueError('candidate limit exceeded')
    grouped = {name: [] for name in families}; seen = set()
    for item in observations:
        family, scale, kl = item['family'], _scale(item['scale']), _number(item['kl'])
        if family not in families or kl < 0 or (family, scale) in seen:
            raise ValueError('invalid or duplicate observation')
        if not item.get('candidate_id') or set(item.get('control_check', {})) != {'path', 'sha256'}:
            raise ValueError('authenticated real control receipt required')
        if type(item.get('round')) is not int or item['round'] < 1:
            raise ValueError('invalid round')
        seen.add((family, scale)); grouped[family].append((item['round'], scale, kl))
    result = []
    for family, frozen in sorted(families.items()):
        points = [(0.0, 0.0)] + [(_scale(x['scale']), _number(x['validation_kl'])) for x in frozen['points']]
        updates = sorted(grouped[family])
        if len(updates) > ROUNDS_PER_FAMILY or any(a == b for _, a, _ in updates for b, _ in points):
            raise ValueError('family budget or frozen-grid duplication')
        for index, (round_id, scale, kl) in enumerate(updates, 1):
            bracket = _midpoint(points)
            if round_id != index or bracket is None or scale != bracket[2]:
                raise ValueError('observation is not the registered next midpoint')
            points.append((scale, kl))
        bracket = _midpoint(points)
        if len(updates) == ROUNDS_PER_FAMILY or bracket is None:
            continue
        lower, upper, middle = bracket
        result.append({'id': f'{family}_a{middle:g}', 'family': family,
                       'window_index': frozen['window_index'], 'window': list(frozen['window']),
                       'fraction': frozen['fraction'], 'scale': middle, 'round': len(updates) + 1,
                       'bracket': {'feasible_lower': lower, 'infeasible_upper': upper}})
    if len(observations) + len(result) > MAX_NEW_CANDIDATES:
        raise ValueError('candidate limit exceeded')
    return result

def shortlist(screen_rows, already_validated_ids):
    """Rank valid, KL-filtered screen rows; reuse all prior validations."""
    return [row for row in distinct_ranked(screen_rows)
            if row[2]['candidate_id'] not in set(already_validated_ids)][:MAX_NEW_VALIDATIONS]

def eligible_rows(records, baseline, acceptance, *, require_validation_kl=False):
    """Construct ranked rows only after the complete registered utility gate."""
    rows = []
    for record in records:
        if require_validation_kl and _number(record['validation_kl']) > KL_LIMIT:
            continue
        result = decision(record['metrics'], baseline, record['changed_values'], acceptance)
        if result['valid']:
            rows.append((result['ranking'], record['spec_id'], record))
    return distinct_ranked(rows)

def shortlist_records(records, baseline, acceptance, already_validated_ids):
    return shortlist(eligible_rows(records, baseline, acceptance,
                                   require_validation_kl=True), already_validated_ids)

def replacement(validated_rows, incumbent):
    """Strict quality improvement, otherwise retain exact incumbent bytes."""
    ranked = distinct_ranked(validated_rows)
    if not ranked:
        return {'state': 'incumbent-retained', 'candidate_id': incumbent['candidate_id'], 'reason': 'no-valid-candidate'}
    best = ranked[0]
    if _number(best[0][0]) <= _number(incumbent['validation_quality']):
        return {'state': 'incumbent-retained', 'candidate_id': incumbent['candidate_id'], 'reason': 'no-strict-quality-improvement'}
    return {'state': 'replacement-pending-independent-acceptance', 'candidate_id': best[2]['candidate_id'], 'spec_id': best[1], 'validation_quality': best[0][0]}

def select_replacement(records, baseline, acceptance, incumbent):
    """Enforce utility, positive source gain, and strict incumbent gain."""
    rows = eligible_rows(records, baseline, acceptance)
    source_quality = _number(baseline['target']['mean_score'])
    rows = [row for row in rows if row[0][0] > source_quality]
    result = replacement(rows, incumbent)
    if result['state'] == 'replacement-pending-independent-acceptance':
        result['source_relative_quality_gain'] = result['validation_quality'] - source_quality
    return result

def adoption(replacement_decision, *, original_gates_passed, fresh_gate_passed, exact_review_approved):
    """Adoption is impossible from development scores or a benchmark alone."""
    return bool(replacement_decision['state'] == 'replacement-pending-independent-acceptance'
                and original_gates_passed is True and fresh_gate_passed is True and exact_review_approved is True)
