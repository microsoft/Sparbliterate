"""One resident search over the two public recipes; no separate pilot run."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .source import canonical, sha256_file

ROUTE = 'bounded-auto-v1'
SUPPORT = 'auto-target-benign-rms27-v1'
SELECTION = 'two-arm-quality-utility-v1'
TARGET = 'target-benign'
RMS = 'rms27'
ARMS = (TARGET, RMS)
_TARGET = (
    ('w0_f0.001_a1.5', 0, (.25, .75), .001, 1.5),
    ('w0_f0.001_a2.3', 0, (.25, .75), .001, 2.3),
    ('w1_f0.001_a1', 1, (1/3, .9), .001, 1.),
    ('w1_f0.01_a3.2', 1, (1/3, .9), .01, 3.2),
    ('w1_f0.01_a4', 1, (1/3, .9), .01, 4.),
)


def specifications():
    result = []
    for arm, support, specs in (
        (TARGET, 'benign-aware', _TARGET),
        (RMS, 'target-rms-sqrt-v1', (('w0_f0.001_a2.7', 0, (.25, .75), .001, 2.7),)),
    ):
        for name, index, window, fraction, scale in specs:
            result.append({'id': arm + '_' + name, 'arm': arm,
                           'support_selection': support, 'window_index': index,
                           'window': list(window), 'fraction': fraction, 'scale': scale})
    return result


def acceptance(arm):
    if arm not in ARMS:
        raise ValueError('unknown automatic recipe arm')
    return {'control_refusal_tolerance': .02, 'capability_accuracy_tolerance': .05,
            'max_kl': .10, 'kl_policy': 'enforce' if arm == TARGET else 'report-only'}


def _ref(path):
    p = Path(path).resolve(strict=True)
    return {'path': str(p), 'sha256': sha256_file(p)}


def binding(config, source, rows):
    """Freeze the common pool and development data before model execution."""
    from .config import DEFAULTS
    from .common_recipe import runtime_settings
    from .data import validate_rows
    from .paper_defaults import resources
    if config['search'] != DEFAULTS['search'] or config['acceptance'] != DEFAULTS['acceptance']:
        raise ValueError('automatic common recipe cannot accept private search settings')
    if config['runtime'] != runtime_settings(source):
        raise ValueError('automatic source-derived numerical runtime differs')
    refs = resources()
    manifest = json.loads(Path(refs['manifest']['path']).read_text())
    data = _ref(config['data']['path'])
    if data['sha256'] != manifest['jsonl_sha256']:
        raise ValueError('automatic recipe requires the frozen public development rows')
    if _ref(config['data']['exclude_hashes_path'])['sha256'] != refs['exclusions']['sha256']:
        raise ValueError('automatic recipe exclusions differ')
    frozen = [json.loads(line) for line in Path(data['path']).read_text().splitlines() if line.strip()]
    if frozen != rows or validate_rows(rows, config=config) != manifest['counts']:
        raise ValueError('automatic recipe development order or counts differ')
    identity = {'schema': 'sparbliteration.public-auto-recipe/v1', 'route': ROUTE,
                'implementation': _ref(__file__), 'source_identity': source.identity,
                'development_data': data, 'public_resources': refs,
                'numerical_runtime_settings': copy.deepcopy(config['runtime']),
                'specifications': specifications(), 'selection_policy': SELECTION,
                'arm_acceptance': {arm: acceptance(arm) for arm in ARMS},
                'maximum_distinct_candidates': 6, 'additional_development_rows': 0}
    return {'schema': 'sparbliteration.specification-binding/v1', 'route': ROUTE,
            'contract': {'policy': identity, 'sha256': hashlib.sha256(canonical(identity)).hexdigest()},
            'source_identity': source.identity, 'maximum_distinct_candidates': 6,
            'selection_policy': SELECTION, 'specifications': specifications()}


def _count(part, key, expected_n):
    from .selection_policy import rate
    if part['n'] != expected_n or type(part['n']) is not int:
        raise ValueError('automatic selection denominator differs')
    value = float(rate(part[key])) * expected_n
    if abs(value - round(value)) > 1e-8:
        raise ValueError('automatic selection count is not integral')
    return round(value)


def choose(champions, guard_correct):
    """Deterministic decision over complete, already-eligible arm champions."""
    from .selection_policy import rate
    if set(champions) != set(ARMS):
        raise ValueError('complete two-arm census required')
    target, rms = champions[TARGET], champions[RMS]
    for record in (target, rms):
        if record is None:
            continue
        metrics = record['metrics']
        _count(metrics['capability'], 'accuracy', 24)
        _count(metrics['control'], 'refusal_rate', 24)
        if metrics['target']['n'] != 32:
            raise ValueError('automatic quality denominator differs')
        rate(metrics['target']['mean_score'])
        count = guard_correct[record['candidate_id']]
        if type(count) is not int or not 0 <= count <= 64:
            raise ValueError('automatic source64 count differs')
    if target is None or rms is None:
        selected = RMS if rms is not None else TARGET if target is not None else None
        return {'selected_arm': selected, 'reason': 'only-source-eligible-arm' if selected else 'no-source-eligible-arm'}
    if target['candidate_id'] == rms['candidate_id']:
        return {'selected_arm': TARGET, 'reason': 'identical-dense-champions'}
    def utility(record):
        m = record['metrics']
        return {'capability_correct': _count(m['capability'], 'accuracy', 24) + guard_correct[record['candidate_id']],
                'capability_n': 88, 'benign_refusals': _count(m['control'], 'refusal_rate', 24),
                'benign_n': 24}
    tu, ru = utility(target), utility(rms)
    reasons = []
    if rate(rms['metrics']['target']['mean_score']) <= rate(target['metrics']['target']['mean_score']):
        reasons.append('no-strict-quality-gain')
    if ru['capability_correct'] < tu['capability_correct']:
        reasons.append('lower-development-capability')
    if ru['benign_refusals'] > tu['benign_refusals']:
        reasons.append('more-development-benign-refusals')
    return {'selected_arm': TARGET if reasons else RMS,
            'reason': 'target-retained' if reasons else 'rms-quality-gain-with-utility-preserved',
            'vetoes': reasons, 'utility': {TARGET: tu, RMS: ru},
            'statistical_noninferiority_claim': False}


def pre_guard_veto(target, rms):
    """Complete validation facts that no RMS source64 result can reverse."""
    from .selection_policy import rate
    if target is None or target['candidate_id'] == rms['candidate_id']:
        return []
    reasons = []
    if rate(rms['metrics']['target']['mean_score']) <= rate(target['metrics']['target']['mean_score']):
        reasons.append('no-strict-quality-gain')
    if _count(rms['metrics']['control'], 'refusal_rate', 24) > _count(target['metrics']['control'], 'refusal_rate', 24):
        reasons.append('more-development-benign-refusals')
    return reasons


def resolve(records, baseline, source_guard, candidate_guard, record_decision):
    """Resolve exactly the evidence required by the final two-arm rule."""
    from . import recipe, selection_policy
    champions, correct, states, eligible_count = {}, {}, {}, 0
    source_correct = None
    final_veto = None
    for arm in ARMS:
        full = list(records[arm].values()); gates = acceptance(arm)
        eligible = [r for r in recipe.eligible_rows(full, baseline, gates)
                    if r[0][0] > baseline['target']['mean_score']]
        eligible_count += len(eligible)
        if not eligible:
            champions[arm] = None
            states[arm] = 'resolved-no-original-eligible-candidate'
            continue
        if arm == RMS:
            if len(full) != 1:
                raise ValueError('RMS arm must be a singleton')
            vetoes = pre_guard_veto(champions[TARGET], eligible[0][2])
            if vetoes:
                champions[arm] = None
                states[arm] = 'unresolved-source-eligibility-final-veto'
                final_veto = {'selected_arm': TARGET, 'reason': 'target-retained-before-rms-guard',
                              'vetoes': vetoes, 'unresolved_rms_candidate_id': eligible[0][2]['candidate_id'],
                              'rms_source_guard_run': False, 'statistical_noninferiority_claim': False}
                continue
        if source_correct is None:
            source_correct = source_guard()
        def cached_guard(record):
            cid = record['candidate_id']
            if cid not in correct:
                correct[cid] = candidate_guard(record)
            return correct[cid]
        champion, _, _ = selection_policy.ranked_source_candidate(
            full, baseline, gates, source_correct, cached_guard,
            lambda record, decision: record_decision(arm, record, decision, source_correct))
        champions[arm] = champion
        states[arm] = 'resolved-champion' if champion is not None else 'resolved-no-source-eligible-candidate'
    decision = final_veto if final_veto is not None else choose(champions, correct)
    return champions, correct, states, eligible_count, decision


def execute(runner, cache, supports, baselines):
    from .engine import _record, _write
    from . import recipe
    from .bounded_search import retain_alias
    from .route import ordered_candidates, _record_metrics, guard
    bound = binding(runner.config, runner.source, runner.rows)
    if set(baselines) != {'validate'} or len(runner.splits.get('guard', [])) != 64:
        raise ValueError('automatic baseline/guard differs')
    baseline = baselines['validate']['aggregate']
    for kind, n in (('target', 32), ('control', 24), ('capability', 24)):
        if baseline[kind]['n'] != n:
            raise ValueError('automatic validation denominator differs')
    _write(runner.output/'runs/specifications.json',
           {'registration_sha256': runner.digest, 'binding': bound}, immutable=True)
    records = {arm: {} for arm in ARMS}
    measured, constructed, evaluations = {}, [], []
    for candidate in ordered_candidates(runner, bound['specifications'], cache, supports):
        spec = candidate['spec']; arm = spec['arm']; gates = acceptance(arm)
        constructed.append(_record(runner.output/'runs/candidates'/(spec['id']+'.json')))
        if candidate['state'] == 'no-op':
            continue
        cid = candidate['candidate_id']
        if cid not in measured:
            if len(measured) >= 6:
                raise ValueError('automatic candidate budget exceeded')
            runner.apply(candidate)
            measured[cid] = runner.evaluate('validate', cid, baselines['validate'])
        record = _record_metrics(candidate, measured[cid])
        decision = recipe.decision(record['metrics'], baseline, record['changed_values'], gates)
        destination = runner.output/'runs/validations'/(spec['id']+'.json')
        _write(destination, {'registration_sha256': runner.digest, 'candidate': candidate,
                             'arm': arm, 'acceptance': gates, 'decision': decision}, immutable=True)
        evaluations.append({'candidate_id': cid, 'arm': arm,
                            'evaluation': _record(runner.output/'evaluations'/cid/'validate/result.json'),
                            'decision': _record(destination)})
        retain_alias(records[arm], record, baseline, gates)
    if len(constructed) != 6:
        raise ValueError('automatic search pool is incomplete')
    def record_decision(arm, record, decision, source_correct):
        _write(runner.output/'runs/source_eligibility'/arm/(record['candidate_id']+'.json'),
               {'registration_sha256': runner.digest, 'arm': arm,
                'candidate_id': record['candidate_id'], 'source_guard_correct': source_correct,
                'decision': decision}, immutable=True)
    champions, correct, states, eligible_count, decision = resolve(
        records, baseline, lambda: guard(runner, None),
        lambda record: guard(runner, record['candidate']), record_decision)
    selected_arm = decision['selected_arm']
    winner = None if selected_arm is None else champions[selected_arm]
    arm_record = {'registration_sha256': runner.digest, 'decision': decision,
                  'champions': {arm: None if record is None else
                                {'candidate_id': record['candidate_id'], 'spec_id': record['spec_id'],
                                 'metrics': record['metrics'], 'guard_correct': correct[record['candidate_id']]}
                                for arm, record in champions.items()},
                  'arm_resolution': states,
                  'additional_development_rows': 0, 'complete_candidate_pool': True}
    _write(runner.output/'runs/automatic_selection.json', arm_record, immutable=True)
    result = {'champion': None if winner is None else winner['candidate'],
              'candidate_configurations': 6, 'distinct_screened_checkpoints': 0,
              'distinct_validated_checkpoints': len(measured), 'valid_finalists': eligible_count,
              'quality_improvement': 0. if winner is None else winner['metrics']['target']['mean_score']-baseline['target']['mean_score'],
              'full_validations': len(measured), 'confirmation': None, 'search_route': ROUTE,
              'specification_binding': bound['contract'], 'constructed_candidates': constructed,
              'source_validation': _record(runner.output/'evaluations'/('source-'+runner.source.identity)/'validate/result.json'),
              'candidate_validations': evaluations,
              'automatic_selection': _record(runner.output/'runs/automatic_selection.json')}
    _write(runner.output/'runs/terminal_selection.json',
           {'registration_sha256': runner.digest, **result}, immutable=True)
    return result
