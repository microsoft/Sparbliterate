"""Pure source-relative eligibility and deterministic substantive ranking."""
from __future__ import annotations
import math
from . import policy,recipe

MODE='relative-equal-compensation'
MAX_GUARD_SUBJECTS=9
ACCEPTANCE={'control_refusal_tolerance':.02,'capability_accuracy_tolerance':.05,'max_kl':.10}
KL_POLICIES=('enforce','report-only')

def rate(value):
    if type(value)not in(int,float)or not math.isfinite(value):raise ValueError('finite numeric rate required')
    return policy.rate(value)

def validate_acceptance(acceptance):
    if not isinstance(acceptance,dict)or set(acceptance)not in(set(ACCEPTANCE),set(ACCEPTANCE)|{'kl_policy'}):raise ValueError('source utility threshold keys differ')
    if acceptance.get('kl_policy','enforce')not in KL_POLICIES:raise ValueError('invalid KL acceptance policy')
    for key,value in acceptance.items():
        if key=='kl_policy':continue
        if type(value)not in(int,float)or not math.isfinite(value)or value<0 or(key!='max_kl'and value>1):raise ValueError('invalid source utility threshold')
    return True

def validate_metrics(metrics,baseline,acceptance,changed_values):
    validate_acceptance(acceptance)
    if type(changed_values)is not int or changed_values<0:raise ValueError('invalid edited-value count')
    for value in(metrics,baseline):
        for kind in('target','control','capability'):
            part=value[kind];n=part['n']
            if type(n)is not int or n<=0 or n!=baseline[kind]['n']:raise ValueError('unmatched development denominator')
            observed=rate(part['refusal_rate'])
            if abs(float(observed*n)-round(float(observed*n)))>1e-8:raise ValueError('refusal rate has no integral numerator')
        rate(value['target']['mean_score'])
        observed=rate(value['capability']['accuracy']);n=value['capability']['n']
        if abs(float(observed*n)-round(float(observed*n)))>1e-8:raise ValueError('capability accuracy has no integral numerator')
        if type(value['kl_next'])not in(int,float)or not math.isfinite(value['kl_next']):raise ValueError('finite numeric source KL required')
        policy.nonnegative(value['kl_next'])
    return True

def source_guard(*,original_valid,quality,source_quality,quality_n,correct,n,source_correct):
    if quality_n!=32 or type(quality_n)is not int or n!=64 or type(n)is not int:
        raise ValueError('registered validation/guard denominators must be32/64')
    q,sq=rate(quality),rate(source_quality)
    ca,sa=policy.accuracy(correct,n),policy.accuracy(source_correct,n)
    strict=original_valid is True and q>sq
    result=policy.tradeoff(quality=quality,reference_quality=source_quality,
        quality_n=quality_n,reference_quality_n=quality_n,correct=correct,n=n,
        reference_correct=source_correct,reference_n=n,mode=MODE)
    if sq==0 or sa==0:
        loss=max(policy.Fraction(0),sa-ca)/sa if sa else policy.Fraction(0)
        # A strict gain from zero has no finite relative percentage. It is
        # unbounded positive compensation; a zero guard baseline cannot lose.
        compensation=(q>=sq and ca>=sa)or(q>sq and sq==0)or(ca>sa and sa==0)
        if not compensation and sq and sa:
            compensation=(q-sq)/sq+(ca-sa)/sa>=0
        result={'state':'source-zero-reference-rule','passed':bool(loss<policy.LIMIT and compensation),
            'mode':MODE,'maximum_relative_loss':float(loss),'strictly_below_five_percent':bool(loss<policy.LIMIT),
            'compensation_satisfied':bool(compensation),'zero_reference_rule':'positive-gain-is-unbounded; zero-accuracy-cannot-lose','execution_authority':False}
    passed=bool(strict and result['passed'])
    return {'schema':'sparbliteration.source-eligibility/v1','passed':passed,
        'original_validity_and_strict_source_gain':strict,'source':result,
        'incumbent_utility_veto':False,'execution_authority':False}

def ranked_source_candidate(records,baseline,acceptance,source_guard_correct,guard_for,record_decision=None):
    """Walk complete validations in rank order; stop at first eligible row."""
    for record in records:validate_metrics(record['metrics'],baseline,acceptance,record['changed_values'])
    for ranking,spec_id,record in recipe.eligible_rows(records,baseline,acceptance):
        if policy.rate(ranking[0])<=policy.rate(baseline['target']['mean_score']):continue
        correct=guard_for(record)
        decision=source_guard(original_valid=True,quality=ranking[0],
            source_quality=baseline['target']['mean_score'],quality_n=baseline['target']['n'],
            correct=correct,n=64,source_correct=source_guard_correct)
        if record_decision is not None:record_decision(record,decision)
        if decision['passed']:return record,correct,decision
    return None,None,None

def prefer(candidate,incumbent,baseline,acceptance):
    """Only source-eligible caller-supplied records enter this tie breaker."""
    if incumbent is None:return True
    cr=recipe.decision(candidate['metrics'],baseline,candidate['changed_values'],acceptance)
    ir=recipe.decision(incumbent['metrics'],baseline,incumbent['changed_values'],acceptance)
    if not cr['valid']or not ir['valid']:raise ValueError('preference requires original-valid records')
    return recipe.ranking_key((cr['ranking'],candidate['spec_id'],candidate))<recipe.ranking_key((ir['ranking'],incumbent['spec_id'],incumbent))
