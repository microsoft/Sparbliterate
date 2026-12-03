"""Pure proposed compensation-aware midpoint selection; grants no authority."""
import hashlib
import importlib.util
import math
from pathlib import Path

from . import policy
MODE = 'relative-equal-compensation'

def _valid(*, original_utility_valid, distinct, quality, source_quality,
           incumbent_quality, quality_n, validation_kl, source_guard_correct,
           incumbent_guard_correct, guard_n):
    rates = (quality, source_quality, incumbent_quality)
    counts = (source_guard_correct, incumbent_guard_correct)
    return (original_utility_valid is True and distinct is True
        and type(quality_n) is int and quality_n == 32
        and type(guard_n) is int and guard_n == 64
        and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in rates)
        and all(type(x) is int and 0 <= x <= 64 for x in counts)
        and type(validation_kl) in (int, float) and math.isfinite(validation_kl)
        and 0 <= validation_kl <= .10 and quality > source_quality)

def decide(*, original_utility_valid, distinct, quality, source_quality,
           incumbent_quality, quality_n=32, validation_kl,
           guard_correct, source_guard_correct, incumbent_guard_correct,
           guard_n=64):
    values = dict(original_utility_valid=original_utility_valid, distinct=distinct,
        quality=quality, source_quality=source_quality, incumbent_quality=incumbent_quality,
        quality_n=quality_n, validation_kl=validation_kl,
        source_guard_correct=source_guard_correct,
        incumbent_guard_correct=incumbent_guard_correct, guard_n=guard_n)
    if not _valid(**values) or type(guard_correct) is not int or not 0 <= guard_correct <= 64:
        return {'decision':'retain-incumbent','passed':False,'state':'blocked-invalid-or-original-gate',
                'execution_authority':False}
    common = dict(quality=quality, quality_n=32, reference_quality_n=32,
        correct=guard_correct, n=64, reference_n=64, mode=MODE)
    source = policy.tradeoff(reference_quality=source_quality,
        reference_correct=source_guard_correct, **common)
    incumbent = policy.tradeoff(reference_quality=incumbent_quality,
        reference_correct=incumbent_guard_correct, **common)
    strict_gain = quality > incumbent_quality or guard_correct > incumbent_guard_correct
    passed = source['passed'] and incumbent['passed'] and strict_gain
    return {'decision':'replace-incumbent' if passed else 'retain-incumbent',
            'passed':passed,'state':'prospective-replacement-eligible' if passed else 'prospective-incumbent-retained',
            'original_source_utility_kl_gates_passed':True,'strict_incumbent_gain':strict_gain,
            'source':source,'incumbent':incumbent,'execution_authority':False}

def nominate(**values):
    """A missing fixed guard is worthwhile only if its maximum can qualify."""
    result = decide(guard_correct=64, **values)
    return {'nominated':result['passed'],'best_possible_guard_correct':64,
            'best_possible_decision':result,'observed_guard_correct':None,
            'selection_performed':False,'execution_authority':False}
