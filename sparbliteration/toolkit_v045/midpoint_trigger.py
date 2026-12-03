"""Pure prospective half-step branch under the chosen compensation policy."""
import hashlib, importlib.util, math, pathlib

from . import midpoint as method, policy
MODE = 'relative-equal-compensation'


def trigger(*, original_valid, normalized_quality, incumbent_quality,
            source_quality, normalized_guard, incumbent_guard, source_guard, n=64):
    """One prospective branch, requiring authenticated exact64 aggregates."""
    rates = (normalized_quality, incumbent_quality, source_quality)
    counts = (normalized_guard, incumbent_guard, source_guard)
    if original_valid is not True or type(n) is not int or n != 64:
        return False
    if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in rates):
        return False
    if any(type(x) is not int or not 0 <= x <= 64 for x in counts):
        return False
    return method.trigger(original_valid=True, normalized_quality=normalized_quality,
        incumbent_quality=incumbent_quality, source_quality=source_quality,
        normalized_guard=normalized_guard, incumbent_guard=incumbent_guard,
        source_guard=source_guard, n=64)


def decide(*, accepted_original_gates, quality, source_quality,
           incumbent_quality, validation_kl, guard_correct,
           source_guard_correct, incumbent_guard_correct, distinct=True):
    try:
        kl = policy.nonnegative(validation_kl)
        valid = accepted_original_gates is True and distinct is True and kl <= policy.Fraction(1, 10)
    except (ValueError, TypeError):
        valid = False
    result = policy.development_guard(
        original_valid=valid, quality=quality, source_quality=source_quality,
        incumbent_quality=incumbent_quality, quality_n=32,
        correct=guard_correct, n=64, source_correct=source_guard_correct,
        incumbent_correct=incumbent_guard_correct, mode=MODE)
    return {'decision': 'replace-incumbent' if result['passed'] else 'retain-incumbent',
            'passed': result['passed'], 'development': result,
            'alternate_or_retry': False, 'held_out_claim': False,
            'execution_authority': False}
