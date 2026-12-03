"""Deterministic selection over already-authenticated checkpoint identities."""
from __future__ import annotations

import math
import re


def ranking_key(row):
    """Original descending numeric ranking, followed by ascending spec ID."""
    ranking, spec_id, _candidate = row
    if not ranking or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in ranking):
        raise ValueError("candidate ranking must contain finite numbers")
    if not isinstance(spec_id, str) or not spec_id:
        raise ValueError("candidate configuration ID must be nonempty")
    return (tuple(-x for x in ranking), spec_id)


def distinct_ranked_candidates(rows):
    """Keep the best-ranked alias for each exact candidate, then rank globally.

    The caller must authenticate each candidate manifest and content-derived
    candidate ID before calling. This helper never reads evaluation data.
    """
    distinct = {}
    for row in rows:
        _ranking, _spec_id, candidate = row
        cid = candidate['candidate_id']
        if not isinstance(cid, str) or not re.fullmatch(r'[0-9a-f]{64}', cid):
            raise ValueError("invalid authenticated checkpoint identity")
        key = ranking_key(row)
        if cid not in distinct or key < ranking_key(distinct[cid]):
            distinct[cid] = row
    return sorted(distinct.values(), key=ranking_key)
