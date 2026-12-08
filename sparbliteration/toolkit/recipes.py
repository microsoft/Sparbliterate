"""Explicit public recipe aliases; no model execution or hidden search."""
from __future__ import annotations

RECIPES = {
    'auto': ('bounded-auto-v1', 'auto-target-benign-rms27-v1', 'report-only'),
    'benign-aware': ('bounded-common-v1', 'benign-aware', 'enforce'),
    'target-only': ('bounded-common-v1', 'target-only', 'enforce'),
    'rms27': ('bounded-rms27-v1', 'target-rms-sqrt-v1', 'report-only'),
}

def overrides(name):
    try:
        route, support, kl = RECIPES[name]
    except (KeyError, TypeError) as exc:
        raise ValueError('unknown public recipe') from exc
    return {'search': {'route': route, 'support_selection': support},
            'acceptance': {'kl_policy': kl}}
