"""Deterministic source-relative column attribution; no execution or I/O."""
from __future__ import annotations
import math
import torch
from sparbliteration.core import ColumnStatistics, column_statistics


def _partition(kinds):
    if any(k not in ('target', 'control') for k in kinds):
        raise ValueError('direction rows must be target/control only')
    ti = [i for i, k in enumerate(kinds) if k == 'target']
    ci = [i for i, k in enumerate(kinds) if k == 'control']
    if not ti or len(ti) != len(ci) or len(ti) % 3:
        raise ValueError('direction groups must be balanced and divisible by three')
    return ti, ci, len(ti) // 3


def row_order(captured_ids, declared_ids):
    if len(set(captured_ids)) != len(captured_ids) or len(set(declared_ids)) != len(declared_ids):
        raise ValueError('duplicate direction row ID')
    if set(captured_ids) != set(declared_ids):
        raise ValueError('direction row membership differs')
    by_id = {v: i for i, v in enumerate(captured_ids)}
    return [by_id[v] for v in declared_ids]


def pullback(direction, writer_output, norm_weight, epsilon):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('normalization epsilon must be finite and positive')
    if writer_output.ndim != 2 or writer_output.shape[1:] != direction.shape or norm_weight.shape != direction.shape:
        raise ValueError('normalization dimensions differ')
    g = norm_weight.to(writer_output) * direction.to(writer_output)
    inv = (writer_output.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    return g * inv - writer_output * (writer_output * g).sum(-1, keepdim=True) * inv.pow(3) / writer_output.shape[-1]


@torch.no_grad()
def normalized_statistics(weight, direction, rows, kinds, *, adapter='identity',
                          norm_weight=None, epsilon=1e-6, layer_scalar=1.0,
                          minimum_contrast=.002):
    """Same three groups and 2/3 row + 1/3 mean control statistic as core.

    Gemma's continuous source-local multiplier is r^T J_N(Wx) r times
    its stored layer scalar. The payload edit remains the original projection.
    Identity dispatches to the original function, preserving its exact bytes.
    """
    ti, ci, n = _partition(kinds)
    if weight.ndim != 2 or rows.ndim != 2 or rows.shape != (len(kinds), weight.shape[1]):
        raise ValueError('writer/capture dimensions differ')
    if direction.shape != (weight.shape[0],):
        raise ValueError('direction dimensions differ')
    if not math.isclose(float(torch.linalg.vector_norm(direction.float())), 1., rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError('direction is not unit length')
    if not math.isfinite(layer_scalar) or not math.isfinite(minimum_contrast):
        raise ValueError('nonfinite declared parameter')
    W, r, x = weight.detach().float(), direction.detach().float(), rows.detach().float()
    if any(t.device.type != 'cpu' for t in (W, r, x)):
        raise ValueError('attribution is CPU-only')
    if any(not bool(torch.isfinite(t).all()) for t in (W, r, x)):
        raise ValueError('nonfinite source/capture')
    means = lambda values, ids: torch.stack([values[ids[b:b+n]].mean(0) for b in range(0, len(ids), n)])
    if adapter == 'identity':
        if norm_weight is not None or layer_scalar != 1.0:
            raise ValueError('identity adapter cannot hide normalization/scaling')
        return column_statistics(W, r, means(x, ti), means(x, ci), x[ci[n:]],
                                 mean_contrast_min=minimum_contrast)
    if adapter == 'olmo3-post-writer-rmsnorm-v1' and layer_scalar != 1.0:
        raise ValueError('OLMo3 has no layer scalar')
    if adapter not in ('gemma4-post-writer-rmsnorm-v1', 'olmo3-post-writer-rmsnorm-v1') or norm_weight is None:
        raise ValueError('unadmitted writer-boundary adapter')
    gamma = norm_weight.detach().float()
    if gamma.device.type != 'cpu' or not bool(torch.isfinite(gamma).all()):
        raise ValueError('invalid stored normalization weights')
    directional = r @ W
    multiplier = (pullback(r, x @ W.T, gamma, epsilon) @ r) * layer_scalar
    effects = x * multiplier[:, None] * directional[None, :]
    control_means = means(effects, ci)
    contrasts = means(effects, ti) - control_means
    contrast = contrasts.mean(0)
    controls = effects[ci[n:]]
    rms = ((2./3.) * controls.square().mean(0) + (1./3.) * control_means[0].square()).sqrt()
    scores = contrast / (rms + 1e-6)
    eligible = (contrasts > 0).all(0) & (contrast > minimum_contrast)
    values = (directional, contrasts, contrast, rms, scores, eligible, controls)
    if any(not bool(torch.isfinite(t).all()) for t in values):
        raise ValueError('nonfinite normalized statistics')
    return ColumnStatistics(*(t.detach().cpu().contiguous() for t in values))
