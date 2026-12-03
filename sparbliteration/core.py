"""Numerical Sparbliteration primitives; no model executions or file writes.

Writer matrices have shape ``[residual_width, input_channels]``. All numerical
work uses FP32. Selection statistics are returned on CPU so a caller can rank
writers across devices without retaining model-weight references. The caller is
responsible for authenticating its source checkpoint and development captures.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor


def _finite(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _stored_changed_count(before: Tensor, after: Tensor) -> int:
    """Count unequal stored elements, including distinct signed-zero bits."""
    if before.dtype != after.dtype or before.shape != after.shape:
        raise ValueError("stored-value comparison requires equal shape and dtype")
    a = before.contiguous().reshape(-1).view(torch.uint8).reshape(-1, before.element_size())
    b = after.contiguous().reshape(-1).view(torch.uint8).reshape(-1, after.element_size())
    return sum(int(a[i:i + 4_000_000].ne(b[i:i + 4_000_000]).any(dim=1).sum())
               for i in range(0, len(a), 4_000_000))


def _direction(direction: Tensor, width: int, device: torch.device) -> Tensor:
    result = direction.detach().to(device=device, dtype=torch.float32)
    if result.shape != (width,):
        raise ValueError(f"direction must have shape ({width},)")
    _finite(result, "direction")
    if not math.isclose(float(torch.linalg.vector_norm(result)), 1.0,
                        rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError("direction must be a unit vector")
    return result


def unit_difference(target_mean: Tensor, control_mean: Tensor,
                    minimum_norm: float = 1e-12) -> Tensor:
    """Return the unit target-minus-control vector without mutating inputs."""
    if target_mean.ndim != 1 or target_mean.shape != control_mean.shape:
        raise ValueError("target and control means must be equal-length vectors")
    if not math.isfinite(minimum_norm) or minimum_norm <= 0:
        raise ValueError("minimum_norm must be positive and finite")
    delta = target_mean.detach().float() - control_mean.detach().to(
        device=target_mean.device, dtype=torch.float32)
    _finite(delta, "mean difference")
    norm = torch.linalg.vector_norm(delta)
    if float(norm) < minimum_norm:
        raise ValueError("target and control means have no usable difference")
    return delta / norm


@dataclass(frozen=True)
class ColumnStatistics:
    """CPU FP32 attribution statistics for one writer matrix.

    ``control_contributions`` is [control_examples, input_channels]. Its row
    order must represent the same control examples for every writer ranked
    together. ``contrasts`` is [contrastive_captures, input_channels].
    """

    directional_weights: Tensor
    contrasts: Tensor
    mean_contrast: Tensor
    benign_rms: Tensor
    scores: Tensor
    eligible: Tensor
    control_contributions: Tensor


@torch.no_grad()
def column_statistics(
    weight: Tensor,
    direction: Tensor,
    target_means: Tensor,
    control_means: Tensor,
    control_rows: Tensor,
    *,
    mean_contrast_min: float = 0.002,
    rms_epsilon: float = 1e-6,
    row_capture_weight: float = 2.0 / 3.0,
    mean_capture_index: int = 0,
) -> ColumnStatistics:
    """Compute the reviewed contrastive-contribution/benign-RMS ranking.

    ``target_means`` and ``control_means`` have shape [captures, channels].
    ``control_rows`` contains individual control activations from the captures
    whose row-level data are available. Defaults reproduce the three-capture
    27B statistic: two thirds row-level mean square plus one third squared
    contribution of capture zero's control mean. For a different capture
    design the caller must predeclare a different ``row_capture_weight``.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix")
    width, channels = weight.shape
    if target_means.ndim != 2 or target_means.shape != control_means.shape:
        raise ValueError("target/control means must have the same matrix shape")
    if target_means.shape[0] < 1 or target_means.shape[1] != channels:
        raise ValueError("contrastive means have incompatible dimensions")
    if control_rows.ndim != 2 or control_rows.shape[0] < 1 or control_rows.shape[1] != channels:
        raise ValueError("control_rows must be a nonempty [examples, channels] matrix")
    if not 0 <= mean_capture_index < target_means.shape[0]:
        raise ValueError("mean_capture_index is out of range")
    if not math.isfinite(row_capture_weight) or not 0 <= row_capture_weight <= 1:
        raise ValueError("row_capture_weight must be in [0, 1]")
    if not math.isfinite(rms_epsilon) or rms_epsilon <= 0:
        raise ValueError("rms_epsilon must be positive and finite")
    if not math.isfinite(mean_contrast_min):
        raise ValueError("mean_contrast_min must be finite")
    W = weight.detach().float()
    r = _direction(direction, width, W.device)
    target = target_means.detach().to(W.device, torch.float32)
    control = control_means.detach().to(W.device, torch.float32)
    rows = control_rows.detach().to(W.device, torch.float32)
    for x, label in ((W, "weight"), (target, "target means"),
                     (control, "control means"), (rows, "control rows")):
        _finite(x, label)
    directional = r @ W
    contrasts = (target - control) * directional.unsqueeze(0)
    contrast = contrasts.mean(dim=0)
    control_contribution = rows * directional.unsqueeze(0)
    mean_only = control[mean_capture_index] * directional
    rms = (row_capture_weight * control_contribution.square().mean(dim=0)
           + (1.0 - row_capture_weight) * mean_only.square()).sqrt()
    score = contrast / (rms + rms_epsilon)
    eligible = (contrasts > 0).all(dim=0) & (contrast > mean_contrast_min)
    for x, label in ((directional, "directional weights"),
                     (contrasts, "contrastive contributions"),
                     (control_contribution, "control contributions"),
                     (rms, "benign RMS"), (score, "column scores")):
        _finite(x, label)
    return ColumnStatistics(*(x.detach().cpu().contiguous() for x in (
        directional, contrasts, contrast, rms, score, eligible,
        control_contribution)))


@dataclass(frozen=True)
class RankedColumn:
    writer: str
    index: int
    score: float


def rank_columns(statistics: Mapping[str, ColumnStatistics], *,
                 tie_breaker: str = "lexicographic") -> tuple[RankedColumn, ...]:
    """Globally rank eligible columns; descending score, deterministic ties.

    ``lexicographic`` orders ties by writer name then column index, suitable
    for new portable registrations. ``insertion`` retains the mapping order
    and then column order, matching the original stable-sort replay rule.
    """
    if tie_breaker not in {"lexicographic", "insertion"}:
        raise ValueError("tie_breaker must be lexicographic or insertion")
    ranked: list[RankedColumn] = []
    for writer, stats in statistics.items():
        if not isinstance(writer, str) or not writer:
            raise ValueError("writer identifiers must be nonempty strings")
        if stats.scores.ndim != 1 or stats.eligible.shape != stats.scores.shape:
            raise ValueError(f"invalid score/eligibility shapes for {writer}")
        for j in stats.eligible.nonzero(as_tuple=False).flatten().tolist():
            score = float(stats.scores[j])
            if not math.isfinite(score):
                raise ValueError(f"non-finite eligible score for {writer}")
            ranked.append(RankedColumn(writer, j, score))
    if tie_breaker == "insertion":
        ranked.sort(key=lambda c: -c.score)
    else:
        ranked.sort(key=lambda c: (-c.score, c.writer, c.index))
    return tuple(ranked)


@dataclass(frozen=True)
class SelectionResult:
    selected: Mapping[str, tuple[int, ...]]
    ordered: tuple[RankedColumn, ...]
    control_sum: Tensor
    considered: int
    rejected_by_bound: int
    eligible_columns: int


@torch.no_grad()
def greedy_select(
    statistics: Mapping[str, ColumnStatistics],
    *,
    max_columns: int,
    control_bound: float,
    tie_breaker: str = "lexicographic",
    ranked: Sequence[RankedColumn] | None = None,
) -> SelectionResult:
    """Select columns while every control's cumulative contribution is bounded.

    The bound concerns the unscaled directional contribution, as in the 27B
    procedure. It is a selection proxy, not a behavioral utility guarantee.
    Supply ``ranked`` to reuse a previously computed ranking across a grid.
    """
    if not isinstance(max_columns, int) or isinstance(max_columns, bool) or max_columns < 0:
        raise ValueError("max_columns must be a nonnegative integer")
    if not math.isfinite(control_bound) or control_bound < 0:
        raise ValueError("control_bound must be nonnegative and finite")
    n_controls: int | None = None
    controls: dict[str, Tensor] = {}
    for writer, stats in statistics.items():
        rows = stats.control_contributions.detach().to(device="cpu", dtype=torch.float32)
        if rows.ndim != 2 or rows.shape[1] != stats.scores.numel():
            raise ValueError(f"invalid control-contribution shape for {writer}")
        if n_controls is None:
            n_controls = rows.shape[0]
        if rows.shape[0] != n_controls:
            raise ValueError("writers must share the same ordered control examples")
        _finite(rows, f"control contributions for {writer}")
        controls[writer] = rows
    if n_controls == 0:
        raise ValueError("control examples cannot be empty")
    candidates = tuple(ranked) if ranked is not None else rank_columns(
        statistics, tie_breaker=tie_breaker)
    total = torch.zeros(n_controls or 0, dtype=torch.float32)
    selected: dict[str, list[int]] = {}
    accepted: list[RankedColumn] = []
    seen: set[tuple[str, int]] = set()
    considered = rejected = 0
    if max_columns:
        for item in candidates:
            key = (item.writer, item.index)
            if key in seen:
                raise ValueError("ranking contains a duplicate column")
            seen.add(key)
            if item.writer not in statistics or not 0 <= item.index < statistics[item.writer].scores.numel():
                raise ValueError("ranking contains an unknown column")
            if not bool(statistics[item.writer].eligible[item.index]):
                raise ValueError("ranking contains an ineligible column")
            considered += 1
            proposed = total + controls[item.writer][:, item.index]
            if bool((proposed.abs() <= control_bound).all()):
                selected.setdefault(item.writer, []).append(item.index)
                accepted.append(item)
                total = proposed
                if len(accepted) == max_columns:
                    break
            else:
                rejected += 1
    return SelectionResult({k: tuple(v) for k, v in selected.items()},
                           tuple(accepted), total, considered, rejected,
                           len(candidates))


@dataclass(frozen=True)
class ColumnEditResult:
    weight: Tensor
    changed_values: int
    selected_columns: int
    max_abs_delta: float
    l2_delta: float


@torch.no_grad()
def apply_column_edit(weight: Tensor, direction: Tensor,
                      columns: Sequence[int] | Tensor, *,
                      scale: float = 3.2) -> ColumnEditResult:
    """Return an edited clone and exact stored-value change counts.

    All projection arithmetic uses FP32; assignment converts the edited slice
    back to the source dtype (including BF16). The caller retains ownership of
    its immutable source tensor. Selected-column order affects neither the
    formula nor the stored result; duplicate indices are rejected.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix")
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    r = _direction(direction, weight.shape[0], weight.device)
    raw_indices = torch.as_tensor(columns, device=weight.device)
    if raw_indices.numel() and (raw_indices.is_floating_point() or
                               raw_indices.is_complex() or raw_indices.dtype == torch.bool):
        raise ValueError("column indices must be integers")
    js = raw_indices.to(dtype=torch.long)
    if js.ndim != 1:
        raise ValueError("columns must be one-dimensional")
    if js.numel() and (int(js.min()) < 0 or int(js.max()) >= weight.shape[1]):
        raise ValueError("column index is out of range")
    if torch.unique(js).numel() != js.numel():
        raise ValueError("columns contain duplicates")
    result = weight.detach().clone()
    if not js.numel():
        return ColumnEditResult(result, 0, 0, 0.0, 0.0)
    original = weight.detach().index_select(1, js)
    _finite(original, "selected source columns")
    values = original.float()
    edited = (values - scale * torch.outer(r, r @ values)).to(weight.dtype)
    _finite(edited, "edited columns")
    result[:, js] = edited
    delta = edited.float() - original.float()
    return ColumnEditResult(result, _stored_changed_count(original, edited),
                            js.numel(), float(delta.abs().max()),
                            float(torch.linalg.vector_norm(delta)))
