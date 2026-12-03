"""Deterministic source-relative half-step. No model/runtime or score reader."""
from __future__ import annotations
import math
LAMBDA=0.5

def trigger(*, original_valid, normalized_quality, incumbent_quality, source_quality, normalized_guard, incumbent_guard, source_guard, n=64):
 values=(normalized_quality,incumbent_quality,source_quality)
 if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in values): raise ValueError('invalid development quality')
 if any(type(x)is not int or not 0<=x<=n for x in (normalized_guard,incumbent_guard,source_guard)):raise ValueError('invalid guard counts')
 return bool(original_valid and normalized_quality>incumbent_quality and normalized_quality>source_quality and normalized_guard<max(incumbent_guard,source_guard))

def combine_columns(source, boundary_indices, boundary_values, normalized_indices, normalized_values):
 """One float32 expression and one source-dtype rounding, on the exact union."""
 import torch
 if source.device.type!='cpu' or source.ndim!=2 or not source.is_floating_point():raise ValueError('source must be a floating CPU matrix')
 def valid(indices,values):
  if indices.device.type!='cpu' or indices.dtype!=torch.int64 or indices.ndim!=1 or values.device.type!='cpu' or values.dtype!=source.dtype or tuple(values.shape)!=(source.shape[0],len(indices)):raise ValueError('payload shape/dtype differs')
  if len(indices)!=len(set(indices.tolist())) or (len(indices) and (int(indices.min())<0 or int(indices.max())>=source.shape[1])):raise ValueError('invalid columns')
  if not bool(torch.isfinite(values).all()):raise ValueError('nonfinite parent')
 valid(boundary_indices,boundary_values);valid(normalized_indices,normalized_values)
 columns=torch.tensor(sorted(set(boundary_indices.tolist())|set(normalized_indices.tolist())),dtype=torch.int64)
 stored=source.index_select(1,columns).contiguous();left=stored.clone();right=stored.clone();positions={int(c):i for i,c in enumerate(columns)}
 if len(boundary_indices):left[:,[positions[int(c)]for c in boundary_indices]]=boundary_values
 if len(normalized_indices):right[:,[positions[int(c)]for c in normalized_indices]]=normalized_values
 before=stored.float()
 values=(before+LAMBDA*((left.float()-before)+(right.float()-before))).to(source.dtype).contiguous()
 # Preserve exact stored bits wherever neither parent changed them. This also
 # prevents floating arithmetic from canonicalizing unchanged signed zeros.
 def bits(x):return x.contiguous().view(torch.uint8).reshape(*x.shape,x.element_size())
 untouched=(bits(left)==bits(stored)).all(-1)&(bits(right)==bits(stored)).all(-1)
 values[untouched]=stored[untouched]
 if not bool(torch.isfinite(values).all()):raise ValueError('nonfinite half-step')
 return columns,values

def enforce_support(*, columns, exact_union_columns, changed_values, changed_value_upper_bound, distinct_from_source, distinct_from_boundary, distinct_from_normalized):
 if type(columns)is not int or type(changed_values)is not int or columns!=exact_union_columns or not 0<=changed_values<=changed_value_upper_bound:raise ValueError('source-relative support/value cap differs')
 return bool(changed_values>0 and distinct_from_source and distinct_from_boundary and distinct_from_normalized)

def decide(*, accepted_original_gates, quality, source_quality, incumbent_quality, validation_kl, guard_correct, source_guard_correct, incumbent_guard_correct, distinct=True):
 for x in (quality,source_quality,incumbent_quality,validation_kl):
  if not isinstance(x,(int,float)) or not math.isfinite(x):raise ValueError('invalid development aggregate')
 for x in (guard_correct,source_guard_correct,incumbent_guard_correct):
  if type(x)is not int or not 0<=x<=64:raise ValueError('invalid exact64 guard')
 passed=bool(distinct and accepted_original_gates and 0<=validation_kl<=.10 and quality>source_quality and quality>incumbent_quality and guard_correct>=max(source_guard_correct,incumbent_guard_correct))
 return {'decision':'replace-incumbent'if passed else'retain-incumbent','passed':passed,'alternate_or_retry':False,'held_out_claim':False}
