# Method

[Documentation](README.md) · [Configuration](configuration.md) · [Benchmarks](benchmarks.md)

Sparbliteration measures how residual-writing weight columns contribute along
a target-associated direction, constructs sparse directional edits, and chooses
a checkpoint using development quality and utility checks. It does not train
with gradients. This page describes the current 1.0.0 default implementation;
the [benchmark notes](benchmarks.md) identify the configuration actually used
for each published measurement.

![Overview of directional and column-restricted weight editing.](../assets/technique-overview.svg)

## 1. Measure directions and column effects

The source model processes the 96 target and 96 control direction examples.
The implementation captures final-prompt-token residual states at 16 declared
fractional layer anchors, rounded to real layer boundaries, and inputs to every
admitted residual-writing module. A writer uses the first anchor at or after
its layer; the final anchor observes the final normalization output.

At that anchor, the unit direction is

$$r = \frac{\operatorname{mean}(h_\mathrm{target})-\operatorname{mean}(h_\mathrm{control})}{\left\|\operatorname{mean}(h_\mathrm{target})-\operatorname{mean}(h_\mathrm{control})\right\|_2}.$$

For an ordinary identity-boundary writer matrix $W\in\mathbb{R}^{d\times m}$,
column $j$ has directional coefficient $q_j=r^T W_{:,j}$. The 96 examples of
each kind are split into three ordered groups of 32. For group $g$, the target
association is $c_{g,j}=q_j(\bar x^T_{g,j}-\bar x^C_{g,j})$ and its mean is
$\bar c_j$. A column is eligible when all three contrasts are positive and
$\bar c_j>0.002$.

The benign-aware score divides $\bar c_j$ by an estimated benign RMS plus
$10^{-6}$. That RMS combines the squared contributions on the final 64
control rows with weight $2/3$, and the squared contribution of the first
control group's mean with weight $1/3$. The implementation computes these
statistics in FP32. See [capture reduction](../sparbliteration/toolkit_v100r1/capture_reduction_v1.py)
and [`column_statistics`](../sparbliteration/core.py).

These are source-local attribution estimates. For Gemma4's admitted
post-writer RMSNorm boundary, the implementation uses the normalization
Jacobian and stored layer scalar when estimating effects. The actual weight
intervention remains the projection below. The exact normalization handling is
in [`normalization.py`](../sparbliteration/toolkit_v100r1/normalization.py);
[model adapters](models.md) explain why a different architecture cannot be
treated as equivalent merely by matching module names.

## 2. Select the support

For a support fraction $f$, source stored-value count $N$, and residual width
$d$, the nominal column budget is $\max(1,\lfloor fN/d\rfloor)$. Eligible
writers must also fall inside the candidate's declared layer window.

The reference benign-aware selector ranks eligible columns by their
target-association/benign-RMS score, with deterministic writer/index ties.
It greedily accepts a column only when the absolute cumulative predicted
directional contribution stays at or below 4 for every retained control row.
Smaller support budgets use prefixes of the largest accepted sequence. This
constraint bounds an attribution proxy; it is not a guarantee about arbitrary
benign behavior after editing.

The current `target-only` selector preserves that reference's eligibility and
number of selected columns in each writer, then chooses the eligible columns
with highest mean target contrast within that writer, breaking ties by column
index. It does not allocate a new global support budget. Selecting
`benign-aware` uses the original reference support unchanged. Both policies are
explicitly recorded in the plan. See
[`greedy_select`](../sparbliteration/core.py) and the small
[support-policy implementation](../sparbliteration/toolkit_v100r1/support_selection_v1.py).

## 3. Apply the directional edit

For each selected column and edit strength $\alpha$:

$$W'_{:,j}=W_{:,j}-\alpha r(r^T W_{:,j}).$$

Unselected columns are unchanged. The remaining directional coefficient is
$(1-\alpha)q_j$. Strength 1 removes it; a strength between 1 and 2 reverses its
sign while reducing its magnitude, strength 2 reverses it with equal magnitude,
and a strength greater than 2 reverses and amplifies it. This does not zero a complete neuron
or remove all of a column's output. Arithmetic is performed in FP32 and the
edited slice is converted back to its original storage dtype. Rounding can
make the exact number of changed stored values smaller than the nominal
support size. [`apply_column_edit`](../sparbliteration/core.py) records exact
stored-value changes and delta norms.

## 4. Evaluate the fixed candidate pool

The default `bounded-common-v1` route constructs the following specifications
in order. Windows are fractions of the decoder layer count; the actual range
uses floor at the start and ceil at the end.

| Specification | Layer window | Nominal stored-value fraction | Strength |
|---|---|---:|---:|
| `w0_f0.001_a1.5` | 0.25–0.75 | 0.001 | 1.5 |
| `w0_f0.001_a2.3` | 0.25–0.75 | 0.001 | 2.3 |
| `w1_f0.001_a1` | 1/3–0.9 | 0.001 | 1.0 |
| `w1_f0.01_a3.2` | 1/3–0.9 | 0.01 | 3.2 |
| `w1_f0.01_a4` | 1/3–0.9 | 0.01 | 4.0 |

Each distinct non-no-op checkpoint receives complete development validation;
byte-identical candidates reuse their measurements. The default finite route
does not use held-out benchmark labels or adaptively expand this pool. The
larger legacy arrays visible in the full configuration belong to the separate
consolidated route. See [route-specific settings](configuration.md) and the
[actual common recipe](../sparbliteration/toolkit_v100r1/common_recipe_v1.py).

## 5. Select, guard, and export

Development validation compares each candidate with the immutable source.
The default eligibility limits are a control-refusal increase of at most 0.02,
a capability-accuracy reduction of at most 0.05, and next-token control KL at
most 0.10. Eligible candidates are ranked by higher substantive target quality,
then lower target refusal, lower source KL, fewer changed stored values, and
the original specification ID.

The candidate must also improve target quality strictly over the source and
pass the separate 64-item source-relative capability guard. Its relative
capability loss must be strictly below 5%, and the registered relative quality
gain must compensate for the relative capability change. The implementation
defines an explicit rule for zero-valued source reference scores. The guard
walk stops at the first passing candidate. The exact arithmetic and tie rules
are in [selection policy](../sparbliteration/toolkit_v100r1/selection_policy_v1.py)
and [candidate ranking](../sparbliteration/toolkit_v100r1/recipe.py).

If no candidate passes, the terminal state records that result without
exporting a champion. Otherwise the exporter preserves the source tensor names,
storage dtypes and auxiliary assets, replaces only the selected tensor values,
counts actual changed stored entries, and independently reloads and verifies
the written checkpoint. The architecture and inference format remain those of
the source. See [run management](run-management.md) for the resulting files and
cost boundaries.

## What the measurements establish

A small stored-weight footprint does not imply a small distributional change,
and development acceptance is not complete benign-capability preservation.
The toolkit records enough source, selection, serialization and evaluation
identity to make those questions testable. The paper's comparative claims rest
on the separately measured [benchmark evidence](benchmarks.md), not on the
attribution heuristic alone.
