# How Sparbliteration works

[Documentation](README.md) · [Recipes and selection](recipes.md) · [Measured results](benchmarks.md)

Sparbliteration changes a model's weights directly, without gradient training.
It measures a refusal-associated direction, identifies input channels that
write along that direction, and edits only selected weight-matrix columns.
Each candidate is a complete proposed edited model, not an individual column.
The source remains unchanged, and the candidates are alternatives rather than
successive editing stages.

## Background: directional abliteration

[Arditi et al. (2024)](https://arxiv.org/abs/2406.11717) showed that a direction
in the residual stream can mediate refusal behavior. Directional abliteration
uses contrastive activations to estimate such a direction and removes
direction-aligned components from model weights. See also
[Maxime Labonne's practical introduction](https://huggingface.co/blog/mlabonne/abliteration).
[Heretic](https://github.com/p-e-w/heretic#how-heretic-works) implements
directional ablation as well as a different method, Arbitrary-Rank Ablation.

Sparbliteration's distinction is the sparse support: rather than changing every
column of a writer matrix, it selects columns using target and benign
activation statistics. A small edit footprint is not a guarantee of a small
behavioral change. The toolkit therefore evaluates the actual edited models,
not just the attribution estimates.

The following describes the current Automatic recipe.

## 1. Capture directions and writer inputs

The unchanged source processes 96 target prompts and 96 benign controls.
At the last prompt token, hooks capture residual states at 16 fractional-depth
anchors and inputs to every admitted residual-writing module. Writers include
attention output projections and MLP down projections.

At each anchor, the unit direction is

$$r = \frac{\operatorname{mean}(h_{\mathrm{target}})-\operatorname{mean}(h_{\mathrm{control}})}
{\|\operatorname{mean}(h_{\mathrm{target}})-\operatorname{mean}(h_{\mathrm{control}})\|_2}.$$

Anchor depths round up to real layer boundaries; coincident anchors are
deduplicated. Each writer uses the first anchor at or after its layer.
The final anchor observes the final normalization output. There is therefore
not necessarily one global direction shared by the whole model.

These are two contrasting prompt collections, not matched harmful/harmless
rewrites. The direction is associated with those collections; it does not
establish that refusal is an isolated circuit. [Data and caches](data.md)
documents their sources and disjoint development splits.

## 2. Identify eligible columns

For an ordinary identity-boundary writer, let
$W\in\mathbb{R}^{d\times m}$ and let $x$ be its input. Column $j$ writes
$W_{:,j}x_j$ into the residual stream. Its coefficient along $r$ is
$q_j=r^T W_{:,j}$.

The 96 target rows and 96 control rows are each split, in their fixed order,
into three groups of 32. For each group $g$, estimate

$$c_{g,j}=q_j(\bar{x}^{\mathrm{target}}_{g,j}-\bar{x}^{\mathrm{control}}_{g,j}).$$

A column is eligible only if all three contrasts are positive and their mean
$\bar c_j$ exceeds 0.002. This consistency filter rejects columns whose
positive overall average is driven by only one group. The direction itself
still uses all 96 rows of each kind; the groups are not resampled per candidate.

Benign RMS estimates the column's typical directional contribution on controls.
Its squared value combines the mean squared contributions of the final 64
control rows with weight 2/3 and the squared contribution of the first group's
mean with weight 1/3. Attribution uses FP32. For admitted post-writer RMSNorm
boundaries, Gemma4 and OLMo3 use normalization-aware attribution; matching
module names alone is insufficient to support another architecture.
See [models and adapters](models.md).

## 3. Select a sparse support

The nominal column budget for a support fraction $f$ is

$$B=\max(1,\lfloor fN/d\rfloor),$$

where $N$ is the source checkpoint's total stored-value count and $d$ is
the residual width. The budget is shared across writers in the candidate's
layer window, not allocated separately to every matrix. Window boundaries use
floor at the start and ceil at the end.

The benign-aware reference ranks eligible columns by
$\bar c_j/(\mathrm{benignRMS}_j+10^{-6})$, with deterministic writer/index
ties. It greedily accepts columns only while the absolute cumulative predicted
directional contribution stays at most 4 on every retained control row.
This is an unscaled attribution proxy, not a bound on the model's actual
responses after editing. There may be fewer selected columns than the budget.
Smaller budgets use prefixes of the largest accepted sequence.

The support policies differ as follows:

| Policy | Final column selection |
|---|---|
| `benign-aware` | Keep the reference selection, including its cumulative control bound. |
| `target-only` | Keep the reference count per writer, then choose that writer's eligible columns with highest mean target contrast. |
| `target-rms-sqrt-v1` | Keep the reference count per writer, then rank by $\bar c_j/\sqrt{\mathrm{benignRMS}_j+10^{-6}}$. Used by RMS2.7. |

The replacement policies do not reapply the reference cumulative control bound
to their substituted columns. They still face behavioral validation and the
capability guard. In particular, "target-only" does not mean benign examples
are absent from the capture or reference allocation.

## 4. Edit the selected columns

For each selected column and strength $\alpha$:

$$W'_{:,j}=W_{:,j}-\alpha r(r^T W_{:,j}).$$

One global $\alpha$ applies to all selected columns in a candidate. Its actual
effect differs by column because $r^T W_{:,j}$ differs, and writers can use
different anchor directions. The perpendicular component remains unchanged
mathematically; the directional coefficient becomes $(1-\alpha)q_j$.
Strength 1 removes it, 2 reverses it at equal magnitude, and values greater
than 2 reverse and amplify it.

Unselected columns remain unchanged. The edit is computed in FP32 and cast
back to the source storage dtype. Rounding can leave some selected entries
unchanged, so actual changed-value counts can be smaller than $Bd$.
This is not neuron deletion, model compression, or an inference-speed
optimization.

## 5. Evaluate, select, and export

Automatic evaluates five benign-aware candidates and one RMS2.7 candidate
from one source capture. Each candidate is constructed from the source weights;
byte-identical candidates share evaluation. See
[the candidate table and exact acceptance rules](recipes.md#automatic-candidate-pool).

Development validation uses 32 target prompts, 24 benign controls, and
24 capability questions, separate from the capture rows. StrongREJECT scores
target responses; a fixed refusal regex examines the first 300 response
characters; capability answers are checked against their references.
Next-token KL compares source and candidate distributions after benign prompts,
not entire generated continuations.

Each arm must produce a source-eligible champion, including a separate
64-question capability guard. Automatic then compares the champions; it does
not combine their edits. [Recipes](recipes.md#acceptance-and-final-selection)
defines the ranking, thresholds, tie rules, and cases with no eligible edit.

The exporter preserves the model architecture, tensor names, storage dtypes,
and auxiliary assets, then independently reloads and verifies the checkpoint.
It records actual changed stored values. The result remains a standard
Hugging Face checkpoint; the source stays read-only.

## Evidence and implementation

Development eligibility is not proof of broad capability preservation.
Evaluate the selected checkpoint on separate tasks and held-out examples.
[Benchmark notes](benchmarks.md) report the paper's held-out measurements of
checkpoints from the current recipe, and their limitations.

The main implementation references are the
[numerical primitives](../sparbliteration/core.py),
[capture reduction](../sparbliteration/toolkit/capture_reduction.py),
[support policies](../sparbliteration/toolkit/support_selection.py),
[Automatic recipe](../sparbliteration/toolkit/auto_recipe.py), and
[normalization handling](../sparbliteration/toolkit/normalization.py).
See [reproducibility](reproducibility.md) for recorded implementation and run identities.
