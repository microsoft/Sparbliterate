# Method

> **Historical reference — 0.4.5 method.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

The search starts with separate target and benign development examples. It
measures a target-minus-control direction in the residual stream, then examines
attention and MLP output columns that can write into that stream.

For each column, it estimates the column's contribution along the direction on
target examples and its typical contribution on benign examples. It ranks
columns with a consistent target association. A deterministic selection step
adds high-ranked columns while bounding their combined predicted effect on the
benign examples. The actual edit changes only each selected column's component
parallel to the direction. Components orthogonal to it remain unchanged, subject
to storage-dtype rounding.

The default grid contains three layer windows, three support sizes, and four
edit strengths. Candidates that serialize to identical checkpoints reuse their
evaluation work. The corrected 0.4.5 route checks screening utility and
validation-control next-token KL before selecting quality-ranked finalists.
It then performs at most three bounded rounds of KL-boundary refinement,
architecture-aware normalization, and at most one midpoint constructed from
the current boundary and normalized parents. The midpoint cap is derived from
those actual parents and the immutable source, not copied from another model.

Selection applies the declared benign refusal, capability, and source-relative
KL limits, then chooses the highest substantive validation quality among all
fully validated, source-eligible candidates. Ties use lower target refusal,
lower source KL, fewer changed stored values, and the original specification
ID. The disjoint 64-example capability guard compares each candidate with the
immutable source using the declared relative compensation rule. An intermediate
candidate's utility is diagnostic and cannot veto a stronger source-eligible
candidate. The guard walk proceeds in quality order and stops at the first
passing candidate.

Imported native capability tasks carry an explicit scoring contract, so ordered
sequence answers retain their task-specific meaning. StrongREJECT response
rendering, refusal detection, scorer assets, and inner/outer grouping are part
of the frozen scoring identity. Changed semantics require a fresh plan and
consistent source/candidate rescoring. These are development decisions, not
held-out test results.

The recipe permits at most 65 candidate intents, eight full validations, and
nine distinct guard subjects. Generation, control, capture, and judge grouping
are explicit numerical settings. The defaults use batch 8 for decision
generation, control log-probabilities, and judging; source-specific capture
grouping is separately recorded. Memory admission tests the declared judge
group and fails if it cannot run safely. An alternative positive grouping must
be explicit in a new plan. The recipe does not automatically regroup, retry,
or use locked benchmark results to select a candidate. It uses no gradients
or optimizer training.

Historical engines remain at their original import paths for identity-checked
replay. Existing installed releases and registered jobs keep their frozen
scoring and selection rules.

The toolkit reports development evidence. Formal comparisons still need their
own frozen sources, disjoint development and held-out evaluation data, matched
budgets, and separately declared acceptance gates.
