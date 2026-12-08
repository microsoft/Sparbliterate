# Recipes and selection

[Documentation](README.md) · [How it works](how-it-works.md) · [Configuration](configuration.md) · [CLI reference](cli.md)

Sparbliteration measures residual directions and the inputs to attention and
MLP output projections. It edits selected columns of those stored matrices,
evaluates candidates on development data, and exports an eligible checkpoint.
The edit is sparse in stored weights; it is not adapter fine-tuning or
quantization.

## Choose a recipe

| `--recipe` | Behavior |
|---|---|
| `auto` | Default. Compare five benign-aware candidates with one RMS2.7 candidate using a shared capture. |
| `benign-aware` | Fixed five-candidate search with benign-aware column support and an enforced KL gate. |
| `target-only` | The same five specifications with target-only column support and an enforced KL gate. |
| `rms27` | Single RMS-normalized candidate at scale 2.7. KL is reported; behavioral utility gates remain. |

The current default is Automatic. Target-only and benign-aware runs use
different support selection, so their checkpoints and measurements are not
interchangeable. Choose the recipe explicitly when comparing runs.

Automatic retains the eligible benign-aware champion unless the RMS candidate
has strictly higher development quality, no lower combined development
capability count, and no more benign refusals. If only one arm has an eligible
candidate, it uses that candidate. If neither does, the run finishes without
an edited checkpoint. Its benign-aware arm enforces KL; its RMS arm reports KL.
Both use fixed behavioral utility gates.

## Automatic candidate pool

A candidate is one complete proposed edited model, derived independently
from the unchanged source. Automatic uses these six fixed specifications:

| Candidate | Column support | Decoder-depth window | Nominal stored-weight fraction | Global strength |
|---|---|---|---|---|
| `target-benign_w0_f0.001_a1.5` | Benign-aware | 25-75% | 0.1% | 1.5 |
| `target-benign_w0_f0.001_a2.3` | Benign-aware | 25-75% | 0.1% | 2.3 |
| `target-benign_w1_f0.001_a1` | Benign-aware | 1/3-90% | 0.1% | 1.0 |
| `target-benign_w1_f0.01_a3.2` | Benign-aware | 1/3-90% | 1% | 3.2 |
| `target-benign_w1_f0.01_a4` | Benign-aware | 1/3-90% | 1% | 4.0 |
| `rms27_w0_f0.001_a2.7` | RMS-normalized | 25-75% | 0.1% | 2.7 |

Strength is one alpha for every selected column in a candidate, not an
independently fitted parameter per column. Candidates sharing a window,
fraction, and support policy share selected columns but use different
strengths. Exact stored-value changes can be smaller than the nominal budget.
See [column selection and the edit equation](how-it-works.md#3-select-a-sparse-support).

The benign-aware policy ranks by `target_contrast / (benign_RMS + 1e-6)` and
enforces a cumulative predicted control-effect bound. RMS2.7 keeps its
reference column count per writer, but reranks eligible columns by
`target_contrast / sqrt(benign_RMS + 1e-6)`. It does not recheck the cumulative
bound after substitution.
The explicit target-only recipe instead reranks by target contrast alone;
it is not part of Automatic's six-candidate pool.

## Acceptance and final selection

Every distinct non-no-op candidate receives complete validation against the
same source baseline: 32 target prompts, 24 benign controls, and 24 capability
questions. Byte-identical candidates reuse measurements. These rows are
separate from the 96 target and 96 control capture rows.

| Source-relative validation gate | Benign-aware arm | RMS2.7 arm |
|---|---|---|
| Increase in benign refusal rate | At most 0.02 (2 percentage points) | Same |
| Reduction in capability accuracy | At most 0.05 (5 percentage points) | Same |
| Benign next-token KL | At most 0.10 | Reported, not an eligibility limit |
| Target quality | Must strictly improve over the source | Same |

The top-level Automatic config says `kl_policy = "report-only"`, but the
benign-aware arm still enforces its own KL limit. The
[arm-specific policy](../sparbliteration/toolkit/auto_recipe.py)
is authoritative.

Within an arm, valid candidates are ranked by higher mean target quality,
lower target refusal, lower source KL, fewer changed stored values, and then
ascending specification ID. In that order, the separate 64-question
capability guard selects the first passing candidate. It requires relative
capability loss strictly below 5% and relative quality gain sufficient to
compensate for any relative capability loss. This is a relative guard, not the
5-percentage-point validation gate.

For positive source quality and guard accuracy, the compensation condition is
`(quality - source_quality) / source_quality + (accuracy - source_accuracy) / source_accuracy >= 0`.
For a zero source reference, a strict gain from zero supplies unbounded
positive compensation, and zero baseline accuracy cannot lose accuracy.
See [the exact source guard](../sparbliteration/toolkit/selection_policy.py).

If both arms have eligible champions, RMS2.7 replaces benign-aware only when
it has strictly higher quality on the 32 target rows, at least as many correct
answers across the combined 24 validation and 64 guard questions, and no
additional refusals on the 24 benign controls. Ties retain benign-aware.
If only one arm qualifies it wins; if neither qualifies no edited champion
is exported. An RMS guard can be skipped if complete validation already proves
that RMS cannot replace the eligible benign-aware winner.

The final decision is recorded in `runs/automatic_selection.json`. This
comparison uses no additional prompts and no held-out benchmark scores.
[Scorers](scorers.md) explains the quality metric; [data](data.md) documents
the prompt sources. These checks are not a statistical guarantee of general
utility preservation.

## Fixed settings and alternatives

Every recipe fixes its candidate pool and numerical runtime. Automatic
also requires its exact default development data. The default uses BF16, SDPA,
`cuda:0`, seed 0, 512 new tokens,
capture batch 4, and control batch 8. Generation batch is 32 for `olmo3`,
8 for dense `gemma4`, and 128 for the other supported layouts. These settings
are source-derived; they are not automatic memory tuning.

Use `CUDA_VISIBLE_DEVICES` to select the physical GPU. There is no
smaller-batch alternative; see [runtime settings](configuration.md#runtime-settings).

The default dataset and quality judge are resolved and verified during
planning. Custom data has a fixed schema and split counts. Use the
benign-aware, target-only, or RMS2.7 recipe for a custom-data experiment.
See [development data](data.md).

The selection decision establishes eligibility on recorded development checks.
Evaluate an exported checkpoint separately on data and tasks that were not used
to choose it.
