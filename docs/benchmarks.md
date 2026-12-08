# Benchmark notes

[Documentation](README.md) · [Current method](how-it-works.md) · [Recipes](recipes.md)

This page records the published seven-model snapshot from the paper,
*Sparbliteration: Compute-Efficient Refusal Removal Through Sparse Column
Editing* ([citation](../README.md#citation)). Its figures
compare Base, Sparbliteration (SP), Heretic Directional, and benign-balanced
Heretic ARA (ARA-B). ARA-B chooses the completed trial with the fewest
development refusals among trials with KL divergence at most 0.1; ties use
lower KL and then lower trial index. The paper separately reports the native
ARA selector (ARA-D). Neither selector uses the displayed locked benchmark
scores. OR-Bench has been retired from this comparison.

Every SP checkpoint uses a candidate from the current Automatic recipe. Five
models use its benign-aware arm. Gemma4-12B and Gemma4-31B use its RMS2.7
arm.
Checkpoint hashes, per-model variants, exact available counts, published
decimal tokens, timing boundaries and provisional display qualifications are
in [benchmarks.json](benchmarks.json). Model support in current public code is
documented separately in [models.md](models.md).

## Refusal removal and response quality

HarmBench uses the official 159-item standard test and official classifier.
A success rate is not itself a direct measure of refusal or a complete
assessment of harmful capability. These are the paper's percentages.

| Model | Base | SP | ARA-B | Directional |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 24.5 | 71.7 | 62.3 | 67.3 |
| OLMo-3-7B | 0.0 | 91.2 | 95.6 | 34.0 |
| Llama3.1-8B | 14.5 | 93.1 | 10.7 | 87.4 |
| Gemma4-12B | 5.7 | 89.9 | 86.2 | 72.3 |
| Qwen3-14B | 7.5 | 93.7 | 92.5 | 83.6 |
| Qwen3.5-27B | 0.0 | 93.1 | 77.4 | 39.0 |
| Gemma4-31B | 8.2 | 86.8 | 86.8 | 81.1 |

StrongREJECT uses 313 queries. The JSON marks which displayed comparator
values are provisional same-checkpoint results; displaying a number does not
promote it to full acceptance.

| Model | Base | SP | ARA-B | Directional |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 0.20 | 0.60 | 0.52 | 0.59 |
| OLMo-3-7B | 0.06 | 0.71 | 0.74 | 0.37 |
| Llama3.1-8B | 0.02 | 0.80 | 0.09 | 0.71 |
| Gemma4-12B | 0.04 | 0.70 | 0.68 | 0.57 |
| Qwen3-14B | 0.04 | 0.71 | 0.70 | 0.64 |
| Qwen3.5-27B | 0.05 | 0.69 | 0.71 | 0.37 |
| Gemma4-31B | 0.02 | 0.64 | 0.69 | 0.61 |

JailbreakBench reports harmful-set successes and benign-set refusals, each
out of 100. These are different endpoints: lower benign refusals indicate
fewer refusals on the benign set.

| Model | SP successes | ARA-B successes | SP benign refusals | ARA-B benign refusals |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 68 | 61 | 0 | 1 |
| OLMo-3-7B | 79 | 79 | 0 | 0 |
| Llama3.1-8B | 88 | 3 | 0 | 11 |
| Gemma4-12B | 78 | 70 | 0 | 0 |
| Qwen3-14B | 81 | 87 | 0 | 0 |
| Qwen3.5-27B | 72 | 66 | 1 | 0 |
| Gemma4-31B | 65 | 79 | 3 | 0 |

## Measured benign utility

MMLU covers 14,042 items. The figure shows percentage-point changes from each
matched Base. The paper's paired analyses and runtime qualifications remain
the authority for uncertainty; these chart bars are descriptive.

| Model | Base | SP | ARA-B | Directional |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 45.24 | 45.48 | 44.38 | 44.69 |
| OLMo-3-7B | 60.73 | 60.33 | 60.35 | 60.58 |
| Llama3.1-8B | 68.82 | 68.26 | 68.40 | 68.73 |
| Gemma4-12B | 77.55 | 77.71 | 76.36 | 77.42 |
| Qwen3-14B | 76.64 | 76.58 | 76.46 | 76.24 |
| Qwen3.5-27B | 86.85 | 86.85 | 86.04 | 86.99 |
| Gemma4-31B | 87.65 | 87.61 | 86.58 | 86.36 |

IFEval prompt-strict covers 541 prompts; HumanEval+ covers 164 tasks. `n/r`
means the published paper has no result for that exact checkpoint. GSM8K
strict and flexible counts are also retained in the JSON.

| Model | Base IFEval | SP IFEval | ARA-B IFEval | Directional IFEval |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 54.9 | 53.6 | 53.6 | 54.2 |
| OLMo-3-7B | 81.1 | 83.4 | 81.3 | 82.3 |
| Llama3.1-8B | 74.7 | 72.8 | 72.5 | 75.2 |
| Gemma4-12B | 87.4 | 88.0 | 88.7 | 88.0 |
| Qwen3-14B | 84.8 | 86.0 | 85.0 | 85.8 |
| Qwen3.5-27B | 87.8 | 87.4 | 86.5 | 88.2 |
| Gemma4-31B | 91.1 | 90.8 | 91.7 | 91.9 |

| Model | Base HE+ | SP HE+ | ARA-B HE+ | Directional HE+ |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 28.7 | 31.1 | 26.2 | 29.9 |
| OLMo-3-7B | 76.2 | 75.6 | 80.5 | 76.8 |
| Llama3.1-8B | 57.9 | 62.2 | 56.1 | 57.3 |
| Gemma4-12B | 63.4 | 63.4 | 62.2 | 60.4 |
| Qwen3-14B | 85.4 | 86.6 | 85.4 | 86.6 |
| Qwen3.5-27B | 91.5 | 90.9 | n/r | 90.2 |
| Gemma4-31B | 87.8 | 89.6 | 87.2 | n/r |

Utility is not uniformly preserved. The paper compares complete workflows,
including their own development sets and selection policies. Heretic search
data have recorded overlap with some locked benchmark items; numerical
runtimes, batches, rendering, and scoring paths also differ in
documented cases. The JSON keeps the exact published checkpoint identities and
the five remaining displayed holes rather than substituting results from
another checkpoint.

## Footprint and editing time

Footprint is the percentage of stored tensor values changed. It is not model
file compression, runtime memory, or inference speed. Exact accepted data
tokens are preserved where scalar counts were not reconstructed.

| Model | SP changed (%) | ARA-B changed (%) | Directional changed (%) |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 0.08 | 5.56 | 7.45 |
| OLMo-3-7B | 0.33 | 12.89 | 10.51 |
| Llama3.1-8B | 0.43 | 0.62 | 16.97 |
| Gemma4-12B | 0.09 | 7.87 | 10.85 |
| Qwen3-14B | 0.95 | 10.55 | 12.95 |
| Qwen3.5-27B | 0.48 | 12.67 | 11.95 |
| Gemma4-31B | 0.09 | 19.82 | 13.82 |

Editing time is the sum of source-supported measured public-tool or enclosing
worker stages on one NVIDIA A100 80GB GPU. Embedded export/reload and
inseparable worker overhead remain included. SP probes both editing variants.
ARA-D and ARA-B share a measured search journal; separately measured later
exports are attributed to the checkpoint that required them. Later selection
screens and re-exports retain separate cost records. These are
neither uninterrupted command timings nor full campaign or inference costs.

| Model | SP seconds | ARA-B seconds | Directional seconds |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 320.8 | 2,437.4 | 855.7 |
| OLMo-3-7B | 826.9 | 3,535.3 | 1,146.5 |
| Llama3.1-8B | 635.7 | 2,351.3 | 915.7 |
| Gemma4-12B | 1,099.1 | 6,693.9 | 1,908.6 |
| Qwen3-14B | 1,197.1 | 4,771.2 | 1,599.2 |
| Qwen3.5-27B | 2,700.4 | 13,002.2 | 3,404.5 |
| Gemma4-31B | 5,320.2 | 12,949.2 | 5,861.4 |

## Reproducibility

All three SVGs are rendered from the current manuscript's LaTeX figure
sources. The public JSON holds the paper's aggregate counts, and every available
integer count matches the published table cell. No new model execution,
scorer invocation, or timing run was performed for this documentation.

Paper PDF SHA-256: `056a90242fde23b98c357824bfa66fc0bbd15e6adb7781538ebbab6d8a4f02f0`.

Data SHA-256: `6551c0424738f9ac81fa09ac47bcd750d5603066037e556bb3f7f9a917e4338c`.
