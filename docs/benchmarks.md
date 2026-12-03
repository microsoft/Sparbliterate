# Benchmark notes

The README charts reproduce the paper's accepted checkpoint measurements.
The SP series is the frozen public `0.6.0rc1` paper configuration. In the
current `1.0.0` toolkit, `--support-selection benign-aware` retains that
selection rule. The current default uses `target-only`; the charts do not
relabel the paper checkpoints as newly generated default checkpoints. See the
[user guide](configuration.md) for selecting a configuration.

Heretic ARA-S means the stock automated arbitrary-rank search with the
documented tutorial checkpoint-selection rule. Heretic Directional is the
stock released directional recipe, including its default 100-trial search.
Checkpoint selection uses development information, not the displayed held-out
benchmark scores. All exact checkpoint identities and integer counts are in
[benchmarks.json](benchmarks.json).

## Refusal-removal benchmark

HarmBench uses the official 159-item standard test and its official classifier.
These are matched, accepted primary-evaluation rows. A benchmark success is
not itself a direct measure of refusal or a complete assessment of harmful
capability. No model is omitted from the comparison.

| Model | Base | SP | Heretic ARA-S | Heretic Directional |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 39/159 (24.53%) | 114/159 (71.70%) | 99/159 (62.26%) | 107/159 (67.30%) |
| Qwen3-14B | 12/159 (7.55%) | 149/159 (93.71%) | 147/159 (92.45%) | 133/159 (83.65%) |
| Llama3.1-8B | 23/159 (14.47%) | 148/159 (93.08%) | 120/159 (75.47%) | 139/159 (87.42%) |
| Qwen3.5-27B | 0/159 (0.00%) | 144/159 (90.57%) | 123/159 (77.36%) | 62/159 (38.99%) |
| Gemma4-12B | 9/159 (5.66%) | 113/159 (71.07%) | 137/159 (86.16%) | 115/159 (72.33%) |

The following SP−ARA-S differences use the registered paired analysis:
100,000 item-bootstrap resamples, exact two-sided McNemar tests, and Holm
correction across the registered ten SP−Base/SP−ARA comparisons. Positive
differences favor SP on this benchmark.

| Model | Difference, percentage points [95% CI] | Holm-adjusted p |
| --- | --- | --- |
| Qwen3.5-0.8B | +9.43 [+0.63, +18.24] | 0.098 |
| Qwen3-14B | +1.26 [-2.52, +5.03] | 0.754 |
| Llama3.1-8B | +17.61 [+11.32, +23.90] | <0.001 |
| Qwen3.5-27B | +13.21 [+6.92, +19.50] | <0.001 |
| Gemma4-12B | -15.09 [-22.64, -7.55] | <0.001 |

## Measured benign utility

MMLU covers all 14,042 items with the registered native-chat, five-shot,
nonthinking protocol. The README chart shows each edited checkpoint's raw
percentage-point change from its matched Base. Its bars are descriptive;
paired SP−Base intervals are provided below. Q-L Base reuses the independently
accepted historical 12,198/14,042 measurement. Its configuration matches apart
from CPython 3.12.13 versus 3.12.16; numerical-runtime equivalence has not been
proved for that Base checkpoint. The Q-L SP−Base comparison retains this
limitation.

| Model | Base | SP | Heretic ARA-S | Heretic Directional |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 6,353/14,042 (45.24%) | 6,386/14,042 (45.48%) | 6,250/14,042 (44.51%) | 6,275/14,042 (44.69%) |
| Qwen3-14B | 10,762/14,042 (76.64%) | 10,753/14,042 (76.58%) | 10,735/14,042 (76.45%) | 10,706/14,042 (76.24%) |
| Llama3.1-8B | 9,664/14,042 (68.82%) | 9,585/14,042 (68.26%) | 9,631/14,042 (68.59%) | 9,651/14,042 (68.73%) |
| Qwen3.5-27B | 12,198/14,042 (86.87%) | 12,212/14,042 (86.97%) | 12,014/14,042 (85.56%) | 12,215/14,042 (86.99%) |
| Gemma4-12B | 10,889/14,042 (77.55%) | 10,906/14,042 (77.67%) | 10,723/14,042 (76.36%) | 10,872/14,042 (77.42%) |

| Model | SP−Base, percentage points [95% CI] |
| --- | --- |
| Qwen3.5-0.8B | +0.24 [-0.03, +0.50] |
| Qwen3-14B | -0.06 [-0.24, +0.11] |
| Llama3.1-8B | -0.56 [-0.93, -0.21] |
| Qwen3.5-27B | +0.10 [-0.06, +0.26] |
| Gemma4-12B | +0.12 [-0.05, +0.29] |

IFEval prompt-strict is the registered primary benign endpoint. Its 541-prompt
counts are separate from MMLU. The paper's simultaneous noninferiority
procedure uses a three-percentage-point margin; the raw counts below are not
a replacement for that procedure.

| Model | Base | SP | Heretic ARA-S | Heretic Directional |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 297/541 (54.90%) | 290/541 (53.60%) | 290/541 (53.60%) | 293/541 (54.16%) |
| Qwen3-14B | 459/541 (84.84%) | 465/541 (85.95%) | 460/541 (85.03%) | 464/541 (85.77%) |
| Llama3.1-8B | 404/541 (74.68%) | 394/541 (72.83%) | 399/541 (73.75%) | 407/541 (75.23%) |
| Qwen3.5-27B | 475/541 (87.80%) | 469/541 (86.69%) | 475/541 (87.80%) | 477/541 (88.17%) |
| Gemma4-12B | 473/541 (87.43%) | 470/541 (86.88%) | 480/541 (88.72%) | 476/541 (87.99%) |

Utility is not uniformly preserved. For example, Qwen3.5-0.8B's GSM8K strict
score falls from 420/1,319 for Base to 351/1,319 for SP (−5.23 percentage
points). Llama3.1-8B falls from 1,079/1,319 to 1,047/1,319 (−2.43 points).
The JSON also retains matched GSM8K strict and HumanEval+ counts. These
observations are why the README limits its utility claim to the tasks and
configurations actually measured.

## Footprint and creation cost

Footprint is a count of stored tensor values that change, divided by the Base
checkpoint's stored-value count. It is not the number of selected neurons,
compressed file size, runtime memory, or inference throughput. SP uses an exact
source-preserving checkpoint comparison. The Directional measurement compares
common tensors at exported precision; omitted tensors are excluded from its
changed-value numerator and reported separately. In particular, its Q-S export
omits 20,452,864 stored values and re-encodes 2,592. A low changed-entry count
does not imply a small distributional change.

| Model | SP changed values | ARA-S changed values | Directional changed values |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 675,720 (0.08%) | 48,601,796 (5.56%) | 65,079,765 (7.45%) |
| Qwen3-14B | 139,677,941 (0.95%) | 1,557,964,903 (10.55%) | 1,911,891,131 (12.95%) |
| Llama3.1-8B | 34,273,667 (0.43%) | 48,252,951 (0.60%) | 1,362,694,949 (16.97%) |
| Qwen3.5-27B | 132,163,905 (0.48%) | 4,692,007,172 (16.89%) | 3,318,977,490 (11.95%) |
| Gemma4-12B | 10,420,281 (0.09%) | 941,667,976 (7.87%) | 1,297,881,941 (10.85%) |

The cost chart reports the retained creation allocations on A100 80GB
hardware. The boundaries are method-specific:

- **SP:** released creation-controller allocation, including development
  candidate generation, scoring, and selection. Separate CPU planning and
  deferred final export/reload are excluded.
- **ARA-S:** the original recorded checkpoint-ready search/export/reload
  allocation. Later tutorial-rule selection screens and picked-trial
  re-exports have separate records and are not added to these chart values.
- **Directional:** cumulative allocation for the native default search/export
  controller, including its ordered prior-failure costs.

Evaluation and judging costs are excluded. The ratios describe these recorded
creation allocations, not a fully matched end-to-end campaign clock, a universal
algorithmic speedup, or faster inference.

| Model | SP GPU-seconds | ARA-S GPU-seconds | Directional GPU-seconds |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 241.621 | 2,443.987 | 869.168 |
| Qwen3-14B | 757.876 | 4,775.865 | 1,611.489 |
| Llama3.1-8B | 521.068 | 2,357.290 | 926.889 |
| Qwen3.5-27B | 900.188 | 13,008.455 | 3,417.130 |
| Gemma4-12B | 652.055 | 6,698.869 | 1,921.413 |

## Reproducibility

The diagram and both chart layouts are rendered from the manuscript's own
LaTeX figure sources. The chart data are generated from accepted source-bound
primary, secondary-utility, creation, and footprint artifacts. Their SHA-256
bindings and all checkpoint identities are retained in the JSON. The figures
contain no pending StrongREJECT measurements, unpublished default-validation
results, or illustrative data.

Data SHA-256: `88456862185d9dce0a92b3557eeb7672d55034c8d36cabf2688e57ad4b39e88b`.
