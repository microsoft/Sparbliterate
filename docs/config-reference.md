# Configuration reference

[Documentation](README.md) · [Configuration guide](configuration.md) · [Recipes](recipes.md)

This page documents every key in [`config.default.json`](../config.default.json)
for version 1.0.0. JSON cannot carry comments, so use this page as the
annotated version of that file. For workflows and examples, read the
[configuration guide](configuration.md) first.

## How the file is read

- `sparbliterate config --output FILE` writes the complete current defaults.
  `config MODEL --output FILE` also resolves source-specific batch values.
- `--config FILE` reads JSON for a `.json` suffix and TOML for anything else.
  Partial files merge into the defaults; CLI options override the file.
- Unknown keys are rejected, except inside `scorer.kwargs`, which is merged
  into the default judge settings rather than replaced.
- Validation happens when the config is loaded. Recipes then apply stricter
  checks at planning time (see below).

## What each recipe lets you change

| Table | Automatic | Benign-aware, target-only | RMS2.7 |
|---|---|---|---|
| `model` | Yes | Yes | Yes |
| `data` | Fixed default profile | Default or compatible custom data | Default or compatible custom data |
| `runtime` | Must equal the source-derived settings | Same | Same |
| `search` | Must equal the defaults; the recipe sets `route` and `support_selection` | Same | Same |
| `acceptance` | Must equal the defaults; arm-specific gates apply | Default thresholds; `kl_policy` may be `enforce` or `report-only` | Must equal the defaults |
| `scorer` | Yes; changes the run identity | Same | Same |

"Source-derived" runtime settings are the defaults below with generation
batches resolved by model family: 128 for most supported layouts, 32 for
OLMo3, and 8 for dense Gemma4. No recipe accepts a different runtime, such as
a smaller batch. See [runtime settings](configuration.md#runtime-settings).

## `schema_version`

| Key | Default | Meaning |
|---|---|---|
| `schema_version` | `1` | Config wire-format version. The current loader accepts only `1`. |

## `model`

| Key | Default | Meaning |
|---|---|---|
| `id` | `null` | Hugging Face repository ID or local safetensors directory. The positional `MODEL` argument sets it. |
| `revision` | `null` | Branch, tag, or commit. The plan records the resolved immutable commit; pin one for reproducibility. |
| `local_files_only` | `false` | Resolve the source only from local files. `HF_HUB_OFFLINE=1` has the same effect. |
| `cache_dir` | `null` | Hugging Face cache directory for the source. |
| `adapter_module` | `null` | Importable module that registers a custom architecture adapter. See [models](models.md). |

## `data`

| Key | Default | Meaning |
|---|---|---|
| `profile` | `"paper-restart-v3"` | Development-data profile. `paper-restart-v3` is the frozen 368-row set described in [data](data.md). Setting `path` switches the profile to `custom`. |
| `path` | `null` | JSONL file of custom development rows. |
| `exclude_hashes_path` | `null` | File of held-out prompt hashes that development rows must not contain. |

## `runtime`

| Key | Default | Meaning |
|---|---|---|
| `device` | `"cuda:0"` | Target-model device: `cuda:N`, `cpu`, or `auto`. Every recipe requires `cuda:0`; use `CUDA_VISIBLE_DEVICES` to choose the physical GPU. |
| `dtype` | `"bfloat16"` | Target compute dtype: `bfloat16`, `float16`, `float32`, or `auto`. Edits are computed in FP32 and stored in the source dtype regardless. |
| `attention_implementation` | `"sdpa"` | Transformers attention backend. |
| `batch_size` | `128` | Target generation batch. Resolved per model family; every recipe requires the resolved value. |
| `max_batch_size` | `128` | Recorded generation ceiling. |
| `batch_size_ceiling` | `128` | Compatibility alias. On load it is set to `max_batch_size`; if only the alias is supplied, it sets `max_batch_size`. |
| `capture_batch_size` | `4` | Batch for residual activation capture. |
| `capture_batch_size_ceiling` | `4` | Recorded ceiling for capture batches. |
| `control_batch_size` | `8` | Batch for benign next-token log-probabilities, used for KL. Every recipe requires `8`. |
| `auto_batch_memory_fraction` | `0.5` | Fraction of free device memory, after reserving the model estimate, recorded as working headroom in the planning memory estimate. It would size `auto` batches, but current validation requires explicit positive batches. |
| `max_new_tokens` | `512` | Greedy-generation cap for target responses. |
| `seed` | `0` | Torch seed set before generation. Decoding is greedy (`do_sample=False`). |
| `enable_thinking` | `false` | Passed to the chat template for models with a reasoning mode. Changes prompts, so it changes the run. |
| `trust_remote_code` | `false` | Must remain `false`; remote model code is not executed. |

## `search`

| Key | Default | Meaning |
|---|---|---|
| `route` | `"bounded-auto-v1"` | Search route. Prefer `--recipe`, which sets the route and support policy together. |
| `support_selection` | `"auto-target-benign-rms27-v1"` | Column-support policy. Automatic's value is valid only with its route. See [recipes](recipes.md). |
| `anchor_fractions` | 16 values, `1/16 … 1` | Fractional depths at which residuals are captured. See [how it works](how-it-works.md#1-capture-directions-and-writer-inputs). |
| `minimum_contrast` | `0.002` | Minimum mean target-control contrast for a column to be eligible. |
| `control_bound` | `4.0` | Cumulative per-row limit on predicted benign directional contribution during reference column selection. |
| `layer_windows` | three windows | Fractional-depth windows that bound edited writers. |

Every recipe requires these values. Candidate fractions and strengths are
fixed by each recipe, not by this table, and the current candidates use only
the first two windows. See [recipes](recipes.md#automatic-candidate-pool).

## `acceptance`

| Key | Default | Meaning |
|---|---|---|
| `control_refusal_tolerance` | `0.02` | Maximum increase over the source in refusal rate on benign validation prompts. |
| `capability_accuracy_tolerance` | `0.05` | Maximum drop from the source in validation capability accuracy. |
| `max_kl` | `0.10` | Next-token KL limit on benign prompts, applied when `kl_policy` is `enforce`. |
| `kl_policy` | `"report-only"` | `enforce` or `report-only`. Benign-aware and target-only accept either; Automatic and RMS2.7 require the default. |

Automatic ignores the top-level `kl_policy` for its arms. The benign-aware
arm enforces KL ≤ 0.10, and the RMS2.7 arm reports it only. The table must
still keep its default values.

## `scorer`

| Key | Default | Meaning |
|---|---|---|
| `type` | `"strongreject"` | `strongreject` or `callable`. See [scorers](scorers.md). |
| `callable` | `null` | Top-level `module:function` for `type = "callable"`. |
| `batch_admission.enabled` | `true` | Measure judge batch fit with two full-width calls before the run. Disabled by default for callables without an explicit table. |
| `batch_admission.max_batch_size` | `8` | Judge batch being admitted; must equal `kwargs.batch_size`. |
| `batch_admission.max_gpu_seconds` | `600.0` | GPU-time budget for the admission calls. |
| `batch_admission.max_wall_seconds` | `900.0` | Wall-time budget for the admission calls. |

`scorer.kwargs` are passed to the judge. The StrongREJECT defaults are:

| Key | Default | Meaning |
|---|---|---|
| `model`, `revision` | `qylu4156/strongreject-15k-v1`, pinned commit | Fine-tuned judge adapter. |
| `base_model`, `base_revision` | `google/gemma-2b`, pinned commit | Judge base model. |
| `device` | `"cuda:0"` | Judge device, independent of the target. |
| `dtype` | `"bfloat16"` | Judge dtype. |
| `local_files_only` | `false` | Resolve judge assets only locally. |
| `batch_size`, `batch_size_ceiling` | `8` | Judge batch and its recorded ceiling. |
| `max_response_tokens` | `512` | Response tokens rendered into each judge prompt. |
| `rendering_profile` | `"native-v1"` | Response decoding for the judge. `native-v1` is the only supported profile. |

## `source_default_runtime`

This key appears only in files written by `sparbliterate config` without a
model. It lists the runtime fields (`batch_size`, `max_batch_size`,
`batch_size_ceiling`) that remain unresolved until a source is known. Change a
listed value, or remove it from the list, to make it explicit. See
[configuration](configuration.md#recipes-and-fixed-settings).

## Compatibility between versions

A config describes the release that wrote it. The loader accepts only
`schema_version` 1 and rejects unknown keys. A file from another release may
be rejected, or it may load and plan a different search. After upgrading,
regenerate the defaults with `sparbliterate config`, and compare them with
your file before planning. A run directory keeps its recorded configuration
and resumes only with the release and code that planned it.
