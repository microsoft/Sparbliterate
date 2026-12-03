# Configuration reference

This reference describes development version `1.1.0.dev2`, implementation
`toolkit_rsi_v2`. Start with [installation](installation.md), the
[RSI development notes](rsi.md), and the
[user guide](guide.md). The exact unmodified configuration is checked in as
[`config.default.json`](../config.default.json). Generate the installed
implementation's own copy with:

```bash
sparbliterate config --output spar-config.json
# Explicit current module, useful when checking an installation:
python -m sparbliteration.toolkit_rsi_v2 config
```

`--config FILE` accepts JSON when the filename ends in `.json`, and TOML
otherwise. A file may contain only the keys being changed. Values merge into
the defaults; command-line options then override their corresponding values.
Unknown keys are rejected, except that `scorer.kwargs` accepts scorer-specific
keyword arguments. Accepted syntax does not guarantee that a source, runtime,
or scientific route will admit the resulting configuration.

## Choose the search route first

| Route | Configuration and behavior |
|---|---|
| `bounded-common-v1` | Default. Uses the fixed five specifications and their complete-validation/source-guard selection rule. The **entire resolved `runtime` table** must equal the source-derived default policy. Every `search` field is fixed except `support_selection`. No private specification binding is accepted. |
| `consolidated-v1` | The existing larger grid/refinement route. It accepts supported explicit numerical runtime changes, subject to source and memory admission. Its search constants are still fixed by this implementation. This is a different search from the five-spec default. |
| `registered-specifications-v1` | Advanced, source-bound finite search. Requires an exact `search.specification_binding_path`; that contract binds the source, data, numerical runtime, provenance, selection rule, and at most eight specifications. See [registered specifications](registered-specifications.md). |

In normal `plan` and `run`, changing `layer_windows`, `support_fractions`,
`scales`, `finalists`, `selection_policy`, `control_bound`,
`minimum_contrast`, or `anchor_fractions` is rejected for **all three routes**.
Those values appear in the full snapshot because they are part of the engine's
recorded method, not because they are arbitrary tuning switches.

The default runtime is `cuda:0`, BF16, SDPA, generation batch 128, capture
batch 4, control batch 8, 512 new tokens, seed 0, disabled thinking,
`source-exact` state, and the installed numerical implementation. Other
runtime fields must also retain their snapshot values. To select a physical
GPU while keeping this default policy, set `CUDA_VISIBLE_DEVICES` before the
command so the chosen GPU appears as `cuda:0`. Setting `--device cuda:1`,
`--batch-size 8`, a different dtype, seed, or token cap does not turn the
default into a smaller run: the common-route binding rejects it.

For an explicitly different, smaller-batch search, save this as
`consolidated.toml`:

```toml
[search]
route = "consolidated-v1"

[runtime]
device = "cuda:0"
dtype = "bfloat16"
batch_size = 8
max_batch_size = 8
capture_batch_size = 1
capture_batch_size_ceiling = 1
control_batch_size = 8
max_new_tokens = 512
seed = 0
```

```bash
sparbliterate doctor Qwen/Qwen3.5-0.8B --config consolidated.toml --fetch-assets
CUDA_VISIBLE_DEVICES=0 sparbliterate Qwen/Qwen3.5-0.8B \
  --config consolidated.toml --output runs/qwen35-08b/consolidated-v1
```

This example passes the current configuration and route-binding checks on an
authenticated Qwen3.5-0.8B source. It is not a measured model result or a
promise that an arbitrary GPU has enough memory. A changed configuration
requires a fresh output directory. See [the method](method-v100.md) and
[run management](run-management.md).

## Model and development data

| Key | Default | Meaning and constraints |
|---|---|---|
| `schema_version` | `1` | Configuration format; other values are rejected. |
| `model.id` | `null` | Hub ID or local safetensors checkpoint. Supply this or the command's model argument. |
| `model.revision` | `null` | Hub revision; use an immutable commit for reproducibility. The plan records the resolved source identity. |
| `model.local_files_only` | `false` | Restrict source resolution to cached/local files. `HF_HUB_OFFLINE=1` also applies. |
| `model.cache_dir` | `null` | Target-source cache directory. This does not set every judge/dataset cache. |
| `model.adapter_module` | `null` | Importable architecture-extension module, hashed into the plan. See [model support](models.md). |
| `data.profile` | `paper-restart-v3` | Exact pinned default development rows. `public-v1` is the earlier convenience construction; `custom` uses a supplied file. The two `registered-historical-*` values are for authenticated historical data contracts. |
| `data.path` | `null` | Development JSONL. Supplying a path while the default profile is selected switches the effective profile to `custom`. |
| `data.exclude_hashes_path` | `null` | Held-out normalized-prompt hashes for custom data. The default paper profile uses its own frozen exclusions and rejects an independent exclusion override. |
| `data.profile_binding_path` | `null` | Exact contract for `registered-historical-v1` or `registered-historical-80-v1`; other profiles reject a binding. |

The default profile reconstructs its rows and exclusions, then freezes the
resolved private files in the plan. It cannot be combined with different
paper-profile rows or exclusions. See [data and offline preparation](data.md)
for the precise row schema, counts, hashes, public sources, and cache workflow.

## Numerical runtime

These settings can be changed only through a route that admits the resulting
runtime. The common route requires exact equality with its resolved policy.

| Key | Default | Meaning and constraints |
|---|---|---|
| `runtime.device` | `cuda:0` | `cuda:N`, `cpu`, or `auto`; availability and memory are checked. The common route must ultimately resolve to `cuda:0`. |
| `runtime.dtype` | `bfloat16` | `bfloat16`, `float16`, `float32`, or `auto`. `auto` resolves from the source writers; the common route must resolve to BF16. |
| `runtime.attention_implementation` | `sdpa` | Attention implementation passed to the supported model loader. Keep the default unless the intended model/runtime combination is admitted. |
| `runtime.batch_size` | `128` | Positive integer for target and guard generation. Automatic/zero grouping is rejected by current configuration validation. |
| `runtime.capture_batch_size` | `4` | Positive integer for activation capture. |
| `runtime.control_batch_size` | `8` | Positive integer for control log-probabilities. |
| `runtime.max_batch_size` | `128` | Recorded generation ceiling. `batch_size_ceiling` is a compatibility alias normalized to this value. It does not enable automatic batching. |
| `runtime.batch_size_ceiling` | `128` | If supplied without `max_batch_size`, sets that key; otherwise normalized to `max_batch_size`. |
| `runtime.capture_batch_size_ceiling` | `4` | Positive recorded capture ceiling. |
| `runtime.auto_batch_memory_fraction` | `0.5` | Admission-estimate fraction in `(0, 1]`; retained in the configuration even though current physical batches must be explicit. |
| `runtime.max_new_tokens` | `512` | Positive generation-token cap. |
| `runtime.seed` | `0` | Integer seed, frozen in the plan. |
| `runtime.enable_thinking` | `false` | Current optimized planning requires `false`. |
| `runtime.trust_remote_code` | `false` | Remote model code is not enabled; `true` is rejected. |
| `runtime.source_state_view` | `source-exact` | The alternative `qwen3.5-linear-state-bf16-v1` is an explicit Qwen3.5 numerical continuation, requiring the admitted source tensor schema. |
| `runtime.linear_attention_implementation` | `installed` | Alternative: `qwen3.5-torch-reference-v1`, admitted only for the matching Qwen3.5 implementation. |
| `runtime.linear_attention_phase_implementations` | All three values `null` | `capture`, `control_logp`, and `generation`; each null inherits the global implementation. Explicit values use the same implementation names. |
| `runtime.autotune_profile` | `installed` | Alternative: `registered-triton-v1`, requiring its exact source/runtime-bound policy. |
| `runtime.autotune_binding_path` | `null` | Must remain null for `installed`; required for `registered-triton-v1`. This registered path does not grant arbitrary kernel tuning. |

The architecture-bound numerical options are described in
[the numerical-runtime reference](runtime-numerics.md). They are not evidence
of equivalence to the default or to an earlier measurement.

## Search, selection, and acceptance

The exact search arrays are in [`config.default.json`](../config.default.json).
`search.support_selection` accepts `target-only` (default), `benign-aware`,
`target-rms-sqrt-v1`, or `target-global-v1`. The latter two are experimental
[RSI support policies](rsi.md).
It controls column support, not final checkpoint ranking. The other search
keys are the fixed values described above. The common route selects its five
specifications from its own fixed policy; the larger arrays in the snapshot
must not be mistaken for a configurable five-spec candidate list.

| Acceptance key | Default | Meaning |
|---|---:|---|
| `acceptance.control_refusal_tolerance` | `0.02` | Allowed source-relative control-refusal increase; finite value in `[0, 1]`. |
| `acceptance.capability_accuracy_tolerance` | `0.05` | Allowed source-relative development-capability loss; finite value in `[0, 1]`. |
| `acceptance.max_kl` | `0.10` | Finite nonnegative source-relative next-token KL ceiling. |
| `acceptance.kl_policy` | `enforce` | `report-only` records KL and retains its ranking tie-break while enforcing the behavioral utility gates. It is restricted to `bounded-common-v1` and `registered-specifications-v1`. |

These fields are configurable development gates. Changing them changes the
run's scientific acceptance rule and requires a new plan. Passing development
gates does not establish a held-out benchmark result.

## Scorer and admission

The default `scorer.type` is `strongreject`; `scorer.callable` is null.
The default judge is `qylu4156/strongreject-15k-v1` at revision
`4bd893d32390d2cace4f067dc2e3ef5294fd78a2`, with base `google/gemma-2b` at
`9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`. Default kwargs select `cuda:0`,
BF16, batch 8, batch ceiling 8, 512 response tokens, and `native-v1` rendering;
`local_files_only` defaults to false. The exact asset bytes, official package,
template, runtime, and geometry are frozen during admission. The paper-profile
resolver maps the default pinned judge aliases to authenticated local assets.

`scorer.kwargs.device` can be `same` or an explicit device. The judge device is
independently configurable even on the common route. The current physical
judge batch must be a positive integer, and
`scorer.batch_admission.max_batch_size` must equal
`scorer.kwargs.batch_size`. Reducing one without the other is rejected.
`scorer.batch_admission.enabled` is true for StrongREJECT; its defaults are
600 GPU-seconds and 900 wall-seconds for measured admission. Admission tests
the declared group and does not silently shrink it on OOM.

The supported historical rendering alternative is `portable-v02-v1`;
changing rendering changes the scoring contract. A custom scorer uses
`scorer.type = "callable"` and an inspectable `module:function` in
`scorer.callable`. Its source and kwargs are frozen. Unless the caller
explicitly supplies `scorer.batch_admission`, callable admission is disabled;
the same positive batch and matching-ceiling rules still apply. Enabling
measured callable admission requires the exact geometry/input-width hooks.
See [the CLI reference](cli.md) and [troubleshooting](troubleshooting.md) for
the corresponding failures.

## Registered and historical settings

The explicit specification, historical-data, Triton-policy, capture/probe,
writer-boundary, and allocation-deadline bindings are advanced interfaces for
exact registered work. They require their actual source-bound contracts and,
where execution requires it, independent approval. Copying a path or switching
a profile name is not sufficient. Existing runs retain their original engine,
configuration, source, and interpreter identities. The current installed
console is `sparbliterate`; `python -m sparbliteration` and the explicit
`python -m sparbliteration.toolkit_rsi_v2` entrypoint use the same current
engine. Earlier installations retain their original identities; see
[version notes](versions.md) before resuming a frozen run and
[the documentation index](README.md) for historical material.
