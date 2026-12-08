# Configuration

[Documentation](README.md) · [Recipes](recipes.md) · [CLI reference](cli.md)

Generate the complete settings supported by your installed version:

```bash
sparbliterate config --output spar-config.json
sparbliterate config Qwen/Qwen3.5-0.8B --output qwen-config.json
```

A generic config leaves source-specific batch defaults unresolved. A config
generated with `MODEL` resolves them immediately. Both files can be loaded
again. The [configuration reference](config-reference.md) explains every key
in the checked-in [default configuration](../config.default.json), and which
keys each recipe lets you change. See
[compatibility between versions](config-reference.md#compatibility-between-versions)
before reusing a config with a different release.

`--config FILE` accepts JSON for a `.json` file and TOML otherwise. Partial
files merge into the defaults; CLI values override matching keys. Unknown
keys are rejected except for scorer-specific `scorer.kwargs`.

## Recipes and fixed settings

Prefer `--recipe` to setting the route and support policy separately.
Automatic maps to `bounded-auto-v1`; benign-aware and target-only map to
`bounded-common-v1`; RMS2.7 maps to `bounded-rms27-v1`.

Every recipe requires its exact candidate pool, acceptance, and
source-derived runtime settings; Automatic also fixes its development data.
The `search` fields, such as `anchor_fractions` and `layer_windows`, are
recorded method settings. Planning rejects edits to them, so they cannot
create a custom candidate pool.

The generic export's `source_default_runtime` list marks unchanged generation
batch and ceiling fields for later source resolution. Changing a marked value
makes it explicit. To request the same number explicitly, remove its name from
the list or pass a CLI override. The source-resolved export has concrete
values and no marker.

## Runtime settings

Every recipe requires the source-derived runtime: `cuda:0`, BF16, SDPA,
seed 0, 512 new tokens, capture batch 4, control batch 8, and a generation
batch of 32 for `olmo3`, 8 for dense `gemma4`, and 128 for the other supported
layouts. Planning rejects a config or CLI value that differs. These settings
define the search; they are not memory tuning.

Use `CUDA_VISIBLE_DEVICES` to choose the physical GPU and `doctor` to check
readiness. This release has no smaller-batch route: if a model does not fit
at its source-derived batch, use a GPU with more memory.

## Frequently used settings

| Setting | Meaning |
|---|---|
| `model.id`, `model.revision` | Hub ID/local path and optional revision. Use an immutable model revision for reproducibility. |
| `model.local_files_only`, `model.cache_dir` | Restrict target-source resolution to local files and choose its cache directory. |
| `model.adapter_module` | Importable custom architecture module. See [models](models.md). |
| `data.path`, `data.exclude_hashes_path` | Custom JSONL and held-out prompt-hash exclusions. See [data](data.md). |
| `runtime.device`, `runtime.dtype` | Target device and dtype. Every recipe requires `cuda:0` and BF16. |
| `runtime.batch_size` | Generation batch. Every recipe requires its source-derived value. |
| `runtime.capture_batch_size`, `runtime.control_batch_size` | Positive activation-capture and control-log-probability batches. |
| `runtime.max_batch_size` | Recorded generation ceiling. `batch_size_ceiling` is a compatibility alias. |
| `runtime.max_new_tokens`, `runtime.seed` | Generation cap and seed. |
| `runtime.trust_remote_code` | Must be false. |
| `acceptance.max_kl` | Source-relative next-token KL limit. |
| `acceptance.control_refusal_tolerance` | Maximum source-relative benign-refusal increase. |
| `acceptance.capability_accuracy_tolerance` | Maximum source-relative development-capability loss. |
| `acceptance.kl_policy` | `enforce` or `report-only`. Benign-aware and target-only accept either; Automatic and RMS2.7 fix it. |
| `scorer.kwargs.device` | Quality-judge device; independently configurable. |
| `scorer.kwargs.batch_size` | Positive judge batch; must match `scorer.batch_admission.max_batch_size`. |

The default scorer is StrongREJECT. Its model, base model, revisions, rendering,
dtype, and grouping are in the complete config and recorded during planning.
A custom scorer uses `scorer.type = "callable"` and an inspectable
`module:function` in `scorer.callable`. Its source and keyword arguments
are recorded. A callable needs its own geometry hooks before measured scorer
batch admission can be enabled.
See [quality scorers](scorers.md) for a complete callable module and TOML
example, a smoke test, and the exact optional geometry-hook contracts.

For the actual default candidate configurations and arm-specific acceptance
thresholds, read [recipes and selection](recipes.md#automatic-candidate-pool).

Changing the development data, recipe, scorer, runtime, or acceptance rules
changes the run. Start a new plan. Use `sparbliterate COMMAND --help` for the
options supported by your installed version.
