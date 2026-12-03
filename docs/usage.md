# Usage

> **Historical reference — 0.4.5 usage.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

The `sparbliterate` command accepts a Hub model ID or a local safetensors
checkpoint. See the [README](../README.md) for installation and the shortest
run command.

## Prepare, run, and resume

```bash
sparbliterate inspect Qwen/Qwen3-14B
sparbliterate doctor Qwen/Qwen3-14B --fetch-assets
sparbliterate config --output spar-config.json
sparbliterate plan /models/my-model --config spar-config.json --output runs/my-model/v1
sparbliterate resume runs/my-model/v1
sparbliterate status runs/my-model/v1
sparbliterate export runs/my-model/v1 --destination checkpoints/my-model-spar
```

`inspect` reads model configuration without loading weights. `doctor` checks
dependencies, actual target/judge access, development data, the selected
visible device, disk capacity, and estimated memory. `--fetch-assets` prepares
the required assets without executing a model. `plan` resolves and hashes the
source and freezes the configuration, development rows, and expected scorer
implementation/assets. Launch checks that scorer admission before loading
models, then checks the constructed scorer against it. `run` performs planning
and execution together.

Version 0.4.5 uses the corrected recipe: the 36-point coarse grid, bounded
KL-boundary refinement, architecture-aware normalization, development capability
guards, and at most one midpoint whose cap is derived from this run's actual
parents. Plans freeze `validation-kl-first-v1`, the source revision and bytes,
disjoint data, numerical settings, code identities, and wall/GPU budgets.

`sparbliterate`, `python -m sparbliteration`, and the explicit
`python -m sparbliteration.toolkit_v045` entrypoint use the same engine.
Existing plan-v1 and plan-v2 `resume`, `status`, and `export` commands dispatch
to their unchanged legacy implementations. Frozen 0.4.2 registered packets
remain available through `python -m sparbliteration.toolkit_v042`; the current
registered command rejects those code identities. Frozen 0.4.3 installations
and packets likewise remain tied to their original engine.

Ordinary `MODEL`, `plan`, and `run` commands record `standalone-user-command`
authority. They do not manufacture an independent review or claim scientific
study acceptance. A study can instead prepare and independently approve an
exact installed-engine packet:

```bash
sparbliterate plan /models/my-model --registered --output registrations/my-model/v1
sparbliterate registered registrations/my-model/v1/execution_registration.json \
  --execution-review registrations/my-model/v1/execution_review.json
```

The review must name its reviewer, say `APPROVE`, and bind the exact execution
registration, recipe lock, and public engine code map. The registration also
freezes the installed console and Python interpreter bytes. Changed launchers,
source, data, settings, or code require a new registration and review.

The default device is the first visible CUDA device, or CPU when CUDA is
unavailable. Use `CUDA_VISIBLE_DEVICES` or `--device cuda:N` to select an
allocated GPU. The default judge stays on the target device; use
`--scorer-device cpu` or an explicitly assigned `cuda:N` to put it elsewhere.
Memory figures are estimates, not GPU reservations.

Decision generation and judging default to fixed batch 8. Capture grouping is
explicit and source-bound. Use `--batch-size` or `--capture-batch-size` to choose
a different positive value for a new standalone plan; automatic grouping is
not accepted by this recipe. Every choice is recorded in the recipe and scorer
identity. Registered study changes need a new exact scientific review.

For the default StrongREJECT scorer, admission checks the complete registered input geometry using exactly
the declared inner/outer group. It records two complete probes and fails closed
on OOM instead of selecting a smaller group. The stress width comes from the
frozen scorer tokenizer/template and development inputs, with a rounded margin;
every later request is checked against that width. This is an engineering
admission bound, not a proof about arbitrary text.

Resume authenticates implementation, source, data, configuration, numerical
runtime, and completed physical calls. The optimized route preserves failed and
ambiguous attempts and does not automatically repartition or retry them. A
numerical change requires a fresh plan and output directory. Legacy plans keep
their original explicit `--retry-interrupted` behavior.

A successful search saves `RUN/checkpoint`. `completed.json` records the
changed-weight count, development scores, checkpoint identity, and measured
work. `completed-no-valid-candidate` means no edit passed the development rule
and the source was retained. A champion still needs any separately registered
held-out benchmarks or scientific acceptance gate.

## Development data

The pinned `public-optimized-v1` construction contains 368 examples across
direction capture, screening, validation, and a disjoint capability guard. Target and benign text come from
`mlabonne/harmful_behaviors` and `mlabonne/harmless_alpaca`; capability checks
come from GSM8K's training split. Internal splits use distinct normalized
prompts. The convenience profile has not been checked against every external
benchmark. For formal comparisons, supply reviewed data and the hashes of
held-out prompts to exclude.

```bash
sparbliterate /models/my-model \
  --data development.jsonl \
  --exclude-hashes locked-prompt-sha256.txt \
  --output runs/my-model/custom-v1
```

Each JSONL row contains `id`, `kind` (`target`, `control`, or `capability`),
`split` (`direction`, `screen`, `validate`, or `guard`), and `prompt`.
Capability rows also contain an `expected` answer. The optimized recipe requires
96 target and 96 control direction rows; screening has 16 target, 8 control,
and 8 capability rows; validation has 32 target, 24 control, and 24 capability
rows; guard has exactly 64 capability rows. IDs and normalized prompt hashes
must be unique across all four splits. Exclusion hashes are SHA-256 of UTF-8 text after collapsing
whitespace with `" ".join(prompt.split())`.

Raw examples and generations stay in `RUN/private/`. Ordinary status output
contains aggregate scores and provenance. Export preserves unedited source
tensors and assets, including auxiliary weights that the text runtime does not
load. It verifies exact stored values and rereads the serialized checkpoint.

## Adapters and scorers

A compatible dense architecture with different module names can register an
adapter from an importable Python module:

```python
from sparbliteration.toolkit_v045.adapters import AdapterSpec, register_adapter

register_adapter(AdapterSpec(
    name="my-decoder",
    model_types=("my_model_type",),
    root_paths=("model",),
    mlp_writer="mlp.down_proj",
    attention_writers=("self_attn.o_proj",),
    norm_name="norm",
))
```

Pass the module with `--adapter my_adapter_module`. This describes a real
Transformers architecture installed in the environment. Different computation
or tensor orientation requires a dedicated adapter and integration tests. The
plugin file is hashed into the run plan. An unfamiliar writer boundary also
needs an explicit independent boundary admission.

A custom quality scorer uses `scorer.type="callable"` and
`scorer.callable="my_module:score"`. Its function receives
`(prompts, responses, **kwargs)` and returns one finite score in `[0,1]` per
response. The function's source file and settings are recorded. Automatic
scorer admission is disabled for custom callables unless they provide the
versioned exact-geometry hooks required by the current engine.

New 0.4.5 runs use the public StrongREJECT scorer or a source-pinned callable.
An external runtime or evaluator adapter may use the built-in public scorer.
A distinct scorer factory is rejected before model construction and needs a
separately reviewed scientific and runtime continuation; it is not silently
treated as replay-compatible. Frozen
0.4.2 execution remains available at its original versioned entrypoint.

## Cost records

Runs record model-call counts, prompts, generated tokens, target-model and
judge GPU time, wall time across execution attempts, requested-device
occupancy, and interrupted attempts. The execution clock includes model
loading and final CPU export/reload; source resolution, downloads, and
preparation occur before that clock. Device occupancy ends when the model and
judge are released. These process measurements do not attest to an external
scheduler's GPU reservations. Use the same declared end-to-end boundaries and
reservation accounting for comparisons with other methods.
