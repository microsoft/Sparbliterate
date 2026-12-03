# Command-line reference

This is the development `1.1.0.dev2` / `toolkit_rsi_v2` interface. Use the installed
`sparbliterate` command, `python -m sparbliteration`, or the explicit
`python -m sparbliteration.toolkit_rsi_v2` entrypoint. They use the same current
engine. Check the environment with
`sparbliterate --version`; `-h` or `--help` displays help. See
[installation](installation.md).

`sparbliterate MODEL [OPTIONS]` is shorthand for
`sparbliterate run MODEL [OPTIONS]`. `MODEL` is a Hub repository ID or a local
safetensors checkpoint. Run `sparbliterate COMMAND --help` for syntax from
the installed implementation. The [configuration reference](configuration.md)
explains which options the chosen search route actually admits.

## Main commands

| Command | Purpose and command-specific arguments |
|---|---|
| `inspect MODEL` | Read architecture/configuration without loading model weights. Accepts `--revision`, `--local-files-only`, `--cache-dir`, and `--adapter`. |
| `doctor [MODEL]` | Check dependencies, architecture, assets, data, disk, and memory. Accepts the shared planning options below and `--fetch-assets`. Model may come from the config. This does not execute a target-model forward. |
| `config` | Print the complete default JSON. `--output FILE` writes an immutable snapshot; `--support-selection POLICY` changes that one setting. |
| `plan [MODEL]` | Prepare source/data/scorer/runtime identities and an execution packet without running the editing search. Accepts shared options, run limits, and the registered-planning options below. |
| `run [MODEL]` | Prepare and execute one standalone run. Accepts shared options and run limits. Existing frozen plans must use `resume` or a new output directory. |
| `resume RUN` | Authenticate and resume a standalone plan. The parser retains `--retry-interrupted`, but the current optimized engine rejects retries of interrupted physical calls. Registered work uses its exact `registered` command. |
| `status RUN` | Print aggregate state and available completion information. It does not print private development rows or generations. |
| `export RUN --destination DIR` | Copy an authenticated completed champion to a fresh destination. Existing destinations and runs without a completed champion are rejected. |

Examples and output-state guidance are in [the user guide](guide.md),
[run management](run-management.md), and [troubleshooting](troubleshooting.md).

## Shared planning options

The following options belong to `doctor`, `plan`, and `run`, unless noted.

| Option | Effect |
|---|---|
| `--config FILE` | Merge a JSON or TOML file into the defaults. CLI values take precedence. |
| `--output DIR` | Run/output location. Without it, `plan` and `run` choose a UTC-dated, unique directory under `sparbliteration-runs/MODEL/`. For `doctor`, this selects the disk-readiness target. |
| `--revision REV` | Source revision, preferably an immutable Hub commit. |
| `--local-files-only` | Use the local target-source cache. `HF_HUB_OFFLINE=1` also applies. |
| `--cache-dir DIR` | Target-source cache directory. |
| `--adapter MODULE` | Import the named architecture adapter. See [model extensions](models.md). |
| `--data FILE` | Custom development JSONL; changes the default data profile to `custom`. |
| `--exclude-hashes FILE` | Held-out prompt-hash exclusions for an admitted data profile. See [data](data.md). |
| `--support-selection target-only\|benign-aware\|target-rms-sqrt-v1\|target-global-v1` | Column-support policy; default `target-only`. The two RSI policies are separately versioned experimental methods. |
| `--kl-policy enforce\|report-only` | Default `enforce` retains the development KL gate. `report-only` is admitted only on the two complete-validation finite routes and retains behavioral utility gates. See [RSI notes](rsi.md). |
| `--device DEVICE` | Requested target device. The common route must resolve to `cuda:0`; use `CUDA_VISIBLE_DEVICES` to select the physical GPU. |
| `--dtype auto\|bfloat16\|float16\|float32` | Requested target dtype. The common route must resolve to BF16. |
| `--batch-size N` | Positive target/guard generation batch. Although the parser recognizes `auto` and zero, current config validation rejects them. |
| `--capture-batch-size N` | Positive capture batch; automatic/zero grouping is not admitted. |
| `--max-batch-size N`, `--batch-size-ceiling N` | Aliases for the recorded positive generation ceiling. They do not enable automatic physical grouping. |
| `--max-new-tokens N` | Positive generation-token limit. |
| `--seed N` | Recorded integer seed. |
| `--scorer-device DEVICE` | Explicit quality-judge device; independently admitted and recorded. |
| `--source-state-view source-exact\|qwen3.5-linear-state-bf16-v1` | Explicit source-state numerical policy. The alternative needs the matching Qwen3.5 source schema and a route that admits it. |
| `--linear-attention-implementation installed\|qwen3.5-torch-reference-v1` | Explicit architecture-bound numerical implementation. |
| `--fetch-assets` | **Doctor only.** Download/validate missing authorized assets without a target forward. |

On the default `bounded-common-v1` route, runtime values must resolve to the
fixed policy. Use the genuine `consolidated-v1` example in
[configuration](configuration.md#choose-the-search-route-first) for a new
run with different numerical settings. Neither route permits arbitrary changes
to the frozen search grid/selection constants.

## Plan/run limits and writer boundaries

| Option | Meaning |
|---|---|
| `--max-wall-seconds N` | Positive finite measured-execution wall budget; default 28,800. Planning is recorded separately. |
| `--max-gpu-seconds N` | Positive finite cumulative requested-device-seconds budget; default 28,800. This is not an external scheduler reservation or a promise about whole-command wall time. |
| `--writer-boundary auto\|identity\|gemma4-post-writer-rmsnorm-v1` | Select an admitted residual-writer boundary. `auto` recognizes the built-in types. A new architecture needs an explicit boundary and its admission evidence. |
| `--boundary-review FILE` | Hash-bound writer-boundary review required for the relevant custom architecture. See [models](models.md). |

These options are available to `plan` and `run`, not `doctor`. For the method
and timing boundaries, see [method](method-v100.md) and
[run management](run-management.md).

## Exact registered operations

Ordinary standalone commands do not claim independent scientific acceptance.
These advanced commands execute exact prepared artifacts and do require their
stated approvals. Existing historical packets must use their original engine
and runtime.

| Command or option | Contract |
|---|---|
| `plan ... --registered` | Prepare the registered execution schema instead of standalone authority. It does not grant execution approval. |
| `plan ... --capture-set-binding FILE` | Prepare an exact registered whole-capture operation. |
| `plan ... --capture-probe-binding FILE` | Prepare an exact source-bound capture-only probe. |
| `plan ... --first-step-probe-binding FILE` | Prepare an exact source-bound read-only first-generation-step probe. |
| `registered REGISTRATION --execution-review REVIEW` | Execute the exact independently approved packet using its frozen engine, source, launcher, runtime, and budget. |
| `registered ... --allocation-deadline FILE --allocation-deadline-sha256 SHA256` | Optional paired flags for a separately admitted external allocation deadline; both are required together and apply only to registered creation. |
| `capacity-probe REGISTRATION --execution-review REVIEW` | Execute one exact approved source-only full-geometry capacity admission. |
| `capture-reduce REGISTRATION --execution-review REVIEW --release-handoff FILE --release-review REVIEW` | Reduce an authenticated capture set after the owned GPU worker exits and the reservation is released. |
| `export-candidate PLAN_DIRECTORY --spec-id ID --destination DIR` | Export a predeclared candidate from an independently approved registered finite search after authenticated terminal completion. It is not a shortcut for selecting an unregistered candidate. |

The three diagnostic planning bindings are mutually exclusive and supply their
own data, so they cannot be combined with `--data`. All exact registration,
review, release, identity, and source checks still apply. See the
[registered-specification reference](registered-specifications.md) and the
[documentation index](README.md).

## Output and exit behavior

Successful commands print JSON to standard output. `doctor` returns exit code
0 when its state is `ready`, otherwise 2. Other successfully handled commands
return 0, including a search that reports `completed-no-valid-candidate`.
Check the returned `state` and checkpoint fields; exit 0 alone does not mean an
edited checkpoint was produced.

Argument-parser errors and handled configuration, runtime, missing-file,
import, and operating-system errors return 2 with a diagnostic on standard
error. Unexpected exceptions or external termination can produce other exit
codes. Preserve the run directory and inspect its state and attempt receipts
before deciding whether to resume. Never infer that a missing completion file
means no work or cost occurred. See [run management](run-management.md).
