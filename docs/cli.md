# Command-line reference

[Documentation](README.md) · [Configuration](configuration.md) · [Run management](run-management.md)

`sparbliterate` and `python -m sparbliteration` use the current public
engine. Check its version with `sparbliterate --version`.
`sparbliterate MODEL [OPTIONS]` is shorthand for
`sparbliterate run MODEL [OPTIONS]`. A model is a Hugging Face repository ID
or local safetensors directory.

## Everyday commands

| Command | Purpose |
|---|---|
| `inspect MODEL` | Read architecture/configuration without loading weights. |
| `doctor [MODEL] --fetch-assets` | Check dependencies, assets, data, memory, and disk. Optionally download missing assets. |
| `config [MODEL] --output FILE` | Write a complete reloadable config, optionally resolving source-specific defaults now. |
| `plan [MODEL] --output RUN` | Prepare a run without executing the editing search. |
| `run [MODEL] --output RUN` | Prepare and execute a new standalone run. |
| `resume RUN` | Authenticate and resume the original standalone plan. |
| `status RUN` | Print aggregate progress and completion information. |
| `export RUN --destination DIR` | Verify and copy a completed champion to a new destination. |

The model may come from `model.id` in the config where shown as optional.
Run `sparbliterate COMMAND --help` for exact syntax.

## Planning and run options

| Option | Effect |
|---|---|
| `--config FILE` | Merge JSON/TOML settings; CLI options take precedence. |
| `--output DIR` | Choose the run directory. Otherwise, a unique dated directory is created under `sparbliteration-runs/MODEL/`. |
| `--revision REV` | Select a model revision. |
| `--local-files-only`, `--cache-dir DIR` | Control target-source resolution. |
| `--adapter MODULE` | Import a custom architecture adapter. |
| `--recipe NAME` | Select `auto`, `benign-aware`, `target-only`, or `rms27`. See [recipes](recipes.md). |
| `--data FILE`, `--exclude-hashes FILE` | Custom development rows and exclusions; not accepted by `auto`. |
| `--support-selection POLICY`, `--kl-policy POLICY` | Explicit policy overrides; each recipe accepts only its own compatible values. |
| `--device DEVICE`, `--dtype DTYPE` | Target numerical runtime. Every recipe requires its source-derived values. |
| `--batch-size N`, `--capture-batch-size N` | Physical batches. Every recipe requires its source-derived values. |
| `--max-batch-size N` | Generation ceiling; `--batch-size-ceiling` is an alias. |
| `--max-new-tokens N`, `--seed N` | Generation limit and seed. |
| `--scorer-device DEVICE` | Quality-judge device. |

These shared options belong to `doctor`, `plan`, and `run`.
`--fetch-assets` belongs to `doctor`. `inspect` and `config` support a
smaller set; check their help. Recognized flags remain subject to the recipe's
runtime and policy checks.

`plan` and `run` also accept `--max-wall-seconds` and
`--max-gpu-seconds` (both default to 28,800), plus
`--writer-boundary` and `--boundary-review` for architecture extensions.
The limits describe measured execution, not an external GPU reservation.

## Results and exit codes

Successful commands print JSON. `doctor` returns 0 for state `ready`, or 2
when readiness checks fail. Other handled commands return 0 on success,
including `completed-no-valid-candidate`. Inspect the state and checkpoint
fields; exit 0 does not always mean a checkpoint was produced.

Parser and handled configuration/runtime/file errors return 2 with a
diagnostic on stderr. External termination or unexpected exceptions may return
other codes. Preserve the run directory and inspect actual attempt records
before resuming.
