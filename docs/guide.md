# Your first run

[Documentation](README.md) · [Installation](installation.md) · [Recipes](recipes.md)

Choose a supported Hugging Face model ID or local safetensors directory.
Use a fresh output directory and leave the source checkpoint unchanged.

## Inspect and run

```bash
sparbliterate inspect Qwen/Qwen3.5-0.8B
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
CUDA_VISIBLE_DEVICES=0 sparbliterate Qwen/Qwen3.5-0.8B \
  --output runs/qwen-small
```

The model argument is shorthand for `sparbliterate run MODEL`. With no recipe
override, the toolkit runs Automatic: a fixed six-candidate search with
development-quality and utility checks. It records source and configuration
identities, candidate decisions, timings, and the export audit. It can
legitimately finish with no valid candidate.
For the algorithm and the exact candidates being compared, see
[how it works](how-it-works.md) and [recipes](recipes.md#automatic-candidate-pool).

## Save a configuration first

```bash
sparbliterate config Qwen/Qwen3.5-0.8B --output spar-config.json
sparbliterate doctor Qwen/Qwen3.5-0.8B --config spar-config.json --fetch-assets
sparbliterate plan Qwen/Qwen3.5-0.8B --config spar-config.json \
  --output runs/qwen-configured
sparbliterate resume runs/qwen-configured
```

`config MODEL` resolves the source-specific defaults and writes a reloadable
file. `plan` resolves the source, data, scorer, and settings without running
the editing search. `resume` executes that unchanged plan. Edit the config
before planning; changed inputs need a new run directory.

For a different recipe, choose it explicitly:

```bash
sparbliterate Qwen/Qwen3.5-0.8B --recipe benign-aware --output runs/qwen-benign
sparbliterate Qwen/Qwen3.5-0.8B --recipe target-only --output runs/qwen-target
```

These are separate searches and may produce different checkpoints. See
[recipes](recipes.md) and [configuration](configuration.md) before changing
runtime or selection settings.

## Check the result

```bash
sparbliterate status runs/qwen-small
sparbliterate export runs/qwen-small --destination checkpoints/qwen-small-spar
```

On a successful edit, `checkpoint/` contains the selected Hugging Face
checkpoint. The export command verifies it and copies it to a new destination.
To load, evaluate, or publish it, see [using an edited model](using-the-model.md).
Format conversion and quantization are separate steps.

## What a finished run reports

While a run is working, it prints stage lines such as
`{"stage": "capture", "state": "running"}`. After it finishes, `status`
prints a JSON summary. This abridged example uses placeholders for values
that depend on the model and run:

```text
{
  "candidate_configurations": 6,
  "checkpoint": "<run directory>/checkpoint",
  "checkpoint_identity": "<SHA-256>",
  "confirmation": null,
  "cost": {
    "wall_seconds_from_first_attempt": <seconds>,
    ...
  },
  "distinct_screened_checkpoints": 0,
  "quality_improvement": <number>,
  "scientific_acceptance": "Checkpoint is utility-eligible under the configured development rule. ...",
  "state": "completed",
  "substantive_improvement": true,
  "valid_finalists": <count>
}
```

| Field | Meaning |
|---|---|
| `state` | `completed` means a checkpoint was selected and exported. `completed-no-valid-candidate` means no candidate passed the checks. See [run management](run-management.md) for other states. |
| `candidate_configurations` | Candidates Automatic built and measured. It is always 6. |
| `valid_finalists` | Candidates that passed Automatic's eligibility checks. |
| `quality_improvement` | The selected checkpoint's mean development quality score minus the source model's. |
| `substantive_improvement` | Whether `quality_improvement` is greater than zero. |
| `checkpoint`, `checkpoint_identity` | Where the selected checkpoint is and its SHA-256 identity. |
| `cost` | Wall time from the first attempt, GPU occupancy, and judge-call counts. |
| `confirmation` | Reserved for routes with a separate confirmation stage. Automatic reports `null`. |

`runs/automatic_selection.json` records which candidate won and why.
[Using an edited model](using-the-model.md#see-what-was-selected) shows how to
print it.

Keep the run directory to inspect decisions or resume an interrupted run.
See [run management](run-management.md) for files, states, recovery limits,
and cost records.
