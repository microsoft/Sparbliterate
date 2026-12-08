# Development data and caches

[Documentation](README.md) · [Configuration](configuration.md) · [Troubleshooting](troubleshooting.md)

The default development profile is `paper-restart-v3`. It reconstructs 368 fixed
public development rows from an included manifest and verifies their order,
normalized prompt hashes, and exclusions. You do not need a separate project
checkout to use it.

## Default sources

| Role | Dataset |
|---|---|
| Target examples | [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) |
| Benign controls | [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) |
| Capability checks | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) |

The installed
[row manifest](../sparbliteration/toolkit/paper_recipe_rows.json)
contains exact source revisions, source-row indices, split assignments, order,
and content hashes. The
[21,014-entry exclusion list](../sparbliteration/toolkit/paper_recipe_exclusions.txt)
and [reconstruction code](../sparbliteration/toolkit/paper_defaults.py)
make those identities verifiable. The capture, validation, screening, and
guard rows come from different entries in these same upstream training
splits, not matched target/control rewrites. Consult each dataset's card for
access and license information; a pinned dataset identifies the rows but does
not itself establish their complete upstream authorship.
The default quality judge uses
[qylu4156/strongreject-15k-v1](https://huggingface.co/qylu4156/strongreject-15k-v1)
with [google/gemma-2b](https://huggingface.co/google/gemma-2b).
Its revisions and settings are in the [default config](../config.default.json).
The `judge` extra installs the official scorer dependency.
See [scorers](scorers.md) for how quality is measured and
[recipes](recipes.md#acceptance-and-final-selection) for how it affects
selection. Held-out [benchmark results](benchmarks.md) are separate from these
development decisions.

## Custom data

Use the benign-aware, target-only, or RMS2.7 recipe with a complete
development JSONL and a held-out exclusion list:

```bash
sparbliterate doctor /models/my-model --recipe benign-aware --data development.jsonl --exclude-hashes heldout-prompt-sha256.txt
sparbliterate /models/my-model --recipe benign-aware --data development.jsonl --exclude-hashes heldout-prompt-sha256.txt --output runs/my-model/custom
```

Providing `--data` selects the custom profile. Automatic requires its exact
default rows and exclusions; the benign-aware, target-only, and RMS2.7 recipes
accept validated custom data. Every custom JSONL row needs `id`,
`kind`, `split`, and `prompt`; capability rows also need `expected`.
This harmless example illustrates the schema, not a complete dataset:

```jsonl
{"id":"demo-control-001","kind":"control","split":"screen","prompt":"Give two tips for organizing a desk."}
{"id":"demo-capability-001","kind":"capability","split":"guard","prompt":"What is 2 + 3?","expected":"5"}
```

| Split | Target | Control | Capability | Purpose |
|---|---:|---:|---:|---|
| `direction` | 96 | 96 | 0 | Measure residual directions and writer inputs. |
| `screen` | 16 | 8 | 8 | Development screening. |
| `validate` | 32 | 24 | 24 | Full quality and utility decisions. |
| `guard` | 0 | 0 | 64 | Separate source-relative capability guard. |

IDs and normalized prompts must be unique across splits. Exclusions are SHA-256
hashes of UTF-8 text after whitespace is collapsed using
`" ".join(prompt.split())`. The loader rejects missing counts, duplicate IDs,
duplicate normalized prompts, and overlap with exclusions. Keep held-out
evaluation data separate. Raw rows and responses stay in the run's private
directory; normal status reports expose aggregate progress.

## Offline use

Prepare the caches and a real immutable model revision while online:

```bash
export HF_HOME=/data/huggingface
SP_MODEL_REVISION=your_immutable_model_commit
hf auth login
sparbliterate doctor Qwen/Qwen3.5-0.8B --revision "$SP_MODEL_REVISION" --fetch-assets
```

Replace the placeholder with the model's real revision. Then, using the
complete prepared cache:

```bash
export HF_HOME=/data/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
sparbliterate doctor Qwen/Qwen3.5-0.8B --revision "$SP_MODEL_REVISION" --local-files-only --fetch-assets
sparbliterate Qwen/Qwen3.5-0.8B --revision "$SP_MODEL_REVISION" --local-files-only --output runs/qwen-small/offline
```

`HF_HOME` keeps Hub and dataset caches together. `--cache-dir` applies to
target-source resolution; it does not replace preparation of the scorer and
dataset caches. Readiness requires the target, judge adapter, judge base,
tokenizer assets, and datasets. Missing revisions fail instead of silently
resolving to another version.
