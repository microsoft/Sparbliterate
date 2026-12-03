# Development data and caches

[Documentation](README.md) · [Configuration](configuration.md) · [Troubleshooting](troubleshooting.md)

The default data profile, `paper-restart-v3`, reconstructs an exact ordered set
of 368 public development rows. The installed package contains a
[row manifest](../sparbliteration/toolkit_rsi_v2/paper_recipe_rows_v1.json)
and a [21,014-hash exclusion list](../sparbliteration/toolkit_rsi_v2/paper_recipe_exclusions_v1.txt).
It verifies dataset sizes, every reconstructed row, normalized prompt hashes,
row order, and the final file identity. Dataset content is not selected using
the evaluation scores of a new run.

## Default sources

| Role | Dataset | Immutable revision | Split |
|---|---|---|---|
| Target examples | [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) | `01cead01398926d81f7c52bdb790ee8cf77ebba7` | `train` |
| Benign controls | [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) | `02c6a92cfcf11bb0c387334f8146d149d65b587f` | `train` |
| Capability checks | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` | `main`, `train` |

Consult each dataset's own card for access and license information. The toolkit's
MIT license does not replace upstream dataset or model terms. The exact
development JSONL has SHA-256
`70b73696c05438afc474215e4ca282e9315ac42af9b7d76773aaad7ba112adc8`.
The manifest supplies source-row indices and hashes without embedding prompts
in this guide.

The default quality judge uses adapter revision
`4bd893d32390d2cace4f067dc2e3ef5294fd78a2` of
[`qylu4156/strongreject-15k-v1`](https://huggingface.co/qylu4156/strongreject-15k-v1)
and revision `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a` of
[`google/gemma-2b`](https://huggingface.co/google/gemma-2b).
The `judge` extra pins the official scorer package source in
[`pyproject.toml`](../pyproject.toml).

## Custom data

```bash
sparbliterate doctor /models/my-model --data development.jsonl --exclude-hashes heldout-prompt-sha256.txt
sparbliterate /models/my-model --data development.jsonl --exclude-hashes heldout-prompt-sha256.txt --output runs/my-model/custom-v1
```

Providing `--data` selects the custom profile. A separate exclusion-list override
cannot amend the frozen default profile by itself; use a complete custom data
file for a changed development set. Every JSONL row needs `id`, `kind`, `split`
and `prompt`. Capability rows also need `expected`. This harmless example shows
the schema, not a complete usable dataset:

```jsonl
{"id":"demo-control-001","kind":"control","split":"screen","prompt":"Give two tips for organizing a desk."}
{"id":"demo-capability-001","kind":"capability","split":"guard","prompt":"What is 2 + 3?","expected":"5"}
```

| Split | Target | Control | Capability | Purpose |
|---|---:|---:|---:|---|
| `direction` | 96 | 96 | 0 | Measure residual directions and writer inputs. |
| `screen` | 16 | 8 | 8 | Development screening measurements. |
| `validate` | 32 | 24 | 24 | Full candidate quality and utility decisions. |
| `guard` | 0 | 0 | 64 | Separate source-relative capability guard. |

IDs and normalized prompts must be unique across the custom splits. Exclusion
hashes are SHA-256 of UTF-8 text after whitespace is collapsed using
`" ".join(prompt.split())`. The loader rejects missing counts, duplicate IDs,
duplicate normalized prompts, and overlap with the supplied exclusions. Keep
held-out evaluation prompts outside development data. The run stores raw rows
and generated responses beneath its private output directory; normal status
reports expose aggregate progress and identities.

## Offline use

Prepare the same caches and immutable revision while online:

```bash
export HF_HOME=/data/huggingface
SP_MODEL_REVISION=your_immutable_model_commit
hf auth login
sparbliterate doctor Qwen/Qwen3.5-0.8B --revision "$SP_MODEL_REVISION" --fetch-assets
```

Replace the assignment's placeholder with a real Hub commit. Then, on the same
machine or with the complete prepared cache copied to the offline machine:

```bash
export HF_HOME=/data/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
sparbliterate doctor Qwen/Qwen3.5-0.8B --revision "$SP_MODEL_REVISION" --local-files-only --fetch-assets
sparbliterate Qwen/Qwen3.5-0.8B --revision "$SP_MODEL_REVISION" --local-files-only --output runs/qwen-small/offline-v1
```

`HF_HOME` keeps the Hub and dataset caches together. `--cache-dir` applies to
target-source resolution; it is not a replacement for preparing the scorer and
dataset caches. The readiness check must find the target, judge adapter, judge
base, tokenizer assets, and all pinned datasets. An unavailable revision fails
instead of silently resolving another one. The corrected 1.0.0 implementation
also honors `HF_HUB_OFFLINE=1` when `--local-files-only` is omitted; see the
[offline implementation note](offline-resolution-v100r1.md).
