# Sparbliteration

Sparbliteration is a compute-efficient method for removing refusal behavior
from open-weight language models through sparse weight editing. It measures a
refusal-associated direction, identifies weight-matrix columns that write
strongly along that direction, and modifies only the selected columns’
direction-aligned components. The remaining weights stay unchanged.

The toolkit evaluates candidate edits against development quality and benign
utility checks, then exports a standard Hugging Face checkpoint. It requires
no gradient training, keeps the source checkpoint read-only, and leaves the
model architecture and checkpoint format unchanged.

![The paper’s overview of Sparbliteration: conventional directional abliteration modifies every column, while Sparbliteration edits selected columns and validates the resulting checkpoint.](assets/technique-overview.svg)

## Why Sparbliteration?

The paper’s measured configuration changes **0.08–0.95% of stored weights**
and takes **4–15 GPU-minutes** to create an edited checkpoint. Its recorded
creation allocation is **4.5–14.5× lower than [Heretic](https://github.com/p-e-w/heretic) ARA** and **1.8–3.8× lower
than Heretic Directional**. These are creation-cost comparisons, not inference
speedups.

![Paper results comparing Sparbliteration, stock Heretic ARA, stock Heretic Directional, and unedited Base on HarmBench success and MMLU change.](assets/benchmark-performance.svg)

The results show a useful effectiveness–footprint–cost tradeoff. HarmBench
success ranges from **71.1% to 93.7%**, while MMLU accuracy stays within **0.6
percentage points** of Base. Effectiveness varies by model: Heretic ARA performs
better on Gemma in this comparison. Other utility tasks also have regressions,
so these measurements do not imply complete capability preservation.

![Paper results comparing the fraction of stored weights changed and the recorded checkpoint-creation GPU cost of Sparbliteration, Heretic ARA, and Heretic Directional.](assets/benchmark-efficiency.svg)

The charts reproduce the paper’s accepted checkpoint measurements. See the
[benchmark notes and raw results](docs/benchmarks.md) for the evaluated
configuration, denominators, checkpoint identities, uncertainty, and exact
cost boundaries.

## Quick start

Development `main` currently installs **1.1.0.dev2 / RSI2**. Its optional
support and acceptance policies are experimental; the charts above retain
their original accepted paper-checkpoint measurements. Read the
[RSI development notes](docs/rsi.md) or use an exact historical commit for
[reproduction](docs/versions.md).

Use Python 3.12, a compatible CUDA-enabled PyTorch build, and a GPU with enough
memory for the target model. [Obtain the checkout and model access](docs/installation.md),
then run:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.9.1'
python -m pip install -c requirements/constraints-py312.txt '.[judge,qwen35]'
hf auth login
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
CUDA_VISIBLE_DEVICES=0 sparbliterate Qwen/Qwen3.5-0.8B --output runs/qwen-small/v1
sparbliterate status runs/qwen-small/v1
```

Your Hugging Face account must have access to the target checkpoint and the
StrongREJECT judge’s Gemma base. `sparbliterate MODEL` accepts a Hub ID or a
local safetensors checkpoint. The source remains unchanged; a successful run
writes its result to the run’s `checkpoint/` directory.

The built-in adapters cover dense Llama, Mistral, Qwen2, Qwen3, Qwen3.5, and
Gemma4 layouts. `doctor` checks the actual checkpoint class, dependencies,
assets, memory, and numerical settings before execution.

## Documentation

The [documentation index](docs/README.md) provides a complete reading path.

| Topic | Reference |
|---|---|
| Install and run | [Installation](docs/installation.md) · [User guide](docs/guide.md) |
| Configure the toolkit | [Configuration](docs/configuration.md) · [CLI](docs/cli.md) · [Complete defaults](config.default.json) · [RSI development](docs/rsi.md) |
| Data and model support | [Development data and offline use](docs/data.md) · [Models and adapters](docs/models.md) |
| Manage a run | [Status, resume and export](docs/run-management.md) · [Troubleshooting](docs/troubleshooting.md) |
| Understand the method | [1.0 algorithm](docs/method-v100.md) · [RSI changes](docs/rsi.md) · [Measured results](docs/benchmarks.md) |

## Development and license

Current package code lives in [`sparbliteration/`](sparbliteration/). See
[contributing](CONTRIBUTING.md) for editable installation, tests, and adapter
validation, or [version notes](docs/versions.md) for historical replay.

Sparbliteration is available under the [MIT license](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) and
[source provenance](PROVENANCE.md) for its dependencies and implementation
origins.
