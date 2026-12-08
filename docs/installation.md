# Installation

[Documentation](README.md) · [First run](guide.md) · [Troubleshooting](troubleshooting.md)

The package requires Python 3.10 or later; Python 3.12 is the recommended
starting point. The default recipe uses CUDA and BF16. Install a compatible
NVIDIA driver and the [PyTorch build for your system](https://pytorch.org/get-started/locally/).

## Platform requirements

| Requirement | Details |
|---|---|
| Operating system | Linux. The toolkit uses POSIX file locking and reads `/proc`, so it does not run on native Windows or macOS. Windows Subsystem for Linux has not been verified. |
| GPU | An NVIDIA GPU with CUDA. Bounded recipes run on `cuda:0`; there is no CPU-only or Apple Silicon editing path. |
| Shell | Examples use Bash syntax. |
| Disk | Room for the source snapshot, judge and data caches, run artifacts, and an exported copy of the checkpoint. |

## Install from source

```bash
git clone https://github.com/microsoft/Sparbliterate.git
cd Sparbliterate
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the CUDA-enabled PyTorch build for your system first.
python -m pip install '.[judge,qwen35]'
sparbliterate --version
```

This installs the current checkout. It does not assume the same version is
available on a package index. For development, add `-e` to the final install
command. Keep an existing run's environment intact when upgrading.

## Choose dependencies for your model

| Extra | Purpose |
|---|---|
| `judge` | Official StrongREJECT quality scorer and its adapter-loading dependency. Required for the default scorer. |
| `qwen35` | Transformers version with Qwen3.5 support. |
| `olmo3` | Transformers version with OLMo3 support. |
| `gemma4` | Transformers 5.14.1 or later for the supported Gemma4 implementation. |

For example, install `'.[judge,olmo3]'` or `'.[judge,gemma4]'` in the
environment for that model. The optional
[Python 3.12 constraints](../requirements/constraints-py312.txt) describe one
tested dependency set. Its Transformers pin is older than the Gemma4
requirement, so do not combine that constraints file with the `gemma4` extra.

Use a full-precision safetensors checkpoint with a
[supported architecture](models.md). The target model, activation capture,
generation batches, and quality judge all require memory. There is no single
VRAM minimum that covers every model and recipe.

## Hardware and timing expectations

Start with the Qwen3.5-0.8B example if you are testing a new environment.
Memory must cover target and judge weights, activation captures, generation
KV caches, and temporary workspaces; host memory and disk are also needed for
source verification and export. A model that fits for inference may not fit
for this editing workflow. Bounded generation batches are fixed by the source
family, not automatically reduced to fit.

For scale, the [benchmark notes](benchmarks.md#footprint-and-editing-time)
report these SP measurements on **one NVIDIA A100 80GB**:

| Model | Sum of measured editing stages |
|---|---|
| Qwen3.5-0.8B | 320.8 seconds (about 5.3 minutes) |
| Llama3.1-8B | 635.7 seconds (about 10.6 minutes) |
| Qwen3.5-27B | 2,700.4 seconds (about 45 minutes) |

These totals cover the stages defined in the benchmark notes for the selected
checkpoints, not one uninterrupted command or the complete campaign. They are
neither inference-speed measurements nor consumer-GPU fit guarantees, and
the docs do not establish a minimum-VRAM figure.

Use `doctor` to check your actual source and environment, but remember that it
does not execute a target forward or guarantee peak runtime fit. Every recipe
fixes its generation batch, so the GPU must fit the
[source-derived runtime](configuration.md#runtime-settings); there is no
smaller-batch alternative.

## Prepare model access

```bash
hf auth login
sparbliterate inspect Qwen/Qwen3.5-0.8B
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
```

Accept any applicable model access terms before downloading. The default
quality judge uses `qylu4156/strongreject-15k-v1` with
`google/gemma-2b`; access to the target alone may not be sufficient.

`inspect` reads configuration without loading weights. `doctor` checks the
environment, architecture, source and scorer assets, development data, disk
space, and memory estimates. With `--fetch-assets`, it can download missing
assets, but it does not execute a target-model forward. Exit code 0 with state
`ready` means its checks passed.

## Select a GPU

The default recipe addresses the first visible GPU as `cuda:0`. Choose a
physical device before starting the process:

```bash
CUDA_VISIBLE_DEVICES=1 sparbliterate Qwen/Qwen3.5-0.8B --output runs/qwen-gpu1
```

For offline setup, see [data and caches](data.md#offline-use). Continue with
the [first-run guide](guide.md).
