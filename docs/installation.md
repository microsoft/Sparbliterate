# Installation

[Documentation](README.md) · Next: [First run](guide.md)

Use a CUDA-capable Linux environment, Python 3.12, and sufficient GPU and disk
memory for the unquantized target checkpoint, the development judge, and a new
checkpoint export. The package metadata permits Python 3.10 or newer; the
repository's pinned environment is Python 3.12. `doctor` reports estimates and
checks the actual architecture and assets before execution.

## Obtain the source

Access to this private repository and access to gated Hugging Face models are
separate. Authenticate to GitHub with an account that can read the repository:

```bash
gh auth login
gh repo clone markrussinovich/sparbliterate
cd sparbliterate
```

Install from development `main` for `1.1.0.dev2` / RSI2, or choose an exact
reviewed source commit for reproduction. [RSI notes](rsi.md) describe the
experimental policies. The preserved 1.0 console is available at commit
`98b3c15e3d5b5b911bf2cd3086e2ce2cb4bf03c5`; the original `v1.0.0` tag predates
its offline-resolution and generic-launcher corrections. See
[version notes](versions.md) before choosing an older checkout for replay.
No package-index publication is implied by the repository version.

## Tested Qwen and dense-decoder environment

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.9.1'
python -m pip install -c requirements/constraints-py312.txt '.[judge,qwen35]'
sparbliterate --version
```

Choose the PyTorch build for the host's driver and CUDA environment using the
[official installation selector](https://pytorch.org/get-started/locally/).
The repository's [constraints file](../requirements/constraints-py312.txt)
pins the environment used for the Qwen-oriented installation, including
Transformers 5.5.4. Use the same constraints with `-e` instead of a normal
install when developing the package.

| Model family | Installation requirement |
|---|---|
| Dense Llama, Mistral, Qwen2, Qwen3 | The tested environment above; `judge` supplies the default quality scorer. |
| Qwen3.5 | Add `qwen35`; the installed Transformers package must provide the checkpoint's actual class. |
| Gemma4 | Use a separate environment with `.[judge,gemma4]`. The extra requires Transformers ≥5.14.1; do **not** combine it with the Qwen constraints file, which pins 5.5.4. |

For a Gemma4 environment:

```bash
python3.12 -m venv .venv-gemma4
. .venv-gemma4/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.9.1'
python -m pip install '.[judge,gemma4]'
sparbliterate doctor /models/gemma4-checkpoint --fetch-assets
```

The second installation command is an architecture-compatible dependency
recipe, not a complete pinned reproduction of a paper runtime. Record the
resolved environment and use `doctor` with the intended source. See
[model support](models.md) for the admitted architecture layouts.

## Prepare Hugging Face access

```bash
hf auth login
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
```

The account needs access to the target and to the default scorer's
[`google/gemma-2b`](https://huggingface.co/google/gemma-2b) base model. Accept
that model's access terms on its Hugging Face page before running `doctor`.
The scorer adapter is
[`qylu4156/strongreject-15k-v1`](https://huggingface.co/qylu4156/strongreject-15k-v1).
Their immutable revisions and the development datasets are recorded in the
[data reference](data.md).

`doctor --fetch-assets` may download checkpoint, tokenizer, scorer and dataset
files, but performs no target-model forward pass. A `ready` result means its
readiness checks passed; it does not reserve a GPU or guarantee that every
later allocation will fit. For a disconnected machine, follow the
[online preparation and offline run](data.md#offline-use) instructions.
