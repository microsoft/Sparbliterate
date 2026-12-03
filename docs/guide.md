# User guide

[Documentation](README.md) · [Installation](installation.md) · [Configuration](configuration.md)

The normal workflow is: inspect a source, check readiness, run one edit, then
use the exported checkpoint. `sparbliterate` accepts a Hugging Face Hub ID or a
local directory containing a supported full-precision safetensors checkpoint.

## First run

After [installation and authentication](installation.md):

```bash
sparbliterate inspect Qwen/Qwen3.5-0.8B
CUDA_VISIBLE_DEVICES=0 sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
CUDA_VISIBLE_DEVICES=0 sparbliterate Qwen/Qwen3.5-0.8B --output runs/qwen-small/v1
sparbliterate status runs/qwen-small/v1
```

`inspect` reads the model configuration without loading weights. `doctor`
checks the installed implementation, assets, development data, architecture,
memory and disk. The final command plans and executes the current default
recipe. Use `--revision` with an immutable Hub commit when the exact source
matters. Keep the output separate from the source and use a fresh directory
for each new plan.

The default recipe uses the first visible CUDA device, BF16, fixed numerical
settings, and a bounded candidate pool. Select a physical GPU with
`CUDA_VISIBLE_DEVICES`; the recipe still sees `cuda:0`. Some options shown in
CLI help belong to other execution routes. Before changing batching, precision,
seed, token limit, or search settings, read the
[route-specific configuration rules](configuration.md).

## Prepare now, execute later

```bash
sparbliterate config --output spar-config.json
sparbliterate doctor Qwen/Qwen3.5-0.8B --config spar-config.json --fetch-assets
sparbliterate plan Qwen/Qwen3.5-0.8B --config spar-config.json --output runs/qwen-small/planned
sparbliterate resume runs/qwen-small/planned
```

Planning records the resolved source, implementation, development data, scorer,
settings and budgets. Resume checks those identities before continuing. Keep
the same environment, source files, adapter and run directory. A changed
configuration or implementation needs a new plan. See
[run management](run-management.md) for interrupted and failed runs.

## Use the resulting checkpoint

A successful run writes `RUN/checkpoint/`. The checkpoint retains the source
architecture and Hugging Face format, so a loader that supports the original
model can load the exported directory. For example, an inference command that
accepted `Qwen/Qwen3.5-0.8B` can use `runs/qwen-small/v1/checkpoint` as its model
path. Use the appropriate Transformers class for the actual source architecture.

To copy the verified result to another **new** directory:

```bash
sparbliterate export runs/qwen-small/v1 --destination checkpoints/qwen-small-spar
```

If the terminal state is `completed-no-valid-candidate`, no candidate passed
the development acceptance rules and there is no champion checkpoint to export.
That is a recorded search result. It is different from a crashed or incomplete
run.

## Next steps

- [Configuration](configuration.md): selectors, fixed defaults, alternative runtime settings and custom scorers.
- [Development data](data.md): exact default inputs, custom JSONL and offline caches.
- [Models and adapters](models.md): supported architectures and the extension contract.
- [Run management](run-management.md): output files, status, resume, export and cost records.
- [Troubleshooting](troubleshooting.md): actionable responses to common failures.
- [Method](method-v100.md): what is measured, edited and accepted.
- [CLI reference](cli.md): all commands and options.
