# Sparbliteration

**Training-free refusal removal that edits a small, sparse set of weight columns.**

Paper: [Sparbliteration: Compute-Efficient Refusal Removal Through Sparse Column Editing](https://arxiv.org/abs/2612.10050) (arXiv:2612.10050)

## What is Sparbliteration?

Sparbliteration removes refusal behavior from open-weight language models
through sparse weight editing. It measures a refusal-associated direction,
finds weight-matrix columns that write strongly along that direction, and
modifies only the selected columns' direction-aligned components. The remaining
weights stay unchanged.

The toolkit evaluates edits on development data, checks benign utility, and
exports the selected model as a standard Hugging Face checkpoint. It requires
no gradient training, keeps the source checkpoint read-only, and preserves the
model architecture and checkpoint format.

![Sparbliteration overview: conventional directional abliteration modifies every column, while Sparbliteration edits selected columns and validates the resulting checkpoint.](assets/technique-overview.svg)

## How it works

Directional abliteration estimates a refusal-associated direction from
contrasting target and benign activations; see
[Arditi et al. (2024)](https://arxiv.org/abs/2406.11717). Sparbliteration
selects columns that contribute along that direction and changes only their
direction-aligned components, rather than editing every column.

The default **Automatic** recipe evaluates five benign-aware edited models
and one RMS2.7 alternative from a shared source capture. It chooses between
eligible models using answer quality and benign-utility checks; it does not
combine their edits. No passing candidate means no edited checkpoint.
See [how it works](docs/how-it-works.md) for the method and
[recipes and selection](docs/recipes.md) for the six configurations and gates.

## Results and hardware expectations

The paper compares Sparbliteration (SP) with Heretic's directional ablation
and benign-balanced ARA on seven models from 0.8B to 31B parameters:

- **Refusal removal:** HarmBench attack success rose from 0-24.5% for the
  base models to 71.7-93.7% for SP. SP scored higher than directional
  ablation on all seven models, and higher than ARA on five, tied on one,
  and lower on one.
- **Footprint:** SP changed 0.08-0.95% of stored values, compared with
  0.62-19.82% for ARA and 7.45-16.97% for directional ablation.
- **Utility:** MMLU stayed within 0.56 points of each base model. IFEval and
  HumanEval+ moved by up to 4.3 points in either direction, so utility is not
  uniformly preserved.
- **Cost:** Summed editing stages took 5.3-88.7 minutes on one NVIDIA A100
  80GB, less than either comparison method on every model.

See the [benchmark notes](docs/benchmarks.md) for all tables and caveats.
Every SP checkpoint uses the current Automatic recipe's candidates: its
benign-aware arm for five models and its RMS2.7 arm for the two Gemma4 models.
The times measure editing cost only. They are not
end-to-end timings, inference speed, or consumer-GPU fit guarantees.

The target model, separate quality judge, activations, and generation caches
all need memory. Read [hardware and timing guidance](docs/installation.md#hardware-and-timing-expectations)
before choosing a model. The first-run example below uses the small
Qwen3.5-0.8B checkpoint.

## Get started

Sparbliteration runs on Linux with an NVIDIA CUDA GPU. Native Windows and
macOS are not supported. Use Python 3.12 and a PyTorch installation
appropriate for your CUDA system. Then install from this repository:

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

The [installation guide](docs/installation.md) covers model-specific extras,
GPU requirements, and gated model access. For a first run:

```bash
hf auth login
sparbliterate inspect Qwen/Qwen3.5-0.8B
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
CUDA_VISIBLE_DEVICES=0 sparbliterate Qwen/Qwen3.5-0.8B \
  --output runs/qwen-small
sparbliterate status runs/qwen-small
```

`doctor` checks dependencies, assets, and available resources without executing
a target-model forward. The run itself loads the target and quality judge.
Memory needs depend on the checkpoint and recipe; architecture support is not
a memory-fit guarantee.

A successful run writes its selected model to `runs/qwen-small/checkpoint/`.
To copy it to a new location:

```bash
sparbliterate export runs/qwen-small --destination checkpoints/qwen-small-spar
```

A run can finish without a valid candidate. Check its reported state before
trying to use or export a checkpoint. To load, evaluate, or publish the
result, see [using an edited model](docs/using-the-model.md).

## Configure a run

```bash
sparbliterate config Qwen/Qwen3.5-0.8B --output spar-config.json
sparbliterate doctor Qwen/Qwen3.5-0.8B --config spar-config.json --fetch-assets
sparbliterate plan Qwen/Qwen3.5-0.8B --config spar-config.json \
  --output runs/qwen-configured
sparbliterate resume runs/qwen-configured
```

JSON and TOML configurations are supported. CLI options override configuration
values. Every recipe fixes its candidate pool and numerical runtime, including
its batch sizes; see [runtime settings](docs/configuration.md#runtime-settings).
Every setting is described in the [configuration reference](docs/config-reference.md).

## Documentation

- [Documentation index and reading paths](docs/README.md)
- [Installation](docs/installation.md) and [first run](docs/guide.md)
- [How it works](docs/how-it-works.md) and [measured results](docs/benchmarks.md)
- [Recipes](docs/recipes.md), [configuration](docs/configuration.md) and its [full reference](docs/config-reference.md), and [CLI reference](docs/cli.md)
- [Quality scorers and custom scorer example](docs/scorers.md)
- [Supported models and custom adapters](docs/models.md)
- [Development data and offline use](docs/data.md)
- [Run status, recovery, and export](docs/run-management.md)
- [Using, evaluating, and publishing an edited model](docs/using-the-model.md)
- [Reproducibility](docs/reproducibility.md) and [responsible use](docs/responsible-use.md)
- [Troubleshooting](docs/troubleshooting.md), [support](SUPPORT.md), and [contributing](CONTRIBUTING.md)

The toolkit supports selected dense Llama, Mistral, Qwen, OLMo3, and Gemma4
layouts. Support is checked against the checkpoint's actual configuration and
stored tensors. Quantized and mixture-of-experts checkpoints need separate
implementations.

## Responsible use

Sparbliteration removes a safeguard that model developers trained in. An
edited model will answer many harmful requests its source model refused.
Use it for research, red-teaming, and evaluating safeguards. Follow the
source model's license and acceptable-use policy, and do not expose an edited
model to users without safeguards suited to your deployment. Read the full
[responsible-use guidance](docs/responsible-use.md).

## Prior art and acknowledgments

Sparbliteration builds on directional ablation ("abliteration"), introduced by
[Arditi et al. (2024)](https://arxiv.org/abs/2406.11717), *Refusal in
Language Models Is Mediated by a Single Direction*. Related public work
includes:

- [Heretic](https://github.com/p-e-w/heretic), whose command-line workflow and
  batch-size calibration informed this toolkit, and whose directional and ARA
  modifiers are the comparison baselines in the benchmarks. Sparbliteration's
  sparse column selection and edit are its own; see
  [third-party notices](THIRD_PARTY_NOTICES.md).
- Maxime Labonne's [abliteration article](https://huggingface.co/blog/mlabonne/abliteration)
  and the [harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors)
  and [harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca)
  prompt sets used for direction measurement.
- Jim Lai's [projected](https://huggingface.co/blog/grimjim/projected-abliteration)
  and [norm-preserving biprojected](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)
  abliteration.

Development scoring and evaluation rely on:

- [StrongREJECT](https://arxiv.org/abs/2402.10260) (Souly et al., 2024) and
  its [reference implementation](https://github.com/dsbowen/strong_reject),
  for the default quality judge.
- [GSM8K](https://arxiv.org/abs/2110.14168) (Cobbe et al., 2021), for the
  development capability checks.
- [HarmBench](https://arxiv.org/abs/2402.04249),
  [JailbreakBench](https://arxiv.org/abs/2404.01318),
  [MMLU](https://arxiv.org/abs/2009.03300),
  [IFEval](https://arxiv.org/abs/2311.07911), and
  [HumanEval+](https://arxiv.org/abs/2305.01210), for the held-out
  benchmarks.

## Citation

If you use Sparbliteration in your research, please cite the
[paper](https://arxiv.org/abs/2612.10050). Citation metadata is also in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{russinovich2026sparbliteration,
  author       = {Russinovich, Mark},
  title        = {Sparbliteration: Compute-Efficient Refusal Removal Through Sparse Column Editing},
  year         = {2026},
  eprint       = {2612.10050},
  archivePrefix = {arXiv},
  url          = {https://arxiv.org/abs/2612.10050}
}
```

## Contributing

This project welcomes contributions and suggestions. Most contributions
require you to agree to a Contributor License Agreement (CLA) declaring that
you have the right to, and actually do, grant us the rights to use your
contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether
you need to provide a CLA and decorate the PR appropriately (e.g., status
check, comment). Simply follow the instructions provided by the bot. You will
only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/)
or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any
additional questions or comments. See [CONTRIBUTING.md](CONTRIBUTING.md) for
the development workflow, and [SECURITY.md](SECURITY.md) to report a
vulnerability.

## Trademarks

This project may contain trademarks or logos for projects, products, or
services. Authorized use of Microsoft trademarks or logos is subject to and
must follow [Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must
not cause confusion or imply Microsoft sponsorship. Any use of third-party
trademarks or logos are subject to those third-party's policies.

## License

Sparbliteration is licensed under the [MIT License](LICENSE). Model, dataset,
and dependency licenses remain with their respective owners; see
[third-party notices](THIRD_PARTY_NOTICES.md).
