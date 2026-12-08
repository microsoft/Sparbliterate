# Documentation

Sparbliteration performs a bounded sparse-weight search and exports the
selected model without overwriting its source. The command is
`sparbliterate`, version **1.0.0**.

## User guides

| I want to… | Read |
|---|---|
| Install the toolkit and prepare model access | [Installation](installation.md) |
| Run my first edit | [User guide](guide.md) |
| Understand how candidates are chosen | [Recipes](recipes.md) |
| Change settings or find a flag | [Configuration](configuration.md) · [Configuration reference](config-reference.md) · [CLI reference](cli.md) |
| Understand or replace the quality judge | [Scorers and a runnable callable example](scorers.md) |
| Choose a model or add an architecture | [Models and adapters](models.md) |
| Supply development data or work offline | [Data and caches](data.md) |
| Inspect, resume, or export a run | [Run management](run-management.md) |
| Load, evaluate, or publish an edited model | [Using an edited model](using-the-model.md) |
| Verify a checkpoint or rerun a configuration | [Reproducibility](reproducibility.md) |
| Understand risks and intended uses | [Responsible use](responsible-use.md) |
| Resolve an error | [Troubleshooting](troubleshooting.md) · [Support](../SUPPORT.md) |
| Report a security vulnerability | [Security policy](../SECURITY.md) |
| Contribute a fix or adapter | [Contributing](../CONTRIBUTING.md) |
| Cite Sparbliteration | [Citation](../README.md#citation) |

Start with [installation](installation.md), then follow the
[first-run example](guide.md). Exact command help is available through
`sparbliterate --help` and `sparbliterate COMMAND --help`.

## Method and results

Read [how Sparbliteration works](how-it-works.md) for the background,
contrastive captures, column budget, benign-effect control, and edit equation.
[Recipes and selection](recipes.md#automatic-candidate-pool) lists the current
six candidates and exact eligibility rules.

[Benchmark notes](benchmarks.md) and [aggregate data](benchmarks.json) record
the paper's seven-model comparison, including utility regressions and timing
boundaries. Your own run may select a
different candidate. [Hardware guidance](installation.md#hardware-and-timing-expectations)
explains how to interpret the measured times.

## Advanced reference

- [Configuration reference](config-reference.md): every key in the default
  configuration and what each recipe lets you change.
- [Reproducibility](reproducibility.md): recorded implementation and run
  identities, and how to verify a checkpoint.
