# Documentation

Sparbliteration edits a small set of stored weight columns, checks candidate
checkpoints on development data, and exports the selected model in its original
Hugging Face format. Start with the [project overview and results](../README.md).
The current development console is **1.1.0.dev2 / RSI2**. Start with the
[RSI development notes](rsi.md) for its experimental policies. The versioned
1.0 method pages and the paper measurements retain their original identities.

| I want to… | Read |
|---|---|
| Install the toolkit and prepare model access | [Installation](installation.md) |
| Run my first edit | [User guide](guide.md) |
| Understand a switch or change a configuration | [Configuration](configuration.md) · [CLI reference](cli.md) · [Complete defaults](../config.default.json) |
| Choose a supported model or add an architecture | [Models and adapters](models.md) |
| Use custom development data or work offline | [Development data and caches](data.md) |
| Resume, inspect, export, or account for a run | [Run management](run-management.md) |
| Resolve an installation or execution failure | [Troubleshooting](troubleshooting.md) |
| Understand the algorithm and acceptance rules | [RSI development](rsi.md) · [1.0 method](method-v100.md) · [1.0 default recipe contract](public-default-v100.md) |
| Inspect the measurements behind the charts | [Benchmarks and provenance](benchmarks.md) |
| Reproduce an earlier implementation | [Version and historical-document index](versions.md) |
| Contribute a fix or adapter | [Contributing](../CONTRIBUTING.md) |

The console command is `sparbliterate`, backed by `toolkit_rsi_v2`.
[Version notes](versions.md) identify the development version, preserved
1.0 implementation, historical engines, and the paper's measured configuration.
