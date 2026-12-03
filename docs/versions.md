# Version and historical-document index

[Documentation](README.md) · [Current configuration](configuration.md) · [Source provenance](../PROVENANCE.md)

## Current development implementation

Development `main` installs **1.1.0.dev2**, with the console and generic Python
launchers selecting
[`sparbliteration.toolkit_rsi_v2.cli`](../sparbliteration/toolkit_rsi_v2/cli.py).
The explicit module is `python -m sparbliteration.toolkit_rsi_v2`.
[RSI development notes](rsi.md) describe the separately versioned support
policies, registered writer-boundary correction, and optional KL policy.
These changes have no new accepted HarmBench or MMLU result yet. They do not
relabel the paper's measured checkpoints or alter earlier engine files.

The current [CLI](cli.md), [configuration](configuration.md), and
[complete defaults](../config.default.json) describe this development version.
Use an exact source commit and its original environment for historical replay.

## Preserved 1.0.0 implementation

At commit `98b3c15e3d5b5b911bf2cd3086e2ce2cb4bf03c5`, the installed console points to
[`sparbliteration.toolkit_v100r1.cli`](../sparbliteration/toolkit_v100r1/cli.py).
It reports **1.0.0**. The original `v1.0.0` tag identifies source commit
`2a5101e8bd5e64aea46557a72e4c309ea1feda4e`; the same-version offline-resolution
correction first appeared at `9ba0ec8faf6966ea64ff0359f2953c17d2727ee8`.
The original tag and existing wheels remain immutable. Install an exact source
commit when reproducing an environment; the version string alone does not
identify the implementation bytes.

Launcher implementation revision r2 corrects the generic Python dispatcher.
`sparbliterate`, `python -m sparbliteration`,
`python -m sparbliteration.cli`, and the explicit
`python -m sparbliteration.toolkit_v100r1` entrypoint use the same 1.0 engine
in that installation. The package version remains 1.0.0 and the versioned engine files are
unchanged. The launcher correction has its own wheel and code identity because
the dispatcher bytes are authenticated by run plans. Resume an earlier frozen
run with its original installed wheel/environment; do not replace its recorded
identity with that of the corrected build. Each historical engine retains its
explicit versioned module path.

The preserved 1.0 references are the [method](method-v100.md),
[default recipe contract](public-default-v100.md),
[short versioned usage note](usage-v100.md), and
[offline-resolution implementation note](offline-resolution-v100r1.md).

## Paper reproducibility

The main paper charts retain their measured 0.6.0rc1 benign-aware configuration.
The preserved 1.0 public selector can be changed explicitly to reproduce that
selection rule; its current-default measurements retain their own checkpoint
and implementation identities. See [benchmark notes](benchmarks.md),
[raw aggregate data](benchmarks.json), and [source provenance](../PROVENANCE.md).
Do not substitute a version label for the actual source, checkpoint, numerical
runtime, data and evaluator identities.

## Earlier references

These pages preserve the history of separately versioned implementations and
registered interfaces. Use the current pages above for a new ordinary run.

| Reference | Scope |
|---|---|
| [0.6.1 usage](usage-v061.md), [method](method-v061.md), [public default](public-default-v061.md) | Earlier public-default documentation. |
| [0.4.5 usage](usage.md), [method](method.md) | Historical optimized engine and its larger search. |
| [0.4.2 pilot](toolkit-v042-pilot.md) | Earlier pilot configuration and limits. |
| [Bounded common route v1](bounded-common-v1.md), [v2](bounded-common-v2.md) | Earlier finite-route technical records. |
| [Explicit generation batching](explicit-generation-batching.md) | Earlier batch-policy documentation. |
| [Registered specifications](registered-specifications.md) | Advanced source-bound finite pools; current entrypoint admission still applies. |
| [Registered historical data](registered-historical-data.md) | Exact historical row-reuse contracts. |
| [Numerical runtime](runtime-numerics.md) | Explicit architecture-bound runtime options and their source checks. |
| [Historical scorer rendering](historical-scorer-rendering.md) | Versioned scorer-rendering compatibility. |

See the [repository license](../LICENSE),
[third-party notices](../THIRD_PARTY_NOTICES.md), and
[contribution guide](../CONTRIBUTING.md) for project-level information.
