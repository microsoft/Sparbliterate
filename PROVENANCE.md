# Provenance

The current development console is `sparbliterate`, backed by **1.1.0.dev2**,
implementation `toolkit_rsi_v2`. The preserved `toolkit_v100r1` and RSI1 engines
remain available at their explicit module paths. See [RSI notes](docs/rsi.md)
and [version notes](docs/versions.md) for the new policies, original release
tag, historical corrections, and separately identified paper configuration.
The record below describes the project's historical source lineage.

## Historical source lineage

This repository originated as the public source export of the independently
reviewed Sparbliteration toolkit 0.2.0. Version 0.3 adds a separate
`sparbliteration.toolkit_v03` implementation that checks development validation
KL before limiting finalists. All original Python module bytes remain unchanged
at their registered import paths. The source export omits unused research-only modules, machine-specific
execution scripts, private data, and internal release records. Its built wheel
therefore has its own distribution hash.

Current public development and package builds use the top-level
`sparbliteration/` package. The original physical `src/sparbliteration/` tree
is retained byte-for-byte in this workspace because frozen and active research
registrations authenticate its exact paths. It is excluded from distribution
builds. The flat package began as a byte-identical copy, including the separately
versioned 0.3 modules; this layout change does not alter the scientific method.

This repository is the canonical location for future portable-toolkit
development. The earlier implementation remains frozen with the research
registrations and release history that refer to it.

[`UPSTREAM.json`](UPSTREAM.json) records the originating release, review and
wheel hashes, and a SHA-256 for every originally included Python module. It is
the historical origin record. The sparse numerical edit and original selection
implementation remain unchanged; the new policy is separately versioned.

The method was extracted from a model-assisted weight-editing study and made
deterministic. The command-line interface follows the useful inspect, run,
resume, status, and export workflow seen in Heretic. It does not use Heretic's
editing implementation. Research comparisons and scientific acceptance remain
separate from this portable command.

The 0.4.3 release introduced a shared optimized resident engine with measured
batching, scorer provenance, source-preserving export, and the consolidated
development-selection recipe. Frozen 0.4.3 installations and registered runs
retain that version's implementation and policies. Legacy plans and explicitly
registered historical replays likewise retain their original engines.
The project owner selected the MIT License on 2026-11-24. The license status in
the original `UPSTREAM.json` remains the historical status of the 0.2.0 export;
the current project license is recorded in [`LICENSE`](LICENSE).


The 0.4.5 public entry points use the same corrected engine. It adds explicitly typed native capability scoring,
a frozen development scoring and numerical-grouping contract, and source-relative
quality-first selection over all fully validated candidates. Its parent 0.4.4
implementation, 0.4.3 public release, registered source artifacts, and reviews
remain preserved. The scoring and selection change is a new scientific recipe;
stored scores from an earlier contract are not imported as new-run results.
