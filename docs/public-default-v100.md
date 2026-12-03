# Public target-only default

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

Public 1.0.0 uses `search.support_selection = "target-only"`. Run `sparbliterate MODEL --revision IMMUTABLE_REVISION --output OUTPUT`, or inspect the resolved configuration with `sparbliterate config`. Use `--support-selection benign-aware` to reproduce the previous paper full-SP column selector. The same switch is available for `plan`, `run`, and `doctor`.

Target-only uses the existing full-SP eligibility and per-writer allocation, then selects eligible columns within each writer by descending target mean contrast, breaking ties by column index. It is the already-tested target-only control. It is not a benign-free global allocator. The flag changes column support, not checkpoint ranking or acceptance.

Both policies use the common ordered five specifications, exact 368 public development rows, fixed target128/capture4/control8, BF16, SDPA, source-exact installed architecture dispatch, seed0 and512 new tokens. The pinned scientific scorer, KL0.1/capability0.05/control-refusal0.02 gates, complete-pool selection and source guard are unchanged. The public manifest reconstructs and verifies every row and exclusion hash. `doctor MODEL --fetch-assets` validates the actual configured profile without loading a target model; cached offline assets are supported.

Planning, metered creation, and CPU export remain separate cost boundaries. Retain the public plan, `standalone_planning_timing.json`, `standalone_costs/`, creation, export and reload receipts. No target-only speed improvement is claimed without a measurement.

The paper_restart_v3 checkpoints and results remain the frozen benign-aware0.6.0rc1 condition. This public-default change does not relabel them or restart that campaign. Historical installed runtimes and entrypoints remain available for their registered replay. This versioned local package is not an external package-index release.
