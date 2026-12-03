# Public default: paper five-spec recipe

> **Historical reference — 0.6.1 default.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

`pip install .[judge]` installs the `sparbliterate` console command. In public 0.6.1rc1, `sparbliterate run MODEL --revision IMMUTABLE_REVISION --output OUTPUT` uses the frozen paper_restart_v3 scientific recipe without a private config. `sparbliterate config` prints the defaults.

The default is the common ordered five-spec route, target batch128, capture4, control8, BF16, SDPA, source-exact installed architecture dispatch, seed0 and512 new tokens. The public architecture registry chooses the admitted source loader and writer-boundary adapter. The existing KL0.1, capability0.05 and control-refusal0.02 gates and complete-pool selection remain unchanged. Unsupported runtime/source combinations fail admission.

The packaged manifest reconstructs exactly368 development rows from immutable public training revisions, preserves their IDs/order/guard strata, and checks every row plus the full JSONL digest. Only indices and hashes are packaged; no private prompt text is bundled. The exact held-out exclusion hashes and pinned StrongREJECT/Gemma2b scorer revisions are included. `doctor MODEL --fetch-assets` checks/downloads required public assets without model calls.

Source planning, creation/search, and CPU export are distinct cost boundaries. The command writes `standalone_planning_timing.json` and an immutable `standalone_costs/` receipt; the latter links the existing engine, CPU export, and independent reload timing receipts without double counting. The run's public plan and metered creation receipts must be retained; any standalone elapsed-time report must include planning and export separately and must not describe the bounded creation time as total campaign cost. The paper's source-specific ceilings and external allocation deadline are research registrations, not a promise that every GPU or source can complete in that time.

Version0.6.0rc1 and its installed registered jobs remain frozen. For its historical replay use its original installed environment and console (or that same environment’s explicit `python -m sparbliteration.toolkit_v060`); do not relabel an earlier checkpoint. This local candidate is not a package-index publication.
