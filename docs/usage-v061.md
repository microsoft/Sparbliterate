# Public 0.6.1 usage

> **Historical reference — 0.6.1 usage.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

Install the package and judge dependencies, authenticate access to the required Hugging Face repositories, then inspect the source and assets before creation:

```bash
sparbliterate config
sparbliterate doctor MODEL --revision IMMUTABLE_REVISION --fetch-assets
CUDA_VISIBLE_DEVICES=0 sparbliterate run MODEL --revision IMMUTABLE_REVISION --output RUN_DIRECTORY
sparbliterate status RUN_DIRECTORY
```

The no-config command uses the [paper five-spec recipe](public-default-v061.md). Its numerical policy is fixed: CUDA device 0 in the visible set, BF16, SDPA, target generation batch 128, capture batch 4, control and judge batch 8, seed 0, and 512 target response tokens. It does not fall back to CPU or silently reduce grouping. The exact source and runtime must pass admission; a machine without the required capacity should stop before creation. The paper's five source-specific runtime and capacity approvals do not certify arbitrary models or hardware.

The `paper-restart-v3` data profile reconstructs the exact 368 ordered development rows from pinned public training splits. The package includes the source-index/row-hash manifest and the frozen held-out exclusion hashes. It validates the full serialized data hash and freezes the resolved files in the plan. The StrongREJECT adapter and Gemma 2B base use pinned revisions. An explicit custom config is a distinct experiment and must not be described as the paper default without a preservation review.

`plan` freezes source, data, code, runtime, scorer identity, recipe lock, and budget. `run` performs planning followed by creation. `resume RUN_DIRECTORY` authenticates the existing plan; registered research work instead uses its reviewed `registered` packet and original installed command. Source planning writes `standalone_planning_timing.json`; successful execution writes an immutable `standalone_costs/` receipt linking creation, CPU export, and independent reload timing. Export/reload are already included in the execution wall time and must not be added twice. These standalone receipts do not claim an external scheduler reservation or total multi-run research cost.

The older [usage guide](usage.md) is preserved for its historical engine versions. Use the original installed environment for historical replay. The current source tree contains those frozen modules, but upgrading the console distribution does not make an old registered launcher identity valid in the new environment.
