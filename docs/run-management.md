# Run management

[Documentation](README.md) · [User guide](guide.md) · [Troubleshooting](troubleshooting.md)

Use one output directory per plan. The source checkpoint stays read-only, and
the source and output directories must not contain one another. Omitting
`--output` creates a dated, unique directory under `sparbliteration-runs/`.

## Status and completion

```bash
sparbliterate status runs/my-model
```

| State or situation | Meaning | Next step |
|---|---|---|
| Prepared plan | Inputs and settings are fixed; execution has not completed. | Run `sparbliterate resume RUN`. |
| Running stage | Status reports the current aggregate stage. | Keep the process and environment intact. |
| `completed` | An eligible checkpoint was exported and verified. | Use `RUN/checkpoint/` or export a copy. |
| `completed-no-valid-candidate` | No candidate passed the configured development rules. | Keep the result; changed settings require a new run. |
| Blocked or interrupted | A check, call, or identity validation failed. | Read the error and use the recovery guidance below. |

The acceptance decision concerns recorded development measurements. Evaluate
an exported model separately on the tasks that matter to you.

## Files to keep

| Path in the run | Contents |
|---|---|
| `plan.json`, `execution_registration.json` | Resolved configuration, identities, and execution settings. |
| `source_manifest.json`, `source_verification.json` | Source inventory and verification. |
| `status.json`, `completed.json` | Aggregate stage or terminal result. |
| `private/` | Development rows, activation measurements, and responses. |
| `logs/attempts/` | Per-attempt start and release records, including failures. |
| `runs/` | Candidate and stage decisions. |
| `export_intent.json`, `export_audit.json`, `reload.json` | Selected edit, serialized-change audit, and reload verification. |
| `checkpoint/` | Successful Hugging Face checkpoint. |
| `standalone_planning_timing.json`, `standalone_costs/` | Planning and execution cost summaries. |

Files appear as their stages complete. Keep the plan, source, and environment
available until any intended replay or verification is finished.

## Resume and recovery

```bash
sparbliterate resume runs/my-model
```

Resume authenticates the original inputs and completed work. It can continue
an unambiguous run or committed export. The engine never replays an
ambiguous physical model call.

If an attempt has `started.json` but no `released.json`, establish whether
the original process still owns the device and reconcile its real status and
cost. Keep the original run and records. Do not delete locks or fabricate
completion to force resume. Changed source, code, data, or numerical settings
require a new plan.

## Export and inference

```bash
sparbliterate export runs/my-model --destination checkpoints/my-model-spar
```

The destination must be new and must not overlap the selected checkpoint.
Export verifies the completed checkpoint and writes a copy plus a receipt.
Use the original model family's appropriate loader or inference service with
the new path. Quantization, format conversion, and uploading are separate
operations.

## Compare run costs

Planning records source, dataset, scorer, and hashing work. Execution records
model-call counts, generated tokens, target and judge timings, requested-device
occupancy, attempts, and wall time. CPU export and reload also have records.
The standalone summary links these without adding export/reload twice when
they are already part of engine wall time.

Requested-device occupancy is not an external scheduler's GPU allocation.
Compare runs with the same timing boundaries and retain failed-attempt costs.
