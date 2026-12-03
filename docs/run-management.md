# Run management

[Documentation](README.md) · [User guide](guide.md) · [Troubleshooting](troubleshooting.md)

Use one output directory per plan. The source checkpoint stays read-only, and
the source and output directories must not contain one another. Omitting
`--output` creates a dated, uniquely named directory under
`sparbliteration-runs/` in the current working directory.

## Status and completion

```bash
sparbliterate status runs/my-model/v1
```

| State or situation | Meaning | Next step |
|---|---|---|
| Prepared plan | Identities and settings are frozen; execution has not completed. | Run `sparbliterate resume RUN`. |
| Running stage | The status file reports the current aggregate stage. | Keep the owner process and environment intact. |
| `completed` | A development-eligible checkpoint was exported and verified. | Load `RUN/checkpoint/` or export a copy. |
| `completed-no-valid-candidate` | No candidate passed the configured development rules. | Keep the recorded result; a changed configuration belongs in a new run. |
| `cpu-export-pending` | A registered workflow deferred final CPU serialization. | Continue through that workflow's recorded export authority. |
| Blocked or interrupted | Admission, an actual call, or an identity check failed. | Read the error and use the recovery guidance below. |

The process returning success is not a held-out benchmark result. The toolkit's
acceptance decision concerns its recorded development measurements. Evaluate an
exported model separately for the tasks that matter to you.

## Files to keep

| Path in the run | Contents |
|---|---|
| `plan.json`, `execution_registration.json` | Resolved configuration, source/data/implementation identities and execution packet. |
| `source_manifest.json`, `source_verification.json` | Authenticated source inventory and verification. |
| `status.json`, `completed.json` | Aggregate stage or terminal result. |
| `private/` | Development rows, activation measurements and responses. |
| `logs/attempts/` | Per-attempt start and release records, including failures. |
| `runs/` | Candidate and stage decisions. |
| `export_intent.json`, `export_audit.json`, `reload.json` | Selected edit, exact serialized-change audit and independent reload verification. |
| `checkpoint/` | The successful Hugging Face checkpoint. |
| `standalone_planning_timing.json`, `standalone_costs/` | Public-command timing and links to engine/export/reload costs. |

Not every file exists before the corresponding stage completes. Keep the plan,
source and environment available until you have finished any intended replay or
verification.

## Resume and recovery

```bash
sparbliterate resume runs/my-model/v1
```

Resume authenticates the original source, implementation, adapter, scorer,
data, runtime and completed work. It can continue an unambiguous run or a
committed export. It cannot turn an interrupted physical model call into a
successful receipt. The current optimized engine rejects
`--retry-interrupted`; that parser option exists for older replay paths.

If an attempt has a `started.json` but no `released.json`, first establish that
its original process no longer owns the device and reconcile the attempt's
real status and cost. Preserve the original run and receipts. Do not remove
locks, overwrite a result, or fabricate a release to force resume. A numerical,
source, code or data change requires a fresh plan and output directory.
Registered research runs resume through their recorded `registered` command
and review artifact, rather than ordinary standalone `resume`.

## Export and inference

```bash
sparbliterate export runs/my-model/v1 --destination checkpoints/my-model-spar
```

The destination must be new and must not overlap the selected checkpoint. The
command verifies the completed checkpoint identity and writes a copy plus an
export receipt. Use the source model's appropriate Hugging Face loader or
inference service with the new path. Quantization, format conversion and
uploading are separate operations performed by the tools that support the
model architecture.

## Cost boundaries

Planning includes source/data/scorer resolution and source hashing. The engine
records model-call counts, generated tokens, target and judge timings,
requested-device occupancy, execution attempts, and wall time. CPU export and
reload also have separate receipts. A standalone summary links these records
and warns against adding export/reload twice when they are already included in
engine wall time.

Requested-device occupancy is not an external scheduler's GPU allocation.
Compare runs using the same declared boundaries and retain failed-attempt
costs. See [benchmark accounting](benchmarks.md) for the exact boundaries used
by the published charts.
