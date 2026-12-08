# Reproducibility

[Documentation](README.md) · [Run management](run-management.md) · [Using an edited model](using-the-model.md)

Sparbliteration records enough to tell exactly which inputs, code, and
settings produced a checkpoint, and to verify that checkpoint's files. It
does not promise that rerunning on different hardware or software produces
byte-identical weights.

## What a run records

| Identity | Where |
|---|---|
| Source checkpoint: resolved revision and a SHA-256 identity over every file and tensor | `plan.json`, `source_manifest.json`, `source_verification.json` |
| Implementation: one SHA-256 over the current engine's source modules | `plan.json`, `execution_registration.json` |
| Environment: Python, PyTorch, CUDA, Transformers, safetensors, Accelerate, Hugging Face Hub, and tokenizers versions | `execution_registration.json` |
| Configuration, development rows, exclusions, and scorer assets | `plan.json` and the files it references |
| Candidate measurements and decisions | `runs/`, including `automatic_selection.json` for Automatic |
| Exported weights: changed values per tensor, before/after tensor hashes, and every output file's SHA-256 | `checkpoint/sparbliteration_export.json`, `export_audit.json`, `reload.json` |

`resume` checks these identities before continuing. A changed source, code,
dependency, or setting is rejected rather than silently mixed into the run.

## What is deterministic

- The development rows, their order, and the three capture groups are fixed.
- The candidate pool, acceptance thresholds, ranking, and tie-breaking are
  fixed for each recipe.
- Generation is greedy (`do_sample=False`) with a recorded seed.
- Column statistics and edits are computed in FP32 from the stored source
  weights, then cast to the source dtype.

## What can differ between environments

GPU forward passes run in BF16 by default. The toolkit does not enable
PyTorch's deterministic-algorithm mode. Results can change slightly with:

- the GPU model
- the driver, CUDA, and PyTorch build
- the Transformers version
- the attention backend
- batch composition

Small activation differences change the measured direction and, after
rounding to the stored dtype, some edited values. Differences in generated
text can change judge scores, which can change which candidate is selected.
Expect identical results only from the same plan in the same environment,
and even then the toolkit does not guarantee it. Treat a rerun elsewhere as
a new measurement, not a replay.

There is no command that rebuilds a published checkpoint from a manifest. To
continue an interrupted run, use `sparbliterate resume` with its original
environment.

## Verify a checkpoint

The export audit lists the SHA-256 of every checkpoint file except itself.
This script checks the files and prints the size of the edit:

```bash
python - checkpoints/qwen-small-spar <<'EOF'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
audit = json.loads((root / "sparbliteration_export.json").read_text())
mismatched = []
for name, item in audit["output_files"].items():
    digest = hashlib.sha256()
    with open(root / name, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != item["sha256"]:
        mismatched.append(name)
print("source revision:", audit["source_revision"])
print("changed values:", audit["changed_values"], "of", audit["source_stored_values"])
print("all files match" if not mismatched else "mismatched: " + ", ".join(mismatched))
EOF
```

A replaced model card is reported as mismatched; the weight shards should
still match.

## Share enough to reproduce

To let someone else rerun your configuration, share:

- the source model ID and immutable revision
- the toolkit version and repository commit
- the output of `sparbliterate config MODEL`
- your package versions and GPU model

Also share the export audit, so they can compare their checkpoint with yours.
`plan.json` and the export audit contain local paths; review them before
publishing.
