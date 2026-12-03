# Versioned 0.4.2 optimisation pilot

> **Historical reference — 0.4.2 pilot.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

This page preserves the historical 0.4.2 pilot replay instructions. The current
0.4.3 `sparbliterate` default is documented in [usage](usage.md); it does not
rewrite these registered identities. The 0.4.2 pilot remains available through
its explicit Python module entrypoints. Run these
commands from the repository root with the intended model/scorer environment:

```bash
PYTHONPATH=toolkit/src python -m sparbliteration.toolkit_v042.portable plan \
  /absolute/path/to/source \
  --data /absolute/path/to/development-and-guard.jsonl \
  --output /absolute/path/to/new-plan \
  --batch-size auto --max-batch-size 128

PYTHONPATH=toolkit/src python -m sparbliteration.toolkit_v042 \
  /absolute/path/to/new-plan/execution_registration.json \
  --execution-review /absolute/path/to/exact-execution-review.json
```

`--batch-size 0` and `--batch-size auto` select the same startup procedure.
An explicit positive integer fixes that batch directly. The automatic procedure
tries powers of two from 1 through the configured maximum, using one warmup and
one timed generation at each size. It ranks throughput using tokenized decoded
responses, then admits a fixed winner against the complete recipe's input and
output geometry while the source model and scorer remain resident. A recognized
CUDA out-of-memory failure in that final geometry check tries the next measured
size; other geometry-check failures stop the run. The selected batch remains
fixed throughout the recipe, and resume authenticates the saved resolution.

The plan requires explicit development and guard rows, an admitted source writer
boundary, and an independently reviewed exact execution registration. It records
source integrity, numerical settings, selector implementation, calibration rows,
budget, and output paths. Unsupported boundaries stop during preparation. This
entrypoint does not imply conformance with any historical research checkpoint;
those comparisons have their own registered inputs and acceptance rules.
