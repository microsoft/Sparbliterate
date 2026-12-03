# Explicit generation batching with Sparbliteration 0.4.5

> **Historical reference — earlier explicit-batching implementation.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

Public 0.4.5 supports an explicit generation grouping without changing its editing engine or package version. Start with the source model’s complete configuration and create a fresh plan:

```bash
sparbliterate plan /models/source \
  --config /registrations/source/config.json \
  --batch-size 128 --max-batch-size 128 \
  --output /registrations/source/generation128
```

The accompanying `generation128.json` contains the three generation runtime values. It is an overlay to apply to a complete source configuration. Using that small file alone would discard the source configuration’s other overrides. Preserve the model’s capture grouping, control grouping, judge grouping, source, development data, decoding, scorer and source-utility limits when deriving a registered continuation.

The default generation group remains 8. An explicit positive alternative is recorded in the plan, scorer/cache identity and physical receipts. Memory admission does not silently choose a smaller scientific group after an OOM. A changed numerical grouping requires fresh source and candidate scoring; earlier scores are diagnostic and must not populate the new search cache. The original source-relative utility, KL, capability-guard and positive substantive-quality gates remain mandatory for a selected export.

The current five-model study admitted generation128 separately for each exact source and runtime. Its development pilots establish finite, source-specific speed and numerical behavior. They do not prove that a full search will choose the same checkpoint or preserve every held-out metric. The Q-L diagnostic candidate remains rejected under both groupings by the same KL limit; its separately reviewed admission permits a fresh search with that limit unchanged. Canonical held-out comparisons and successful-creation timing against stock Heretic are separate postfreeze checks, with missing or inequivalent evidence reported as unresolved.

For a different model or numerical runtime, record the complete configuration and establish its capacity and development behavior before selecting a larger group. The public engine remains configurable; the study’s source-specific registrations are not a universal batch-size guarantee.
