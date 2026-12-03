# RSI development version

Version `1.1.0.dev2` uses `toolkit_rsi_v2` through the public
`sparbliterate` command. It retains the frozen `toolkit_rsi_v1` and
`toolkit_v100r1` implementations for historical replay. Development `main`
uses this experimental version; it has no new accepted HarmBench or MMLU
result yet.

Registered finite searches now use the admitted writer boundary for their
actual declared layer windows. In particular, Gemma 4 uses its post-writer
RMSNorm attribution before constructing support. The default common recipe
keeps its existing five specifications and target-only selector.

Two optional support policies reuse the same captured source statistics:

| `search.support_selection` | Behavior |
|---|---|
| `target-rms-sqrt-v1` | Retain each writer's reference column count and rank eligible columns by `target_contrast / sqrt(benign_rms + 1e-6)`. |
| `target-global-v1` | Retain the reference total column count and rank eligible columns globally by target contrast, breaking ties by writer name and column index. |

Both policies retain the source-relative behavioral utility checks and
capability guard. They are different scientific methods from the released
target-only and benign-aware selectors. Their effect on answer quality,
capabilities, and creation time must be measured on frozen checkpoints.

Use `--support-selection` with either policy, or set the configuration field.
For a predeclared finite pool, use `registered-specifications-v1` and its
source-bound specification contract as described in
[registered specifications](registered-specifications.md). Changed numerical
runtime settings require their own plan and output directory.

The default `--kl-policy enforce` keeps the development next-token KL limit.
For a separately registered utility study, `--kl-policy report-only` records
the same KL statistic and retains it as a ranking tie-break while enforcing the
behavioral benign-refusal and capability gates. This option is restricted to
the two finite, complete-validation routes. It does not itself establish
utility preservation; the RSI study requires a disjoint MMLU pilot and the
registered final measurements before accepting a checkpoint.
