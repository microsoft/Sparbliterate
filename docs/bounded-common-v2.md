# Bounded common recipe, public 0.6.0

> **Historical reference — earlier bounded-common route continuation.** For current 1.0.0 use, start with the [documentation index](README.md). See [version notes](versions.md) before replaying an earlier run.

The `bounded-common-v1` route is one finite, deterministic public Sparbliteration recipe. It uses the same five ordered specifications for every supported source:

| ID | Layer interval | Support fraction | Strength |
| --- | --- | ---: | ---: |
| `w0_f0.001_a1.5` | `[0.25, 0.75)` | 0.001 | 1.5 |
| `w0_f0.001_a2.3` | `[0.25, 0.75)` | 0.001 | 2.3 |
| `w1_f0.001_a1` | `[1/3, 0.9)` | 0.001 | 1.0 |
| `w1_f0.01_a3.2` | `[1/3, 0.9)` | 0.01 | 3.2 |
| `w1_f0.01_a4` | `[1/3, 0.9)` | 0.01 | 4.0 |

Set `search.route` to `bounded-common-v1`. The route rejects a private specification binding and altered search settings. Its common numerical policy uses source-exact weights, installed dispatch, BF16, SDPA, target-generation batch 128, capture batch 4, control batch 8, a 512-token generation ceiling, greedy decoding, and seed 0. The public architecture registry chooses the source loader and writer boundary from immutable model metadata. Identity writers retain their captured statistics; the admitted Gemma4 post-writer RMSNorm boundary uses the same source-preserving public normalization calculation. Unsupported source architectures or boundaries fail admission.

The source baseline and every distinct non-no-op candidate receive the complete validation split. The existing public quality-first eligibility, utility/KL bounds, deterministic tie rule, and exact 64-row source/candidate capability guard select the result. There is no screening shortlist, midpoint, refinement, private candidate override, automatic retry, or selection using benchmark results. A budget interruption or incomplete candidate census does not produce an accepted winner.

Registered runs use the ordinary public `sparbliterate plan` and `sparbliterate registered` commands. A registered external allocation-deadline receipt can only shorten the frozen public budget. It binds the source, execution review, live scheduler task and lease, boot identity, and conservative host deadline. The engine checks it before model loading and before every existing budget-guarded unit. The scheduling supervisor retains process cleanup authority.

This recipe changes search work and can change the selected edit. Historical searches and their costs remain separate evidence. A new checkpoint's creation cost and evaluations must refer to that exact checkpoint. The published package and source-specific registration record the numerical dependencies, development data, source identity, adapter resolution, budgets, and public implementation hashes.

Public 0.5.9rc3 and its four-spec recipe remain physically preserved. The new version adds the pre-existing public development midpoint `w0_f0.001_a1.5` for every source. It does not relax the KL, capability, refusal, or source-relative acceptance gates, and does not promise a valid candidate for every source.
