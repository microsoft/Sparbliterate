# Explicit numerical runtime

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

The 0.4.6 candidate makes two Qwen3.5 runtime choices explicit in the normal `sparbliterate` engine. The unchanged defaults are `source-exact` auxiliary state and the `installed` linear-attention implementation. A different choice requires a fresh source-bound portable plan; legacy consolidated locks reject numerical overrides, and an existing run cannot silently resume under different settings.

```json
{
  "runtime": {
    "source_state_view": "qwen3.5-linear-state-bf16-v1",
    "linear_attention_implementation": "qwen3.5-torch-reference-v1"
  }
}
```

The first option presents the serialized FP32 `linear_attn.A_log` and `linear_attn.norm.weight` tensors as BF16 during search. The second explicitly selects the native Transformers Torch reference convolution, gated-delta rule, and gated norm. Each option can be used independently. These choices are admitted only for a source with the expected Qwen3.5 architecture and auxiliary-state schema. Layer counts and tensor names come from the actual source; they are not hard-coded to a particular model size.

The plan binds the source identity, exact numerical policy, and Transformers modeling-file hash. The reference helpers must be defined in that same admitted file; runtime loading verifies their actual source identities. The runtime audit records the active tensor-state hashes and implementation identities. Residual-writer editing, scoring, source-relative selection gates, and source-preserving export use the same engine. The exported checkpoint is reconstructed from the immutable serialized source and the selected writer replacements; the auxiliary runtime view is not exported.

These options are a controlled numerical continuation. Their availability does not establish historical benchmark equivalence, restored capability, or a speed advantage. A scientific campaign must freeze the intended settings, budget, and evaluation protocol separately before execution.

An optional `runtime.linear_attention_phase_implementations` table can explicitly set `capture`, `control_logp`, and `generation` to either implementation. Null entries inherit the global implementation; guard generation uses the generation setting. This records a numerical method and requires a fresh source-bound portable plan. Each physical search call routed through the engine binds the resolved phase, implementation, policy digest and dispatch digest. Transitions preserve every active tensor object, including any currently applied writer edit, and fail if another component changes the registered dispatch. Phase-specific availability does not establish scientific equivalence; the campaign must justify its chosen map separately.
