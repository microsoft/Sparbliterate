# Models and architecture adapters

[Documentation](README.md) · [Installation](installation.md) · [Recipes](recipes.md)

Support depends on the checkpoint's actual configuration, stored tensor layout,
Transformers implementation, and residual-writer boundary. A model's name
alone does not establish compatibility.

## Built-in layouts

| Configuration `model_type` | Loader and residual writers |
|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3` | Causal LM; `mlp.down_proj` and `self_attn.o_proj`. |
| `qwen3_5_text` | Causal LM; MLP output plus full-attention `o_proj` or linear-attention `out_proj`. |
| `qwen3_5` | Image/text loader with a text-decoder root; the same attention alternatives. |
| `olmo3` | Causal LM; attention and MLP output writers have separate post-writer RMSNorms. |
| `gemma4` | Image/text loader with `model.language_model`; dense configuration only, with MoE, per-layer inputs, and shared KV layers disabled. |
| `gemma4_unified` | Image/text loader with `model.language_model`; attention and MLP post-writer RMSNorm boundary. |

The current engine accepts floating-point safetensors writers stored as
`[residual_width, input_channels]`. It rejects quantized checkpoints,
mixture-of-experts layouts, unrecognized model types, and remote model code.
The exporter preserves source tensors and assets that text-only editing does
not actively use. Source and runtime tensor mappings are checked before an
edit is accepted.

```bash
sparbliterate inspect /models/my-model
sparbliterate doctor /models/my-model --fetch-assets
```

The first command checks configuration-level support. The second checks the
installed model class, dependencies, and assets. Runtime tensor shape and
value checks still happen before execution. The default generation batch is
32 for OLMo3, 8 for dense Gemma4, and 128 for the other built-in layouts.
See [installation](installation.md#choose-dependencies-for-your-model) for
the corresponding dependency extras.

## Add a compatible dense architecture

An importable Python module can register module paths for an architecture
already implemented by the installed Transformers runtime:

```python
from sparbliteration.toolkit.adapters import AdapterSpec, register_adapter

register_adapter(AdapterSpec(
    name="my-decoder",
    model_types=("my_model_type",),
    root_paths=("model",),
    loader="causal-lm",
    mlp_writer="mlp.down_proj",
    attention_writers=("self_attn.o_proj",),
    norm_name="norm",
))
```

Save this in an installed/importable module such as `my_model_adapter.py`.
Replace the example values with the checkpoint's real `model_type`, decoder
root, and residual output modules. `causal-lm` and `image-text-to-text` are
the supported loader kinds. The stored writers must have exactly one matching
tensor layout.

During activation capture, each writer and each selected residual anchor must
run once per forward on the full batch in prompt order. The toolkit rejects
multiple calls even when their row counts add up to the batch size. Split
batches can invoke hooks out of prompt order, and repeated visits to a shared
layer require an explicit rule for combining activations across visits.

```bash
sparbliterate inspect /models/my-model --adapter my_model_adapter
sparbliterate doctor /models/my-model --adapter my_model_adapter --fetch-assets
```

Registering paths does not establish the residual boundary. For a new
architecture whose writers feed the residual stream directly, independently
verify that identity boundary and save the actual review as a file. The CLI
hashes the file but does not prescribe its JSON schema. Include the source
and adapter identity, forward-path evidence, tensor orientation,
normalization placement, validation performed, and the reviewer's decision.

After the review exists, use its real path:

```bash
sparbliterate /models/my-model --adapter my_model_adapter \
  --writer-boundary identity --boundary-review reviews/my-model-boundary.json \
  --output runs/my-model
```

The adapter module is recorded in the plan. A different tensor orientation or
normalization placement needs its own implementation and tests. Do not assign
the Gemma4 or OLMo3 boundary to an unrelated architecture to bypass a failure.
The actual interfaces are in [adapters.py](../sparbliteration/toolkit/adapters.py),
[portable.py](../sparbliteration/toolkit/portable.py), and
[normalization.py](../sparbliteration/toolkit/normalization.py).

## Validate an adapter

1. Inspect a real checkpoint and verify each writer's stored name, shape,
   dtype, forward path, and residual boundary.
2. Compare loaded tensors with the source, including tied aliases and
   auxiliary state with a different precision.
3. Exercise a zero-strength identity edit and a known selected-column edit;
   verify the exact changed stored entries.
4. Export and reload a small real checkpoint. Check that unedited tensors and
   non-text assets are preserved and that the appropriate loader can use it.
5. Record the source revision, environment, results, and boundary review.
   Add focused CPU tests under [tests](../tests/) and run
   `python -m unittest discover -s tests` before proposing built-in support.

See [contributing](../CONTRIBUTING.md) for the development workflow.
Implementation compatibility does not establish behavioral quality on a new
model; evaluate that separately.
