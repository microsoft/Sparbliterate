# Models and architecture adapters

[Documentation](README.md) · [Installation](installation.md) · [Method](method-v100.md)

Support depends on the actual checkpoint configuration, stored tensor layout,
Transformers implementation and residual-writer boundary. A model's marketing
name alone does not establish compatibility.

## Built-in layouts

| Configuration `model_type` | Loader and residual writers |
|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3` | Causal language model; `mlp.down_proj` and `self_attn.o_proj`. |
| `qwen3_5_text` | Causal language model; MLP output plus either full-attention `o_proj` or linear-attention `out_proj`. |
| `qwen3_5` | Image/text model loader with a text-decoder root; the same full/linear-attention alternatives. |
| `gemma4_unified` | Image/text model loader with `model.language_model`; MLP and attention writers use the admitted post-writer RMSNorm boundary. |

The current adapter accepts floating-point safetensors writers stored as
`[residual_width, input_channels]`. It rejects quantized checkpoints,
mixture-of-experts layouts, unrecognized model types and remote model code.
The exporter preserves source tensors and assets that the text-only execution
path does not actively use. Source and runtime tensor mappings are checked
before an edit is accepted.

```bash
sparbliterate inspect /models/my-model
sparbliterate doctor /models/my-model --fetch-assets
```

The first command establishes configuration-level support. The second checks
the installed model class, dependencies and assets. Neither replaces runtime
tensor-schema and value checks. See the current
[adapter implementation](../sparbliteration/toolkit_rsi_v2/adapters.py) and
[source adapter tests](../tests/test_toolkit_adapters_source.py).

## Add a compatible dense architecture

An importable adapter module can register module paths for an architecture
already implemented by the installed Transformers runtime. For example:

```python
from sparbliteration.toolkit_rsi_v2.adapters import AdapterSpec, register_adapter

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

Save this as an installed/importable module such as `my_model_adapter.py`.
`model_types` must match the checkpoint's real configuration, and `root_paths`
must locate its decoder. The writer paths must identify the modules that map
their inputs back to residual space. Both `causal-lm` and
`image-text-to-text` loaders are supported. A configuration's stored writers
must have exactly one admitted tensor layout.

```bash
sparbliterate inspect /models/my-model --adapter my_model_adapter
sparbliterate doctor /models/my-model --adapter my_model_adapter --fetch-assets
```

These commands check the mapping; registering names alone does not admit a
new residual boundary. In the current engine, automatic boundary selection
recognizes the built-in model types. A new identity-boundary architecture needs
an **actual independent writer-boundary review** before execution. The CLI
accepts that review as an existing file and records its SHA-256; it does not
prescribe a JSON schema for the file. A useful review identifies the source
and adapter, demonstrates where the residual addition occurs, records tensor
orientation and normalization, links the validation results, and states the
reviewer's decision. This record must describe work actually performed.

After that review exists, use its real path:

```bash
sparbliterate /models/my-model --adapter my_model_adapter --writer-boundary identity --boundary-review reviews/my-model-boundary.json --output runs/my-model/v1
```

The adapter module is hashed into the plan. A different tensor orientation,
normalization placement or residual boundary needs a dedicated implementation
and appropriate tests. The existing Gemma4 boundary must not be assigned to an
unrelated architecture merely to make a plan pass. The precise checks are in
[`portable.py`](../sparbliteration/toolkit_rsi_v2/portable.py) and
[`normalization.py`](../sparbliteration/toolkit_rsi_v2/normalization.py).

## Validation before submitting an adapter

1. Inspect a real checkpoint and verify every writer's stored name, shape,
   dtype, forward path and residual boundary.
2. Verify loaded tensors against the immutable source, including tied aliases
   and any auxiliary state that has different precision.
3. Exercise a zero-strength identity edit and a known selected-column edit;
   verify the exact changed stored entries.
4. Export and reload a small real checkpoint. Confirm unedited tensors and
   non-text assets are preserved and that the appropriate loader can use it.
5. Record the source revision, environment, tests, admission results and
   boundary review. Run the relevant adapter and source tests before proposing
   a built-in registration.

See [contributing](../CONTRIBUTING.md) for the development workflow. Larger
behavioral claims require their own development and held-out evaluations;
passing an adapter test establishes implementation compatibility.
