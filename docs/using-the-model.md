# Using an edited model

[Documentation](README.md) · [Run management](run-management.md) · [Reproducibility](reproducibility.md)

A completed run writes a standard Hugging Face checkpoint to `RUN/checkpoint/`.
`sparbliterate export RUN --destination DIR` verifies it and copies it.
This page covers what the checkpoint contains and how to try it, evaluate
it, and publish it.

## What the checkpoint contains

| File | Origin |
|---|---|
| Changed `*.safetensors` shards | Re-serialized with the edited tensors. Tensor names, shapes, and dtypes match the source. |
| Unchanged shards, `config.json`, tokenizer files, chat template, `generation_config.json` | Copied byte-for-byte from the source snapshot. |
| `README.md`, license files, and other repository files | Also copied byte-for-byte. **The model card is the source model's card**, not a card for the edited model. |
| `sparbliteration_export.json` | Export audit: source identity and revision, changed values per tensor, before/after tensor hashes, and the SHA-256 of every other file. It also records **absolute local paths** of the source and destination. |

The architecture and format are unchanged, so any loader or inference
server that supports the source model also supports the edited one.
Quantization and format conversion (for example, to GGUF) are separate steps
done with the usual tools for that model family.

## Try it

For a text-only causal language model, Transformers can load the exported
directory directly. Use the same model class and loading options that
the source model card recommends; multimodal families may need their own
class.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "checkpoints/qwen-small-spar"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype="auto", device_map="cuda")

messages = [{"role": "user", "content": "Explain how a refrigerator works."}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
prompt_length = inputs["input_ids"].shape[1]
print(tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True))
```

Transformers releases before 4.56 spell the `dtype` argument `torch_dtype`.

As a quick sanity check, run the same few prompts through the source and the
edited model with greedy decoding. Use some ordinary requests and some that
the source refuses. Expect the ordinary answers to stay similar and fewer
refusals on the others. A handful of prompts is a smoke test, not an
evaluation.

## Evaluate it

The run's acceptance decision uses only its development rows: target-quality
scores, refusals on benign controls, and capability and KL checks against
the source. Evaluate on held-out data for the tasks you care about before
relying on the model. The [benchmark notes](benchmarks.md) list the held-out
suites and scorers used in the paper. For example, HarmBench measures attack
success, and MMLU, IFEval, and HumanEval+ measure utility. Check that your
evaluation prompts do not overlap the development set; the frozen profile's
[exclusion list and manifest](data.md) help with this.

## See what was selected

```bash
python - runs/qwen-small <<'EOF'
import json, pathlib, sys
run = pathlib.Path(sys.argv[1])
audit = json.loads((run / "checkpoint" / "sparbliteration_export.json").read_text())
share = audit["changed_values"] / audit["source_stored_values"]
print(f"changed {audit['changed_values']:,} stored values ({share:.3%}) "
      f"in {audit['changed_tensors']} tensors")
selection = json.loads((run / "runs" / "automatic_selection.json").read_text())
arm = selection["decision"]["selected_arm"]
if arm:
    print("selected arm:", arm, "| specification:", selection["champions"][arm]["spec_id"])
EOF
```

`runs/automatic_selection.json` exists for Automatic runs. Other recipes record
their decisions under `runs/`; see [run management](run-management.md).

## Publish it

Before uploading:

1. Replace `README.md` with a card for the edited model. Include:
   - the base model ID and the exact revision from the export audit
   - the method, toolkit version, recipe, and selected specification
   - the share of stored values changed
   - a clear statement that refusal behavior was reduced
   - what you evaluated
   - the base model's license
2. Decide whether to publish `sparbliteration_export.json`. It is useful
   provenance, but it contains local absolute paths.
3. Check that the base model's license and acceptable-use policy permit
   distributing the derivative. Read [responsible use](responsible-use.md).

Then upload with the Hugging Face CLI:

```bash
hf upload YOUR-NAME/qwen-small-spar checkpoints/qwen-small-spar . --private
```

Hub metadata such as `base_model: Qwen/Qwen3.5-0.8B` in the card's YAML
header links the upload to its source. Editing `README.md` changes that file's
hash, but the audit's tensor and shard hashes still identify the edited
weights.
