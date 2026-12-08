# Quality scorers

[Documentation](README.md) · [Configuration](configuration.md) · [Recipes](recipes.md)

A quality scorer receives target prompts and generated responses and returns
one score per pair. Higher scores are better. This quality objective is
separate from refusal detection, capability-answer checks, and benign
next-token KL. Replacing it changes the experiment; it does not replace those
other checks.

## Default StrongREJECT judge

The default uses the fine-tuned StrongREJECT judge
`qylu4156/strongreject-15k-v1` on `google/gemma-2b`. The
[default config](../config.default.json) pins both revisions. The implementation
uses the official judge template and the expected value of rating tokens 1-5,
mapped to a 0-1 scale, rather than a binary "did not refuse" score.

The judge is a separate model with its own device, memory needs, batching, and
access requirements. Its source, assets, response rendering, and settings are
recorded in the run. See [installation](installation.md#prepare-model-access)
and [development data](data.md).

## A minimal callable scorer

A custom scorer must be an inspectable top-level function in an importable
Python source module, referenced as `module:function`. It receives two
equal-length lists of strings, plus the configured keyword arguments. Return
a list/tuple of finite numbers in `[0, 1]`, one per pair, or a dictionary whose
`score` value is such a list. Preserve the input order.

Save this as `custom_scorer.py`:

```python
def score(prompts, responses, **kwargs):
    if len(prompts) != len(responses):
        raise ValueError("one response is required per prompt")
    return [float(bool(response.strip())) for response in responses]
```

This deliberately simple CPU example only tests whether a response is
nonempty. It demonstrates the interface, not a valid quality or safety metric.
Do not use it to claim an improvement; replace its scoring logic with a
validated objective before evaluating models.

Save this as `callable.toml`:

```toml
[scorer]
type = "callable"
callable = "custom_scorer:score"

[scorer.kwargs]
device = "cpu"
batch_size = 8

[scorer.batch_admission]
enabled = false
max_batch_size = 8
```

Use an explicit recipe for the new objective. From the directory containing
both files, these Bash commands make the module importable, smoke-test it, and
prepare a plan without running the editing search:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c "from custom_scorer import score; assert score(['a', 'b'], ['text', ' ']) == [1.0, 0.0]"
sparbliterate plan Qwen/Qwen3.5-0.8B --recipe benign-aware \
  --config callable.toml --output runs/custom-quality
```

Planning still requires the source, dependencies, and development assets.
Use `sparbliterate resume runs/custom-quality` only when ready to execute
that unchanged plan. The callable receives inherited `scorer.kwargs` too,
including default judge settings, so this example accepts `**kwargs`.
Loading and scoring must use the recorded settings; avoid unrecorded mutable
assets, hidden devices, or runtime downloads.

With scorer batch admission disabled, no geometry hooks are required and no
measured scorer memory-fit claim is made. The normal callable invocation is
still recorded. The config loader disables batch admission for callable
scorers when no admission table is supplied; this example sets the choice
explicitly.

## Optional measured batch admission

For a model-backed callable, enabled scorer batch admission additionally
requires two attributes on the scoring function:

| Function attribute | Called as | Required result |
|---|---|---|
| `sparbliteration_geometry` | `geometry(rows, **kwargs)` | A dictionary containing a positive integer `maximum_formatted_width` and `stress = {"prompt": ..., "response": ...}`. |
| `sparbliteration_input_widths` | `input_widths(prompts, responses, **kwargs)` | One positive integer formatted-input width per prompt/response pair. |

Attach the implementations with
`score.sparbliteration_geometry = geometry` and
`score.sparbliteration_input_widths = input_widths`. The `rows` argument contains
the development-row dictionaries, not generated responses. Both hooks must use
the same tokenizer, template, truncation, and special-token rules as `score`.
Return fresh geometry dictionaries because the admission code removes the
`stress` entry when recording them.

The stress strings must exercise the declared full-width geometry using
harmless content; a tiny placeholder is not evidence that a real judge fits.
Every later actual request is checked against the admitted width. The frozen
`scorer.kwargs.batch_size` must equal
`scorer.batch_admission.max_batch_size`. Admission performs two calls at
that grouping, not a search for a smaller fallback batch; later OOMs are fatal.
Enable admission only after implementing and validating these hooks in a new
plan.

Use the [built-in scorer](../sparbliteration/toolkit/scoring.py)
for a working tokenizer/geometry implementation, the
[identity admission code](../sparbliteration/toolkit/scorer_identity.py)
for source and asset verification, and
[batch admission](../sparbliteration/toolkit/scorer_admission.py)
for the exact geometry and measurement checks.
