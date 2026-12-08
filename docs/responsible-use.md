# Responsible use

[Documentation](README.md) · [Using an edited model](using-the-model.md) · [Security](../SECURITY.md)

Sparbliteration reduces a model's tendency to refuse. An edited model will
answer many requests that its source model declined, including harmful ones.
The edit does not add knowledge or capabilities, but it removes a safeguard
that the model's developer trained in.

## Intended uses

- Research on how refusal is represented and how robust safety training is.
- Red-teaming, and evaluating external safeguards such as content filters.
- Studying and reducing over-refusal of benign requests.
- Building systems where model-level refusals are inappropriate and other
  safeguards are in place.

## Your responsibilities

- Follow the source model's license and acceptable-use policy. Some policies
  restrict how derivatives may be used or distributed.
- Follow applicable laws and the terms of any service that hosts your model.
- Do not expose an edited model to end users without safeguards suited to
  your deployment, such as input and output filtering, monitoring, and access
  controls.
- When you publish an edited model, state clearly that refusal behavior was
  reduced, and document the base model and method. See
  [publishing guidance](using-the-model.md#publish-it).

## Limitations

- Acceptance uses development measurements only: English prompts, an
  automated quality judge, a regular-expression refusal detector, and short
  capability checks. These can be wrong, and they do not evaluate safety.
- Benign utility is not uniformly preserved; see the
  [benchmark notes](benchmarks.md#measured-benign-utility).
- The edit targets one measured refusal direction. Some refusals may
  remain, and results may not carry over to other languages, formats,
  or system prompts.
- A run can finish with no eligible candidate. That is a valid outcome, not
  an error to work around.

Report security vulnerabilities in this project as described in
[SECURITY.md](../SECURITY.md), not through public issues.
