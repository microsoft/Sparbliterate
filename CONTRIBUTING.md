# Contributing

Start with the [user documentation](docs/README.md) and the
[current implementation](sparbliteration/toolkit/). Create a separate
environment and install the checkout in editable mode with the extras required
by your model:

```bash
python -m pip install -e '.[judge,qwen35]'
python -m unittest discover -s tests
```

See [installation](docs/installation.md) before choosing dependency
constraints, especially for Gemma4.

Open an [issue](https://github.com/microsoft/Sparbliterate/issues) with a
minimal reproduction, or submit a pull request describing the problem, final
behavior, and checks performed. Include the toolkit, Python, PyTorch, and
Transformers versions; model ID/revision; relevant non-sensitive config; and
aggregate error or status. Keep credentials, private data, and generated
responses out of ordinary issue logs. Report security vulnerabilities as
described in [SECURITY.md](SECURITY.md), not through public issues.

For a new architecture, follow [models and adapters](docs/models.md). Verify
the real stored tensor layout and residual-writer boundary, test identity and
selected-column edits, and check export/reload preservation. A class name or
config-only inspection is not sufficient evidence of full support.

Keep changes focused and run checks relevant to the behavior being changed.
Documentation examples must agree with the current parser and configuration
loader. Preserve versioned engines and completed run artifacts. If a change
can alter selection, stored weights, numerical behavior, or acceptance,
describe that change explicitly and keep old runs attributable to their
original implementation.

## Contributor License Agreement and Code of Conduct

Most contributions require you to agree to a Contributor License Agreement
(CLA) declaring that you have the right to, and actually do, grant us the
rights to use your contribution. For details, visit
[Contributor License Agreements](https://cla.opensource.microsoft.com). When
you submit a pull request, a CLA bot will determine whether you need to
provide a CLA and decorate the PR appropriately. Follow the bot's
instructions; you only need to do this once across all repositories using
our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](CODE_OF_CONDUCT.md).
Contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any
questions or comments.

Contributions are covered by the project's [MIT License](LICENSE) and
[third-party notices](THIRD_PARTY_NOTICES.md).
