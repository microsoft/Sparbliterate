# Contributing

Start with the [documentation index](docs/README.md),
[configuration reference](docs/configuration.md), and
[current development implementation](sparbliteration/toolkit_rsi_v2/). Use a separate
environment and install the checkout in editable mode with the same dependency
constraints appropriate for your model family; see
[installation](docs/installation.md).

```bash
python -m pip install -c requirements/constraints-py312.txt -e '.[judge,qwen35]'
python -m unittest discover -s tests
```

Keep fixes focused and include a concrete reproduction plus the checks relevant
to the changed behavior. New architecture support needs the real source and
writer-boundary validation described in [models and adapters](docs/models.md).
Documentation examples should agree with the current parser and configuration
loader. Use the explicit `toolkit_rsi_v2` interface when checking development
`main`; use a frozen versioned interface when checking a historical release.

Versioned implementation modules, source identities, numerical settings and
recorded run artifacts are part of reproducibility. Preserve existing versioned
engines and completed runs; describe any change that can alter selection,
stored weights, runtime behavior or acceptance. Do not silently rewrite a
historical result or present an unrun benchmark as validation.

Open an [issue](https://github.com/markrussinovich/sparbliterate/issues) with a
minimal reproduction or submit a pull request with the problem, final behavior
and checks performed. The repository is private, so access is required.
Contributions are covered by the project's [MIT license](LICENSE) and existing
[third-party notices](THIRD_PARTY_NOTICES.md).
