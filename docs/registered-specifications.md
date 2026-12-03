Public 0.5.0 supports an explicit finite development search in addition to the consolidated grid. Set `search.route` to `registered-specifications-v1` and set `search.specification_binding_path` to a JSON contract with schema `sparbliteration.registered-specifications/v1`.

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

The contract binds the immutable source identity, exact development data and profile, numerical runtime settings, development provenance, and at most eight distinct specifications. Each specification supplies a safe unique ID, a window index and matching configured layer window, a positive support fraction and scale, and optionally the expected source-bound candidate content identity. The plan, recipe lock, and execution packet all authenticate the contract.

The public engine captures fresh source statistics, constructs the declared candidates through its shared constructor, and measures complete validation for the source and every distinct candidate. It uses the existing utility limits, positive quality requirement, quality-first ranking, and source-relative 64-row capability guard. The fixed pool makes a screening pass unnecessary. This route does not add grid candidates, refinements, normalization candidates, or midpoint candidates. Failed eligibility leaves the source intact. Search cost and exported-source identity remain subject to the same metering and source-preserving export path.

This is a separately specified search method. Its use does not establish equivalence to a larger grid or acceptance on held-out benchmarks.
