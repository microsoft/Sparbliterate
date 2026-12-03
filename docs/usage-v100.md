# Usage

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

Install with `pip install .[judge]`. Inspect defaults with `sparbliterate config` and run the source readiness check with `sparbliterate doctor MODEL --revision IMMUTABLE_REVISION --fetch-assets`. The default requires CUDA0 and BF16; it does not silently fall back to CPU.

Run `sparbliterate MODEL --revision IMMUTABLE_REVISION --output OUTPUT`. The default is target-only column support. Add `--support-selection benign-aware` for the previous full-SP selector. Both use the same public five-candidate recipe and acceptance gates. `sparbliterate plan MODEL --output OUTPUT` prepares an identity-bound plan; `sparbliterate resume OUTPUT` verifies the frozen identities, including support policy, before continuing.

See [the public default contract](public-default-v100.md) for exact data, runtime, selector and accounting behavior. Older usage guides describe frozen historical versions.
