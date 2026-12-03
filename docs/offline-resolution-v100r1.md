# Public1.0.0 offline source resolution

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

Implementation revisionr1 of public1.0.0 honors Hugging Face offline mode during both source inspection and immutable snapshot resolution. With `HF_HUB_OFFLINE=1`, a pinned source already present in the configured cache is resolved locally even when `--local-files-only` is omitted. An unavailable revision still fails; this patch does not substitute another revision or skip source verification.

The target-only default, explicit `--support-selection benign-aware` option, exact public development data, common five-candidate pool, numerical settings and acceptance gates are unchanged from1.0.0. The frozen paper remains its original0.6.0rc1 benign-aware condition. Original1.0.0 source, installed environments and failed invocation receipts remain available for exact replay. Any experimental retry needs its own reviewed remaining-budget continuation.
