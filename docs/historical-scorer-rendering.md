# Historical StrongREJECT rendering

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

Public 0.4.8 keeps `native-v1` as the default scorer rendering profile. It removes special tokens when decoding a left-truncated response before formatting the judge input.

To reproduce the original portable 0.2 scorer, set `scorer.kwargs.rendering_profile` to `portable-v02-v1`. That profile retains special tokens during response decoding. The scorer admission and loaded identity record the resulting decode convention. The model, adapter, tokenizer, template, response cap, fixed judge groups and expected-value score stay unchanged.

Choose this explicitly in a source-bound experiment registration. A change of profile is a scientific scoring change, so existing plans, score caches and frozen results cannot be silently reused across profiles. The default profile remains appropriate for the native historical Q-S scorer.
