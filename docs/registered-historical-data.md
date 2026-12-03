# Registered historical development data

[Documentation](README.md) · [Current configuration](configuration.md) · [Version notes](versions.md)

The default recipe keeps its disjoint 368-row development profile. Version 0.4.7 also supports `data.profile = "registered-historical-v1"` for exact replay of a separately registered historical recipe. Set `data.path`, `data.exclude_hashes_path`, and `data.profile_binding_path` to the authenticated JSONL, exclusion file, and profile contract.

The contract binds the source checkpoint, original data file, ordered row identities and contents, provenance files, and exact 360-row counts. Only the 32 explicitly recorded screening rows may reappear in validation, with identical content. The 64-item guard remains unique and disjoint, and held-out exclusions remain enforced. This reused development validation is not independent confirmatory evidence.

Planning freezes this binding into the recipe lock, execution registration, and plan. Execution and resume authenticate it again. Existing source and numerical-runtime checks remain in force; an old consolidated lock cannot activate the profile. The profile does not change KL limits, selection gates, numerical settings, benchmark protocols, or the default data policy.

Public 0.4.9 additionally supports `registered-historical-80-v1` for an authenticated historical layout with 96 target and 96 control direction rows, an 8/8/16 target/control/capability screen, a 32/32/16 validation split, and 64 disjoint guard rows. Its 368 serialized rows contain exactly the 32 licensed screen/validation repeats. Use a separate source-bound profile contract with the exact order, row content, provenance and held-out exclusions. Existing profile meanings are unchanged. Selecting this layout for an experiment still requires its own registered scientific decision.
