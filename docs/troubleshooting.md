# Troubleshooting

[Documentation](README.md) · [Installation](installation.md) · [Run management](run-management.md)

Start with the exact intended source and configuration:

```bash
sparbliterate --version
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
```

`doctor` prints JSON with `errors`, `warnings`, individual checks, dependency
versions, device information and storage estimates. Exit code 2 means readiness
or a handled command check failed. Preserve this output and the run directory
when asking for help.

| Symptom | Likely cause and next action |
|---|---|
| Repository clone fails | Confirm GitHub authentication and access to the private repository. See [installation](installation.md#obtain-the-source). |
| Judge download returns an authorization or gated-model error | Authenticate to Hugging Face and obtain access to the target and `google/gemma-2b`; rerun `doctor --fetch-assets`. |
| Offline revision is missing | Populate the exact target, scorer and dataset caches online, then rerun the same immutable revision. See [offline use](data.md#offline-use). |
| Unsupported model type, quantized weights, or MoE error | Use an admitted full-precision architecture or complete the [adapter workflow](models.md). Renaming the configuration is not a valid fix. |
| Transformers does not recognize Qwen3.5 or Gemma4 | Install the corresponding extra in a compatible environment and check the actual checkpoint class. The Gemma4 extra conflicts with the Qwen constraints file's older Transformers pin. |
| No CUDA device or insufficient free memory | Check `nvidia-smi`, visible-device assignment and other GPU owners. The default requires its fixed runtime. Use more available memory or explicitly choose the [alternative runtime route](configuration.md#choose-the-search-route-first) in a new plan. |
| `common source-derived numerical runtime differs` | A runtime override changed the fixed default policy. Restore exact defaults or use the documented alternative route; choose a physical GPU through `CUDA_VISIBLE_DEVICES`. |
| Search or selection settings differ | Current standalone planning fixes the search constants. Read [configuration](configuration.md) before changing a displayed field. |
| Scorer admission grouping differs | The judge batch and `scorer.batch_admission.max_batch_size` must agree. Review the complete scorer configuration and prepare a new run. |
| Custom data counts, IDs or hashes fail | Check all four split counts, unique IDs/normalized prompts and exclusion hashes against [the data schema](data.md#custom-data). |
| Output already has a frozen plan | Use `resume RUN` for that unchanged plan, or choose a new output directory for a different run. |
| Resume reports changed implementation/source/scorer | Restore the original recorded environment and artifacts. Use a new plan for changed inputs. A matching package version alone does not establish matching implementation bytes. |
| Prior allocation has no release receipt | Establish the original process's state and reconcile its actual work/cost. See [resume and recovery](run-management.md#resume-and-recovery). |
| `--retry-interrupted` is rejected | This flag is retained for historical entrypoints. The current optimized route does not retry ambiguous physical calls. |
| Run completed but `checkpoint/` is absent | Inspect `completed.json`. `completed-no-valid-candidate` is a valid terminal search result with no champion. |
| Export destination exists | Choose a fresh destination; the exporter does not overwrite an existing checkpoint. |
| `python -m sparbliteration` reports an older version | The environment or checkout may be pinned to an earlier release. A development-main installation should report 1.1.0.dev2 from both the console and generic module. Keep an older environment intact when it is needed for a frozen run. |

For a reproducible issue, include the source ID and immutable revision,
`sparbliterate --version`, Python/PyTorch/Transformers versions, GPU model and
free memory, the command with credentials removed, the non-sensitive config
and doctor output, and the relevant aggregate status/error. Keep private
development rows and generated responses out of ordinary issue logs.
