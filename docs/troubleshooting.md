# Troubleshooting

[Documentation](README.md) · [Installation](installation.md) · [Run management](run-management.md)

Start with the intended source and configuration:

```bash
sparbliterate --version
sparbliterate doctor Qwen/Qwen3.5-0.8B --fetch-assets
```

`doctor` prints JSON with errors, warnings, dependency versions, device
information, and storage estimates. Exit code 2 means a readiness or handled
command check failed. Keep this output and the run directory when asking for
help.

| Symptom | Next step |
|---|---|
| Judge download is gated or unauthorized | Authenticate to Hugging Face and obtain access to the target and judge base; rerun `doctor --fetch-assets`. |
| Offline revision is missing | Populate the exact target, scorer, and dataset caches online. See [offline use](data.md#offline-use). |
| Unsupported model, quantized weights, or MoE | Use a supported full-precision checkpoint or complete the [adapter workflow](models.md). Renaming the config is not a fix. |
| Transformers does not recognize the model class | Install the relevant model extra. Gemma4 requires a newer Transformers than the optional constraints file pins. |
| CUDA or memory error | Check visible devices, available memory, and other GPU users. Recipes fix their batch sizes; use a GPU that fits the [source-derived runtime](configuration.md#runtime-settings). |
| Source-derived numerical runtime differs | Remove explicit device, dtype, or batch overrides so the recipe's exact defaults apply. Select a physical GPU with `CUDA_VISIBLE_DEVICES`. |
| Search or selection settings differ | Ordinary planning fixes the search constants. Read [configuration](configuration.md) before editing displayed fields. |
| Scorer admission grouping differs | The judge batch and `scorer.batch_admission.max_batch_size` must match. |
| Custom data validation fails | Check split counts, unique IDs/prompts, and exclusion hashes against [the schema](data.md#custom-data). |
| Output already has a frozen plan | Use `resume RUN` for that unchanged plan, or choose a new output directory. |
| Resume reports changed inputs or implementation | Restore the original environment/artifacts. Use a new plan for changed inputs. |
| Started attempt has no release | Establish the original process's state and reconcile its actual work. See [recovery](run-management.md#resume-and-recovery). |
| No `checkpoint/` after completion | Inspect `completed.json`; `completed-no-valid-candidate` has no champion. |
| Export destination exists | Choose a fresh destination. |
| Console and Python module versions differ | Check which environment and checkout each command uses. Preserve older environments needed by existing runs. |

For a reproducible issue, include model ID/revision, toolkit and dependency
versions, GPU model, command with credentials removed, non-sensitive config,
doctor output, and aggregate status/error. Keep private development rows and
generated responses out of ordinary issue logs.
