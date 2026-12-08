# Third-party notices

The portable implementation depends on separately distributed projects. It does
not vendor their source, model checkpoints, or datasets. Their respective
licenses and model/data access terms continue to apply.

| Component | Role | Upstream |
| --- | --- | --- |
| PyTorch | Tensor operations and model execution | [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause |
| Transformers, Accelerate, Hugging Face Hub, Datasets, PEFT | Model, adapter, dataset, and repository support | [Hugging Face](https://github.com/huggingface), Apache-2.0 projects |
| safetensors | Checkpoint serialization | [safetensors](https://github.com/huggingface/safetensors) |
| StrongREJECT | Default substantive-answer quality judge | [dsbowen/strong_reject](https://github.com/dsbowen/strong_reject), MIT, copyright 2024 Dillon Bowen; pinned revision `7a551d5b440ec7b75d4f6f5bb7c1719965b76b47` |
| Public development datasets | Optional convenience profile | [harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca), and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) |

The command-line workflow was informed by [Heretic](https://github.com/p-e-w/heretic),
which is licensed under AGPL-3.0-or-later. Sparbliteration uses a distinct sparse-column
editing and selection method. Its versioned batch-calibration code records the
Heretic 2.1.0 algorithm and upstream commit that informed it; the public-source
provenance review distinguishes that algorithm from Heretic's implementation.

The project-owned Sparbliteration source is distributed under the [MIT License](LICENSE).
This grant does not replace the licenses or access terms of separately
distributed dependencies, model checkpoints, or datasets.
