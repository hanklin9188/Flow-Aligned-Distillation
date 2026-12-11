# Dependencies and available version evidence

Reconstructed inventory from the supplied repository and latest manuscript. No versions below were inferred to be the exact historical environment unless explicitly stated.

| Dependency | Available constraint / record | Evidence scope |
|---|---|---|
| torch | >=2.6 | Original `requirements-reproduction.txt` |
| transformers | >=4.49,<5 | Original dependency range |
| accelerate | >=1.2 | Original dependency range |
| peft | >=0.14 | Original dependency range |
| datasets | >=3.2 | Original dependency range |
| numpy | >=1.26 | Original dependency range |
| scipy | >=1.12 | Original dependency range |
| safetensors | >=0.5 | Original dependency range |
| sentencepiece | >=0.2 | Original dependency range |
| tqdm | >=4.66 | Original dependency range |
| matplotlib | >=3.8 | Original dependency range |
| lm_eval | 0.4.12 | Latest manuscript's MMLU evaluator version; reconstructed supplemental requirement |
| Python | 3.10+ inferred | Source uses modern union types; exact experiment version absent |
| CUDA/cuDNN/driver/GPU model | Not fully recorded | Manuscript: four GPUs for primary 3B training; auxiliary 25% runtime archive: H100 batch 1 |

`deployment/web-demo/requirements.txt` is retained separately for the optional web demo. Original PNG metadata records Matplotlib 3.10.8 for one runtime plot and 3.10.1 for two teacher-scale plots; these are plotting provenance only, not a training dependency lockfile.

## Recorded external baseline revisions

These are revisions recorded by the supplied repository, not fetched or newly audited during packaging. Third-party commit identifiers are retained for reproducibility; this package contains no original-project Git history or own-project commit identifiers.

| Method | Official repository | Recorded revision |
|---|---|---|
| FLAP | https://github.com/CASIA-LMC-Lab/FLAP | `3bb57db3449dd2fa04a5c2192de80e87e33be2b1` |
| Tyr-the-Pruner | https://github.com/AMD-AGI/Tyr-the-Pruner | `cc73bc219457bf5f373a06fd33fd1592c7a2c98c` |
| LLM-Streamline | https://github.com/RUCKBReasoning/LLM-Streamline | `adf50baa83a1fabb644a2bd165fb9636838ff00b` |

The original wrappers call these external checkouts. No upstream implementation or its license file was vendored by this task. Preserve each checkout's required LICENSE/NOTICE and use its own dependency constraints where narrower. We did not invent a unified pinned environment, Docker image for historical training or historical lockfile.
