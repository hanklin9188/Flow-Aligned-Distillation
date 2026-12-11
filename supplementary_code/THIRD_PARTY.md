# Third-party software and model notice

This supplementary package interoperates with, but does not redistribute, the following projects:

- **FLAP**, official repository: <https://github.com/CASIA-LMC-Lab/FLAP>. Consult its Apache-2.0 license and dependency notices.
- **Týr-the-Pruner**, official repository: <https://github.com/AMD-AGI/Tyr-the-Pruner>. Consult the license in the audited checkout.
- **LLM-Streamline**, official repository: <https://github.com/RUCKBReasoning/LLM-Streamline>. Consult the license in the audited checkout.
- **Meta Llama 3.1/3.2** model artifacts. Obtain weights directly under Meta's applicable community license and acceptable-use policy.
- **Hugging Face Transformers, PyTorch, Accelerate, PEFT, NumPy, and SciPy**. These retain their own licenses.
- **PIQA, Social-IQA, WinoGrande, ARC, HellaSwag, OpenBookQA, MMLU, C4, and WikiText**. Full benchmark and calibration corpora are not included; obtain each dataset under its own terms. The mock web demo contains ten curated HellaSwag examples with their labels and historical outputs.

The paper figure files in `assets/paper/` were supplied by the repository author as original research material. Baseline method names and citations are used for scholarly comparison.


## Packaging scope

The upstream notices above are retained from the supplied repository. No upstream baseline implementation, model weights, or full benchmark corpus has been added during packaging. Baseline wrappers and the shared evaluator are retained as supplied. No separate LICENSE, COPYING or vendor license file was present in the supplied repository; no such file has been dropped. Obtain upstream baseline checkouts at the revisions recorded in [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) and retain their license/NOTICE files. Anonymous attribution applies only to this work's rights holder, not to third-party attribution. The optional demo's curated examples remain included with the original demo.
