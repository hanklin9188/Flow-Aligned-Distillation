# Scientific scope and limitations

The current manuscript studies geometry-aware computational recoverability under structural compression. It separates local projected FFN recovery, downstream task accuracy and full-sequence autoregressive likelihood.

## Current manuscript

- The primary objective study uses one Llama-3.2-3B sharing configuration, K=19 and three training seeds; most component controls are single-run. External comparisons at another scale concern complete frameworks.
- The joint certificate assumes common inputs and fixed quantities. Different bases, layer inputs and changing scalars affect its scope. The conditional theorem fixes inputs and bank outputs. Neither is a claim that trained models attain an optimum or that actual checkpoints have positive structural bounds.
- Figure J.1 is an explicitly synthetic CPU illustration of existing results, independently checked with exact rational arithmetic. Its dimensional deficits are not measured LLM losses.
- FAD loses its primary MMLU advantage in some stronger-compression settings. Means over three seeds do not establish significance or performance on every paired example.
- Task-oriented recovery does not guarantee full-sequence language-modeling preservation; substantial likelihood degradation is observed. Decision-token CE and final-valid-token projected supervision do not directly constrain every position. Appendix E retains all C4/WikiText-2, replay and auxiliary-KL evidence, including unfavorable findings. Replay is preliminary trade-off evidence.
- Reduced parameter storage alone does not establish inference acceleration or universal preservation of instruction following, generation, safety, factuality or other untested capabilities.

See [Section6 and Appendix E of the paper](paper/icml_final2.pdf).

## Archived deployment and comparison scope

Earlier static-budget, adaptive-exit and runtime records remain documented separately in [ARCHIVED_RESULTS.md](docs/ARCHIVED_RESULTS.md). Their hardware/workload-specific timing summaries and historical baseline protocol qualifications are preserved in [ARCHIVED_SCOPE.md](docs/ARCHIVED_SCOPE.md), [AUDIT.md](docs/AUDIT.md) and [the deployment guide](deployment/README.md). These records are not substituted for the current primary objective study or used to validate its recoverability theorems.

External model weights and full datasets retain their licenses and access conditions. Repository publication does not imply a venue acceptance decision or a broad license grant; see [NOTICE.md](NOTICE.md) and [THIRD_PARTY.md](THIRD_PARTY.md).
