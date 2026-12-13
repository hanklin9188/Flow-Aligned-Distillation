# Manuscript parameter and notation guide

The current manuscript separates trainable model parameters, frozen calibration quantities, fixed hyperparameters, and analytical variables. Appendix A.1, Table A.1 summarizes the primary numerical configuration; Appendix A.7, Table A.3 indexes the notation and its role.

| Category | Main quantities | Manuscript location |
|---|---|---|
| Architecture | L=28 logical layers; D=3072; K=19 unique FFN banks; projection rank r=256; private adapter rank rho=128 | Sections 3.1/3.4; A.1 |
| Learned parameters | Shared banks, private U/V factors, and one FFN scalar per layer | Section 3.1; A.1 |
| Frozen geometry | Coordinate-group assignment c, centroids, PCA bases, layer-conditioned scales, and reliabilities | Section 3.4; A.3 |
| Supervised layers | `all_shared_layers` selects members of non-singleton sharing groups; primary zero-based layers 16–26, eleven layers | Section 3.4; A.3 |
| Training | Decision-token CE + final-valid-token FAD; coefficients one; separate bank/adapter learning rates and validation decision-CE selection | A.1–A.2 |
| Conditional analysis | Fixed inputs/bank outputs/scalars, input row-space projector, accessible spectrum, and private rank limit | Section 4.2; H |
| Joint analysis | Common-input assumption, stacked bank map, layer precisions, contrast dimension, and aggregate rank allowance | Section 4.1; J |
| Supporting interpretation | Analytical smoothing, Gaussian conditional model, and sequence-state amplification/remainder terms | Sections 4.4; G/I |

The code resolves the supervision set in `_resolve_tau_layer_ids` in `reproduction/fad/core/newthesis_pipeline_final_llama.py`. The runner passes `--core_layers all_shared_layers`. This mask differs from the all-layer inventory of private adapter factors and scalars.

The same core file defines the CUDA bfloat16 loader and parser gradient-clipping default of 1.0. AdamW receives the parameter groups and weight decay; moment and optimizer numerical-stability settings are left to the library defaults. These defaults are separate from the geometric stabilizer epsilon=1e-5. The primary launcher overrides the generic adapter-rank default to 128.

Geometry-group count Q and assignment c belong to the fixed calibration input, independently of bank assignment g and K. The notation guide defines their roles without inferring their numeric values from the sharing partition. Similarly, smoothing scale tau and stability constants in the analysis are not implemented training hyperparameters.

All research executables, launchers, seeds, configuration values, numerical results, and original figures are unchanged. This guide and the synchronized manuscript reference excerpts make the existing implementation easier to read; they introduce no algorithmic change or model workload. See [implementation correspondence](MANUSCRIPT_ALIGNMENT.md) and [legacy identifier mapping](TERMINOLOGY.md).

## Layer indices and capacity

Mathematical layer ℓ corresponds to zero-based code index ℓ − 1. At K = 19, all 28 adapters store 22,020,096 factor parameters. The 11 directly supervised layers (16–26) account for 8,650,752 of these. Scalars are counted separately.

Applying the shared-layer rule to the nested partitions gives 19–26, 16–26, 14–26 and 12–26 for K = 22, 19, 17 and 15. These are derived masks, not independently logged per-run masks. Changing the mask also changes reliability normalization. The final training losses do not test fixed-mask monotonicity.
