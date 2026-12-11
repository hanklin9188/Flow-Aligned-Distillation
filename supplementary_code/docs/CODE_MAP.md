# Implementation map

Reconstructed navigation only. Original research files retain their paths, contents, imports and CLI interfaces. Structural policy groups `g` and geometry groups `c` are separate objects.

| Area | Original entry points |
|---|---|
| Structural compression | `reproduction/fad/core/ffn_functional_redundancy_ddp.py`, `analyze_ffn_grouping_views.py`, `retarget_sharing_policy_by_functional_cost_final_llama.py`, `validate_ffn_input_gate_policy.py`, `select_ffn_zero_shot_seed_strategy.py`; launcher `run_policy_prep.sh` |
| Teacher geometry | `reproduction/fad/core/newthesis_pipeline_final_llama.py` and `thesis_common_final_llama.py`; `atlas` subcommand |
| FAD recovery and objective baselines | Same pipeline, `pass1`; `run_latest_fad_train.sh` and `run_try_to_recovery_final_llama.sh` |
| External baselines | `reproduction/baselines/{flap,tyr,llm-streamline}/`; shared `common/eval.py` |
| Evaluation/export | Pipeline `eval` and `export`; `reproduction/baselines/common/eval.py`; adaptive-exit evaluation and sweeps in `reproduction/fad/core/` |
| Original configurations | `reproduction/fad/config/experiment_matrix.tsv`, `budgets.csv`, all `.sh` files and `slurm/fad_budgets.sbatch` |
| Optional historical deployment | `deployment/web-demo/`; original server, mock UI, runtime snapshot and example outputs retained |

## Symbols in the original pipeline

- Teacher geometry / PCA: `_fit_projection_basis`, lines 1019-1105 in `reproduction/fad/core/newthesis_pipeline_final_llama.py`.
- Layer reliability: `_compute_layer_reliability`, lines 1254-1266 in `reproduction/fad/core/newthesis_pipeline_final_llama.py`.
- Shared bank and private adapter: `SharedMLPAdapter`, lines 1452-1575 in `reproduction/fad/core/newthesis_pipeline_final_llama.py`.
- Sharing initialization: `apply_shared_ffn`, lines 2280-2372 in `reproduction/fad/core/newthesis_pipeline_final_llama.py`.
- Geometry collection: `stage_atlas`, lines 3296-3840 in `reproduction/fad/core/newthesis_pipeline_final_llama.py`.

The original `CORE`/`point_core` identifiers implement the manuscript FAD term; identifiers have not been renamed. “Metric whitening” in CLI names is diagonal standardization in the group basis, not full layer covariance whitening.

## Objective availability

| Manuscript objective | Implementation correspondence |
|---|---|
| CE only | Selected launcher variant `ce_only` |
| CE + logit KL | Variant `kl`, temperature 2 |
| CE + hidden-state MSE | Variant `hidden` |
| CE + projected isotropic residual-update matching | Variant `isotropic` (metric standardization disabled) |
| CE + FAD | Variant `fad` |
| CE + ambient update MSE | Reported numerical comparison retained in the manuscript reference table; distinct from the hidden-state objective. |

Metric-global/shrinkage, rank sweeps, replay and nested studies retain their manuscript definitions and result-family labels; the generic pipeline options are documented by its original CLI.

## Current terminology and analysis

See [TERMINOLOGY.md](TERMINOLOGY.md) for residual-update names and unchanged executable identifiers. The joint structural certificate in Section 4.1 / Appendix J and the conditional adapter optimum describe local analytical models. They are not additional training steps; the implementation retains the original functional allocation and CE + point-FAD procedure.
