# Manuscript and supplementary-code correspondence

Static review on 2026-12-12. The primary settings are author-confirmed and agree with the selected implementation entry point. Every original research executable, launcher, configuration and numerical artifact is preserved byte for byte. Reference excerpts and documentation were synchronized; no algorithm, default, seed forwarding or numerical result was changed.

## Primary recipe and source evidence

| Setting | Value / implementation | Source evidence |
|---|---|---|
| Adapter rank | `128` | `reproduction/fad/scripts/run_latest_fad_train.sh:221` |
| Trainable scalar initialized to one | `True` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1477` |
| Output factor initialized to zero | `True` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1496` |
| Projection rank | `256` | `reproduction/fad/scripts/run_try_to_recovery_final_llama.sh:103` |
| CE coefficient | `1` | `reproduction/fad/scripts/run_latest_fad_train.sh:230` |
| FAD coefficient | `1` | `reproduction/fad/scripts/run_latest_fad_train.sh:98` |
| Population variance | `False` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:3629` |
| Metric epsilon | `1e-05` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:9614` |
| Coordinate mean | `True` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:6389` |
| Reliability normalization | `True` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:6469` |
| Final prediction token | `last_pred` | `reproduction/fad/scripts/run_latest_fad_train.sh:237` |
| Bank LR | `3e-05` | `reproduction/fad/scripts/run_latest_fad_train.sh:244` |
| Adapter LR | `8e-05` | `reproduction/fad/scripts/run_latest_fad_train.sh:245` |
| Training steps | `7500` | `reproduction/fad/scripts/run_latest_fad_train.sh:242` |
| Warmup | `750` | `reproduction/fad/scripts/run_latest_fad_train.sh:247` |
| Validation interval | `500` | `reproduction/fad/scripts/run_latest_fad_train.sh:252` |
| Checkpoint selection | `decision_ce` | `reproduction/fad/scripts/run_latest_fad_train.sh:256` |
| Exclude step-zero candidate | `True` | `reproduction/fad/scripts/run_latest_fad_train.sh:257` |
| Evaluation normalization | `none` | `reproduction/fad/scripts/run_latest_fad_train.sh:266` |
| Scaled bank plus parallel adapter | `s*F(x)+UVx` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1557` |
| Bank scaling | `trainable layer scalar` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1555` |
| LoRA multiplier | `alpha/rank` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1492` |
| Default alpha equals chosen private rank | `128` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:9711` |
| Coordinate-variance stabilization | `clip then add epsilon` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:3536` |
| Reliability lower and upper limits | `[0.1, 1.0]` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1266` |
| Batch reduction | `mean` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:6393` |
| Metric diagonal interpretation | `covariance` | `reproduction/fad/scripts/run_try_to_recovery_final_llama.sh:166` |
| Metric trace normalization | `False` | `reproduction/fad/scripts/run_try_to_recovery_final_llama.sh:164` |
| Metric inverse standard deviation | `sqrt precision` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:4187` |
| No last-pred token importance weighting | `none` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:4120` |
| Per-device 3B batch | `8` | `reproduction/fad/scripts/run_latest_fad_train.sh:38` |
| Default GPU count | `4` | `reproduction/fad/scripts/run_latest_fad_train.sh:18` |
| Gradient accumulation | `1` | `reproduction/fad/scripts/run_try_to_recovery_final_llama.sh:141` |
| Context cutoff | `384` | `reproduction/fad/scripts/run_latest_fad_train.sh:220` |
| Decision prompt | `decision_aligned` | `reproduction/fad/scripts/run_latest_fad_train.sh:226` |
| Decision loss | `decision` | `reproduction/fad/scripts/run_latest_fad_train.sh:227` |
| FAD token count | `1` | `reproduction/fad/scripts/run_latest_fad_train.sh:238` |
| Logit-KL alternative temperature | `2.0` | `reproduction/fad/scripts/run_latest_fad_train.sh:232` |
| Optimizer | `AdamW` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:5571` |
| Cosine learning rate schedule | `warmup_cosine` | `reproduction/fad/scripts/run_latest_fad_train.sh:246` |
| Minimum learning rate ratio | `0.01` | `reproduction/fad/scripts/run_latest_fad_train.sh:249` |
| Weight decay | `0.01` | `reproduction/fad/scripts/run_latest_fad_train.sh:250` |
| Validation maximum records | `2048` | `reproduction/fad/scripts/run_latest_fad_train.sh:253` |
| Validation seed follows training seed | `training seed` | `reproduction/fad/scripts/run_latest_fad_train.sh:255` |
| Checkpoint minimum improvement | `1e-06` | `reproduction/fad/scripts/run_latest_fad_train.sh:258` |
| Checkpoint comparison | `lower decision CE` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:5958` |
| Legacy residual-update PCA source | `velocity_pca` | `reproduction/fad/scripts/run_try_to_recovery_final_llama.sh:104` |
| Legacy teacher-update PCA alias | `teacher_velocity_pca` | `reproduction/fad/core/newthesis_pipeline_final_llama.py:1034` |
| Directional structural score | `delta NLL plus weighted KL` | `reproduction/fad/core/ffn_functional_redundancy_ddp.py:565` |
| Functional complete-link score | `negative symmetric cost` | `reproduction/fad/core/analyze_ffn_grouping_views.py:1042` |
| Group linkage | `complete_link` | `reproduction/fad/core/analyze_ffn_grouping_views.py:1210` |
| Training launcher records a contract | `run_contract.json` | `reproduction/fad/scripts/run_latest_fad_train.sh:150` |
| Training launcher records input hashes | `input_hashes.sha256` | `reproduction/fad/scripts/run_latest_fad_train.sh:147` |

The selected launcher is the primary recipe under its documented environment/defaults; arbitrary environment overrides and generic CLI defaults are not asserted to be the paper recipe. Scalar parameters are collected with the private-adapter optimizer group; the rest of the student remains frozen. Teacher precision is diagonal standardization in a group basis, not full covariance whitening.

## Implementation correspondences

### Selected entry point

The original primary launcher selects rank 128, cutoff 384 and decision_ce over the preserved generic defaults.

### Evaluation seed

Integrated commonsense evaluation inherits SEED. The paper specifies evaluation seed 44 separately from training seeds 42, 43 and 44.

### Structural allocation

Functional allocation and policy/medoid selection are original offline stages; g and teacher geometry groups c remain distinct.

### Objective interfaces

The selected launcher variants are fad, ce_only, kl, hidden and isotropic. The manuscript reference retains the full six-objective numerical table.

### Result families

Released K19 85.66, primary seed-44 85.30 and primary three-seed mean 84.84 retain separate family labels.

### Terminology and theory

Residual-update language maps to unchanged legacy identifiers. The conditional theorems are analysis, not new execution steps.

## Read-only verification

Run `python scripts/verify_manuscript_alignment.py`, `python scripts/verify_data.py`, `python scripts/summarize_manuscript.py`, and `python scripts/verify_package.py`. These inspect source, hashes, syntax, archive structure and existing numerical artifacts without loading a model.

`provenance/EXECUTION_PRESERVATION.json` records the pre-revision hashes of every original execution file and retained numerical artifact. `IMPLEMENTATION_ALIGNMENT.json` records source markers and line locations. `MANUSCRIPT_ALIGNMENT_REVIEW.json` records current reference-text hashes. Original code, launchers, configuration values, seed forwarding and numerical results are preserved byte for byte.

See [reproduction inputs](REPRODUCTION_INPUTS.md), [terminology](TERMINOLOGY.md), and [result families](RESULTS_AND_PROVENANCE.md).

## Editorial parameter clarification

The manuscript now gives a numerical configuration summary in A.1 and a notation index in A.7. The `all_shared_layers` mask selects the eleven primary zero-based layers 16-26. See [PARAMETER_GUIDE.md](PARAMETER_GUIDE.md). No executable or configuration has changed.
