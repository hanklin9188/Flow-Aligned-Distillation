# Reproduction guide

The commands below use the original executable interfaces. The documentation update did not execute these model workflows or change their settings. Use Linux with Bash and a CUDA-capable PyTorch installation.

## Environment and inputs

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
# For the manuscript's MMLU evaluation environment:
python -m pip install -r requirements-manuscript-evaluation.txt
```

Dependency ranges are in [DEPENDENCIES.md](DEPENDENCIES.md). See [REPRODUCTION_INPUTS.md](REPRODUCTION_INPUTS.md) for the model, tokenizer, teacher, data, atlas and policy inputs. Set portable paths for the original launchers:

```bash
export FAD_WORKSPACE_ROOT="$PWD/work"
export FAD_TEACHER_CKPT="$PWD/external/merged_teacher"
export FAD_CANONICAL_ROOT="$PWD/external/canonical"
export FAD_TRAIN_SPLIT="$PWD/external/commonsense/train.json"
export FAD_VAL_SPLIT="$PWD/external/commonsense/val.json"
export NUM_GPUS=4 PYTHON_BIN=python
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29501
export PROJECT_ROOT="$PWD/reproduction/fad"
python scripts/check_prerequisites.py
```

The preflight only checks paths. The selected training launcher reads seven-task evaluation data from `$FAD_WORKSPACE_ROOT/data/datasets` and teacher atlas/prior files from the canonical root. Keep original input hashes with each execution.

## Teacher geometry and allocation

The pipeline's `atlas` subcommand collects teacher FFN updates and fits the teacher basis, layer-coordinate scales and reliability. Its original options are exposed by:

```bash
python reproduction/fad/core/newthesis_pipeline_final_llama.py atlas --help
```

The runner's `atlas_args` array supplies the original launch interface, including projection rank 256. The legacy `velocity_pca` value selects residual-update PCA; see [TERMINOLOGY.md](TERMINOLOGY.md).

With atlas and split inputs prepared, use the original allocation launcher:

```bash
bash reproduction/fad/scripts/run_policy_prep.sh llama32_3b anonymous_review
```

It collects held-out functional replacement costs, applies admissible complete-link grouping, validates policies and selects a medoid strategy. The manuscript's primary K19 partition shares zero-based layers 16-18 and 19-26. Preserve the generated policy and strategy together.

## Recovery

The original selected entry point takes eight positional arguments:

```bash
bash reproduction/fad/scripts/run_latest_fad_train.sh \
  llama32_3b 20 19 44 fad velocity_pca \
  3b_b20_k19_s44_fad anonymous_review
```

This command performs training, export and integrated evaluation. It selects private rank 128, context cutoff 384, CE/FAD coefficients one, final-prediction-token point alignment and validation decision-CE checkpoint selection. The generic wrapper defaults are preserved; use this selected entry point for the documented primary recipe. Available variants are `fad`, `ce_only`, `kl`, `hidden` and `isotropic`. The complete six-objective numerical comparison is retained in `manuscript_reference/data/verified_results.json` and its table excerpt.

For the original static-budget suite or Slurm interface:

```bash
bash reproduction/fad/scripts/run_all_budgets.sh anonymous_review
mkdir -p logs
export FAD_SUITE_ID=anonymous_review
sbatch reproduction/fad/slurm/fad_budgets.sbatch
```

The all-budget suite selects K22/19/17/15 and seed 44. The configuration matrix is a separate preserved selection. Scheduler account/partition settings are site-specific.

## Evaluation

The selected launcher's integrated commonsense evaluator uses seven-task log-probability scoring and inherits its training seed. The manuscript uses evaluation seed 44; keep evaluation and training seeds as separate protocol fields. For the original standalone evaluation interface:

```bash
python reproduction/fad/core/newthesis_pipeline_final_llama.py eval --help
```

Use the selected student bundle with the required model/tokenizer and task inputs. The manuscript's MMLU protocol is lm_eval v0.4.12, 14,042 questions and 0/5 shots. Record task revisions, prompts, seeds, aggregation and the selected checkpoint alongside evaluation outputs. Preserve the distinction between primary objective results and the released static-budget family.

## Baselines and optional deployment

The original external wrappers are `reproduction/baselines/run_budget.sh`, with `flap`, `tyr` and `streamline` method arguments. Their upstream dependency revisions are documented in `DEPENDENCIES.md`. The optional adaptive-exit workflow uses `reproduction/fad/scripts/run_adaptive_exit_budget.sh`; deployment instructions are in `deployment/README.md`. These are separate framework/deployment studies.

## Read-only verification

```bash
python scripts/verify_manuscript_alignment.py
python scripts/verify_data.py
python scripts/summarize_manuscript.py
python scripts/verify_package.py
```

These inspect source, hashes and existing artifacts without importing model libraries or running a model. The original execution files, settings, seed forwarding and numerical artifacts are unchanged.
