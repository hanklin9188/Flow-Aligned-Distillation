# Reproduction inputs and workflow

Use the original implementation and launchers with the input assets required by their interfaces:

| Stage | Inputs | Original entry point |
|---|---|---|
| Environment | Linux/Bash, CUDA-capable PyTorch, supplied dependency ranges, licensed model access | `requirements-reproduction.txt`; `docs/DEPENDENCIES.md` |
| Teacher/data | Base model, merged task-tuned teacher and tokenizer, commonsense train/validation and evaluation data | Environment variables in `docs/REPRODUCE.md`; original data loaders |
| Geometry | Calibration examples, group choices and projection/metric settings | Pipeline `atlas` subcommand |
| Allocation | Teacher atlas, split/calibration inputs and target bank budget | `reproduction/fad/scripts/run_policy_prep.sh` |
| Recovery | Selected policy/strategy, teacher atlas, model/data paths, budget, seed and objective | `reproduction/fad/scripts/run_latest_fad_train.sh` |
| Evaluation | Selected student bundle, teacher/tokenizer and task inputs, evaluation protocol | Pipeline `eval` subcommand; manuscript task protocol |
| Records | Commands, input/model/task versions, atlas/policy, run contract, input hashes, validation/checkpoint metadata and evaluation outputs | Preserve generated records alongside each reproduction |

Keep new outputs in a separate experiment workspace. The selected launcher's provenance outputs include `run_contract.json` and `input_hashes.sha256`; the core records validation and checkpoint metadata. Archived result families retain their original identity and values.
