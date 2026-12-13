# Flow-Aligned Distillation: anonymous supplementary code

Supplement to **Flow-Aligned Distillation: Geometry-Aware Computational Recovery under Structural Compression**, prepared for anonymous ICML 2027 review against the latest supplied manuscript.

This package retains the supplied research implementation, all original experimental configurations, archived numerical artifacts, and figures. The research code and configurations are unchanged. PDF metadata and identifying documentation were sanitized in a separate copy. No training, inference benchmark, or new model experiment was run to prepare it.

**Archive use:** run the read-only checks below to verify integrity, source correspondence and arithmetic on archived results. To execute the original research pipeline, follow [the reproduction guide](docs/REPRODUCE.md) and [its input requirements](docs/REPRODUCTION_INPUTS.md). Primary objective, static-budget and deployment results are documented as separate families.

## Reviewer quick start (no model execution)

From the extracted `supplementary_code/` directory, using Python 3.10 or newer:

```bash
python scripts/verify_package.py
python scripts/verify_manuscript_alignment.py
python scripts/verify_data.py
python scripts/summarize_manuscript.py
```

These commands verify file hashes, parse Python/JSON/configuration files, recompute archived result relationships, and summarize already reported manuscript values. They do not import model libraries or execute any research pipeline. Optional PDF inspection needs `pypdf`; the delivered archive was also checked at the PDF object and rendered-pixel levels during packaging.

## Package organization

| Location | Contents / provenance |
|---|---|
| `reproduction/fad/core/` | Original structural compression, teacher geometry, FAD recovery, export, evaluation and diagnostic implementation |
| `reproduction/fad/scripts/`, `slurm/`, `config/` | Original launch commands, scheduler script, budget/seed matrix |
| `reproduction/baselines/` | Original objective/external baseline wrappers and shared evaluation |
| `data/raw/`, `data/processed/` | Byte-identical selected archived artifacts and processed tables; `raw` is the inherited directory name |
| `assets/` | Original figures; PDF document metadata stripped, visual content preserved |
| `manuscript_reference/` | Current method/protocol excerpts, preexisting manuscript table transcriptions and source figures, explicitly distinguished from execution records |
| `deployment/` | Optional original adaptive-exit deployment/demo snapshot; supplementary historical scope |
| `docs/` | Documentation reconstructed during packaging |
| `provenance/` | Per-file category/checksum manifest, source-file dispositions, static alignment and packaging audit |

The original files remain in compatible paths to preserve their imports and interfaces. [CODE_MAP.md](docs/CODE_MAP.md) organizes entry points by structural compression, teacher geometry, recovery objectives and evaluation. Original internal names such as `CORE`, `point_core` and `newthesis` are retained.

## Main experimental protocol

The current manuscript's primary study uses Llama-3.2-3B (28 layers), 19 shared FFN banks, private adapter rank 128/alpha 128 and projection rank 256. CE and FAD coefficients are both one. Teacher geometry is frozen; FAD averages coordinates and examples and normalizes teacher-reliability weights over supervised layers. Recovery uses final-prediction-token FFN updates. Shared FFN banks, private factors and layer scalars are optimized; other student weights are frozen.

The reported training protocol is commonsense_170k with 161,899/8,521 train/validation records, training seeds 42/43/44, 7,500 AdamW steps, 4 GPUs, per-device batch 8, accumulation 1, cutoff 384, bank LR 3e-5, adapter/scalar LR 8e-5, 750 warmup steps, cosine minimum ratio 0.01 and weight decay 0.01. Checkpoints minimize validation decision-CE checked every 500 steps (up to 2,048 records, training-seed sampling), excluding step zero. These settings are documented by the manuscript and the primary training entry point.

Commonsense is the unweighted macro over PIQA, Social-IQA, WinoGrande, ARC-Challenge, ARC-Easy, HellaSwag and OpenBookQA. The manuscript MMLU protocol is lm_eval v0.4.12, all 14,042 questions, 0/5 shots and evaluation seed 44. The original integrated launcher uses its training seed for evaluation; consult [the alignment audit](docs/MANUSCRIPT_ALIGNMENT.md) before treating it as the exact main-table command.

| Primary objective (three training seeds) | Commonsense (%) | MMLU 0-shot (%) | MMLU 5-shot (%) |
|---|---:|---:|---:|
| CE only | 85.10 +/- 0.57 | 33.37 +/- 5.34 | 34.08 +/- 4.47 |
| Logit KL | 84.91 +/- 0.08 | 39.88 +/- 1.12 | 43.38 +/- 0.47 |
| Hidden-state MSE | 85.06 +/- 0.07 | 44.26 +/- 2.21 | 45.71 +/- 2.31 |
| Ambient update MSE | 85.17 +/- 0.39 | 40.99 +/- 1.47 | 43.50 +/- 1.42 |
| Projected isotropic residual-update matching | 84.96 +/- 0.06 | 45.02 +/- 0.72 | 48.60 +/- 1.12 |
| FAD | 84.84 +/- 0.42 | 47.55 +/- 3.84 | 52.09 +/- 1.96 |

Values above are retained **manuscript transcriptions**, not results regenerated by this package. Standard deviations are sample SD over three training seeds. The primary FAD seed rows can be arithmetically checked; the other objective rows retain their reported summary precision. A separate released K19 artifact reports 85.66% commonsense; it must not replace the primary 84.84% mean or the 85.30% primary seed-44 value.

See [SCIENTIFIC_SCOPE.md](docs/SCIENTIFIC_SCOPE.md) for the distinction between local FFN recovery, downstream task recovery and full-sequence language modeling. Detailed likelihood/replay/KL evidence remains in Appendix E; the concise main-text disclosure is in Limitations.

## Current-manuscript alignment

The reference excerpts and display terminology were synchronized with the revised paper on 2026-12-12. See [the source correspondence audit](docs/MANUSCRIPT_ALIGNMENT.md), [unchanged identifier mapping](docs/TERMINOLOGY.md), and the rewritten Appendix A.6 in `manuscript_reference/appendix/a_implementation.tex`. The supplementary archive contains original procedures and selected artifacts; the reproduction guide lists the original entry points and required inputs.

Run `python scripts/verify_manuscript_alignment.py` to verify the primary recipe markers, current reference-text hashes, and preservation of every original executable/configuration/result artifact. No original training, evaluation, export, deployment, shell or configuration file was changed. No new model run was performed.

## Reproducing results

1. Read [REPRODUCE.md](docs/REPRODUCE.md) for environment setup, required external assets, executable original entry points, geometry preparation, training and evaluation commands.
2. Read [DEPENDENCIES.md](docs/DEPENDENCIES.md) for the original dependency ranges, recorded baseline revisions and the limits of environment provenance.
3. Use [MANUSCRIPT_ALIGNMENT.md](docs/MANUSCRIPT_ALIGNMENT.md) to distinguish selected settings from generic defaults and the original execution interfaces.
4. Use [RESULTS_AND_PROVENANCE.md](docs/RESULTS_AND_PROVENANCE.md) to locate each main result family and understand what can be recomputed.

All command examples reconstructed during packaging are labelled as such. The original `.sh`, `.sbatch`, `.csv` and `.tsv` files are separately retained; availability of a launcher or matrix row does not prove a historical execution.

## Anonymity, integrity and licensing

The author citation file, public portfolio site, project badges, repository identity, Git metadata/history and older manuscript text are excluded. The original copyright reservation is retained with an anonymous rights-holder label. Third-party attribution is preserved in [THIRD_PARTY.md](THIRD_PARTY.md); [NOTICE.md](NOTICE.md) describes rights. No new permissive license is asserted.

See [ANONYMITY_AND_INTEGRITY.md](docs/ANONYMITY_AND_INTEGRITY.md) for the audit scope, and `provenance/FILE_MANIFEST.json` for every file's origin, size and SHA-256. No conference-policy compliance or bit-for-bit experimental reproduction is inferred from packaging checks.

## Editable publication figures

See [the figure design guide](docs/FIGURE_DESIGN.md) and [standalone plotting subtree](visualization/README.md). The renderer changes presentation only and does not run models. Original research code, configurations, numerical results and assets remain unchanged.

The limited [synthetic theory illustration](visualization/SYNTHETIC_RECOVERABILITY.md) accompanies Figure J.1. It illustrates existing results only; empirical data and original execution logic are unchanged.

The current [parameter and notation guide](docs/PARAMETER_GUIDE.md) maps Appendix A.1/A.7 to the unchanged implementation, including the supervised-layer mask.

Run python scripts/verify_record_reconciliation.py to check [archived numerical records and Appendix E rounding](manuscript_reference/data/audit_records/README.md).
