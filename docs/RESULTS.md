# Results in the current manuscript

[Read the complete PDF](../paper/icml_final2.pdf). All numbers below are existing manuscript results; no new model experiment accompanies this release.

## Primary objective study: fixed K=19

Three training seeds; values are accuracy percentages, mean plus/minus sample SD. All six objectives share the tested architecture, initialization procedure, data and optimization settings.

| Objective | Commonsense | MMLU 0-shot | MMLU 5-shot |
|---|---:|---:|---:|
| CE only | 85.10 ± 0.57 | 33.37 ± 5.34 | 34.08 ± 4.47 |
| Logit KL | 84.91 ± 0.08 | 39.88 ± 1.12 | 43.38 ± 0.47 |
| Hidden-state MSE | 85.06 ± 0.07 | 44.26 ± 2.21 | 45.71 ± 2.31 |
| Ambient Update MSE | 85.17 ± 0.39 | 40.99 ± 1.47 | 43.50 ± 1.42 |
| Projected isotropic | 84.96 ± 0.06 | 45.02 ± 0.72 | 48.60 ± 1.12 |
| FAD | 84.84 ± 0.42 | 47.55 ± 3.84 | 52.09 ± 1.96 |

[![Primary mean/SD comparison](../assets/icml2027/objectives.png)](../assets/icml2027/objectives.pdf)

Commonsense means span 0.33 points and five-shot MMLU means 18.01 points. FAD improves MMLU over projected isotropic matching by 2.53/3.49 points, but does not have the highest commonsense mean. These are descriptive comparisons of three seeds, not significance claims.

## Single-run allocation and geometry controls

[![Fixed-budget assignment](../assets/icml2027/structural.png)](../assets/icml2027/structural.pdf)

| Sharing policy at K=19 | Commonsense (%) |
|---|---:|
| Restricted-late | 85.30 |
| Random | 82.52 |
| Unrestricted CL | 80.36 |
| Same-regime CL | 80.32 |
| Adjacent | 65.74 |

[![Basis and precision interventions](../assets/icml2027/geometry.png)](../assets/icml2027/geometry.pdf)

Seed 44 basis/precision ablations are single runs. Residual-update PCA plus layer-conditioned scales yields 51.97/54.10% MMLU, distinct from the primary three-seed means 47.55/52.09%. These ablations do not measure input accessibility, singular tails, bank-ordering reversal or the joint certificate.

## Boundaries remain part of the evidence

- At K=17, FAD MMLU-5 is 31.95%, below logit KL 39.02%; at K=15, the corresponding values are 28.44% and 31.49%. These stress-test checkpoints are distinct from the fixed-geometry nested study and the external-framework comparison.
- Appendix E retains every original C4/WikiText-2, replay and auxiliary-KL result, including unfavorable results. Substantial likelihood degradation remains explicitly disclosed; preliminary replay trade-offs do not establish complete recovery.
- Raw state and ambient update discrepancies can favor hidden-state MSE even where teacher-standardized diagnostics favor FAD. The paper does not assert universal fidelity ordering.

## Keep experiment families distinct

| Record | Role |
|---|---|
| FAD 84.84 ± 0.42% commonsense | Current primary three-seed objective mean |
| FAD 85.30% commonsense | Current primary seed 44 anchor and allocation/geometry controls |
| FAD 85.66% commonsense | Separately archived static-budget checkpoint family |
| Adaptive-exit/runtime results | Separate optional deployment study |
| Figure J.1 | Deterministic synthetic matrices, not an LLM experiment |

The full external 3B/8B comparisons, domain breakdowns, diagnostics, nested partitions and likelihood results remain in the [paper](../paper/icml_final2.pdf). The unchanged current result transcriptions are in [verified_results.json](../supplementary_code/manuscript_reference/data/verified_results.json); their source-table and graphical precision distinctions are retained. [Archived portfolio tables](ARCHIVED_RESULTS.md) remain available with their original values and protocol notes.
