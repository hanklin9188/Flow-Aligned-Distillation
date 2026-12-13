<div align="center">

# Flow-Aligned Distillation

### Geometry-Aware Computational Recovery under Structural Compression

[Read the paper](paper/icml_final2.pdf) · [Download PDF](https://github.com/hanklin9188/Flow-Aligned-Distillation/raw/refs/heads/main/paper/icml_final2.pdf) · [LaTeX ZIP](paper/ICML2027_FAD_sources.zip) · [繁體中文](README_zh-TW.md) · [Method](docs/METHOD.md) · [Results](docs/RESULTS.md) · [Reproduce](REPRODUCIBILITY.md)

[![Verify research artifact](https://github.com/hanklin9188/Flow-Aligned-Distillation/actions/workflows/verify.yml/badge.svg)](https://github.com/hanklin9188/Flow-Aligned-Distillation/actions/workflows/verify.yml)

</div>

**Which teacher computations can a structurally compressed model recover within its remaining capacity?** FAD studies this budget-constrained question by connecting shared FFN allocation, teacher-induced residual geometry, and layer-private low-rank correction. The contribution concerns local FFN computational recoverability and measured downstream task recovery.

The [current ICML-format manuscript](paper/icml_final2.pdf) contains eight main-text pages and 35 pages in total. [LaTeX sources](paper/ICML2027_FAD_sources.zip), [supplementary code](supplementary_code.zip), and a [standalone synthetic-theory reproduction package](paper/ICML2027_synthetic_recoverability.zip) accompany the PDF. File hashes are recorded in [paper/manifest.json](paper/manifest.json). Primary numerical settings are consolidated in Appendix A.1; Appendix A.7 explains the notation and parameter roles. See the [parameter guide](supplementary_code/docs/PARAMETER_GUIDE.md).

At K = 19, all 28 layers have private adapters. Only the 11 layers in the two shared groups receive direct FAD supervision. Code indices 16–18 and 19–26 correspond to layers 17–19 and 20–27 in the equations. Applying the same selection rule to the four nested partitions changes the supervised set, so the loss curve does not test the fixed-mask theorem. See Appendices D.2 and K.3.

## One recovery problem, three connected stages

[![Figure 1: author-drawn teacher/student architecture with the three-stage FAD pipeline](assets/icml2027/figure1.png)](assets/icml2027/figure1.pdf)

*Figure 1 combines the author's Teacher–Student illustration with the manuscript pipeline. Red/blue paths are schematic update codes, not measured trajectories.*

1. **Structural allocation.** Functional replacement costs and restricted complete-link grouping allocate 28 logical layers to 19 stored FFN banks. The main configuration shares layers 16–18 and 19–26 (zero-based); 17 other layers retain private banks.
2. **Teacher geometry.** Residual-update PCA defines frozen teacher coordinates. Layer-conditioned teacher scales and fixed normalized reliability weights define which projected discrepancies receive more emphasis.
3. **Computational recovery.** Optimize shared banks, rank-128 private adapters and trainable FFN output scalars with decision-token CE plus final-valid-token FAD supervision. The projection rank is 256; the two ranks have different roles.

Allocation creates a mismatch; geometry defines its distortion; student inputs and private rank constrain its correction. [Method details](docs/METHOD.md) connect these choices to the existing implementation. FAD retains its name, but does not learn a continuous-time velocity field, solve an ODE, or perform generative Flow Matching.

## Central evidence: similar in-domain scores, different cross-task recovery

[![Figure 2: all six recovery objectives, exact means and sample SDs, and the commonsense/MMLU contrast](assets/icml2027/objectives.png)](assets/icml2027/objectives.pdf)

At the same Llama-3.2-3B allocation with **K=19**, all six objectives' commonsense means lie within **0.33 percentage points**, while MMLU five-shot means span **18.01 points**. FAD's mean MMLU accuracy is **47.55 ± 3.84% / 52.09 ± 1.96%** (zero/five shot), versus projected isotropic matching's **45.02 ± 0.72% / 48.60 ± 1.12%**: gains of **2.53 / 3.49 points** over the strongest tested alternative by overall mean.

Intervals are sample SDs over three training seeds, not confidence intervals. FAD's commonsense mean, 84.84%, is not the highest. These comparisons concern the tested hyperparameters; three seeds do not establish statistical significance or universal capability preservation. [Full numerical table and evidence scope](docs/RESULTS.md).

## Allocation and geometry each change recovery

[![Figure 3: functional replacement-cost heatmap, actual 3/8-layer sharing groups, and fixed-budget policy results](assets/icml2027/structural.png)](assets/icml2027/structural.pdf)

**Allocation at fixed budget.** With K=19 and recovery fixed, restricted-late sharing reaches **85.30%** commonsense accuracy in the single-run control, versus **82.52%** for random allocation and **65.74%** for adjacent grouping. This supports the relevance of assignment; it does not establish global optimality of the replacement algorithm or measure a theoretical lower bound.

[![Figure 4: single-run categorical projection-basis and precision interventions](assets/icml2027/geometry.png)](assets/icml2027/geometry.pdf)

**Teacher-induced geometry.** The seed-44 basis/precision interventions support residual-update PCA and layer-conditioned scaling among the tested configurations. Their **51.97% / 54.10%** MMLU values are single-run results, distinct from the three-seed means above. Segments compare shots within each setting; they do not interpolate unordered categories.

## Theory: what can and cannot be repaired?

For fixed student inputs, scaled bank outputs and teacher geometry, write

$$Y=\Sigma^{-1/2}B^\top(T-F_g),\qquad P_X=X^\dagger X.$$

The existing conditional-capacity theorem gives the attainable, unnormalized distortion

$$D_\rho^\star=\underbrace{\|Y(I-P_X)\|_F^2}_{\text{input-inaccessible error}}+\underbrace{\sum_{j>\rho}s_j^2(YP_X)}_{\text{rank-limited error}}.$$

Increasing private rank reduces the accessible spectral tail, while a fixed-input accessibility error can remain. The joint common-input certificate additionally captures simultaneous sharing-group constraints that independent pair fits can miss. These are conditional local statements; actual layer inputs and geometry matter, and group size alone does not guarantee a positive checkpoint bound.

[![Figure J.1: explicitly synthetic pairwise/joint fits, potential dimensional deficits and accessibility/spectral decomposition](assets/icml2027/synthetic_recoverability.png)](assets/icml2027/synthetic_recoverability.pdf)

**Synthetic illustration only.** Appendix J.3's small sharp examples have exact pairwise fits and attained joint optima 1 and 6. At r=256 and private rank 128, the actual group sizes permit dimensional deficits 128 and 768 under the stated common-input/common-basis assumptions; these are dimensions, not measured LLM losses. A separate deterministic example shows spectral saturation with an accessibility floor of 5. Independent exact-rational checks verify the constructions. [CPU code, exact outputs and vector figure](paper/ICML2027_synthetic_recoverability.zip).

## Scientific scope

Local projected FFN recovery, downstream task accuracy and full-sequence autoregressive likelihood are different outcomes. Task-oriented recovery does not guarantee language-modeling preservation; substantial likelihood degradation is observed. The complete C4/WikiText-2, replay and auxiliary-KL results, including unfavorable outcomes, remain in Appendix E. Replay is preliminary trade-off evidence. Stronger compression also removes FAD's primary MMLU advantage in some tested settings. Fewer stored parameters alone do not establish inference acceleration. See [the paper](paper/icml_final2.pdf) and [limitations](LIMITATIONS.md).

## Code and reproducibility

The [supplementary archive](supplementary_code.zip) ([SHA-256](supplementary_code.zip.sha256)) includes the current manuscript excerpts, editable experimental/synthetic figure code, 53 implementation correspondences and checks for 149 preserved original execution/configuration/result/asset files. Original research code, launchers, configurations and numerical artifacts retain their logic and values.

```bash
cd supplementary_code
python scripts/verify_manuscript_alignment.py
python scripts/verify_package.py
python scripts/verify_data.py
python scripts/summarize_manuscript.py
```

These are integrity/arithmetic checks and run no models. For the synthetic figure, use the [standalone package](paper/ICML2027_synthetic_recoverability.zip) and its independent verifier. Full model reproduction requires separately obtained licensed weights and data; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

| Location | Purpose |
|---|---|
| [paper/](paper/) | Current PDF, compilable sources, synthetic reproduction and checksums |
| [supplementary_code/](supplementary_code/) | Manuscript-aligned code package and editable visualizations |
| [reproduction/fad/](reproduction/fad/) | Original research pipeline and launchers |
| [docs/RESULTS.md](docs/RESULTS.md) | Current paper's numerical evidence and experiment-family distinctions |
| [docs/ARCHIVED_RESULTS.md](docs/ARCHIVED_RESULTS.md) | Preserved earlier static-budget/runtime/deployment tables |
| [deployment/](deployment/) | Separate optional adaptive-exit module and weight-free demo |

The archived static-budget 85.66% checkpoint, primary seed-44 85.30% result and primary three-seed 84.84% mean belong to different records. Deployment speedups are retained in their own documentation and are not evidence for the paper's local recoverability theorems.

Original material and third-party assets retain the terms in [NOTICE.md](NOTICE.md) and [THIRD_PARTY.md](THIRD_PARTY.md). [Citation metadata](CITATION.cff).
