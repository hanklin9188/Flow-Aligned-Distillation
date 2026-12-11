# Scientific scope of computational recovery

FAD studies geometry-aware, budget-constrained computational recovery under structural compression. Structural allocation sets the mismatch, teacher-induced residual geometry defines local distortion, and input accessibility plus adapter rank limit conditional correction.

Three outcomes are distinguished. Local recovery concerns projected FFN residual updates under the stated analytical conditions. Downstream recovery is assessed by the reported commonsense and MMLU task scores. Full-sequence autoregressive language modeling is assessed separately by sequence-wide next-token likelihood.

Decision-token CE and final-valid-token projected residual alignment do not directly supervise likelihood at every sequence position. The manuscript's Limitations section explicitly reports substantial likelihood degradation and refers to Appendix E. Detailed C4/WikiText-2 likelihood tables, replay and auxiliary-KL results remain together in `manuscript_reference/appendix/e_scope.tex`, including unfavorable outcomes.

Replay is preliminary single-run evidence of a likelihood--task trade-off. Its improvement does not restore teacher likelihood, and the existing interventions do not establish a general remedy or causal explanation. Cross-distribution PCA statistics in Appendix C are geometry diagnostics, distinct from the likelihood experiments in Appendix E.

This revision changes presentation only. All original empirical values, tables, formal display equations, research code, launchers and configurations are unchanged. No training, inference, calibration or benchmark was run.
