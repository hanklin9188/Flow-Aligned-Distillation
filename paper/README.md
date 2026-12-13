# Current ICML-format manuscript

[Read icml_final2.pdf](icml_final2.pdf) · [Compilable LaTeX sources](ICML2027_FAD_sources.zip) · [Synthetic illustration reproduction](ICML2027_synthetic_recoverability.zip)

**Flow-Aligned Distillation: Geometry-Aware Computational Recovery under Structural Compression.** The PDF contains eight main-text pages and 35 complete pages. It is the author's supplied manuscript; this repository does not assert a review or acceptance outcome.

Figure1 preserves the author-drawn architecture. Figures2–4 show the existing primary objective, allocation and geometry results. Figure J.1 contains deterministic synthetic numerical illustrations of existing theory, with no model evaluation or historical experiment input. All empirical results, limitations and conclusions remain unchanged.

The source ZIP builds with `icml2027/scripts/build.ps1` using LaTeX/BibTeX/TikZ and shipped figures. The standalone synthetic ZIP provides CPU code, explicit matrices, exact-rational checks, numerical outputs and vector PDF. Current code and manuscript-reference excerpts are also in [supplementary_code/](../supplementary_code/).

SHA-256 identifiers are in [manifest.json](manifest.json). Images for GitHub/website reading are in [assets/icml2027/](../assets/icml2027/); their vector counterparts match the manuscript figures. No model weights or benchmark datasets are added by this publication.

The editorial revision improves the English prose and adds a consolidated configuration table (A.1) and notation/parameter index (A.7). The supervised-layer mask is explicit. Methods, original scientific code, underlying measurements, and figure assets are unchanged; see the [parameter guide](../supplementary_code/docs/PARAMETER_GUIDE.md).

[Archived likelihood records and rounding corrections](../supplementary_code/manuscript_reference/data/audit_records/README.md) document the two corrected NLL displays in Appendix E.
