# Current manuscript reference material

These anonymous excerpts accompany *Flow-Aligned Distillation: Geometry-Aware Computational Recovery under Structural Compression*. They were synchronized with the revised manuscript on 2026-12-12 and are reference text, not a standalone compilable paper.

- `sections/` includes the current abstract, introduction, method, experiments, theory, and limitations/conclusion excerpts. `appendix/` contains the current implementation details and selected supporting appendices, including the joint structural proof. File hashes are recorded in `provenance/MANUSCRIPT_ALIGNMENT_REVIEW.json`.
- `data/verified_results.json`, `objectives_table.tex`, and `transport_table.tex` use the current display terminology. Every numerical value is unchanged. The schema key `ambient_velocity` is retained.
- `data/terminology_correspondence.json` connects residual-update terminology to legacy identifiers, including `velocity_pca`, without changing executable names.
- `data/source_tables.json` remains an unchanged historical table transcription, including original labels, source lines, and claims subsequently scoped in the manuscript. `arithmetic_audit.json` and `nested_vector_extraction.json` are preexisting arithmetic and graphical extraction records.
- `data/experiment_provenance.csv` retains the original experiment-family map. Its `not supplied` seed cells describe transcription availability, not the absence of author-confirmed training seeds.
- `figures_original/` contains preserved historical source figures. Their old display wording is historical; their document metadata was removed during the original anonymous assembly without changing the page content. The current manuscript uses residual-update terminology. No archived figure is a new model result.

The joint structural and conditional adapter theorems analyze explicitly stated local models. They are not additional optimization steps or new experiments in the research code. In particular, the implementation does not claim to minimize the joint certificate or to find a globally optimal geometry-aware allocation.

See `docs/MANUSCRIPT_ALIGNMENT.md`, `docs/TERMINOLOGY.md`, and `docs/RESULTS_AND_PROVENANCE.md`. The accompanying read-only checks verify source correspondence and archived arithmetic.

The likelihood scope revision retains all experimental tables and values. C4/WikiText-2 likelihood, replay and auxiliary-KL results are consolidated in Appendix E; the main Limitations section supplies one concise disclosure. See `docs/SCIENTIFIC_SCOPE.md`.
