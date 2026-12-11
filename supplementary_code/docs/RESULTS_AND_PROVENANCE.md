# Results, experiment families and evidence provenance

This guide was reconstructed during packaging. Every original numerical file is preserved byte for byte. The supplied repository already curated its `data/raw` directory: that directory name does not establish a complete original raw execution archive.

| Family / manuscript location | Archived evidence and interpretation |
|---|---|
| Primary K19 six-objective comparison | `manuscript_reference/data/verified_results.json` (`objectives`, `fad_seeds`); summary transcriptions and primary FAD seed rows |
| Fixed-K structural allocation | `assignment` table and original figures; same K19 budget |
| Geometry and diagnostics | `basis`, `metric`, `energy`, `transport`; teacher-scale and diagnostic source figures |
| D.1 stress / D.2 nested | Separate `stress` table and fixed-geometry nested graphical extraction; graphical values retain plot precision |
| Generic C4/replay | `generic`, `replay`, original tables and Appendix E; original reported values preserved |
| External framework comparison | `external`, `external_mmlu`, processed CSVs and selected raw summaries |
| Released static FAD | `data/raw/fad_static/{15,20,25,30}pct/` and processed static-budget tables; distinct from primary objective means |
| Auxiliary adaptive exit/runtime | Controller JSON and selected runtime/paired summaries; separate deployment family |
| Optional demonstration | Original web-demo examples and runtime snapshot; interface examples |

## Recomputable checks (no experiments)

`python scripts/verify_data.py` retains the original numeric check functions: seven-task static macro means, adaptive-exit result/histogram relationships, runtime aggregate versus task-geometric summaries, and paired-question accounting. The obsolete portfolio-website link check was removed from its main sequence, the personal scanner marker anonymized, and its success message generalized. The numeric check functions are AST-identical to the source.

`python scripts/summarize_manuscript.py` recomputes the primary FAD means and sample SD from already transcribed seed rows, checks their agreement with the transcribed summary, and prints all six objective rows. It computes arithmetic on the supplied rows and retains the reported objective summaries.

Original released static commonsense scores are 85.38/85.66/85.03/83.20% for nominal 15/20/25/30% budgets. The primary three-seed FAD mean is 84.84%, and the primary seed-44 row is 85.30%. They remain separate. The archived 25% runtime has 1.465x aggregate throughput ratio and 1.388x task-geometric speedup versus its merged teacher; these are different summaries.

## Known discrepancies retained without invention

- The original source table's FAD C4 NLL 14.011 and PPL 1,215,258 are incompatible at their stated rounding precision. The latest manuscript omits that PPL; the original transcription is retained unchanged. It is not “fixed” by generating a replacement measurement.
- Nominal compression percentages are historical labels. With reference D=3072, FFN width 8192, tied embedding/readout and all rank-128 factors/scalars, K19 has a derived 2,555,292,700 unique parameters (20.4640% reduction), not a checkpoint-certified count. The underlying reference config is not the experiment checkpoint.
- The primary objective, seed-44 components, stress, nested, external and released-deployment families are not pooled. Historical external comparisons do not isolate the FAD auxiliary objective.
- `source://local-results/` entries are original logical provenance references; absent source targets have not been manufactured.
- Prior source-table text and legacy figures can contain historical wording, budgets or counts. The latest reference excerpts and alignment audit explain the current interpretation; source artifacts were not silently edited.

See the per-file origin categories in `provenance/FILE_MANIFEST.json` and the current manuscript's Appendix A.6 excerpt for implementation and archive verification.
