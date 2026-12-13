# Existing numerical records and display corrections

These files copy already-existing archived numerical summaries byte for byte. `record_manifest.json` records their SHA-256 hashes and original Git blob identifiers. They are not new experiments, new samples, model reruns, or checkpoint reconstructions.

The 18 rows of `all_seed_results.csv` reproduce all 36 displayed mean/sample-standard-deviation cells in the primary six-objective table. `training_seed_summary.csv` agrees with a separate recomputation. Existing component controls, compression stress results, diagnostic aggregates, sharing-policy summaries, calibration summaries and nested-curve summaries are retained as distinct experiment families.

The unrounded likelihood records resolve two transcription/rounding errors in earlier manuscript tables:

| Record | Earlier display | Unrounded existing value | Correct display |
|---|---:|---:|---:|
| FAD C4 NLL | 14.011 | 14.010466789377146 | 14.010 |
| Strong-replay WikiText-2 NLL | 7.534 | 7.533467229807152 | 7.533 |

FAD's archived C4 perplexity, 1,215,257.795208993, equals the exponential of its unrounded NLL and is displayed as 1,215,258. The earlier incompatibility arose from the NLL display, so the current Appendix E restores that perplexity. All 38 archived likelihood pairs are numerically consistent. Mild replay reduces unrounded C4 NLL by 7.612174165659937 (54.33205245832031%), displayed as 7.612 (54.33%). Substantial likelihood degradation and the preliminary nature of the replay trade-off remain unchanged.

The older `verified_results.json` and `source_tables.json` remain unchanged transcriptions of the original manuscript, including its original display errors. The ledger here supplies the corrected display values; preserving both avoids rewriting historical records.

Run `python scripts/verify_record_reconciliation.py` from the manuscript directory, or the same script in the supplementary package. It checks archived bytes, recomputes the primary statistics, verifies exponentiation, and checks the corrected Appendix E. It imports no model library and performs no inference. Aggregate-summary reconciliation does not establish that every underlying checkpoint or per-question execution has been independently reconstructed.
