# Residual-update terminology and unchanged identifiers

The manuscript centers geometry-aware computational recoverability under structural compression. The method name Flow-Aligned Distillation (FAD) and the paper title are unchanged.

| Current manuscript term | Legacy wording or executable identifier | Correspondence |
|---|---|---|
| Local FFN residual update | velocity; `delta`; the symbol `v` | The FFN output added to the post-attention residual stream |
| Teacher / student FFN update | teacher / student velocity | Each model's own local FFN output; student includes the scaled bank and private adapter |
| Residual-update PCA | velocity PCA; `velocity_pca`, `teacher_velocity_pca` | Teacher-update basis selected by `--projection_basis_source`; the launcher uses `ATLAS_PROJECTION_BASIS_SOURCE` |
| Residual-update subspace | velocity subspace | Retained columns of the teacher-fitted basis |
| Projected isotropic residual-update matching | projected isotropic velocity; variant `isotropic` | Existing point update loss with metric scaling disabled |
| Ambient update MSE | ambient velocity MSE | Experimental display name; no dedicated primary launcher is supplied |
| Local update error | velocity error; manuscript data key `ambient_velocity` | Existing diagnostic; the data schema is unchanged |
| Teacher-induced residual geometry | velocity geometry | Frozen teacher basis, layer-coordinate variances, and reliability |
| Geometry-aware residual alignment | velocity alignment; `CORE`, `point_core`, `lambda_core` | The point FAD objective in the primary recipe |
| Update cosine / update norm ratio | velocity cosine / velocity norm ratio | Unchanged diagnostic definitions; raw cosine is not renamed as a geometry-aware loss |

These are documentation correspondences, not new aliases accepted by the CLI. Use the original identifiers in commands, configurations, exported state, and data readers. No `residual_update_pca` CLI choice was added.

The derivative of the prescribed local interpolation `phi(t)=u+t*v` is the update `v`. This supporting identity does not make FAD a learned continuous-time field, an ODE solver, or generative Flow Matching. Existing optional experimental identifiers containing `flow` remain untouched; they do not redefine the primary FAD objective.

Original configuration TSV/CSV files, research code, launchers, result JSON/CSV files, and historical source-table/figure labels are preserved. Current reference prose and display labels use the revised vocabulary.
