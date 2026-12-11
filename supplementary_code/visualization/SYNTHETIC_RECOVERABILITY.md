# Synthetic illustration of existing recoverability theory

This package reproduces one three-panel figure, Figure J.1. All matrices are deterministic and synthetic. It uses CPU NumPy linear algebra and an independent exact-rational verifier. No model library, historical experiment data, checkpoint, empirical result table, dataset, calibration, training, inference or benchmark is used. These illustrations do not establish active bounds in actual LLM checkpoints.

Run from this source directory, with Python 3.10+, NumPy, Matplotlib and an available LaTeX installation:

```bash
python scripts/synthetic_recoverability.py
python scripts/verify_synthetic_recoverability.py
```

The generator exports one vector PDF with embedded Type-1 fonts plus PNG previews. Numeric outputs are `data/synthetic_recoverability.json`; the explicit matrices are in `data/synthetic_recoverability_matrices.npz`. The verifier writes `data/synthetic_recoverability_exact_checks.json`. No stochastic sampling or optimizer is used.

| Panel | Exact quantities | Scope |
|---|---|---|
| (a) Appendix J.3, r=2, rho=1 | All 3 pairs for m=3 and all 28 for m=8 have exact zero-error feasible fits; joint lower bound and attained optimum equal 1 and 6, respectively | Each pair has its own bank; a group has one common bank. Attainment is established only for this existing sharp free-output family, with unit code precision and scalar entries one. |
| (b) r=256 | max(0,(m-1)r-m*rho)=128 for m=3 and 768 for m=8 at rho=128 | Algebraic potential dimensions under common inputs/common basis and a nonzero fixed scalar vector, not measured spectral energy. A zero deficit does not establish full recovery. |
| (c) Theorem 4.2 | Accessibility=5; accessible singular values 4,2,1; tails 21,5,1,0,0; attained optima 26,10,6,5,5 for rho=0,...,4 | Fixed synthetic X of shape 4x6 and rank4, B of shape 4x3, Sigma=diag(1,4,9), zero bank output. Saturation at rank3 leaves a positive accessibility floor. |

The generator uses floating-point SVD/pseudoinverses and a Helmert contrast basis. The separate verifier does not import it: Fraction arithmetic, Gauss-Jordan elimination and an explicit rational contrast projector check all 31 pair fits, the lifted ambient corrections and joint attainment exactly. For panel (c), exact orthogonal rotations establish singular values through the Gram identity, then certify the constructed adapters and losses without an SVD. Exported floating-point matrices and objective values are checked against these independent exact results at absolute tolerance 1e-10.

The manuscript adds only this figure/caption in Appendix J and one short Section4 reference. Existing proofs, experimental results, limitations and conclusions are unchanged. No new theorem, research question or empirical claim is introduced. All three panels are retained because they clarify different issues: incompatible pair-specific fits; architecture-related dimensional room; and a nonzero accessibility floor after spectral saturation.

For the supplementary archive, run archive-integrity checks before generating outputs, or copy the plotting subtree to a separate working directory. Generated NPZ/PDF files are new outputs and are not entries in the immutable archive manifest. The standalone reproduction ZIP already includes the matrices and vector figure.
