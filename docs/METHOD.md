# Method: budget-constrained computational recovery

The [current paper](../paper/icml_final2.pdf) asks which teacher FFN computations can be recovered after structural sharing, and which geometry should define their distortion.

[![The author's teacher/student architecture and the current three-stage pipeline](../assets/icml2027/figure1.png)](../assets/icml2027/figure1.pdf)

## 1. Structural allocation sets the mismatch

Functional replacement temporarily substitutes one FFN for another while retaining the rest of the model. Bidirectional costs guide restricted complete-link grouping and medoid initialization. The primary model retains 28 logical layers with 19 stored FFN banks: layers 16–18 share one bank,19–26 another, and the other 17 layers remain private (zero-based indexing). Attention/depth are retained.

This is the implemented allocation surrogate. It does not solve a geometry-aware global optimum or directly minimize the theoretical recovery frontier.

## 2. Teacher-induced residual geometry defines the local distortion

The supervised quantity is an FFN residual update. Frozen teacher residual-update PCA coordinates, layer-conditioned diagonal scales and normalized fixed reliabilities define coordinate-mean projected discrepancy. Projection rank r=256 is distinct from private adapter rank rho=128.

Population directional variance is clipped and stabilized with epsilon 1e-5. Reliability weights come from teacher code-histogram entropy and code-residual statistics; they are not token-level teacher correctness/confidence gates. Group PCA selects retained directions, while diagonal layer standardization need not remove all coordinate correlations. No learned ODE or generative Flow Matching is involved; local-linear-interpolation language is only a supporting interpretation.

## 3. Private corrections supply limited recovery capacity

The student update combines a scaled shared FFN output with a parallel layer-private low-rank correction. The primary recipe uses rank/alpha 128/128 and a trainable scalar initialized to one at each layer. Shared banks, private factors and scalars are optimized; attention and the other remaining parameters are frozen. Recovery combines decision-token CE and final-valid-token FAD with coefficient one each. Checkpoints minimize validation decision-CE, without MMLU selection.

The conditional theorem fixes student inputs, scaled bank outputs and geometry. Its attainable optimum separates input-inaccessible error from the accessible spectral tail. The joint theorem studies simultaneous group constraints under explicit common-input assumptions; different inputs require the stated mismatch remainder. Neither guarantees trained checkpoint error or downstream scores.

## 4. Trace the implementation

- [53 source correspondences](../supplementary_code/docs/MANUSCRIPT_ALIGNMENT.md)
- [Original pipeline snapshot](../reproduction/fad/core/newthesis_pipeline_final_llama.py)
- [Primary recipe and reproduction inputs](../supplementary_code/docs/REPRODUCE.md)
- [Residual-update terminology and preserved legacy code identifiers](../supplementary_code/docs/TERMINOLOGY.md)
- [Independent synthetic checks](../supplementary_code/visualization/SYNTHETIC_RECOVERABILITY.md)

The original execution logic and numerical records are preserved. Optional adaptive exit belongs to a separate deployment study, documented in [ARCHIVED_METHOD.md](ARCHIVED_METHOD.md) and [the deployment guide](../deployment/README.md).
