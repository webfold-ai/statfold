# Bounded explicit leading MDS path (not default fit)

Base actual integrated statfold3beb1cf1e81565b8068ea6b44c9d82a20807f92e.
AnchorMap pinned3739f4a4a420c603f40defa75b276526e3e6fa11
[`anchormap/_cpu_setup.py`](https://github.com/jacobgil/anchormap/blob/3739f4a4a420c603f40defa75b276526e3e6fa11/anchormap/_cpu_setup.py)
uses scipy eigsh(k=2, LA, tol1e-10) above64 centres, dense subset eigh below.
Native prior MDS computed the full dense Jacobi spectrum. The dominant
non-FFT digits profile showed n256 eigen890.7ms vs weighted SMACOF19.75ms
before exact Jacobi layout optimization. Full eigenvectors are not required
by MDS; unlike separate PCA/principal-axes callers, only two are consumed.

Existing Apeiron checked top_eigh uses block subspace iteration on bounded
Q32.32 PSD inputs, requires rank >= r+oversample and a ~2^-20 residual
target. Geodesic MDS double-centered distances may be indefinite and here
require f64, so direct reuse/quantization would change the numerical
contract. This explicit candidate uses a deterministic, twice
reorthogonalized Krylov basis of up to64 vectors, existing Statfold
symmetric_eigen on the smaller Rayleigh-Ritz projection, and two distinct
fixed start seeds. No new dependency, no PSD assumption. Symmetrizes
roundoff in the mathematical centered operator; canonical signs for
returned coordinates. It is a source-inspired leading Krylov solver,
not a byte-equivalent port of ARPACK eigsh.

Predeclared local numerical admission: returned Ritz residual L2 relative
to matrix infinity norm <=1e-10; norm/orthogonality error <=1e-10; second/
third projected separation >1e-8 relative norm; independent-start
coordinate Gram consensus <=1e-7. Checks at fixed basis16/32/64 and
breakdown. Nonconvergence/ambiguous/consensus failure explicitly returns
`DenseFallback` with existing dense results, n<=64 `DenseSmall`.
A small residual and two-start agreement are not a general
global-leading eigenpair proof; preserve the separate API for independent
holdout qualification. Do not silently substitute for the existing fit.
No evaluation cohort used or fitted, no threshold/hyperparameter tuning.

Executed exact owner zero-dependency locked offline 100/100 tests.
Independent frozen Euclidean and indefinite cycle-distance synthetic
matrices (n96/128/256, three Euclidean feature dimensions) all 6/6 admitted;
coordinate Gram and eigenvalue agreement against actual dense MDS <=1e-7
required before test; measured max relative Gram3.311e-13, residual8.773e-14.
Equidistant repeated-boundary eigenvalue explicitly dense fallback,
small problem dense, invalid distance shape refusal. Two-start
consensus guards degenerate cutoff, not universal correctness proof.

CPU7 release stage timing, six alternate-order dense/candidate calls per
case, median last five, both candidate starts included:

| Geometry | n/d | Dense MDS ms | leading ms | basis (first start) |
|---|---|---:|---:|---:|
| Euclidean |96/3|.718151|.083334|5|
| Euclidean |128/8|6.111219|.331575|10|
| Euclidean |256/64|248.117099|12.141998|64|
| cycle geodesic |96|8.231045|.958770|32|
| cycle geodesic |128|26.242937|1.633065|32|
| cycle geodesic |256|488.100638|3.861379|32|

Observed stage gains 8.6–126× on these selected synthetic cases only.
Fallback could cost dense plus the attempted basis. No native full fit,
upstream runtime comparison, dataset-wide quality, or global asymptotic
speedup claim. Results are numerically close, not byte-identical.

Run:
```
cargo test --offline --locked --lib
cargo build --offline --locked --release --example anchormap_leading_mds_bench
target/release/examples/anchormap_leading_mds_bench
```

Affinity architecture distinction: upstream uses exact cKDTree only at low
dimension, FAISS IndexFlatL2 otherwise below the specified pair-work
threshold, and HNSW above. Native exact f32 distance order and tie
semantics can't be assumed equivalent to norm-dot BLAS or approximate
HNSW. An exact low-dimensional tree may improve average pruning but not
all arbitrary high-dimensional workloads. Current selected fit remains
bounded exact kNN; no high-dimensional asymptotic claim. An approximate
index belongs behind a separately declared recall/quality contract, not
an invisible replacement.
