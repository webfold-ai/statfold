# AnchorMap exact small-map CPU stage qualification

Upstream: jacobgil/anchormap @ 3739f4a4a420c603f40defa75b276526e3e6fa11. Original BSD-3-Clause license reproduced in LICENSE-ANCHORMAP. Rust port uses statfold's existing SplitMix64 stream, no new dependencies. Portable CPU stage only; not full default AnchorMap. O(n²) exact pair repulsion, explicit initial coordinates, unranked Euclidean point-LMC; no centre/PCA initialization, FFT, geodesic/sheet rank, cluster LMC, coherence, global bank, 3D or polish.

From repository root:
```
cargo test --offline
cargo build --release --example anchormap_stage
root=$PWD
mkdir -p /tmp/anchormap-stage && cd /tmp/anchormap-stage
"$root/target/release/examples/anchormap_stage"
g++ -O2 -ffp-contract=off -fopenmp -fPIC -shared "$root/benches/anchormap-stage/oracle.cpp" -o oracle.so
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$root/benches/anchormap-stage/compare.py"
```

The C++ oracle extracts the exact original scalar force/step/affinity functions, with minimal context and explicit fixture-sampling wrappers. Python/NumPy is solely an independent test driver, not runtime. The native module and existing RNG were compiled independently using rustc 1.97.0, 8 tests passed. Full owning cargo test not yet executed at this revision.

Fixed independent fixture n=128, d=8, 30 neighbors, 15 local neighbors, perplexity 10, no metric-based parameter tuning. Input f32 SHA256 d4afdb8c7686d88362dfffb7dc30b9b9f7b8b38aea45fbf62ea7a72dd67bf47f; shared initial f32 SHA 8e04b4a53ded71acb19d0897a462a7338b2afd5d9e72a9f1c8ba4816122cba40. Output fit SHA 28c4e4fd6c15e017edc201aba232bbb10b0e8c59b85eb77d8e886e9976c5443c.

Executed reference-stage (portable upstream C++, one OpenMP thread):
- perplexity max absolute 0.000102043152 (upstream-relative tolerance < 1e-5), RMS 1.70971532e-6.
- fuzzy max absolute 2.5331974e-6, RMS 1.05364343e-7.
- Symmetric CSR 4730 exact edges and exact f32 values **given same affinity weights**.
- Scalar attraction, repulsion, normalization Z, fixed-sample LMC, correlation and all three optimizer update arrays: exact f32 outputs on fixture.
- Rust exact small-variant fit 125 iterations, 20.207 ms on the shared host one observed run; no comparable upstream full-fit time or speed/accuracy win claimed. Full public benchmark remains open.
