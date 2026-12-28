# Frozen CPU incumbent targets: full bundled digits + independent S-curve (2026-12-28)

No native full candidate was fitted in this lane. This is an incumbent target, not a winner claim.
Separate candidate/native arms must use the same frozen input and scorer without score-based tuning.

- Full 1797 × 64 sklearn bundled digits, using the exact upstream AnchorMap loader `bench/data.py::digits` at [3739f4a4](https://github.com/jacobgil/anchormap/blob/3739f4a4a420c603f40defa75b276526e3e6fa11/bench/data.py), git blob 702a87da3522d3389c095c34c6fe0999f7b0a635, SHA256 a45091b88019bd2405d3037d9cbb5697becce549808e73c65612a91c77e96ece. Float32 and exact duplicate removal, original first row order; all 1797 remain. Class labels are in a **separate score-only directory**, never passed to any method.
- Independent diagnostic `make_s_curve(256, noise=0.05, random_state=20261228)`, 256 × 3 float32, no class labels, not the upstream 20k-point S-curve benchmark.
- Shared diagnostic initial map is independent Gaussian seed0/std1e-4; only the existing sklearn t-SNE shared-init/p10/375-iteration arm uses it. All others use defaults from [previous exact runner](https://github.com/webfold-ai/statfold/blob/4c2149def996b1174e61e41169c70fe83dcbce69/benchmarks/dr/baseline.py). No hyperparameter or fixture selection based on scores. No input labels for initialization or fitting.
- Pre-fit matrix, initial coordinates, label and source-list hashes [frozen before fitting](cohorts-2026-12-28.json). Full execution/timing/metrics receipts [incumbents-2026-12-28.json](incumbents-2026-12-28.json). No dataset rows, labels, wheels or embeddings are published here.
- CPU AMD EPYC 9V45 96-Core Processor, logical CPU **index 2** affinity, one worker thread (not two threads); configured OMP/OpenBLAS/MKL/NumExpr/VECLIB/Numba limits1; fit phases separate from scoring. Shared executor, not isolated physical host. Python3.12.16, NumPy2.3.5, SciPy1.17.0, sklearn1.8.0, threadpoolctl3.6.0. Actual AnchorMap0.3.0 CPU and FAISS1.16.1 official PyPI wheels verified exact prior documented SHA256s in one bounded download. All 8 arms × 6 = **48/48 actual fits**, six bit-identical output hashes per arm.
- Native scorer exact Statfold [source](https://github.com/webfold-ai/statfold/blob/4c2149def996b1174e61e41169c70fe83dcbce69/src/dr_metrics.rs), standalone optimized zero-dependency module and exact CLI; binary SHA a3932c8a2bf027fe59f86854c778eb18a669ea01803067ae9d86923d68768a83. k10, stable original-index top-k, average-rank Spearman, all pairwise distances, fixed300 digits DEMaP source rows (538800 reachable positive pairs), all256 synthetic rows (65280). Class-centroid score only digits. Independent SciPy/NumPy oracle agrees on **52/52 defined scores**, max absolute difference 5.06506e-12. Scoring ran after fits on logical CPU3.

## Quality and warm fit latency

| Cohort | Actual CPU method | Recall@10 | LCMC | Trust | Cont | Spearman | Centroid | DEMaP | Warm median ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|digits|sklearn PCA|0.117863|0.112295|0.830125|0.950518|0.582371|0.814625|0.490190|2.556|
|digits|sklearn t-SNE default|0.584808|0.579240|0.992691|0.987527|0.504930|0.814361|0.660382|5937.249|
|digits|sklearn t-SNE shared-init|0.573511|0.567943|0.992604|0.984657|0.352530|0.410013|0.530538|1960.545|
|digits|AnchorMap 0.3.0 CPU|0.580078|0.574510|0.992626|0.981413|0.605712|0.813702|0.682940|473.941|
|scurve256|sklearn PCA|0.467187|0.427972|0.945192|0.979403|0.964402|N/A|0.891775|0.201|
|scurve256|sklearn t-SNE default|0.880859|0.841644|0.997710|0.994955|0.893494|N/A|0.985324|587.699|
|scurve256|sklearn t-SNE shared-init|0.826562|0.787347|0.996056|0.988749|0.776576|N/A|0.895331|161.792|
|scurve256|AnchorMap 0.3.0 CPU|0.836328|0.797112|0.994234|0.992090|0.933680|N/A|0.924158|36.090|

## Timing boundaries

| Cohort | Method | First fit ms | Warm median of 5 ms | Whole process wall s | Peak process RSS KiB |
|---|---|---:|---:|---:|---:|
|digits|sklearn PCA|21.657|2.556|1.730|147564|
|digits|sklearn t-SNE default|6070.954|5937.249|37.210|165168|
|digits|sklearn t-SNE shared-init|2300.982|1960.545|13.714|155336|
|digits|AnchorMap 0.3.0 CPU|690.069|473.941|3.278|85920|
|scurve256|sklearn PCA|1.232|0.201|1.261|145048|
|scurve256|sklearn t-SNE default|716.644|587.699|4.922|149776|
|scurve256|sklearn t-SNE shared-init|160.744|161.792|2.223|148496|
|scurve256|AnchorMap 0.3.0 CPU|226.427|36.090|0.654|72728|

First fit includes initial in-process work but imports occur before fit timer. Wall covers all six fits, interpreter/imports and TSV output. Peak RSS includes Python and external libraries; these are not kernel-only measurements. Cold/warm sample distributions and all output hashes are in the raw JSON receipt.

## Limitations and reproduction

Upstream AnchorMap benchmark uses GPU scoring, 180 datasets and its own rank/sample conventions; these are exact local CPU same-cohort scores, not an official upstream leaderboard reproduction. Upstream t-SNE comparator uses openTSNE; this existing local runner uses sklearn TSNE1.8.0 and does not claim openTSNE equivalence. UMAP absent (umap-learn/numba/llvmlite/pynndescent not installed); NCVis+ absent (upstream pinned source e2d6af1 requires C++/Cython build). No additional wheel/build attempt, no scores invented.

Copy exact upstream `data.py` into a scratch directory, verify git blob, provide the verified local Python wheel target in `site/`, and run the source-only scripts from this benchmark directory copied to scratch:

```sh
python prepare-cohorts.py upstream_data.py cohorts
python run-incumbents.py
# Build exact dr_score as documented in RESULTS.md; use actual score-only path,
# not the all-row sources.tsv file emitted by baseline.py.
target/release/examples/dr_score runs/digits/anchor/x.tsv runs/digits/anchor/anchor.tsv 10 average cohorts/digits/score-only/labels.tsv cohorts/digits/score-only/sources.tsv
python oracle-check-cohorts.py runs/digits/anchor/x.tsv runs/digits/anchor/anchor.tsv target/release/examples/dr_score cohorts/digits/score-only/sources.tsv --labels cohorts/digits/score-only/labels.tsv
```

Use all256 sources and omit `--labels` for the synthetic manifold. Fixture generation and baseline invocation are bounded, no dataset downloads or external benchmark services.
