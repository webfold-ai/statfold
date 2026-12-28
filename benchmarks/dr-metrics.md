# Shared dimensionality-reduction quality scorer

Native statfold scorer for a pre-frozen, row-aligned input matrix and every
method's 2-D or 3-D result. Fit/seed/config/timing are independent of scoring.
Labels are optional and used only to derive class centroids after fitting.

```
cargo test --test dr_metrics
cargo run --release --example dr_score -- high.tsv low.tsv 10 average labels.tsv sources.tsv
```

Headerless tab-separated numeric matrices (one row per point), optional one
integer label per line, optional distinct 0-based DEMaP source indices per line.
Use "-" to omit either optional input. Every row is scored: no sample selection
or PCA-50 preprocessing. All methods must provide embeddings for the same rows
in the same order. Correlations with zero rank variance are null in average
rank mode. Distances are Euclidean f64, neighbor ties use row index, trust
and continuity use strict-less ranks (ties share minimum rank). LCMC is exact
full-cohort recall minus k/(n-1). Global rank correlations use upper triangle in
row-major order. Average ranks are mathematical Spearman; ordinal mode uses
deterministic pair index tie order for upstream-style argsort ranks. Neither
mode promises exact tie parity with GPU argsort. DEMaP selects undirected union
of high-dimensional kNN edges with Euclidean weights; excludes unreachable and
zero-geodesic pairs. Source rows are explicitly declared, not random. Centroid
order is calculated over all supplied rows, requires three or more classes.

This exhaustive scorer refuses shapes larger than 2048 rows, 4096 columns or
250 million n*n*d pair-coordinate budget, non-finite/extreme values, insufficient
neighborhood size and invalid labels or DEMaP source indices. DEMaP caps sources
at 300. It is O(n²) distance storage and not a large-n ANN evaluator.

Definitions adapted from [AnchorMap bench/metrics.py](https://github.com/jacobgil/anchormap/blob/3739f4a4a420c603f40defa75b276526e3e6fa11/bench/metrics.py).
Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke. The upstream BSD-3-Clause
license is retained in LICENSE-ANCHORMAP-METRICS. Upstream final published scores
use different cohort/preprocessing/sampling and hardware; this scorer cannot
reproduce leaderboard results without those exact inputs and protocol.
