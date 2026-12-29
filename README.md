# statfold

![statfold](assets/social-card.png)

> **Preview build.** Research code, not published to crates.io (`publish = false`), no stability, compatibility or support guarantee, results not peer reviewed.

Fold-native statistics in Rust. **Zero dependencies, `#![forbid(unsafe_code)]`, Apache-2.0.**

Every accumulator is a monoid with an inverse:

| op | meaning |
|---|---|
| `push` | fold one observation |
| `merge` | combine two accumulators, in any order |
| `unmerge` | exactly remove a part that was merged in |

That single shape gives streaming, thread/shard-parallel, federated (merge summaries, not rows) and
leave-one-out / jackknife / walk-forward statistics without re-reading data.

## What is here (v0.1, prototype)

| module | what | notes |
|---|---|---|
| `moments` | mean / variance / SEM, `push_slice`, `from_slice_par` | Welford + Chan merge; chunked 4-lane reduction; non-finite values counted as `missing`, never mixed in |
| `sketch` | `DdSketch` quantiles | log-bucketed, relative-error guarantee `alpha`; **exact** merge and unmerge (bucket counts); O(1) insert |
| `gram` | OLS / ridge from `(n, Σx, Σy, XᵀX, Xᵀy, yᵀy)` | the `Gram` type holds the sufficient statistics (the Gram matrix XᵀX is the standard mathematical term; the rank-k update that builds it is the syrk / wsyrk kernel family); exact merge/unmerge ⇒ k-fold and leave-block-out without rows; SEs and p-values; singular systems are an error, never silently jittered |
| `infer` | Welch t, one-sample/paired t, Wilson, exact McNemar, χ² independence, seeded bootstrap CI | every result carries n, method and an interval |
| `special` | ln-gamma, incomplete gamma/beta, erf/erfc, normal cdf/ppf, t cdf/ppf, χ² sf | checked against independent references (see tests); **provenance of the incomplete gamma/beta routines is under review, see [ATTRIBUTION.md](ATTRIBUTION.md)** |
| `concentration` | participation-ratio concentration statistic over weight deltas | mergeable and removable like the rest |
| `par` | deterministic `par_fold` | disjoint chunks folded on scoped threads, merged in chunk order ⇒ reproducible output |
| `reliability` | per-source accuracy from agreement | `Agreement` (per-source and pairwise counts) and `PatternCounts` (the label-pattern histogram) are exact monoids with an inverse; Dawid-Skene EM over the histogram; accuracy is the invariant (classes are identified only up to permutation) |
| `rng` | SplitMix64 | seedable; unbiased `below` (rejection sampling) |

## Design

* **Order-free accumulate ⇒ parallel by construction.** Disjoint chunks fold independently and merge.
* **Subtract instead of recompute.** `unmerge` derives a complement in O(state), independent of row count.
* **Read quantiles off a histogram, never sort.** `DdSketch` is a fixed-memory log histogram; insert is one `ln`.
* **Total functions.** Non-finite input and impossible `unmerge` return `false` / `None` / `Err`. Nothing
  panics on data, nothing scores NaN as a perfect result.

**No performance claims are made.** `cargo run --release --example bench` prints local timings for your
machine; they are an orientation aid, not a benchmark, and no published number is backed by a claim row
with a receipt, a control and a same-data baseline. The files under `bench-results/` are outputs of the
**SYNTHETIC** examples (generated data), not measurements of real workloads.

## Build

```sh
cargo build --release
cargo test --release
```

## Verification

`cargo test` covers: split-merge == batch; merge order independence; `unmerge` restores state
(including exact equality for sketches); parallel determinism; NaN/inf handling in both code paths; large-offset
stability (NIST StRD NumAcc-style); sketch relative-error bound over negative, zero and wide-range data;
regression recovery, SEs, p-values and leave-block-out equivalence; special functions and quantiles against known
values; Welch t against an independently computed reference; Wilson, McNemar and χ² against closed forms;
per-source reliability recovered from planted source accuracies within a tolerance written before the run
(binary and three-class).

Not yet done: NIST StRD datasets as a regression suite, property tests across random shapes, formal proofs of the
merge/unmerge laws (float error is bounded empirically).

## Known limits

* `unmerge` of floating-point accumulators is exact in real arithmetic, approximate in floating point (removing a
  very large part from a total can cancel).
* `Gram` accumulates raw (uncentred) sums, which squares the condition number; keep predictors on a sane scale.
* `DdSketch` does not track min/max (not removable) and clamps magnitudes below 1e-300 into the zero bucket.
* Rank tests (Mann-Whitney, Wilcoxon), GLM/IRLS, survival and survey weighting are not implemented yet.
* Dawid-Skene EM finds a local stationary point, not a global optimum; the confusion matrices are identified only
  up to a class permutation (accuracy is the invariant reported), and sources biased in the same direction are not
  identifiable at all. `labelled == 0` means no estimate was possible for that source.

## Licence and attribution

Apache-2.0, see [LICENSE](LICENSE), [NOTICE](NOTICE) and [CLEANROOM.md](CLEANROOM.md). The algorithms and papers this code implements, and
anything that could not be verified, are listed in [ATTRIBUTION.md](ATTRIBUTION.md). Report security issues
as described in [SECURITY.md](SECURITY.md); contribution notes are in [CONTRIBUTING.md](CONTRIBUTING.md).

**Webfold AI** — <https://webfold.ai>

## Run the actual statistics API

The independent [self-host API](service/README.md) accepts your own bounded numeric input, with operator Bearer authentication and real Rust Moments/DdSketch. Build and run locally on Workerd, or follow the separate Worker, Docker and Kubernetes setup. It is not an activated hosted Webfold endpoint and does not persist customer data.
