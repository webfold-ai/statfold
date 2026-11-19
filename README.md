# statfold

Fold-native statistics in Rust. **Zero dependencies, `#![forbid(unsafe_code)]`, Apache-2.0.**

Every accumulator is a monoid with an inverse:

| op | meaning |
|---|---|
| `push` | fold one observation |
| `merge` | combine two accumulators, in any order |
| `unmerge` | exactly remove a part that was merged in |

That single shape gives streaming, thread/shard-parallel, federated (merge summaries, not rows) and
leave-one-out / jackknife / walk-forward statistics without re-reading data. It is the same algebra the
rest of the platform already uses (`boostfold` histogram subtraction, `webtrainer-core` order-free
gradient merge, `memoryfold` `LinkIndex`).

## What is here (v0.1, prototype)

| module | what | notes |
|---|---|---|
| `moments` | mean / variance / SEM, `push_slice`, `from_slice_par` | Welford + Chan merge; chunked 4-lane reduction; non-finite values counted as `missing`, never mixed in |
| `sketch` | `DdSketch` quantiles | log-bucketed, relative-error guarantee `alpha`; **exact** merge and unmerge (bucket counts); O(1) insert |
| `gram` | OLS / ridge from `(n, Σx, Σy, XᵀX, Xᵀy, yᵀy)` | exact merge/unmerge ⇒ k-fold and leave-block-out without rows; SEs and p-values; singular systems are an error, never silently jittered |
| `infer` | Welch t, one-sample/paired t, Wilson, exact McNemar, χ² independence, seeded bootstrap CI | every result carries n, method and an interval |
| `special` | ln-gamma, incomplete gamma/beta, erf/erfc, normal cdf/ppf, t cdf/ppf, χ² sf | verified against independent references (see tests) |
| `par` | deterministic `par_fold` | disjoint chunks folded on scoped threads, merged in chunk order ⇒ reproducible output |
| `rng` | SplitMix64 | seedable; unbiased `below` (rejection sampling) |

## Performance design

Taken from algorithms already proven in this codebase:

* **Order-free accumulate ⇒ parallel for free.** Disjoint chunks fold independently and merge (the
  `Web.preduce_schedule_free` / `pmapAt_disjoint_commute` idea behind `boostfold`'s parallel column sweeps).
* **Subtract instead of recompute.** `unmerge` is the histogram-subtraction trick generalised: deriving the
  complement costs O(state), independent of row count.
* **Read quantiles off a histogram, never sort** (`boostfold`'s closed-form CDF binning): `DdSketch` is a
  fixed-memory log histogram; insert is one `ln`, no sort, no allocation after warm-up.
* **No per-element division / hardware-friendly layout.** `push_slice` reduces 256-element chunks with four
  independent lanes (two passes) and merges with Chan's formula; `Gram::push` updates contiguous
  upper-triangle rows.
* **Total functions.** Non-finite input and impossible `unmerge` return `false` / `None` / `Err`. Nothing
  panics on data, nothing scores NaN as a perfect result.

### Throughput (single run, 4 threads, one machine; not a statistical benchmark)

`cargo run --release --example bench`:

```
Moments push loop            148 M items/s
Moments push_slice           770 M items/s   (~5x the loop)
Moments from_slice_par      2562 M items/s   (4 threads)
DdSketch insert (1% rel)      85 M items/s
Gram push (d=16)              13 M rows/s
```

These are one-shot timings on a shared cloud box. Treat them as an order-of-magnitude indication, and re-run
with repeats before quoting them anywhere. Means from the three `Moments` paths agree to ~5e-14 relative.

## Verification

`cargo test` (29 tests) covers: split-merge == batch; merge order independence; `unmerge` restores state
(including exact equality for sketches); parallel determinism; NaN/inf handling in both code paths; large-offset
stability (NIST StRD NumAcc-style); sketch relative-error bound over negative, zero and wide-range data;
regression recovery, SEs, p-values and leave-block-out equivalence; special functions and quantiles against known
values; Welch t against an **independently computed** reference (Python stdlib, p-value by numerical integration
of the t density); Wilson, McNemar and χ² against closed forms.

Not yet done: NIST StRD datasets as a regression suite, property tests across random shapes, Lean proofs of the
merge/unmerge laws (planned over exact/integer types; float error is bounded empirically).

## Known limits

* `unmerge` of floating-point accumulators is exact in real arithmetic, approximate in floating point (removing a
  very large part from a total can cancel). An `i128` fixed-point mode (as in `apeiron/numeric`) is the planned
  fix where bit-exactness matters.
* `Gram` accumulates raw (uncentred) sums, which squares the condition number; keep predictors on a sane scale.
* `DdSketch` does not track min/max (not removable) and clamps magnitudes below 1e-300 into the zero bucket.
* Rank tests (Mann-Whitney, Wilcoxon), GLM/IRLS, survival and survey weighting are not implemented yet.

## Roadmap

1. NIST StRD suite; repeated-run benchmarks with confidence intervals (using this crate).
2. `i128` fixed-point exact moments; Clopper-Pearson; Mann-Whitney / Wilcoxon; BCa bootstrap.
3. GLM (IRLS as per-pass accumulators), Kaplan-Meier / Cox, survey weights.
4. Split-conformal quantile with coverage check, calibration (ECE, risk-coverage), CUSUM/EWMA drift detection.
5. `hashtrinity` adapter crate (separate, so this one stays zero-dependency).

## Where the rest of the stack lives

This repository is one part of the Webfold stack. The parts you need are **not** here:

| what | where |
|---|---|
| **the evals** — one binary, 101 benchmarks, closed-form scoring, zero model calls in the judging path | [`webfold-ai/agent-evals`](https://github.com/webfold-ai/agent-evals) |
| **the gates** — the caretakers that refuse work (policy, provenance, scope) | [`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker) |
| **the store** — the substrate; new storage code belongs here | [`Ptyktos/sangdb`](https://github.com/Ptyktos/sangdb), [`webfold-ai/iotadb`](https://github.com/webfold-ai/iotadb) |
| **the training** — the distributed fleet and the Gram/RidgeFold shards | [`webfold-ai/webtrainer`](https://github.com/webfold-ai/webtrainer) |
| **the models** — the model crates and the checkpoint format | [`webfold-ai/modelfold`](https://github.com/webfold-ai/modelfold), [`Ptyktos/seed-format`](https://github.com/Ptyktos/seed-format) |
| **the serving** — the engine, the gateway and the admission guard | [`webfold-ai/peregrine-ng`](https://github.com/webfold-ai/peregrine-ng), [`webfold-ai/ai-gateway`](https://github.com/webfold-ai/ai-gateway), [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) |
| **the statistics** — the monoid, the Gram, the significance tests | [`Ptyktos/statfold`](https://github.com/Ptyktos/statfold) |
| **the product** — the engine, the API and the console | [`webfold-ai/webfold`](https://github.com/webfold-ai/webfold), [`webfold-ai/webfold-saas-api`](https://github.com/webfold-ai/webfold-saas-api), [`Ptyktos/ptyktos-webgui`](https://github.com/Ptyktos/ptyktos-webgui) |
| **the agent** — the coding agent the harness adapters are written for | [`Ptyktos/ptyktos-coding-agent`](https://github.com/Ptyktos/ptyktos-coding-agent) |

**The evals are the gate.** A change is measured by `agent-evals` (or by the benchmark
harness in this repository), never by a private script:

```sh
git clone https://github.com/webfold-ai/agent-evals && cd agent-evals
cargo build --release
./target/release/agent_evals list                    # every benchmark it knows
./target/release/agent_evals run <bench> --dataset=<file>.jsonl
```

If a benchmark you need does not exist there, add it there — not in a scratch
directory next to the code.

## License

Apache-2.0.

<!-- webfold-release:start -->
## What this is

**statfold** is fold-native statistics in Rust: zero dependencies, every accumulator
a monoid with an inverse. `push` folds one observation, `merge` combines two
accumulators in any order, `unmerge` exactly removes a part that was merged in —
which is what gives leave-one-out, jackknife and walk-forward statistics without
re-reading a row.

## Quick start

```sh
cargo build --release
```

```sh
cargo test --release
```

## Status

Merged on `main`: the moments, the sketch, the Gram and the inference modules
(Welch and paired t, exact McNemar, chi-square, seeded bootstrap CI), and the
weight-delta concentration statistic.

## Upstream and attribution

Extracted from the **fold monorepo** (Ptyktos, Apache-2.0) — the upstream authors are
credited in `LICENSE`/`NOTICE`.

## Authors and attribution

- **Lucas 'Paperboy' Rose-Winters** — creator of the fold/machine-proof framework this
  repository's algebra and kernels are derived from; his work inspired and underpins it.
- **Clay Townsend** and **Liam Lloyd** — core of the pre-print and of the benchmark narrative.
- **Webfold AI** (Launceston, Tasmania, Australia) — platform integration, production
  services, release engineering, and the business framing.

## License

See `LICENSE` in this repository. Third-party datasets, models and upstreams keep their own
terms; the licence and the attribution for each are named above and in `NOTICE`.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
<!-- webfold-release:end -->
