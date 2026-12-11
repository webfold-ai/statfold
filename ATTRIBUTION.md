# Attribution

Preview build. This file lists the priors, algorithms and any copied or adapted code behind `statfold`,
what was read or copied, the licence, and whether permission is on record. Anything that could not be
verified from this repository alone is marked **UNVERIFIED**; it is never assumed fine.

Method of this audit: source headers and comments searched for `ported / adapted / based on / derived from /
copied / vendored`; every algorithm in `src/` compared against the published literature; no external
repository was diffed line by line, so "reimplemented from the paper" means *no copied text was found and none
is claimed*, not that a clean-room process was followed.

## A. Lifted or adapted code (needs a decision)

| what | where | source | licence | how much | permission | status |
|---|---|---|---|---|---|---|
| Regularised incomplete gamma (`gamma_pq`: series for `x < a+1`, modified-Lentz continued fraction otherwise) and incomplete beta (`beta_inc`, `beta_cf`, switch at `(a+1)/(a+b+2)`) | `src/special.rs` | Structure, constants (`EPS`, `FPMIN`, `MAX_ITER`) and variable names (`qab`, `qap`, `qam`, `bt`, `del`) match the `gser` / `gcf` / `betai` / `betacf` routines of *Numerical Recipes* (Press, Teukolsky, Vetterling, Flannery). Underlying maths: Lentz (1976), Thompson & Barnett (1986), standard series. | *Numerical Recipes* source code is proprietary (not an open-source licence); the maths is not copyrightable, the code expression may be | suspected **adapted** (algorithm-shaped, possibly transliterated); no verbatim copy has been confirmed | **None on record** | **UNVERIFIED, HIGH.** Owner decision: replace with an independent reimplementation from the maths (DLMF §8.17, §8.9) or a permissively licensed implementation before wider distribution. |
| Lanczos ln-gamma, g = 7, 9 coefficients | `src/special.rs` `ln_gamma` | Lanczos (1964); this coefficient set is widely circulated (e.g. Godfrey's notes, public tutorials) | numerical constants; origin of this exact table **UNVERIFIED** | constants copied as numbers | n/a | **UNVERIFIED**; low risk, confirm provenance |
| Acklam inverse normal cdf (rational approximation + one Halley step) | `src/special.rs` `norm_ppf` | Peter J. Acklam, "An algorithm for computing the inverse normal cumulative distribution function" (2003, author's web page) | author's page states free use; the page itself is not archived in this repo | coefficients adapted | stated on author's page (**UNVERIFIED**: not archived here) | **UNVERIFIED**; archive the terms or replace |

## B. Algorithms reimplemented from the literature (no code copied)

| algorithm | where | source | licence of reference | how much | notes |
|---|---|---|---|---|---|
| Welford running mean/variance | `src/moments.rs` | Welford (1962), *Technometrics* 4(3) | n/a | reimplemented | textbook |
| Pairwise/Chan parallel variance merge | `src/moments.rs` | Chan, Golub, LeVeque (1979 / 1983) | n/a | reimplemented | textbook |
| DDSketch-style log-bucketed quantile sketch | `src/sketch.rs` | Masson, Rim, Lee, "DDSketch", VLDB 2019, arXiv:1908.10693; reference implementations by Datadog (Apache-2.0) | Apache-2.0 | reimplemented from the paper; whether the reference code was read is **UNVERIFIED** | `unmerge` and signed buckets are additions here |
| SplitMix64 generator | `src/rng.rs` | Steele, Lea, Flood, OOPSLA 2014; Vigna's public-domain reference `splitmix64.c` | public domain | reimplemented; the unit test uses the reference's first output for seed 0 | |
| OLS / ridge from sufficient statistics | `src/gram.rs` | textbook normal equations; Hoerl & Kennard (1970) | n/a | reimplemented | |
| Welch t, one-sample/paired t, Pearson χ², exact McNemar, Wilson interval, percentile bootstrap | `src/infer.rs` | Welch (1947), Pearson (1900), McNemar (1947), Wilson (1927), Efron (1979) | n/a | reimplemented | |
| Participation ratio (inverse participation ratio) | `src/concentration.rs` | standard in physics and spectral analysis (Bell & Dean 1970; Wegner 1980) | n/a | reimplemented | |
| Dawid-Skene per-source reliability (EM over confusion matrices) | `src/reliability.rs` | Dawid & Skene (1979), "Maximum likelihood estimation of observer error-rates using the EM algorithm", *Journal of the Royal Statistical Society C* 28(1):20-28; the Snorkel label-model framing (Snorkel, Apache-2.0) is the idea only | n/a | reimplemented from the paper; no Snorkel code was read or copied, and the pattern-histogram accumulator and the `unmerge` discipline are additions here | |
| Student-t quantile by bisection, χ² survival | `src/special.rs` | standard | n/a | reimplemented | |

## C. Conceptual priors named in examples (no code taken)

`examples/ontology_evo_planning.rs` and `examples/search_interleaving.rs` name architectural ideas: object/link/
action ontologies (Palantir Foundry), a quad store (QuipuDB), HTN planning (Ferroplan), recursive self-improvement
("EvoOntology"), deferred tool calls, team-draft interleaving (Radlinski, Kurup, Joachims 2008; Chapelle et al.
2012) and NDCG (Järvelin & Kekäläinen 2002). All code in the examples is original and uses generated data
(**SYNTHETIC**); no external dataset is read. The product and project names are third-party names used descriptively;
whether to keep them is an owner decision (**UNVERIFIED**).

## D. Authorship and upstream framework

The previous README credited **Lucas "Paperboy" Rose-Winters** as creator of the fold / machine-proof framework
from which this repository's algebra and kernels are derived, and described the code as extracted from the
*fold monorepo* (Apache-2.0). This repository has zero dependencies and no vendored directories; which functions
are derived from that framework (as opposed to independently written) is **UNVERIFIED** (no file headers record
it). Permission and licence of that upstream: the related public repository `webfold-ai/apeiron` is a GitHub fork
of `sanguinehost/apeiron`; the upstream's licence terms and any written permission were not checked here
(**UNVERIFIED**). The copyright holder line is not in `LICENSE` or `NOTICE`; the owner must confirm it.

## E. Dependencies

None (`[dependencies]` is empty). No dependency licences to list.
