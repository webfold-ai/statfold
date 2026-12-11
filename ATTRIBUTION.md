# Attribution

Preview build. This file lists the priors, algorithms and any copied or adapted code behind `statfold`,
what was read or copied, the licence, and whether permission is on record. Anything that could not be
verified from this repository alone is marked **UNVERIFIED**; it is never assumed fine.

Method of this audit: source headers and comments searched for `ported / adapted / based on / derived from /
copied / vendored`; every algorithm in `src/` compared against the published literature; no external
repository was diffed line by line, so "reimplemented from the paper" means *no copied text was found and none
is claimed*, not that a clean-room process was followed.

## A. Lifted or adapted code

None. `src/special.rs` was replaced (this change) with an implementation written from published mathematics;
the previous version, which was structurally identical to the *Numerical Recipes* routines `gser` / `gcf` /
`betai` / `betacf` (proprietary), no longer exists in the tree. The one third-party table that remains is the
public-domain Acklam coefficient set, listed in section B.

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
| ln-gamma: Stirling series with exact Bernoulli-number coefficients, upward recurrence to x ≥ 15, reflection for x < ½ | `src/special.rs` `ln_gamma` | NIST DLMF 5.11.1 (Stirling), 5.5.1 (recurrence), 5.5.3 (reflection), 24.2 (Bernoulli numbers B₂ₖ = 1/6, −1/30, 1/42, −1/30, 5/66, −691/2730, 7/6, −3617/510) | DLMF content is published by NIST for public use; formulas are mathematics | formulas only; coefficients are the exact rationals, no numeric table copied | replaces the previous Lanczos g = 7 table of unverified origin. Lanczos (1964) is **not** used. |
| Regularised incomplete gamma, small `x`: power series | `src/special.rs` `gamma_pq` | NIST DLMF 8.7.1, 8.2.4 | as above | formulas only | switch at `x < a + 1` (convergence region of the series) |
| Regularised incomplete gamma, large `x`: Legendre continued fraction | `src/special.rs` `gamma_pq` | NIST DLMF 8.9.2 (evaluated as written, not in a contracted form) | as above | formulas only | |
| Regularised incomplete beta: continued fraction and symmetry | `src/special.rs` `beta_inc`, `beta_fraction` | NIST DLMF 8.17.22 (fraction), 8.17(v) (convergence region `x < (a+1)/(a+b+2)`), 8.17.4 (symmetry), 5.12.1 (B from ln-gamma) | as above | formulas only | the DLMF fraction is the standard one, so any correct implementation of it has the same recurrence coefficients; shared formulas are not shared code |
| Modified Lentz continued-fraction evaluator (one generic routine used by both fractions above) | `src/special.rs` `lentz` | Lentz, *Applied Optics* 15(3):668–671 (1976); zero-denominator guard from Thompson & Barnett, *J. Comput. Phys.* 64:490–509 (1986) | papers; no code | reimplemented from the papers | |
| Inverse normal cdf: rational approximation + one Halley step | `src/special.rs` `norm_ppf` | Peter J. Acklam, "An algorithm for computing the inverse normal cumulative distribution function" (2003, author's page); the 4 coefficient arrays are Acklam's published numbers | author states the algorithm and coefficients are free to use without restriction; this repository treats them as public domain | the coefficient arrays (numbers) are taken from the published algorithm; the surrounding code is original | verified by tests: output agrees with an independent Φ inversion to 1e-12 and table quantiles to 1e-12 |
| erf, erfc, normal cdf, χ² survival, Student-t cdf | `src/special.rs` | DLMF 7.11.1–7.11.2 (erf/erfc via incomplete gamma), 8.2.4, 8.17.2 | as above | formulas only | |
| Student-t quantile by bisection | `src/special.rs` `t_ppf` | standard | n/a | reimplemented | |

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

## F. `src/special.rs` rewrite: how it was produced

Written from the formulas cited in section B, without opening any third-party source file or fetching any
library code. The author was an AI coding assistant; its training data may include public numerical code, so the
claim made is limited to this: the file was composed from the cited mathematics, uses different structure and
names from the routines it replaced (one generic Lentz routine, closed-form terms indexed straight from DLMF,
Stirling instead of Lanczos), and was checked against independent oracles in `src/special.rs` tests (exact
factorials, binomial tails, Poisson tails, Maclaurin series, closed forms) and against published reference
values from Abramowitz & Stegun / Cephes / Boost output used as numbers only.
