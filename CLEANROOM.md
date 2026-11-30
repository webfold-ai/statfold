# Clean-room status

Public wording for the parts written from the literature: *implemented from the published algorithms and
documentation, in Rust, without copying upstream source (maintainers' statement)* — **OWNER-STATED and UNVERIFIED**.

`src/special.rs` was rewritten in this change from NIST DLMF formulas, Lentz (1976), Thompson & Barnett (1986) and
Acklam (2003); see ATTRIBUTION.md sections B and F. It replaces an earlier version that was structurally identical
to *Numerical Recipes* routines and for which no clean-room statement could be made.

## Prior work reimplemented

| prior work | language | licence | URL | what |
|---|---|---|---|---|
| DDSketch reference implementations (Datadog) | Java, Go, Python | Apache-2.0 | https://github.com/DataDog/sketches-java and siblings | log-bucketed quantile sketch (`src/sketch.rs`) |
| Splitmix64 (Vigna) | C | public domain | https://prng.di.unimi.it/splitmix64.c | generator (`src/rng.rs`) |
| NIST Digital Library of Mathematical Functions | n/a (formulas) | published by NIST | https://dlmf.nist.gov | ln-gamma, incomplete gamma/beta (`src/special.rs`) |
| Lentz 1976; Thompson & Barnett 1986 | papers | n/a | Applied Optics 15(3); J. Comput. Phys. 64 | continued-fraction evaluator (`src/special.rs`) |
| Acklam's inverse normal cdf | n/a | free-use statement on the author's page; treated as public domain | author's web page (2003) | `norm_ppf` coefficients |
| Welford, Chan et al., Wilson, McNemar, Welch, Efron | papers / textbooks | n/a | see ATTRIBUTION.md | moments, intervals, tests |

## What the implementers read (owner-stated, UNVERIFIED)

Papers and textbooks. For `src/special.rs`: only the DLMF formulas and papers named above; Cephes and Boost
outputs were used as reference *values* in tests, not as code.

## Verification performed for this audit

1. Searched `src/` and `examples/` for `ported`, `adapted`, `based on`, `derived from`, `copied`, `vendored`, `http`,
   and for named upstream sources: no copy notices, no vendored directories.
2. The previous `src/special.rs` matched the structure of the proprietary Numerical Recipes routines (series /
   modified-Lentz split, constants, variable names). That file is gone; the replacement shares no constants or
   variable names and the only structural overlap is what the cited formulas force (the DLMF 8.17.22 fraction's
   coefficients, the convergence-region switch).
3. `src/rng.rs` carries the reference first output for seed 0, which only shows the algorithm is correct; it does
   not show independence from Vigna's C file (public domain, so no licence issue).
