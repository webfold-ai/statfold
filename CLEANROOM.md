# Clean-room status

Public wording for the parts written from the literature: *implemented from the published algorithms and
documentation, in Rust, without copying upstream source (maintainers' statement)* — **OWNER-STATED and UNVERIFIED**.
**This statement is not made for `src/special.rs` (incomplete gamma / incomplete beta)**; see below.

*Not legal advice.*

## Prior work reimplemented

| prior work | language | licence | URL | what |
|---|---|---|---|---|
| DDSketch reference implementations (Datadog) | Java, Go, Python | Apache-2.0 | https://github.com/DataDog/sketches-java and siblings | log-bucketed quantile sketch (`src/sketch.rs`) |
| Splitmix64 (Vigna) | C | public domain | https://prng.di.unimi.it/splitmix64.c | generator (`src/rng.rs`) |
| Numerical Recipes (Press et al.): `gser`, `gcf`, `betai`, `betacf` | C | proprietary (not open source) | https://numerical.recipes | **suspected**: incomplete gamma / beta (`src/special.rs`) |
| Acklam's inverse normal cdf | n/a | free-use statement on the author's page | author's web page (2003) | `norm_ppf` |
| Welford, Chan et al., Wilson, McNemar, Welch, Efron | papers / textbooks | n/a | see ATTRIBUTION.md | moments, intervals, tests |

## What the implementers read (owner-stated, UNVERIFIED)

Papers and textbooks. No record exists of whether any upstream source was consulted.

## Verification performed for this audit

1. Searched `src/` and `examples/` for `ported`, `adapted`, `based on`, `derived from`, `copied`, `vendored`, `http`,
   and for named upstream sources: no copy notices, no vendored directories.
2. Compared `src/special.rs` structure against the well-known Numerical Recipes routines from memory of their
   published structure (no upstream text was fetched or diffed): the series / modified-Lentz split, the switch at
   `x < a + 1` and `x < (a+1)/(a+b+2)`, the constants `EPS`, `FPMIN`, `MAX_ITER` and the names `qab`, `qap`, `qam`,
   `bt`, `del` match. **Result: structurally identical; clean-room status cannot be stated for this file.**
3. `src/rng.rs` carries the reference first output for seed 0, which only shows the algorithm is correct; it does
   not show independence from Vigna's C file (public domain, so no licence issue).

## Owner actions

Replace or independently re-derive `gamma_pq`, `beta_inc` and `beta_cf` from the underlying mathematics (DLMF
8.17, 8.9) or an open-source implementation, then re-run the existing tests (they check against independent
references and would still apply).
