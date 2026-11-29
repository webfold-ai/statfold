# Contributing

This is a preview, research-grade repository: no stability, compatibility or support guarantee.

- Build and test: `cargo test --release`; also run `cargo fmt --all -- --check` and
  `cargo clippy --all-targets -- -D warnings` (the same checks CI runs).
- Keep the crate dependency-free and `#![forbid(unsafe_code)]`.
- Do not add performance numbers to docs without a reproducible receipt, a control and a same-data baseline.
- Do not paste code from other projects without recording its source and licence in `ATTRIBUTION.md`.
- By submitting a contribution you agree it is licensed under Apache-2.0 (section 5 of the licence).
- Security issues: see `SECURITY.md`, not a public issue.
