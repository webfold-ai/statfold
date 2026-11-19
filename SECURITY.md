# Security policy

`statfold` computes statistics by folding. Every accumulator is a monoid with
an exact inverse (`push`, `merge`, `unmerge`), the crate is
`#![forbid(unsafe_code)]`, and it has no dependencies at all.

## Threat model

There is no parsing, no I/O and no allocation strategy an attacker controls.
The surface is therefore arithmetic, and the realistic issues are:

1. **Catastrophic cancellation in `unmerge`.** Unmerging a very large part
   from a very large accumulator is exact in principle but loses precision in
   floating point when the remainder is many orders of magnitude smaller than
   what was merged in. If you need bit-exactness across an unmerge, merge the
   complement instead of unmerging the part. This is a documented property of
   the arithmetic, not a vulnerability.
2. **Unbounded accumulator growth.** A caller that folds unbounded input grows
   its accumulators proportionally to the cardinality of the keys it folds on.
   Bound the key space at the call site.
3. **Division by zero on an empty fold.** The derived statistics (mean,
   variance, ...) are defined only once at least one observation has been
   folded. The API makes the empty case explicit rather than returning `NaN`
   silently; do not bypass it.

Because the crate is dependency-free, the usual dependency-vulnerability class
does not apply. A compromised build of *this crate* is the whole risk, which is
why the source is short enough to read in one sitting.

## Reporting a vulnerability

Email **`security@ptyktos.com`**. For non-sensitive issues, open a public issue
at https://github.com/webfold-ai/statfold/issues.

## Response targets

| Severity | First response | Fix target |
|---|---|---|
| Critical (wrong result without error, memory unsafety) | 24h | 7d |
| High (silent precision loss beyond the documented case) | 48h | 30d |
| Medium / Low | next release window | next release window |

These are internal targets, not contractual SLAs.

## Supported versions

Pre-1.0: only the latest `main` receives fixes.
