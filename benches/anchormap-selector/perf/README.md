# Compiled mixed-radix FFT schedule

Parent 92877cb057efeeba8fd0b5519e127820ea19c4f3. No selector, force,
split, grid-size, output format or fitting behavior changes. This compiles
the existing recursive decimation topology per cached plan into a
digit-permutation and inner-to-outer contiguous butterfly schedule with
the original twiddle-table entries and identical arithmetic order.
No per-transform recursion, repeated modulo or twiddle-index arithmetic.
Plan memory adds O(N * max radix²) schedule entries; radix-2 plan path
unchanged. Native bounded zero-dependency implementation, no new SIMD,
no approximation and no parameter changes.

Actual profile before: n2048 N90 spread52–71µs, FFT forward435–545µs,
products+inverse396–1153µs, readback33–36µs. n8192 N256 power2
P3M other work dominates, so no reason expected to improve that arm.

All 30 non-power-of-two supported even 2/3/5 sizes N64..512 were tested
both forward and inverse against the frozen previous recursive scalar
implementation (60 exact f32 bit comparisons of every transform value).
Full owner locked offline library 83/83. Four frozen full selector
stage fixtures: output force bytes, normalization f64 bytes and mode/
cooldown log byte-identical in all paired runs. All 27 original C++
mode/grid/outlier/cooldown checks and five final numerical gates repeat.

Eight interleaved process pairs, six steps per process, median of each
process's five warm steps (then median across eight), same fixture and
Cargo profile. Cold includes selector setup/first step. Wall includes
six steps and process. Raw samples/sha digests retained.

| Source-selected fixture | warm old ms | warm new ms | cold old/new ms | wall old/new ms |
|---|---:|---:|---:|---:|
| n2048 N90 unsplit |1.088348|.927433|1.666656/1.354055|10.0390/9.3545|
| n2048 N72 P3M |2.032812|1.910294|2.542682/2.425367|15.9609/16.0983|
| n2048 N120 P3M + robust outliers |2.978392|2.514911|4.134907/3.180058|22.6165/18.5593|
| n8192 N256 power2 P3M (unchanged implementation) |6.068505|6.419514|7.757519/8.436923|44.7221/48.6943|

Measured modest 1.17x/1.06x/1.18x warm for mixed cases; wall unchanged
on N72, power2 control noisy and slower. No general performance or
incumbent win claim. C++ original still faster on mixed paths. Tests and
timing preserve exact prior results, not a new accuracy claim.

Re-run using the preceding selector example and pinned C++ oracle:
```
cargo test --offline --locked --lib
cargo build --offline --locked --release --example anchormap_selector_bench
```
The paired script expects perf-base/perf-new completed owning builds and
two empty working dirs perf-base-run/perf-new-run in its current dir.
No external package acquisition is required.
