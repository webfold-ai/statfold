# Bounded CPU repulsion selector, robust box and P3M

Source: AnchorMap @3739f4a4a420c603f40defa75b276526e3e6fa11,
`anchormap/_params.py`, `_cpu.py` and `_native/anchor_native.cpp`
(original licenses in LICENSE-ANCHORMAP and LICENSE-POCKETFFT). Existing
opt-in unsplit grid stage b9d2c459 extended through mixed even 2/3/5 FFT
sizes, source-specific full-vs-robust 0.5/99.5% box + margin, exact
outlier interactions, P3M cell occupancy/pair model and smoothstep
far/near complement. Cost coefficients, source-specific 2/3/5 size
ladder, exact threshold, cooldown seven calls, and near/robust policy
follow original code, not tuned to any cohort. Selector owns fit-local
state and up to eight spectra plans keyed by size/spacing/split. The
default standard CPU config starts cell1.5, cap2048, exact_n2=20,000,
robust on, P3M(2,6,2); caller updates cell to0.75 at original schedule
point .9. Same explicit source policy; **this is not default fit dispatch**.

Bounded native implementation accepts finite coordinate points 2..100,000,
selected smooth grid size ≤512 and selected exact n≤4096. Unsupported
selected branch/extent and >100m near/outlier correction pair quota refuse
rather than switching to another approximation. Native mixed-radix
FFT independent of pocketfft, no bitwise equivalence claim. Source's
actual C++ stage can support larger sizes; those remain unqualified here.

Actual locked offline full owning library 82/82. Mixed FFT checked
independently against direct dense cyclic convolution N8/12/18/30.
Three added selector tests: exact source nine-call cooldown, unsplit,
forced split/robust outliers/standard split, unsupported extent/refusals.
Actual original C++ prefix through repulsion compiled and run one
thread (with only diagnostic integer chosen-N inserted), exact blob
hashes and code retained in reproducible oracle builder.

27/27 matched mode, grid size, outlier count and cooldown comparisons,
force+Z final step on each fixed map. Native exact n128 bitwise matches,
max relative Z2.468e-8, max absolute force2.387e-9, max relative RMS1.196e-5
across five cases. Raw times in RESULTS.log. Warm medians (ms,
first call excluded):

| n / fixture | Source-selected mode | Native | C++ |
|---|---|---:|---:|
|128 generated|exact|.0155|.0190|
|2048 generated|N90 grid unsplit|1.288|.2199|
|2048 forced r0=-2|N72 P3M|2.136|3.355|
|2048 forced r0=-2, 6 outliers|N120 P3M|3.545|1.957|
|8192 scale4, standard|N256 P3M|8.261|4.486|

Only two warm samples per P3M case, shared host noisy;
do not infer an incumbent speed win from one timer region.
Mixed grid and standard split remain slower. No full-fit quality claim.

Run:
```sh
cargo test --offline --locked --lib
cargo build --offline --locked --release --example anchormap_selector_bench
root=$PWD
python benches/anchormap-selector/build_oracle.py /path/to/pinned/anchormap /tmp/selector-oracle
cd /tmp/selector-oracle
"$root/target/release/examples/anchormap_selector_bench" 2048 1 outliers 3 -2 20000
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$root/benches/anchormap-selector/compare.py" 2048 3 -2 20000
```
Other cases: 128 1 normal 9 2 20000; 2048 1 normal 9 2 20000;
2048 1 normal 3 -2 20000; 8192 4 normal 3 2 20000.
C++ score harness external Python only, native actual runtime Rust.
