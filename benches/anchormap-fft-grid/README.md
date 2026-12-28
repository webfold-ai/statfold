# Bounded native 2-D FFT-grid repulsion (unsplit, all inliers)

AnchorMap source revision 3739f4a4a420c603f40defa75b276526e3e6fa11,
original BSD-3-Clause in LICENSE-ANCHORMAP. Original pocketfft notice retained
in LICENSE-POCKETFFT for the upstream oracle; no pocketfft source or binaries
are copied into this crate. Native code is independent bounded radix-2
complex FFT, R2C/C2R half-plane, no external dependencies. Cached Apeiron
has WHT/Givens butterflies, not a compatible complex Fourier convolution
transform; no forced dependency on unrelated transforms.

`GridSpec::covering(points,fft_size)` implements original all-inlier
bounding-box coverage, 5% geometric spacing rung and G=N/2−2. Explicit
radix2 N64..512 only, points2..100,000, finite coordinate magnitude≤1e6.
No hidden fallback or automatic size/quality decision. Quadratic Lagrange
spreading to density and two coordinate-weighted channels, stable linear
row buckets, two Student-t grid kernels, R2C Parseval Z, half-spectrum
product scale, C2R readback of only needed rows, grouped self subtraction.
The GridPlan reuses kernel spectra for its admitted spec; stale geometric
coverage refused, no global cache. No P3M near/far, robust outliers,
non-radix2 sizes, adaptive selector, FFT fitting loop integration or 3D.

Executed actual owner statfold locked offline lib79/79 (3 new tests).
Independent asymmetric dense cyclic convolution, direct nine-node
interpolated pair reference and degenerate/boundary refusals pass.
Actual pinned upstream C++ stage compiled with original source prefix
through repulsion + original FFT2/pocketfft headers, GCC -O2
-ffp-contract=off, one OpenMP thread; wrapper selects exact same N,
robust/P3M/exact dispatch off, no change to its interpolation. Native
Cargo release profile, one thread. Ten matched cases from n128 to8192,
N64/128/256, alpha0.5/1/2.5, shifted and coincident coordinates.
Maximum relative normalizer error 1.343e-7, absolute force error 3.046e-7,
relative RMS force error 2.387e-5 vs C++ stage. Same candidate output
across repeated steps. No fit or incumbent end-to-end claim.

Warm medians from five repeats on the same fixed map after preparation:
| n | FFT N | Native grid ms | C++ grid ms | Native exact pair ms |
|---:|---:|---:|---:|---:|
|128|64|.099188|.057767|.014962|
|512|64|.151236|.076154|.225536|
|2048|128|.615227|.359716|3.380160|
|4096|128|.915986|.418083|17.538462|
|8192|128|.881615|.680235|not admitted by native exact API|

Native grid still slower than optimized upstream C++ (one-thread stage).
Compared with native exact stage, n2048 ~5.5x and n4096 ~19.1x faster,
but **approximation differs from exact pair**: relative RMS force error
27.13% and 24.74% on this deliberately fixed grid, respectively (relative
Z error .1195% and .0919%). Coarse N64 n128/n512 RMS force errors versus
exact 306.9%/250.7%, so this is not interchangeable with exact repulsion.
Use upstream selector/near-far/robust handling plus fit-level validation
before mounting; do not choose smaller FFT size to claim speed. No
accuracy tuning. Cold setup, individual warm samples and exact diagnostics
in RESULTS.log. Timing noisy on shared host; no claims across other
cohorts, hardware or process startup.

Reproduce with an immutable local clone of upstream revision above:
```sh
cargo test --offline --locked --lib
cargo build --offline --locked --release --example anchormap_fft_grid_bench
root=$PWD
python benches/anchormap-fft-grid/build_oracle.py /path/to/pinned/anchormap /tmp/fft-oracle
cd /tmp/fft-oracle
"$root/target/release/examples/anchormap_fft_grid_bench" 4096 128 1 6 normal --exact
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$root/benches/anchormap-fft-grid/compare.py" 4096 128 1 exact
```
Omit --exact for n>4096; last compare arg only “exact” for exact diagnostic.
The optional translated fixture mode is shift; degenerate is same. External
Python is solely the C++ result comparator, not production algorithm.
