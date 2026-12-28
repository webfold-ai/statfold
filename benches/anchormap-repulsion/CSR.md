# Immutable CSR admission reused across optimizer steps

Base f7cdaf61daa7f1b1cdbf48ca1a89d9aa39247378, the actual merged
centre-initializer + symmetric-repulsion owner branch. Only attraction's
fixed graph admission is moved out of the repeated fit loop, with a private
`AdmittedCsr<'a>` borrowing the immutable validated normalized graph and
its row count. The public attraction entry validates graph on every call.
All fit iterations still validate dynamic point count, finite coordinates,
positive finite alpha and finite output; no unchecked indexing or changed
arithmetic. The original 375-iteration attraction/repulsion/LMC/update
schedule and fixed output bits remain unchanged.

Prior repulsion-optimized profile n128: attraction 5.7–5.9 ms, repulsion
5.9–6.9 ms, LMC/setup 8.3–10.2 ms, step 1.2–1.4 ms over 375 iterations.
Graph is immutable for all 375. A separate exploratory LMC static-moment
cache gave no meaningful speed improvement; excluded entirely.

Actual unchanged fixed fixture direct rustc 1.97.0 release -O, identical
parameters, six to eight alternating before/after processes (final wrapper
eight pairs, two fits each). Second-fit warm timing, and whole process wall:

| n | old warm median | new warm median | old wall two fits | new wall |
|---:|---:|---:|---:|---:|
|128|19.0651605 ms|17.7055755 ms|41.392343 ms|38.944757 ms|
|512|147.728440 ms|138.426886 ms|294.720724 ms|299.110081 ms|

Warm speedup 1.077× / 1.067×; wall improvement only n128. Shared host
noisy, n512 wall slightly regressed. No generalized speed or external
baseline win claim. Paired warm samples:
- n128 baseline: 17.460277,21.212419,18.627071,19.298298,18.781869,22.758090,18.832023,21.264626.
- n128 new: 19.141668,17.429777,17.361663,17.348624,17.981374,15.895820,18.792545,24.141992.
- n512 baseline: 143.988169,147.881613,320.612911,164.607979,150.263867,132.309081,147.575267,147.559940.
- n512 new: 134.233109,137.014991,151.157982,151.402238,124.954413,172.237576,133.281685,139.838781.

All 375-step supplied-initial embeddings byte-identical, all paired repeats:
n128 SHA256 889e7aa492ce8509815092b83d34a600b8a7a9f1caf52a6dc468cd437cea14fb;
n512 f9db3f281b3c64c37aa7721a1e3a09f66aeef4aaa5df16b132695329dfa21db4.
Actual integrated centre-initializer six repeats also byte-identical to prior
SHA256 d13565c04ea446d2d1f196b346c9d7acf8ec917740a10783bb03f061903a8a16.
The admitted attraction path bitwise matched an independent prior scalar loop
on 192 generated cases. Invalid dynamic row count, nonfinite input,
invalid alpha and malformed CSR are still refused. Full actual owner
`cargo test --offline --locked --lib`: 76/76; 10/10 focused; original
portable C++ stage comparison all 10 gates passed, original 125-step
stage outputs byte-identical. Reproduce using prior
`examples/anchormap_repulsion_bench.rs` for both commits.

## Independent score of actual centre-init arm (not a parameter search)

Same n128×8 X as original metrics (SHA d4afdb8c7686d88362dfffb7dc30b9b9f7b8b38aea45fbf62ea7a72dd67bf47f),
375 iterations, exact integrated native-centred output d13565c0… above.
Native scorer 4c2149def996b1174e61e41169c70fe83dcbce69, no labels, full
10-NN and all 128 DEMaP sources, average-rank Spearman. Same results
before and after immutable CSR admission (byte-identical embedding).

| actual method | recall | LCMC | trust | continuity | Spearman | DEMaP |
|---|---:|---:|---:|---:|---:|---:|
| supplied initial native subset 375 |.411719|.332979|.841236|.775903|.480152|.404978|
| native centre-initialized subset 375 |.385156|.306416|.817729|.770264|.472104|.389836|
| AnchorMap CPU 0.3.0 defaults |.460156|.381416|.886410|.786424|.455247|.362670|

Centre initialization did not improve this one fixture. It retains better
two global scores, but loses local scores to actual CPU AnchorMap here.
No tuning, no full upstream objective or quality claim.
