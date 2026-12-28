# Exact Jacobi contiguous-column working layout

Base integrated selected ranked + polish eb6a5acd35c43e5388e50697e7a1022265a7207a.
Only `symmetric_eigen` internal working layout changes; the public row-major
matrix and eigenvector results, rotation order, stopping tolerance, maximum
sweeps, diagonal expressions, f64 operation ordering and errors remain.
Transpose input exactly in place, including any initial sub-ulp asymmetry.
The rotating columns become contiguous; mirrored writes are flushed after
the disjoint pair updates; eigenvector columns likewise contiguous. Transpose
outputs back. No extra dense matrix, altered PCA dimension, new optimizer,
approximation or parameter changes.

Exact full selected fit profiled on reserved CPU7, three repetitions of
already-frozen digits input (1797×64), output identical SHA
aa9d9ee32c4443bbbd8de0506fda51a6e1d55bbc8102daa762391ee176fb5d6f
with 375 grid /231 split/0 outlier steps/max grid144. Stage microseconds:
- centre + geo: 51,418 / 59,850 / 51,942
- init quality + centre initialization: 849,280 / 860,784 / 804,671
- rotation pool: 20,910 / 27,796 / 23,742
- affinity: 182,183 / 136,569 / 142,140
- teleport + loop overhead: 294 / 193 /181
- attraction: 72,104 /60,997 /60,603
- repulsion: 646,470 /592,718 /581,931
- LMC:254,929 /221,743 /214,155
- cluster:8,268 /5,821 /6,090
- step:5,689 /5,362 /5,398
- polish:448,017 /425,684 /428,957
Full fit 2540.396/2398.018/2320.101ms with profiling. A nested separate
profile attributed n256 Jacobi eigensolve 890.693ms, SMACOF100 19.749ms;
n64 Jacobi2.400ms, SMACOF1.270ms. Eigensolve clearly dominated init.
Profiled output exact versus original record. Not a benchmark against
the earlier upstream run on another core/time.

Independent frozen old row-major eigensolve oracle vs change: 14 exact
matrix/eigenvector bit comparisons at n1,2,3,8,17,64,128, symmetric and
initial-asymmetric inputs plus zero and nonfinite refusal. Actual owner
locked offline lib94/94. Complete digits embedding and selector receipt
unchanged. Synthetic MDS non-evaluation fixture generated before
benchmark, n64/128/256,d64, same source distance/fit, five alternating
CPU7 process pairs of two fits. Second-fit warm medians:
| Centres | Before ms | After ms | First-fit old/new ms |
|---:|---:|---:|---:|
|64|2.401470|2.452496|2.463312/2.411675|
|128|19.603856|18.890385|22.535074/18.176489|
|256|618.757965|219.824589|717.608464/237.559453|

n256 2.81× on this fixture, lower n no material gain; all MDS coordinate
f64 bytes exact across arms and repetitions. Samples:
- n64 old4.530395,2.310316,2.429211,2.271918,2.401470; new2.553377,2.614327,2.452496,2.258798,2.329974
- n128 old18.807501,20.162457,26.597784,17.687894,19.603856; new16.953996,18.890385,16.616745,21.599419,20.102253
- n256 old682.079214,587.351203,618.757965,625.414164,564.088376; new241.666425,219.824589,306.441101,211.942557,209.847887
MDS f64 SHA256:
64 19d21a9faa8f383caefab4a29c95fe79f56583d628f3604d7be5d899940fa5f4;
128 726fed04613cd2ab916bce813e8fc5e7c00427a564b800a64ef079efdcdbd5db;
256 0cfecde24ef8284d9d1950e8812ed406b757a2623225a07cdbe2d2ddb030a869.

Reproduce:
```
cargo test --offline --locked --lib
cargo build --offline --locked --release --example anchormap_eigen_layout_bench
target/release/examples/anchormap_eigen_layout_bench 256 2 output.f64
```
The source benchmark is deterministic and independent of the four DR eval
cohorts. Full-fit paired results must be interpreted separately, shared
host timing noisy. Nothing tuned on observed cohort scores.

## Full selected fit paired receipt

Four alternating CPU7 process pairs, two actual complete selected+polish fits
per process, same original digits input and all parameters, uninstrumented.
Warm median 2081.074→1855.554ms (1.122×), cold median
2264.355→1838.822ms, whole two-fit process wall4344.651→3721.337ms.
All mode receipts and exact embedding bytes unchanged (same SHA aa9d9ee3).
Raw samples in fit-paired.log. Still much slower than earlier upstream
full CPU run; timing across that separate run is not a clean speed ratio.

Other three frozen cohorts replayed once exact output vs prior integrated
eb6a5: scurve256 SHA 7d65c3ee4a574db30c93d5736b688849d73705f8650cb7ca722f37a3b85163ca;
wine178 SHA 603f52f49fef98acfc6a94407d84a5ac958980d15915fe36b67d2c41380d6363;
hierarchy512 SHA cede35cdcf3f030a415d07667c8608fa77257dcd5704aaecfc462495da4d2582.
Since all four embeddings and mode counts remain exact, no classification/
DR metric changed. No quality evaluation used to select the change.
