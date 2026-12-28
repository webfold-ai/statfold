# Exact candidate-tiled nearest neighbours

Parent 4f011ff899fc30352a5ee86e22faecea8d3eeed1. The exact native squared-distance kernel used by affinity now holds eight independent candidates in a feature-major tile. Each lane still adds the same squared f32 differences in feature order. No reassociation, FMA, norm-dot identity, approximate index, modified tie order or new dependency. The compiler emits packed add/sub/mul on the tested x86_64 target; portable scalar compilation remains valid. Additional bounded workspace is ceil(n/8)*d*8*sizeof(f32), at most 64 MiB under the existing n,d≤4096 admission; no memory-reduction claim.

Locked native owner tests: 104/104 including 48 independent fully sorted scalar comparisons (signed zero, duplicate rows, odd tails, multiple feature counts), all distance bits exact and unchanged overflow/nonfinite refusals.

Synthetic stage runs with the included example, one CPU, release opt-level3/LTO, six runs each, warm last five median in milliseconds. All complete ordered IDs and f32 distances are byte-identical:

|n,d|Original|Tile|
|---|---:|---:|
|128,8|.187789|.148190|
|513,3|2.784129|1.480796|
|1797,64|90.988192|31.347976|
|1025,128|51.502293|16.632235|
|2048,64|101.009988|50.425044|

Different runs on shared executor; small-case variability high. No asymptotic change; O(n²d) exact arithmetic, partial selection unchanged. Build both original and this revision with cargo build --release --offline --locked --example knn_tile (copy the unchanged example into parent), run the same arguments N D OUTPUT, compare bytes. No evaluation outcomes used for design or tuning.

Frozen prior public sklearn digits input replay only, unchanged complete selected+leading+polished fit, three paired processes with two rounds each. Original warm 1341.399 / 1485.654 / 1559.162 ms; tiled 1411.324 /1491.543 /1404.006 ms. Median 1485.654→1411.324ms (1.053×; variable, not a competitive win). All six paired outputs equal byte-for-byte, SHA256 aa9d9ee32c4443bbbd8de0506fda51a6e1d55bbc8102daa762391ee176fb5d6f, identical selector and solver path. No new data or labels stored here. No claim of upstream full-speed parity; earlier actual upstream warm ~474ms. Existing LMC, polish, exact high-dimensional neighbor complexity and software FFT remain distinct costs.