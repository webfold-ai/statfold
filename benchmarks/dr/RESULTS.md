# Frozen small-fixture comparison (CPU)

128 rows × 8 features, no class labels. Shared raw little-endian f32 input
SHA256 `d4afdb8c7686d88362dfffb7dc30b9b9f7b8b38aea45fbf62ea7a72dd67bf47f`,
initial 2-D coordinates SHA256
`8e04b4a53ded71acb19d0897a462a7338b2afd5d9e72a9f1c8ba4816122cba40`.
Rust source fixture is generated independently in the algorithm candidate,
not fitted to observed evaluation scores. Native embedding fixed before scoring.
All methods receive exact same rows; no labels. Full exact 10-NN, mean-rank
Spearman, DEMaP all 128 explicit source rows (16,256 positive reachable pairs).
Independent SciPy/NumPy oracle agrees for all 36 defined scores within
1.11e-16 on the six embeddings.

| Actual method | recall | LCMC | trust | continuity | Spearman | DEMaP | Warm fit median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn PCA full SVD | .215625 | .136885 | .725896 | .786653 | .449687 | .312278 | .296 |
| sklearn t-SNE default | .491406 | .412666 | .882958 | .801187 | .361336 | .377695 | 260.353 |
| sklearn t-SNE shared init, p10, 375 iterations | .478125 | .399385 | .820764 | .753715 | .197234 | .207101 | 102.111 |
| AnchorMap 0.3.0 CPU defaults | .460156 | .381416 | .886410 | .786424 | .455247 | .362670 | 21.387 |
| Native small subset, 25+100 iterations | .289063 | .210322 | .739896 | .716778 | .394113 | .358597 | 20.207 single fit, not median |
| Native small subset, 25+350 iterations | .411719 | .332979 | .841236 | .775903 | .480152 | .404978 | 32.508 |

Equal iteration count does not imply equal work. Native subset lacks full
upstream group/FFT/geodesic/refinement stages; it is not a full port. Its
375-iteration result loses all four local measures and warm time to actual
default AnchorMap here, but wins both global measures on this one cohort. It
is faster than sklearn shared-init t-SNE but loses recall/LCMC. No general
leaderboard, scaling, class-order, or accuracy claim is supported by this
one synthetic matrix. No UMAP, openTSNE or NCVis+ result yet.

External Python3.12.16, numpy2.3.5, scipy1.17.0, sklearn1.8.0, one configured
CPU thread; AnchorMap0.3.0 official CPU wheel SHA256
`1a723ef2f8d1cbdddfd9fe79aa712314f38d4c94dac4c4e79f3c49b7896f302f`,
faiss-cpu1.16.1 official wheel SHA256
`244e8e0a49a947387df07315d94be3d476f643daa00edcde723815ec8abec8a3`;
both verified against official PyPI metadata. No wheel contents retained in
repo. External each six identical embeddings; durations first fit then five
warm independent fits (ms), whole process wall (s), process peak RSS (KiB):

| method | first | warm samples | wall | RSS |
|---|---:|---|---:|---:|
| PCA |18.539| .636,.351,.296,.269,.259 |1.543|145032|
| t-SNE default |265.307|287.043,260.353,237.655,251.987,269.432|3.107|148984|
| t-SNE shared|110.023|99.752,112.652,102.111,98.969,184.429|2.014|148120|
| AnchorMap|380.978|21.387,25.372,20.868,18.826,21.847|.798|72000|
| Native375|36.198|32.743,31.857,33.887,32.508,30.792|.2007|8064|

Native measurements by independent algorithm runner, process child getrusage;
external includes Python interpreter and NumPy, imports and TSV output in wall,
not fit duration. Different runtime boundaries, no memory-efficiency guarantee.
Native375 output SHA256
`889e7aa492ce8509815092b83d34a600b8a7a9f1caf52a6dc468cd437cea14fb`.
Six exactly identical native375 outputs. No score-based parameter tuning.

Re-run baseline script with a directory containing frozen x.f32 and initial.f32:
```sh
python benchmarks/dr/baseline.py fixture output pca
python benchmarks/dr/baseline.py fixture output tsne-default
python benchmarks/dr/baseline.py fixture output tsne-shared
python benchmarks/dr/baseline.py fixture output anchor
cargo build --release --example dr_score
target/release/examples/dr_score output/x.tsv output/anchor.tsv 10 average - output/sources.tsv
python benchmarks/dr/oracle-check.py output/x.tsv output/anchor.tsv target/release/examples/dr_score output/sources.tsv
```
