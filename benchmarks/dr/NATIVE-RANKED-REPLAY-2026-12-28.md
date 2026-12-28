# Native ranked candidate: independent frozen-cohort replay

Native source: [0a998f116cdaba9afb8b9cb06c864aed242eda10](https://github.com/webfold-ai/statfold/commit/0a998f116cdaba9afb8b9cb06c864aed242eda10), ranked source-derived small-map variant. This is **not** the full default AnchorMap port: polish, teleport, high-dimensional PCA and FFT are not implemented in this arm. No labels were supplied to fitting. Both cohorts were frozen before incumbent fitting, and are now exposed; no further tuning on them may count as fresh acceptance.

The independent Statfold scorer and SciPy oracle from this branch used the unchanged 1797×64 digits and 256×3 S-curve inputs and fixed DEMaP source selection. Native six repetitions per cohort were reported bit-exact by the native-run owner; the supplied f32 outputs were validated for shape, finiteness and exact SHA-256. All metrics are higher-is-better. Centroid correlation is not applicable to unlabeled S-curve.

| Metric | Digits native ranked | Digits AnchorMap 0.3 CPU | S-curve native ranked | S-curve AnchorMap 0.3 CPU |
|---|---:|---:|---:|---:|
| kNN recall (k=10) | .5839732888146911 | .5800779076238175 | .8171875 | .836328125 |
| LCMC | .5784053600841789 | .5745099788933052 | .7779718137254902 | .7971124387254902 |
| Trustworthiness | .9922596225255208 | .992625623739694 | .9963844854469854 | .9942340176715176 |
| Continuity | .982358035525889 | .9814132169951135 | .9911252598752599 | .9920900467775468 |
| Global Spearman | .6431153229464179 | .6057122529831068 | .9241919738988325 | .9336796404090547 |
| Centroid Spearman | .8077733860342556 | .8137022397891963 | n/a | n/a |
| DEMaP | .6295960200767834 | .6829397078586433 | .9543503589443046 | .9241576885532833 |
| Reachable positive DEMaP pairs | 538800 | 538800 | 65280 | 65280 |

Independent numerical maximum absolute difference: digits 4.662048525005957e-12, S-curve 1.1102230246251565e-16. Exact native score-file SHA-256 digits 22528e8fb46c1c0ddc96b839e66816677461d283ab566d1aad874a3fdf54b024, S-curve c7ac4a55b0adc9e9b74d3ceac2b2ee51cfecfedae5fca3789ff0bd5a1e683489.

Native embedding SHA-256 (not redistributed): digits 7f1078f505bd776db741bde1cefdc2a16613f5559a5e03e132fe3e62d40a3a96; S-curve 6c32cd0145d31a641f2ea54ee105e48b7ce759123b33f2188ca5689a4c3036dd.

Timing from native-run owner, same logical CPU index 2, one-thread protocol; score computed independently later on CPU3. Warm digits native 2453.99/2207.32/2419.85/2485.80/2704.85 ms (median2453.99), incumbent473.941 ms; native **5.18× slower**. S-curve native80.786/78.714/74.688/70.885/66.108 ms (median74.688), incumbent36.090 ms; native **2.07× slower**. Native owner reported cumulative child high-water RSS 20520KiB digits/8064KiB S-curve; incumbent Python process high-water RSS85920/72728KiB. These are different process boundaries, not a measured kernel-allocation reduction. No overall win: recall/global Spearman improve on digits while DEMaP deteriorates; S-curve trust and DEMaP improve while recall and continuity deteriorate. Reproduce on a future disjoint held-out cohort before acceptance.

UMAP/openTSNE acquisition attempt did not return official PyPI metadata within a bounded attempt and was cancelled. No unsupported comparison. NCVis+ not available.

Native-run owner additionally preserved exact first fit 2721.408964ms digits and 82.825553ms S-curve; whole six-fit process wall15.050069113s and .468180273s respectively, reported child RSS as above. Runner source SHA-256 fb1e9fb8760b4c6a8a49e5875c8f0a39f70655607ffb8cf2c3d9c8355a29ce98; rustc optimized (`-O -C lto=fat -C codegen-units=1`). The full six times were digits 2721.408964,2453.990558,2207.317538,2419.853081,2485.803997,2704.847594; S-curve 82.825553,80.785975,78.714186,74.688368,70.884998,66.108319 ms.
