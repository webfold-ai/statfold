# Exact tiled kNN integration

True merge of NumPy setup source 9d3c3625bf383a7d4e2bb3fb09ab4b4fe5ac936a and exact tiled kNN 2e96c4fce9b3b1eb4b317dcb5dfc9d2b5be0c0d0; disjoint source changes, no defaults changed. 109/109 actual owner all-target tests (locked, offline), release leading benchmark binary SHA256 b80cc210db09cc98efd89fcb13d7f3ad2fc1661078d21db8601f85909d4f20d6. Replayed the unchanged explicit leading fit (NOT new NumPy setup opt-in) on four previously frozen label-free cohorts, CPU2, six runs. All four output bytes compare exact before/after, identical mode/path receipts. Replicated isolated kernel speed receipt in KNN_TILE.md; concurrent full fit timings noisy, no blanket gain claim. Warm medians digits1423.958ms, S-curve101.840ms, wine70.899ms, hierarchy342.863ms. No quality rescore necessary for unchanged bytes, no held tuning.

```
digits
input_sha a627aed550b0b29bf76a981bc1ecbab5ef775aac454c94154f20ec9f61a04c83
round=0 ms=1452.309230 exact=0 grid=375 split=231 outlier=0 max_grid=144 mds=[Krylov { basis: 16, relative_residual: 1.679439353950728e-11, relative_gap: 0.0942822896697794 }, DenseSmall]
round=1 ms=1373.385454 exact=0 grid=375 split=231 outlier=0 max_grid=144 mds=[Krylov { basis: 16, relative_residual: 1.679439353950728e-11, relative_gap: 0.0942822896697794 }, DenseSmall]
round=2 ms=1423.958003 exact=0 grid=375 split=231 outlier=0 max_grid=144 mds=[Krylov { basis: 16, relative_residual: 1.679439353950728e-11, relative_gap: 0.0942822896697794 }, DenseSmall]
round=3 ms=1520.377499 exact=0 grid=375 split=231 outlier=0 max_grid=144 mds=[Krylov { basis: 16, relative_residual: 1.679439353950728e-11, relative_gap: 0.0942822896697794 }, DenseSmall]
round=4 ms=1395.512176 exact=0 grid=375 split=231 outlier=0 max_grid=144 mds=[Krylov { basis: 16, relative_residual: 1.679439353950728e-11, relative_gap: 0.0942822896697794 }, DenseSmall]
round=5 ms=1479.610986 exact=0 grid=375 split=231 outlier=0 max_grid=144 mds=[Krylov { basis: 16, relative_residual: 1.679439353950728e-11, relative_gap: 0.0942822896697794 }, DenseSmall]
wall_s 8.655058275999863 peak_child_rss_KiB 19032 output_sha aa9d9ee32c4443bbbd8de0506fda51a6e1d55bbc8102daa762391ee176fb5d6f
scurve256
input_sha 5f056c1928bc686b68d2a8d418f600591f2d42777502fe5f7057eefd32511de8
round=0 ms=106.612593 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=1 ms=101.839943 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=2 ms=96.845692 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=3 ms=87.917632 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=4 ms=103.593313 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=5 ms=104.695052 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
wall_s 0.6050883270002032 peak_child_rss_KiB 11136 output_sha 7d65c3ee4a574db30c93d5736b688849d73705f8650cb7ca722f37a3b85163ca
wine178
input_sha ce0901cfb25fa1ab7791a47632b40d367d82a8a9918f2d45f2eb70a4a22f6856
round=0 ms=66.408227 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=1 ms=72.697891 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=2 ms=94.264316 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=3 ms=70.898903 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=4 ms=57.076501 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
round=5 ms=57.307395 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[DenseSmall, DenseSmall]
wall_s 0.4262064970000665 peak_child_rss_KiB 11136 output_sha 603f52f49fef98acfc6a94407d84a5ac958980d15915fe36b67d2c41380d6363
hierarchy512
input_sha 3a4c74277d4fd0f0a979fa972a98454a85bb00bf3e7b6dd76467c05289988cb7
round=0 ms=328.922867 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[Krylov { basis: 16, relative_residual: 4.105437766395227e-14, relative_gap: 0.08052985125390612 }, DenseSmall]
round=1 ms=346.341489 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[Krylov { basis: 16, relative_residual: 4.105437766395227e-14, relative_gap: 0.08052985125390612 }, DenseSmall]
round=2 ms=338.022527 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[Krylov { basis: 16, relative_residual: 4.105437766395227e-14, relative_gap: 0.08052985125390612 }, DenseSmall]
round=3 ms=342.863038 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[Krylov { basis: 16, relative_residual: 4.105437766395227e-14, relative_gap: 0.08052985125390612 }, DenseSmall]
round=4 ms=342.607538 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[Krylov { basis: 16, relative_residual: 4.105437766395227e-14, relative_gap: 0.08052985125390612 }, DenseSmall]
round=5 ms=418.801531 exact=375 grid=0 split=0 outlier=0 max_grid=0 mds=[Krylov { basis: 16, relative_residual: 4.105437766395227e-14, relative_gap: 0.08052985125390612 }, DenseSmall]
wall_s 2.130787220000002 peak_child_rss_KiB 11136 output_sha cede35cdcf3f030a415d07667c8608fa77257dcd5704aaecfc462495da4d2582
```
