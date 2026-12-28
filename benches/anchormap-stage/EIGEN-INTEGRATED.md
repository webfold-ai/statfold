# Exact eigen-layout integration

True source merge of bounded PCA b6f709ed67c15cffd64557b62f19cfddd0a4e171 and exact column-major eigensolver 23e6ab24956ae0d2e79acc5fff12c1581291a45f. This preserves the compiled mixed-radix plan, PCA dual branch, and upstream-stage receipts. Only the eigensolver patch/test and peer benchmark artifacts were appended, not an overwrite of the PCA module. Integrated owner `cargo test --offline --all-targets`: 98 passed, 0 failed. Release example binary SHA256 7a0bfcbaae35c35c9ac5c1fd51a3f587f12650b0fd1d11077ee8c89170514ef2.

All four previously frozen label-free cohorts replayed on logical CPU2 with six repetitions; byte-for-byte output matches original eb6a5 and geometry decision counts unchanged. Warm medians of runs 1..5: digits 1842.633 ms, S-curve 153.031 ms, wine 55.040 ms, hierarchy 531.226 ms; no isolated paired speed or overall superiority claim from these concurrent runs. Peer paired isolated stage and full-fit speed evidence remains in EIGEN_LAYOUT.md. No scoring rerun is necessary for identical embeddings.

```
dataset digits input_sha a627aed550b0b29bf76a981bc1ecbab5ef775aac454c94154f20ec9f61a04c83
round=0 ms=1852.396633 exact=0 grid=375 split=231 outlier=0 max_grid=144
round=1 ms=1839.185125 exact=0 grid=375 split=231 outlier=0 max_grid=144
round=2 ms=1966.449841 exact=0 grid=375 split=231 outlier=0 max_grid=144
round=3 ms=1972.115386 exact=0 grid=375 split=231 outlier=0 max_grid=144
round=4 ms=1817.259015 exact=0 grid=375 split=231 outlier=0 max_grid=144
round=5 ms=1842.633417 exact=0 grid=375 split=231 outlier=0 max_grid=144
wall_s 11.32506255599992 peak_child_rss_KiB 19116 output_sha aa9d9ee32c4443bbbd8de0506fda51a6e1d55bbc8102daa762391ee176fb5d6f
dataset scurve256 input_sha 5f056c1928bc686b68d2a8d418f600591f2d42777502fe5f7057eefd32511de8
round=0 ms=204.796336 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=1 ms=153.030844 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=2 ms=141.254707 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=3 ms=157.785769 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=4 ms=159.448489 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=5 ms=146.982230 exact=375 grid=0 split=0 outlier=0 max_grid=0
wall_s 0.9776993489999768 peak_child_rss_KiB 10752 output_sha 7d65c3ee4a574db30c93d5736b688849d73705f8650cb7ca722f37a3b85163ca
dataset wine178 input_sha ce0901cfb25fa1ab7791a47632b40d367d82a8a9918f2d45f2eb70a4a22f6856
round=0 ms=56.883556 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=1 ms=54.755701 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=2 ms=55.795214 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=3 ms=51.965766 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=4 ms=56.269360 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=5 ms=55.039780 exact=375 grid=0 split=0 outlier=0 max_grid=0
wall_s 0.368158250000306 peak_child_rss_KiB 10752 output_sha 603f52f49fef98acfc6a94407d84a5ac958980d15915fe36b67d2c41380d6363
dataset hierarchy512 input_sha 3a4c74277d4fd0f0a979fa972a98454a85bb00bf3e7b6dd76467c05289988cb7
round=0 ms=380.838616 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=1 ms=363.646637 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=2 ms=600.209185 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=3 ms=532.395873 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=4 ms=524.321783 exact=375 grid=0 split=0 outlier=0 max_grid=0
round=5 ms=531.225784 exact=375 grid=0 split=0 outlier=0 max_grid=0
wall_s 2.9865242719997696 peak_child_rss_KiB 10752 output_sha cede35cdcf3f030a415d07667c8608fa77257dcd5704aaecfc462495da4d2582
```
