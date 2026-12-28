# Full-fit parity of compiled mixed-radix FFT plan
Merge exact peer 3a9c837d60a3b79c5a479434a2a346eadf4a2f76 into integrated selected ranked-polished source eb6a5acd35c43e5388e50697e7a1022265a7207a. Only peer FFT module plus its stage evidence changed. Actual full owner cargo --offline --all-targets 94/94 tests; release example built. On complete score-blind frozen datasets, CPU2, six repeats per dataset, all outputs bit-identical across the old and new source AND all repeated mode receipts exact:
- S-curve256 7d65c3ee4a574db30c93d5736b688849d73705f8650cb7ca722f37a3b85163ca, exact375.
- digits1797 aa9d9ee32c4443bbbd8de0506fda51a6e1d55bbc8102daa762391ee176fb5d6f, grid375 split231 max144.
- wine178 603f52f49fef98acfc6a94407d84a5ac958980d15915fe36b67d2c41380d6363, exact375.
- hierarchy512 cede35cdcf3f030a415d07667c8608fa77257dcd5704aaecfc462495da4d2582, exact375.
Replayed binary SHA 23bc6b12d4d0ed6af22a467da0a75bbf531b67fd68b8730cf617ea16e9ec07e6; prior f865d49811d89ece9d67a6b80c31754d75db0476d189990130a74d0247d5fe20.
Digits warm median prior2083.014627ms, new2141.215678ms, shared host noisy; no full-fit throughput improvement claim. Exact-mode datasets do not exercise FFT acceleration. Peer isolated stage speedup is qualified independently and exact. No scoring or parameter tuning in runner. No input/output bytes committed; hashes only. Source default/routing unchanged.
