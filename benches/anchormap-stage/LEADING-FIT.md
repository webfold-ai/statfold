# Explicit leading-MDS fit mount

Based on the actual leading-MDS stage at 685917bc250a0c72042eed6d3851b6d4955464ad. This is a new explicit selected fit and polished fit API; existing callers remain dense. Only the common MDS seed function is parameterized. Every invocation (geometry quality probe(s) and centre seed) reports DenseSmall (n<=64), Krylov with basis, residual and gap, or DenseFallback; no unsupported solver fallback is concealed. The stage is not byte-equivalent above64; no benchmark tuning or blanket default.

Owner source (zero dependencies, locked offline): 102/102 tests passed including deterministic mounted larger geometry receipts and small exact selected-fit byte parity. Release example SHA256 236290bf353f93cbd22cbdb9a27186b675854d4a633e83e9f2dbaa013f068ca5. Frozen four-cohort replay pending restore after executor reset; no full benchmark result claimed here.
