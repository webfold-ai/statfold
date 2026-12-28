# Frozen native ranked + polish: second independent cohort

Native source [156ef8be3fc6b392b69c372eb9542fb9a557d853](https://github.com/webfold-ai/statfold/commit/156ef8be3fc6b392b69c372eb9542fb9a557d853), frozen before the second-cohort incumbent scores were disclosed. Matching [prefit cohort manifest](second-cohorts-2026-12-28.json) and [all 48 incumbent fits](second-incumbents-2026-12-28.json). No score-only labels used for fitting; no raw embeddings published. Both cohorts are now exposed; no subsequent tuning on them can count as fresh acceptance. This candidate is not full upstream default parity.

| Metric | Wine native | Wine AnchorMap0.3 CPU | Hierarchy native | Hierarchy AnchorMap0.3 CPU |
|---|---:|---:|---:|---:|
| Recall@10 | .6101123595505618 | .5797752808988764 | .658984375 | .6609375 |
| LCMC | .5536151844093188 | .5232781057576334 | .6394149033757338 | .6413680283757338 |
| Trust | .955419187554019 | .9444390665514261 | .9952239898036254 | .9952294971047332 |
| Continuity | .9538599827139153 | .9451685393258427 | .9954517560422961 | .9956087141238671 |
| Global Spearman | .8434125884931918 | .8478548627998942 | .9270812569545602 | .9097629455770964 |
| Centroid Spearman | 1 | 1 | .8836152452162498 | .8516014326279591 |
| DEMaP | .9017530724879836 | .9087025630247466 | .7723445217512818 | .770984213781562 |
| Reachable positive DEMaP pairs |31506|31506|9490|9490|

Independent scorer vs SciPy maximum absolute difference 2.220446049250313e-16 wine; 1.1102230246251565e-16 hierarchy. Hierarchy geodesic necessarily covers only its disconnected positive component pairs; do not compare that coverage with wine. Native fitting was reported on logical CPU2, one thread, six exact same embedding output per cohort. Wine f32 SHA256 4437b91b4d10064f03dfb12ed3c9fab4a4ef36afdd7cce1975b82cbd7ba8f569; hierarchy 4e96623942a5463f89361b47976f35b2a472cbcc06437cfc07914b4d64565780. Scoring validated shape/finiteness and hashes, ran CPU3.

Native fit timings from native-run owner: wine first53.695831ms, warm51.768406/52.79018/54.544475/53.705935/54.272729ms, median53.705935, six-fit process wall.366499459s, reported cumulative child RSS8064KiB. Hierarchy first292.246731, warm318.857736/306.353085/294.485562/308.71662/323.644882ms, median308.71662, six-fit process wall1.870994251s, RSS8924KiB. Official AnchorMap0.3 warm29.976333/107.411769ms respectively; native is **1.79× and 2.87× slower**. Native child RSS vs incumbent Python process RSS70436/73304KiB are different boundaries, not an isolated kernel allocation win. Quality improves selected metrics on both, loses others; no overall win or production availability claim.
