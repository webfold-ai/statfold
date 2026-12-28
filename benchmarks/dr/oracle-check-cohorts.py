"""Independent exact CPU score check for frozen full cohorts and fixed DEMaP sources."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

p = argparse.ArgumentParser()
p.add_argument("high", type=Path)
p.add_argument("low", type=Path)
p.add_argument("scorer", type=Path)
p.add_argument("sources", type=Path)
p.add_argument("--labels", type=Path)
a = p.parse_args()
x = np.loadtxt(a.high)
y = np.loadtxt(a.low)
sources = np.atleast_1d(np.loadtxt(a.sources, dtype=int))
labels = np.loadtxt(a.labels, dtype=int) if a.labels else None
n = len(x)
k = 10
h, l = cdist(x, x), cdist(y, y)
np.fill_diagonal(h, np.inf)
np.fill_diagonal(l, np.inf)
hi = np.argsort(h, kind="stable", axis=1)[:, :k]
lo = np.argsort(l, kind="stable", axis=1)[:, :k]
recall = sum(len(set(i) & set(j)) for i, j in zip(hi, lo)) / (n*k)
def trust(other, neighbours):
    penalty = sum(max(int(np.count_nonzero(other[i] < other[i,j])) + 1-k, 0)
                  for i, row in enumerate(neighbours) for j in row)
    return 1-2*penalty/(n*k*(2*n-3*k-1))
upper = np.triu_indices(n, k=1)
graph = csr_matrix((h[np.arange(n)[:, None], hi].ravel(),
                    (np.repeat(np.arange(n), k), hi.ravel())), shape=(n,n))
geo = dijkstra(graph, directed=False, indices=sources)
ok = np.isfinite(geo) & (geo > 0)
metrics = [recall, recall-k/(n-1), trust(h,lo), trust(l,hi),
           spearmanr(h[upper],l[upper]).statistic]
native_indices = [2,3,4,5,6]
if labels is not None:
    cats = np.unique(labels)
    hc = cdist(np.stack([x[labels==c].mean(0) for c in cats]),
               np.stack([x[labels==c].mean(0) for c in cats]))
    lc = cdist(np.stack([y[labels==c].mean(0) for c in cats]),
               np.stack([y[labels==c].mean(0) for c in cats]))
    iu = np.triu_indices(len(cats),k=1)
    metrics.append(spearmanr(hc[iu],lc[iu]).statistic)
    native_indices.append(7)
metrics.append(spearmanr(geo[ok],l[sources][ok]).statistic)
native_indices.append(8)
row = subprocess.check_output([str(a.scorer),str(a.high),str(a.low),"10","average",
    str(a.labels) if a.labels else "-",str(a.sources)],text=True).splitlines()[1].split("\t")
assert int(row[9]) == np.count_nonzero(ok)
native = np.array([float(row[i]) for i in native_indices])
assert np.isfinite(metrics).all() and np.isfinite(native).all()
diff = np.abs(np.array(metrics)-native)
print(a.low, "independent max_abs", diff.max(), "per_component", diff.tolist())
assert diff.max() < 1e-6
