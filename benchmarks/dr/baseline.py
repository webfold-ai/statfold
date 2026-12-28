"""Scikit-learn/optional external CPU comparators; native Rust scores all outputs."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name]="1"
import argparse, hashlib, json, resource, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser()
p.add_argument("fixture",type=Path);p.add_argument("out",type=Path);p.add_argument("method",choices=["pca","tsne-default","tsne-shared","anchor","umap"])
p.add_argument("--repeats",type=int,default=5)
p.add_argument("--n",type=int,default=128);p.add_argument("--d",type=int,default=8)
a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
x=np.fromfile(a.fixture/"x.f32",dtype="<f4").reshape(a.n,a.d)
initial=np.fromfile(a.fixture/"initial.f32",dtype="<f4").reshape(a.n,2)
inputs={k:hashlib.sha256((a.fixture/k).read_bytes()).hexdigest() for k in ("x.f32","initial.f32")}
np.savetxt(a.out/"x.tsv",x,delimiter="\t",fmt="%.17g")
np.savetxt(a.out/"sources.tsv",np.arange(a.n),fmt="%d")
if a.method=="pca":
 from sklearn.decomposition import PCA
 fit=lambda:PCA(n_components=2,svd_solver="full").fit_transform(x)
elif a.method.startswith("tsne"):
 from sklearn.manifold import TSNE
 fit=lambda:TSNE(n_components=2, random_state=0, n_jobs=1, **({"init":initial.copy(),"perplexity":10.,"max_iter":375} if a.method=="tsne-shared" else {})).fit_transform(x)
elif a.method=="anchor":
 from anchormap import AnchorMap
 fit=lambda:AnchorMap(device="cpu", random_state=0).fit_transform(x)
elif a.method=="umap":
 import umap
 fit=lambda:umap.UMAP(n_components=2,random_state=0,n_jobs=1).fit_transform(x)
times=[];digests=[]
with threadpool_limits(limits=1):
 for i in range(a.repeats+1):
  t=time.perf_counter(); y=np.ascontiguousarray(fit()); times.append((time.perf_counter()-t)*1000)
  assert y.shape==(a.n,2) and np.isfinite(y).all()
  digests.append(hashlib.sha256(y.tobytes()).hexdigest())
np.savetxt(a.out/(a.method+".tsv"),y,delimiter="\t",fmt="%.17g")
print(json.dumps({"method":a.method,"hashes":inputs,"first_fit_ms":times[0],"warm_fit_ms":times[1:],"warm_median_ms":float(np.median(times[1:])),"output_hashes":digests,"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
