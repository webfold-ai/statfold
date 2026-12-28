"""Second frozen H2H cohort; run before any fit. Existing packaged data only."""
import argparse, hashlib, importlib.util, json, os
from pathlib import Path
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import sklearn
from sklearn.datasets import load_wine
p=argparse.ArgumentParser()
p.add_argument("upstream_data",type=Path)
p.add_argument("out",type=Path)
a=p.parse_args()
raw=a.upstream_data.read_bytes()
blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
assert blob=="702a87da3522d3389c095c34c6fe0999f7b0a635"
spec=importlib.util.spec_from_file_location("anchormap_bench_data",a.upstream_data)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
wine=load_wine()
# Fixed unsupervised population standardization; no target labels consulted.
w=np.asarray(wine.data,dtype=np.float64)
sd=w.std(0,ddof=0);assert (sd>0).all()
w=(w-w.mean(0))/sd
hier,hier_labels=mod.hierarchy(n=512,d=50,seed=20261229)
a.out.mkdir(parents=True,exist_ok=False)
records=[]
for name,values,labels in (("wine178",w,wine.target),("hierarchy512",hier,hier_labels)):
    x=np.ascontiguousarray(values,dtype="<f4");n,d=x.shape
    assert np.isfinite(x).all() and len(np.unique(x,axis=0))==n
    y=np.ascontiguousarray(np.random.default_rng(0).normal(0,1e-4,(n,2)),dtype="<f4")
    f=a.out/name/"fixture";s=a.out/name/"score-only";f.mkdir(parents=True);s.mkdir()
    x.tofile(f/"x.f32");y.tofile(f/"initial.f32")
    sources=np.random.default_rng(0).choice(n,300,replace=False) if n>300 else np.arange(n)
    np.savetxt(s/"sources.tsv",sources,fmt="%d")
    np.savetxt(s/"labels.tsv",labels,fmt="%d")
    records.append({"name":name,"rows":n,"features":d,"geodesic_sources":len(sources),
      "hashes_sha256":{str(q.relative_to(a.out/name)):hashlib.sha256(q.read_bytes()).hexdigest() for q in tuple(f.iterdir())+tuple(s.iterdir())}})
out={"protocol":"frozen second cohort; label-free fit; six repetitions; one logical CPU @2, one worker; k=10 average rank ties; exact independent score; no tuning", "numpy":np.__version__,"sklearn":sklearn.__version__,"wine_source":"sklearn.datasets.load_wine bundled, all178 rows; population standardization in float64 then f32","hierarchy_source":{"upstream_data_git_blob":blob,"n":512,"d":50,"seed":20261229},"initial_seed":0,"geodesic_source_seed":0,"datasets":records}
(a.out/"cohorts.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
