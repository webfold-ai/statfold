"""Freeze incumbent H2H cohorts before any fit; no external dataset downloads."""
import argparse, hashlib, importlib.util, json, os
from pathlib import Path

# Configuration is fixed; labels are never in any optimizer fixture directory.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import sklearn
from sklearn.datasets import make_s_curve

p = argparse.ArgumentParser()
p.add_argument("upstream_data", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
raw = a.upstream_data.read_bytes()
git_blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
assert git_blob == "702a87da3522d3389c095c34c6fe0999f7b0a635", "unexpected upstream data.py"
spec = importlib.util.spec_from_file_location("anchormap_bench_data", a.upstream_data)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
# Exact upstream bundled digits loader, without its optional disk-cache wrapper.
digits, labels = mod.digits()
scurve, _ = make_s_curve(256, noise=0.05, random_state=20261228)
a.out.mkdir(parents=True, exist_ok=False)
receipts = []
for name, values, labels_only in (
    ("digits", digits, labels),
    ("scurve256", scurve, None),
):
    x = np.ascontiguousarray(values, dtype="<f4")
    n, d = x.shape
    assert np.isfinite(x).all() and len(np.unique(x, axis=0)) == n
    initial = np.ascontiguousarray(np.random.default_rng(0).normal(0, 1e-4, (n, 2)), dtype="<f4")
    fixture = a.out / name / "fixture"
    scoring = a.out / name / "score-only"
    fixture.mkdir(parents=True)
    scoring.mkdir()
    x.tofile(fixture / "x.f32")
    initial.tofile(fixture / "initial.f32")
    sources = np.random.default_rng(0).choice(n, 300, replace=False) if n > 300 else np.arange(n)
    np.savetxt(scoring / "sources.tsv", sources, fmt="%d")
    if labels_only is not None:
        np.savetxt(scoring / "labels.tsv", labels_only, fmt="%d")
    files = tuple(fixture.iterdir()) + tuple(scoring.iterdir())
    receipts.append({
        "name": name, "rows": n, "features": d, "geodesic_sources": len(sources),
        "hashes_sha256": {str(f.relative_to(a.out / name)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    })
receipt = {
    "upstream_data_git_blob": git_blob,
    "upstream_data_sha256": hashlib.sha256(raw).hexdigest(),
    "numpy": np.__version__, "sklearn": sklearn.__version__,
    "synthetic_seed": 20261228, "shared_initial_seed": 0, "geodesic_source_seed": 0,
    "datasets": receipts,
}
(a.out / "cohorts.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
