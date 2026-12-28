# Original AnchorMap teleport source, Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke.
# BSD-3-Clause; see ../../LICENSE-ANCHORMAP; upstream rev 3739f4a4a420c603f40defa75b276526e3e6fa11.
import numpy as np
def teleport(x, y, assign, k, upd=None, frac=0.0, win=1):
    """CPU version of _gpu._teleport: groups placed away from their data neighbours move as a whole (in place).
    Returns the number of groups moved."""
    from scipy.sparse import csr_matrix
    a = np.asarray(assign, np.int64); n = len(a); G = int(a.max()) + 1
    if G < max(2 * k, win * k) + 2:
        return 0
    cnt = np.maximum(np.bincount(a, minlength=G), 1).astype(np.float64)
    M = csr_matrix((np.ones(n, np.float32), (a, np.arange(n))), shape=(G, n))
    cx = (M @ x) / cnt[:, None]; cy = (M @ y) / cnt[:, None]

    def dist(c):
        q = (c * c).sum(1); D = np.maximum(q[:, None] + q[None] - 2 * (c @ c.T), 0); np.fill_diagonal(D, np.inf); return D
    dx, dy = dist(cx.astype(np.float64)), dist(cy.astype(np.float64))
    nx = np.argpartition(dx, k, 1)[:, :k]; ny = np.argpartition(dy, win * k if frac > 0 else k, 1)[:, :win * k if frac > 0 else k]
    inmap = np.zeros((G, G), bool); np.put_along_axis(inmap, ny, True, 1)
    hits = np.take_along_axis(inmap, nx, 1)
    hit = hits.mean(1) >= frac if frac > 0 else hits.any(1)
    bad = ~hit & (cnt >= 5)
    if not bad.any():
        return 0
    tgt = cy[nx].mean(1)
    r = np.bincount(a, weights=((y - cy[a]) ** 2).sum(1), minlength=G) / cnt
    away = tgt - cy.mean(0); away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
    shift = np.where(bad[:, None], tgt + away * np.sqrt(r)[:, None] * 2 - cy, 0.0)
    y += shift[a].astype(y.dtype)
    if upd is not None:
        upd[bad[a]] = 0
    return int(bad.sum())


x=np.fromfile('tp-x.f32','<f4').reshape(-1,3);y=np.fromfile('tp-y.f32','<f4').reshape(-1,2);a=np.arange(len(x))//6;u=np.ones_like(y)
moved=teleport(x,y,a,10,u,.5,3);ref=np.fromfile('tp-out.f32','<f4').reshape(-1,2);upd=np.fromfile('tp-upd.f32','<f4').reshape(-1,2);print('moved',moved,'max',np.max(np.abs(y-ref)),'upd exact',np.array_equal(u,upd));assert moved>0;assert np.max(np.abs(y-ref))<1e-6;assert np.array_equal(u,upd)
