//! Bounded exact-pair CPU kernels adapted from AnchorMap.
//! Copyright (c) 2026, Jacob Gildenblat and Jens Pahnke.
//! Original AnchorMap source: https://github.com/jacobgil/anchormap
//! revision 3739f4a4a420c603f40defa75b276526e3e6fa11 (BSD-3-Clause).
//! See LICENSE-ANCHORMAP for the original copyright, terms and disclaimer.
//! This is an opt-in exact-small Euclidean point-LMC path, not a port of the
//! default sheet/geodesic, ranked, centre initialization, cluster LMC or FFT path.
use crate::rng::SplitMix64;
pub mod fft_grid;
pub mod global;
pub mod init;
pub mod polish;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Shape,
    Bounds,
    NonFinite,
    Parameter,
    NoEdges,
}
const MAX_N: usize = 4096;
const MAX_K: usize = 1024;
const MAX_D: usize = 4096;
const MAX_PAIRS: usize = 16_777_216;

fn finite(x: &[f32]) -> bool {
    x.iter().all(|x| x.is_finite())
}
fn points(y: &[[f32; 2]]) -> bool {
    y.iter().all(|p| finite(p))
}
fn checked_rows(n: usize, k: usize, len: usize) -> bool {
    n > 0 && n <= MAX_N && k > 0 && k <= MAX_K && n.checked_mul(k) == Some(len)
}
fn distances_ok(dist: &[f32], n: usize, k: usize) -> bool {
    checked_rows(n, k, dist.len())
        && finite(dist)
        && dist
            .chunks_exact(k)
            .all(|r| r[0] >= 0. && r.windows(2).all(|p| p[0] <= p[1]))
}
// Exact portable polynomial of upstream setup_kernels.inc expn_.
fn expn(x: f32) -> f32 {
    let t = (-1.4426950409f32 * x).max(-126.);
    let e = (t - 0.5) as i32;
    let f = t - e as f32;
    let p = 1.
        + f * (0.6931471806
            + f * (0.2402265070
                + f * (0.0555041087 + f * (0.0096181291 + f * (0.0013333558 + f * 0.0001540353)))));
    p * f32::from_bits(((e + 127) as u32) << 23)
}
pub fn perplexity_rows(
    dist: &[f32],
    n: usize,
    k: usize,
    perplexity: f64,
) -> Result<Vec<f32>, Error> {
    if !distances_ok(dist, n, k) {
        return Err(Error::Shape);
    }
    if !perplexity.is_finite() || perplexity < 1. || perplexity > k as f64 {
        return Err(Error::Parameter);
    }
    let target = perplexity.ln() as f32;
    let mut out = vec![0.; dist.len()];
    let mut delta = vec![0.; k];
    for (d, o) in dist.chunks_exact(k).zip(out.chunks_exact_mut(k)) {
        let d0 = d[0] as f64 * d[0] as f64;
        let mean = d.iter().map(|&x| x as f64 * x as f64 - d0).sum::<f64>() / k as f64;
        if mean <= 0. {
            o.fill(1.);
            continue;
        }
        for (v, &x) in delta.iter_mut().zip(d) {
            *v = ((x as f64 * x as f64 - d0) / mean).max(0.) as f32;
        }
        let (mut lo, mut hi, mut beta) = (0., -1., 1.);
        for _ in 0..48 {
            let (mut z, mut hs) = (0., 0.);
            for &v in &delta {
                let e = expn(v * beta);
                z += e;
                hs += e * v;
            }
            let h = z.ln() + beta * hs / z;
            if (h - target).abs() < 1e-5 {
                break;
            }
            if h > target {
                lo = beta
            } else {
                hi = beta
            }
            if hi < 0. && beta > 1e12 {
                break;
            }
            beta = if hi < 0. { 2. * beta } else { (lo + hi) / 2. };
        }
        let mut z = 0.;
        for (x, &v) in o.iter_mut().zip(&delta) {
            *x = expn(v * beta);
            z += *x;
        }
        let sc = k as f32 / z;
        for x in o {
            *x *= sc;
        }
    }
    Ok(out)
}
pub fn fuzzy_rows(dist: &[f32], n: usize, k: usize, kk: usize) -> Result<Vec<f32>, Error> {
    if !distances_ok(dist, n, k) {
        return Err(Error::Shape);
    }
    if kk < 2 || kk > k {
        return Err(Error::Parameter);
    }
    let target = (kk as f32).log2();
    let mut out = vec![0.; dist.len()];
    let mut delta = vec![0.; kk];
    for (d, o) in dist.chunks_exact(k).zip(out.chunks_exact_mut(k)) {
        let rho = d[0] as f64;
        let sum = d[..kk]
            .iter()
            .map(|&x| (x as f64 - rho).max(0.))
            .sum::<f64>();
        let mean = if sum > 0. { sum / kk as f64 } else { 1. };
        for (v, &x) in delta.iter_mut().zip(&d[..kk]) {
            *v = ((x as f64 - rho).max(0.) / mean) as f32;
        }
        let (mut lo, mut hi, mut beta) = (0., -1., 1.);
        for _ in 0..48 {
            let s = delta.iter().map(|v| expn(v * beta)).sum::<f32>();
            if (s - target).abs() < 1e-5 {
                break;
            }
            if s > target {
                lo = beta
            } else {
                hi = beta
            }
            if hi < 0. && beta > 1e12 {
                break;
            }
            beta = if hi < 0. { 2. * beta } else { (lo + hi) / 2. };
        }
        for (x, &v) in o[..kk].iter_mut().zip(&delta) {
            *x = expn(v * beta);
        }
    }
    Ok(out)
}
#[derive(Debug, Clone, PartialEq)]
pub struct Csr {
    pub rowptr: Vec<usize>,
    pub col: Vec<usize>,
    pub val: Vec<f32>,
}
impl Csr {
    fn valid(&self, n: usize) -> bool {
        self.rowptr.len() == n + 1
            && self.rowptr.first() == Some(&0)
            && self.rowptr.last() == Some(&self.col.len())
            && self.col.len() == self.val.len()
            && self.rowptr.windows(2).all(|p| p[0] <= p[1])
            && finite(&self.val)
            && self.val.iter().all(|&v| v >= 0.)
            && (0..n).all(|i| {
                let r = self.rowptr[i]..self.rowptr[i + 1];
                let c = &self.col[r];
                c.iter().all(|&j| j < n && j != i) && c.windows(2).all(|w| w[0] < w[1])
            })
    }
    pub fn normalized(mut self) -> Result<Self, Error> {
        let s = self.val.iter().sum::<f32>();
        if !s.is_finite() || s <= 0. {
            return Err(Error::NoEdges);
        }
        for v in &mut self.val {
            *v /= s;
        }
        Ok(self)
    }
}
/// Unique directed neighbor IDs (no self edges) are required. Zero weights are
/// retained in the mean threshold exactly as the reference, then compacted.
pub fn symmetric_blend(
    idx: &[usize],
    weights: &[f64],
    n: usize,
    k: usize,
    blend: f64,
) -> Result<Csr, Error> {
    if !checked_rows(n, k, idx.len()) || weights.len() != idx.len() {
        return Err(Error::Shape);
    }
    if !blend.is_finite()
        || !(0. ..=1.).contains(&blend)
        || weights.iter().any(|&w| !w.is_finite() || w < 0.)
    {
        return Err(Error::Parameter);
    }
    let mut pairs: BTreeMap<(usize, usize), [Option<f64>; 2]> = BTreeMap::new();
    for i in 0..n {
        for e in i * k..(i + 1) * k {
            let j = idx[e];
            if j >= n || j == i {
                return Err(Error::Bounds);
            }
            let (a, b, side) = if i < j { (i, j, 0) } else { (j, i, 1) };
            let pair = pairs.entry((a, b)).or_default();
            if pair[side].replace(weights[e]).is_some() {
                return Err(Error::Shape);
            }
        }
    }
    let mut rows = vec![Vec::new(); n];
    let mut sum = 0.;
    for (&(i, j), v) in &pairs {
        let a = v[0].unwrap_or(0.);
        let b = v[1].unwrap_or(0.);
        let w = (1. - blend) * (a + b) * 0.5 + blend * (a * b).sqrt();
        if !w.is_finite() {
            return Err(Error::NonFinite);
        };
        sum += w;
        rows[i].push((j, w));
        rows[j].push((i, w));
    }
    let threshold = 1e-3 * sum / (pairs.len().max(1) as f64);
    let mut out = Csr {
        rowptr: vec![0],
        col: vec![],
        val: vec![],
    };
    for r in &mut rows {
        r.sort_unstable_by_key(|x| x.0);
        for &(j, v) in r.iter() {
            if v > threshold {
                out.col.push(j);
                out.val.push(v as f32);
            }
        }
        out.rowptr.push(out.col.len());
    }
    if !out.valid(n) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
fn delta(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
/// Upstream scalar Student-t attraction (alpha 1 is Cauchy).
pub fn attraction(y: &[[f32; 2]], p: &Csr, alpha: f32) -> Result<Vec<[f32; 2]>, Error> {
    AdmittedCsr::new(p, y.len())?.forces(y, alpha)
}

/// The fit borrows one immutable, validated CSR. Re-admitting its sorted
/// column identities/weights on every optimizer step is unnecessary.
/// The borrow prevents mutation after admission; each call still checks
/// changing coordinates, exact row count, alpha, and finite output.
struct AdmittedCsr<'a> {
    graph: &'a Csr,
    n: usize,
}
impl<'a> AdmittedCsr<'a> {
    fn new(graph: &'a Csr, n: usize) -> Result<Self, Error> {
        if n == 0 || n > MAX_N || !graph.valid(n) {
            return Err(Error::Shape);
        }
        Ok(Self { graph, n })
    }
    fn forces(&self, y: &[[f32; 2]], alpha: f32) -> Result<Vec<[f32; 2]>, Error> {
        if y.len() != self.n || !points(y) {
            return Err(Error::Shape);
        }
        if !alpha.is_finite() || alpha <= 0. {
            return Err(Error::Parameter);
        }
        let p = self.graph;
        let inv = 1. / alpha;
        let mut f = vec![[0.; 2]; y.len()];
        for i in 0..y.len() {
            for e in p.rowptr[i]..p.rowptr[i + 1] {
                let [dx, dy] = delta(y[i], y[p.col[e]]);
                let w = p.val[e] / (1. + (dx * dx + dy * dy) * inv);
                f[i][0] += w * dx;
                f[i][1] += w * dy;
            }
        }
        if !points(&f) {
            return Err(Error::NonFinite);
        }
        Ok(f)
    }
}
/// Exact-pair CPU repulsion, not the FFT/near-far approximation. Same row
/// accumulation and no-self denominator as upstream repulsion2_exact.
pub fn repulsion_exact(y: &[[f32; 2]], alpha: f32) -> Result<(Vec<[f32; 2]>, f64), Error> {
    let n = y.len();
    if n < 2 || n > MAX_N || !points(y) {
        return Err(Error::Shape);
    }
    if !alpha.is_finite() || alpha <= 0. {
        return Err(Error::Parameter);
    }
    let mut f = vec![[0.; 2]; n];
    let mut row_z = vec![0f32; n];
    let mut zs = 0f64;
    // The kernel weight is symmetric. Visit unordered pairs lexicographically
    // (i, j) with i < j. Each row receives j<i contributions in increasing
    // order from earlier outer iterations, then j>i in increasing order here.
    // Thus both the per-row f32 accumulation and final f64 row-sum order are
    // identical to the scalar reference; only the duplicate kernel evaluation
    // is removed. Reverse deltas are evaluated directly to preserve signed-zero
    // subtraction semantics. No N×N pair buffer or floating reduction reorder.
    for i in 0..n {
        let mut z = row_z[i];
        let mut force = f[i];
        let center = y[i];
        for ((&other, peer), peer_z) in y[i + 1..]
            .iter()
            .zip(&mut f[i + 1..])
            .zip(&mut row_z[i + 1..])
        {
            let [dx, dy] = delta(center, other);
            let (k, k2) = if alpha == 1. {
                let k = 1. / (1. + dx * dx + dy * dy);
                (k, k * k)
            } else {
                let a = alpha as f64;
                let ds = dx as f64 * dx as f64 + dy as f64 * dy as f64;
                let w = (1. + ds / a).powf(-a);
                (w as f32, w.powf(1. + 1. / a) as f32)
            };
            z += k;
            force[0] += k2 * dx;
            force[1] += k2 * dy;
            *peer_z += k;
            let [rx, ry] = delta(other, center);
            peer[0] += k2 * rx;
            peer[1] += k2 * ry;
        }
        f[i] = force;
        zs += z as f64;
    }
    let z = zs.max(1e-12);
    let inv = (1. / z) as f32;
    for p in &mut f {
        p[0] *= inv;
        p[1] *= inv;
    }
    if !points(&f) || !z.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok((f, z))
}
/// Fixed explicit point/landmark sample with transformed data targets. Reuse
/// it while map coordinates change, just like point-LMC's reusable sample.
#[derive(Debug, Clone)]
pub struct LmcSample {
    n: usize,
    pts: Vec<usize>,
    landmarks: Vec<usize>,
    b: Vec<f32>,
}
impl LmcSample {
    pub fn from_targets(
        n: usize,
        pts: &[usize],
        landmarks: &[usize],
        b: &[f32],
    ) -> Result<Self, Error> {
        if n < 2
            || n > MAX_N
            || pts.is_empty()
            || landmarks.is_empty()
            || landmarks.len() > 256
            || pts.len().checked_mul(landmarks.len()) != Some(b.len())
            || b.len() > MAX_PAIRS
            || pts.iter().chain(landmarks).any(|&i| i >= n)
            || !finite(b)
            || b.iter().any(|&v| v < 0.)
        {
            return Err(Error::Shape);
        }
        Ok(Self {
            n,
            pts: pts.to_vec(),
            landmarks: landmarks.to_vec(),
            b: b.to_vec(),
        })
    }
    pub fn euclidean(
        x: &[f32],
        n: usize,
        d: usize,
        pts: &[usize],
        landmarks: &[usize],
    ) -> Result<Self, Error> {
        if d == 0
            || d > MAX_D
            || n.checked_mul(d) != Some(x.len())
            || !finite(x)
            || n < 2
            || n > MAX_N
            || pts.is_empty()
            || landmarks.is_empty()
            || landmarks.len() > 256
            || pts
                .len()
                .checked_mul(landmarks.len())
                .is_none_or(|m| m > MAX_PAIRS)
            || pts.iter().chain(landmarks).any(|&i| i >= n)
        {
            return Err(Error::Shape);
        }
        let mut b = Vec::with_capacity(pts.len() * landmarks.len());
        for &i in pts {
            for &j in landmarks {
                let ds = distance_sq(&x[i * d..(i + 1) * d], &x[j * d..(j + 1) * d]);
                b.push((ds.sqrt() + 1e-6).sqrt());
            }
        }
        Self::from_targets(n, pts, landmarks, &b)
    }
    /// The upstream scalar LMC finish treats anchor coordinates as fixed for
    /// this step and scatters duplicate source point forces. It does NOT add
    /// the opposite gradient to sampled anchor identities.
    pub fn forces(&self, y: &[[f32; 2]]) -> Result<(Vec<[f32; 2]>, f64), Error> {
        let (f, r) = self.forces_wide(y)?;
        let f: Vec<_> = f.into_iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
        if !points(&f) {
            return Err(Error::NonFinite);
        }
        Ok((f, r))
    }
    fn forces_wide(&self, y: &[[f32; 2]]) -> Result<(Vec<[f64; 2]>, f64), Error> {
        if y.len() != self.n || !points(y) {
            return Err(Error::Shape);
        }
        let l = self.landmarks.len();
        let mut a = vec![0.; self.b.len()];
        let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (q, &i) in self.pts.iter().enumerate() {
            let (mut ta, mut tb, mut taa, mut tbb, mut tab) = (0f32, 0f32, 0f32, 0f32, 0f32);
            for (h, &j) in self.landmarks.iter().enumerate() {
                let [dx, dy] = delta(y[i], y[j]);
                let av = ((dx * dx + dy * dy).sqrt() + 1e-6).sqrt();
                let bv = self.b[q * l + h];
                a[q * l + h] = av;
                ta += av;
                tb += bv;
                taa += av * av;
                tbb += bv * bv;
                tab += av * bv;
            }
            sa += ta as f64;
            sb += tb as f64;
            saa += taa as f64;
            sbb += tbb as f64;
            sab += tab as f64;
        }
        let count = a.len() as f64;
        let ma = sa / count;
        let mb = sb / count;
        let na = (saa - sa * ma).max(0.).sqrt() + 1e-12;
        let nb = (sbb - sb * mb).max(0.).sqrt() + 1e-12;
        let r = (sab - sa * mb) / (na * nb);
        let (c1, c2, c3) = (1. / nb as f32, r as f32 / na as f32, -0.5 / na as f32);
        let mut f = vec![[0f64; 2]; self.n];
        for (q, &i) in self.pts.iter().enumerate() {
            let mut g = [0.; 2];
            for (h, &j) in self.landmarks.iter().enumerate() {
                let [dx, dy] = delta(y[i], y[j]);
                let av = a[q * l + h];
                let rr = av * av - 1e-6;
                let ga = c3 * ((self.b[q * l + h] - mb as f32) * c1 - c2 * (av - ma as f32));
                let cf = if rr < 1e-9 { 0. } else { ga / (av * rr) };
                g[0] += cf * dx;
                g[1] += cf * dy;
            }
            f[i][0] += g[0] as f64;
            f[i][1] += g[1] as f64;
        }
        if !r.is_finite() || f.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok((f, r))
    }
}
fn distance_sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}
/// Deterministic exact kNN, ties by source row id, no self neighbor.
pub fn exact_knn(x: &[f32], n: usize, d: usize, k: usize) -> Result<(Vec<usize>, Vec<f32>), Error> {
    if n < 2
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || n.checked_mul(d) != Some(x.len())
        || !finite(x)
        || k == 0
        || k >= n
        || k > MAX_K
    {
        return Err(Error::Shape);
    }
    // Tiles hold eight independent candidate points per coordinate.
    // Every lane accumulates features in the original scalar order.
    let lanes = 8;
    let blocks = n.div_ceil(lanes);
    let mut xt = vec![[0f32; 8]; blocks * d];
    for (i, row) in x.chunks_exact(d).enumerate() {
        for (h, &v) in row.iter().enumerate() {
            xt[(i / lanes) * d + h][i % lanes] = v;
        }
    }
    let mut idx = Vec::with_capacity(n * k);
    let mut dist = Vec::with_capacity(n * k);
    let mut row = Vec::with_capacity(n - 1);
    for i in 0..n {
        row.clear();
        let query = &x[i * d..(i + 1) * d];
        for (b, tile) in xt.chunks_exact(d).enumerate() {
            let mut sums = [0f32; 8];
            for (&q, column) in query.iter().zip(tile) {
                for l in 0..8 {
                    let delta = q - column[l];
                    sums[l] += delta * delta;
                }
            }
            for (l, ds) in sums.into_iter().enumerate() {
                let j = b * lanes + l;
                if j >= n || j == i {
                    continue;
                }
                if !ds.is_finite() {
                    return Err(Error::NonFinite);
                }
                row.push((ds, j));
            }
        }
        let order = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if k < row.len() {
            row.select_nth_unstable_by(k, &order);
        }
        row[..k].sort_unstable_by(order);
        for &(ds, j) in &row[..k] {
            idx.push(j);
            dist.push(ds.sqrt());
        }
    }
    Ok((idx, dist))
}
/// Upstream openTSNE update: gain adjustment, momentum, cap and centering.
pub fn step(
    y: &mut [[f32; 2]],
    upd: &mut [[f32; 2]],
    gains: &mut [[f32; 2]],
    attr: &[[f32; 2]],
    rep: &[[f32; 2]],
    extra: Option<&[[f32; 2]]>,
    exag: f32,
    mom: f32,
    lr: f32,
) -> Result<(), Error> {
    let n = y.len();
    if n == 0
        || n > MAX_N
        || [upd.len(), gains.len(), attr.len(), rep.len()]
            .iter()
            .any(|&m| m != n)
        || extra.is_some_and(|e| e.len() != n)
        || ![exag, mom, lr].iter().all(|x| x.is_finite())
        || exag <= 0.
        || !(0. ..1.).contains(&mom)
        || lr <= 0.
        || !points(y)
        || !points(upd)
        || !points(gains)
        || !points(attr)
        || !points(rep)
        || extra.is_some_and(|e| !points(e))
    {
        return Err(Error::Shape);
    }
    let mut sum = [0f64; 2];
    for i in 0..n {
        for d in 0..2 {
            let g = 4. * (exag * attr[i][d] - rep[i][d]) + extra.map_or(0., |e| e[i][d]);
            let u = upd[i][d];
            let same = (g > 0.) == (u > 0.) && g != 0. && u != 0.;
            let gn = if same {
                gains[i][d] * 0.8
            } else {
                gains[i][d] + 0.2
            };
            gains[i][d] = gn.max(0.01);
            upd[i][d] = mom * u - lr * gains[i][d] * g;
        }
        let nr = (upd[i][0] * upd[i][0] + upd[i][1] * upd[i][1]).sqrt();
        if nr > 5. {
            let q = 5. / nr;
            upd[i][0] *= q;
            upd[i][1] *= q;
        }
        for d in 0..2 {
            y[i][d] += upd[i][d];
            sum[d] += y[i][d] as f64;
        }
    }
    for p in y.iter_mut() {
        for d in 0..2 {
            p[d] -= (sum[d] / n as f64) as f32;
        }
    }
    if !points(y) || !points(upd) || !points(gains) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
#[derive(Debug, Clone)]
pub struct SmallParams {
    pub neighbors: usize,
    pub local_neighbors: usize,
    pub perplexity: f64,
    pub local_mix: f32,
    pub aff_top: usize,
    pub aff_geo: f64,
    pub early_iters: usize,
    pub main_iters: usize,
    pub early_exaggeration: f32,
    pub late_exaggeration: f32,
    pub lr_div: f32,
    pub global_weight: f32,
    pub landmarks: usize,
    pub sample_points: usize,
    pub reuse: usize,
    pub seed: u64,
}
impl Default for SmallParams {
    fn default() -> Self {
        Self {
            neighbors: 90,
            local_neighbors: 15,
            perplexity: 30.,
            local_mix: 0.5,
            aff_top: 30,
            aff_geo: 0.,
            early_iters: 25,
            main_iters: 350,
            early_exaggeration: 12.,
            late_exaggeration: 1.1,
            lr_div: 3.,
            global_weight: 12.,
            landmarks: 64,
            sample_points: 4096,
            reuse: 4,
            seed: 0,
        }
    }
}
fn build_affinity(x: &[f32], n: usize, d: usize, p: &SmallParams) -> Result<Csr, Error> {
    let (idx, dist) = exact_knn(x, n, d, p.neighbors)?;
    let ws = fuzzy_rows(&dist, n, p.neighbors, p.local_neighbors)?;
    let wb = perplexity_rows(&dist, n, p.neighbors, p.perplexity)?;
    let mut indices = Vec::with_capacity(n * p.aff_top);
    let mut weights = Vec::with_capacity(n * p.aff_top);
    for i in 0..n {
        let off = i * p.neighbors;
        let a = &ws[off..off + p.neighbors];
        let b = &wb[off..off + p.neighbors];
        let (sa, sb) = (a.iter().sum::<f32>(), b.iter().sum::<f32>());
        let w: Vec<f32> = (0..p.aff_top)
            .map(|j| p.local_mix * a[j] / sa + (1. - p.local_mix) * b[j] / sb)
            .collect();
        let sw = w.iter().sum::<f32>();
        indices.extend_from_slice(&idx[off..off + p.aff_top]);
        weights.extend(w.into_iter().map(|v| {
            if p.aff_top < p.neighbors {
                (v / sw) as f64
            } else {
                v as f64
            }
        }));
    }
    symmetric_blend(&indices, &weights, n, p.aff_top, p.aff_geo)?.normalized()
}
/// Exact-small variant with caller's *same supplied* initialization for
/// matched experiments. Uses original local mix/schedule, exact repulsion,
/// Euclidean unranked point-LMC and reference RNG stream. No PCA, centre
/// initialization, geodesic/rank/coherence/cluster/global bank or polish.
pub fn fit_with_initial(
    x: &[f32],
    n: usize,
    d: usize,
    initial: &[[f32; 2]],
    p: &SmallParams,
) -> Result<Vec<[f32; 2]>, Error> {
    if initial.len() != n
        || !points(initial)
        || p.main_iters == 0
        || p.early_iters
            .checked_add(p.main_iters)
            .is_none_or(|v| v > 2000)
        || p.neighbors < 2
        || p.local_neighbors < 2
        || p.local_neighbors > p.neighbors
        || p.aff_top == 0
        || p.aff_top > p.neighbors
        || !p.local_mix.is_finite()
        || !(0. ..=1.).contains(&p.local_mix)
        || !p.global_weight.is_finite()
        || p.global_weight < 0.
        || p.landmarks == 0
        || p.landmarks > 256
        || p.sample_points == 0
        || p.sample_points
            .checked_mul(p.landmarks)
            .is_none_or(|v| v > MAX_PAIRS)
        || p.reuse == 0
        || ![p.early_exaggeration, p.late_exaggeration, p.lr_div]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
    {
        return Err(Error::Parameter);
    }
    let graph = build_affinity(x, n, d, p)?;
    let admitted_graph = AdmittedCsr::new(&graph, n)?;
    let mut y = initial.to_vec();
    let mut upd = vec![[0.; 2]; n];
    let mut gains = vec![[1.; 2]; n];
    // Same upstream seed transform and multiply-high bounded draws, reusing
    // statfold's existing SplitMix64 generator; no new random dependency.
    let mut rng = SplitMix64::new(
        p.seed
            .wrapping_add(7)
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(1),
    );
    let mut sample = None;
    let mut calls = 0usize;
    let total = p.early_iters + p.main_iters;
    let start = ((p.early_iters as f64 / total as f64 - 0.001).max(0.) * 1e4).round() / 1e4;
    let full = (((p.early_iters + p.main_iters.min(50)) as f64 / total as f64).min(1.) * 1e4)
        .round()
        / 1e4;
    for it in 0..total {
        let early = it < p.early_iters;
        let exag = if early {
            p.early_exaggeration
        } else {
            p.late_exaggeration
        };
        let m = it.saturating_sub(p.early_iters) as f32;
        let mom = if early {
            0.5
        } else {
            0.8 + 0.1
                * ((m - 50.) / 50.)
                    .min((p.main_iters as f32 - 60. - m) / 60.)
                    .clamp(0., 1.)
        };
        let lr = (n as f32 / exag.max(if early { 1. } else { p.lr_div })).max(50.);
        let a = admitted_graph.forces(&y, 1.)?;
        let (r, _) = repulsion_exact(&y, 1.)?;
        let f = it as f64 / (total - 1).max(1) as f64;
        let ramp = if full <= start {
            0.
        } else {
            ((f - start) / (full - start)).clamp(0., 1.) as f32
        };
        let extra = if ramp > 0. && p.global_weight > 0. {
            if sample.is_none() || calls % p.reuse == 0 {
                let mut draw = || ((rng.next_u64() as u128 * n as u128) >> 64) as usize;
                let pts: Vec<_> = (0..n.min(p.sample_points.max(n / 2)))
                    .map(|_| draw())
                    .collect();
                let lm: Vec<_> = (0..p.landmarks).map(|_| draw()).collect();
                sample = Some(LmcSample::euclidean(x, n, d, &pts, &lm)?);
            }
            calls += 1;
            let (mut g, _) = sample.as_ref().unwrap().forces(&y)?;
            for q in &mut g {
                q[0] *= p.global_weight * ramp;
                q[1] *= p.global_weight * ramp;
            }
            Some(g)
        } else {
            None
        };
        step(
            &mut y,
            &mut upd,
            &mut gains,
            &a,
            &r,
            extra.as_deref(),
            exag,
            mom,
            lr,
        )?;
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admitted_csr_preserves_attraction_bits_and_validates_changing_points() {
        let graph = symmetric_blend(&[1, 2, 0, 2, 0, 1], &[1., 2., 3., 4., 5., 6.], 3, 2, 0.5)
            .unwrap()
            .normalized()
            .unwrap();
        let admitted = AdmittedCsr::new(&graph, 3).unwrap();
        let mut rng = SplitMix64::new(123);
        for _ in 0..64 {
            let y: Vec<[f32; 2]> = (0..3)
                .map(|_| [rng.unit() as f32, -(rng.unit() as f32)])
                .collect();
            for alpha in [0.1, 1., 3.25] {
                // Frozen original scalar row accumulation, not the admitted helper.
                let inv = 1. / alpha;
                let mut expected = vec![[0f32; 2]; 3];
                for i in 0..3 {
                    for e in graph.rowptr[i]..graph.rowptr[i + 1] {
                        let [dx, dy] = delta(y[i], y[graph.col[e]]);
                        let w = graph.val[e] / (1. + (dx * dx + dy * dy) * inv);
                        expected[i][0] += w * dx;
                        expected[i][1] += w * dy;
                    }
                }
                let actual = admitted.forces(&y, alpha).unwrap();
                assert_eq!(
                    expected
                        .iter()
                        .flatten()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    actual
                        .iter()
                        .flatten()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(admitted.forces(&[[0.; 2]; 2], 1.), Err(Error::Shape));
        assert_eq!(
            admitted.forces(&[[f32::NAN, 0.], [0.; 2], [0.; 2]], 1.),
            Err(Error::Shape)
        );
        assert_eq!(
            admitted.forces(&[[0.; 2]; 3], f32::NAN),
            Err(Error::Parameter)
        );
        let bad = Csr {
            rowptr: vec![0, 2, 1, 1],
            col: vec![1],
            val: vec![1.],
        };
        assert!(AdmittedCsr::new(&bad, 3).is_err());
        assert_eq!(attraction(&[[0.; 2]; 3], &bad, 1.), Err(Error::Shape));
    }

    // Frozen prior row-major scalar implementation. Keep as an independent
    // exact oracle; it deliberately does not share the pair traversal.
    fn scalar_repulsion_oracle(y: &[[f32; 2]], alpha: f32) -> Result<(Vec<[f32; 2]>, f64), Error> {
        let n = y.len();
        if n < 2 || n > MAX_N || !points(y) {
            return Err(Error::Shape);
        }
        if !alpha.is_finite() || alpha <= 0. {
            return Err(Error::Parameter);
        }
        let mut f = vec![[0.; 2]; n];
        let mut zs = 0.;
        for i in 0..n {
            let mut z = 0.;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let [dx, dy] = delta(y[i], y[j]);
                let (k, k2) = if alpha == 1. {
                    let k = 1. / (1. + dx * dx + dy * dy);
                    (k, k * k)
                } else {
                    let a = alpha as f64;
                    let ds = dx as f64 * dx as f64 + dy as f64 * dy as f64;
                    let w = (1. + ds / a).powf(-a);
                    (w as f32, w.powf(1. + 1. / a) as f32)
                };
                z += k;
                f[i][0] += k2 * dx;
                f[i][1] += k2 * dy;
            }
            zs += z as f64;
        }
        let z = zs.max(1e-12);
        let inv = (1. / z) as f32;
        for p in &mut f {
            p[0] *= inv;
            p[1] *= inv;
        }
        if !points(&f) || !z.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok((f, z))
    }

    #[test]
    fn pair_symmetry_preserves_scalar_bits_and_refusals() {
        let mut rng = SplitMix64::new(457);
        let alphas = [1., 0.5, 2., 3.25, 0.01, f32::MIN_POSITIVE, f32::NAN];
        for n in [2usize, 3, 4, 7, 16, 31, 64, 127, 257] {
            let y: Vec<[f32; 2]> = (0..n)
                .map(|i| {
                    if i % 11 == 0 {
                        [0., -0.]
                    } else if i % 13 == 0 {
                        [-0., 0.]
                    } else if i % 17 == 0 {
                        [f32::MIN_POSITIVE, -f32::MIN_POSITIVE]
                    } else {
                        [
                            (rng.unit() as f32 - 0.5) * 100.,
                            (rng.unit() as f32 - 0.5) * 100.,
                        ]
                    }
                })
                .collect();
            for alpha in alphas {
                let prior = scalar_repulsion_oracle(&y, alpha);
                let next = repulsion_exact(&y, alpha);
                match (prior, next) {
                    (Ok((a, z)), Ok((b, w))) => {
                        assert_eq!(z.to_bits(), w.to_bits(), "n={n} alpha={alpha}");
                        assert_eq!(
                            a.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            b.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "n={n} alpha={alpha}"
                        );
                    }
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    other => panic!("mismatch n={n} alpha={alpha}: {other:?}"),
                }
            }
        }
        for points in [
            vec![[f32::MAX, 0.], [-f32::MAX, 0.]],
            vec![[f32::NAN, 0.], [1., 0.]],
            vec![[0., 0.]],
            vec![],
        ] {
            assert_eq!(
                scalar_repulsion_oracle(&points, 1.),
                repulsion_exact(&points, 1.)
            );
        }
    }

    #[test]
    fn rows_and_ties() {
        let d = [0.1, 0.3, 1., 2., 1., 1., 1., 1.];
        let p = perplexity_rows(&d, 2, 4, 2.).unwrap();
        assert!((p[..4].iter().sum::<f32>() - 4.).abs() < 1e-5);
        assert_eq!(&p[4..], &[1.; 4]);
        let f = fuzzy_rows(&d, 2, 4, 3).unwrap();
        assert_eq!(f[3], 0.);
        assert!((f[..3].iter().sum::<f32>() - 3f32.log2()).abs() < 1e-5);
    }
    #[test]
    fn symmetric_support() {
        let g = symmetric_blend(&[1, 2, 0], &[1., 2., 3.], 3, 1, 0.).unwrap();
        assert_eq!(g.rowptr, vec![0, 2, 4, 6]);
        assert_eq!(g.col, vec![1, 2, 0, 2, 0, 1]);
        assert_eq!(g.val, vec![0.5, 1.5, 0.5, 1., 1.5, 1.]);
        assert!(symmetric_blend(&[1, 2, 0], &[1., 2., 3.], 3, 1, 1.)
            .unwrap()
            .val
            .is_empty());
    }
    #[test]
    fn exact_pair_forces() {
        let y = [[0., 0.], [1., 0.]];
        let g = symmetric_blend(&[1, 0], &[1., 1.], 2, 1, 0.)
            .unwrap()
            .normalized()
            .unwrap();
        let a = attraction(&y, &g, 1.).unwrap();
        let (r, z) = repulsion_exact(&y, 1.).unwrap();
        assert_eq!(z, 1.);
        assert_eq!(a, r);
        assert_eq!(a, [[-0.25, 0.], [0.25, 0.]]);
    }
    #[test]
    fn duplicate_point_scatter_and_degenerate() {
        let y = [[0., 0.], [1., 0.], [0., 2.]];
        let s =
            LmcSample::from_targets(3, &[0, 0, 1], &[1, 2], &[1., 2., 1., 2., 0.001, 3.]).unwrap();
        let (f, r) = s.forces(&y).unwrap();
        assert!(r.is_finite());
        assert_eq!(f[2], [0., 0.]);
        let s = LmcSample::from_targets(3, &[0], &[0], &[0.]).unwrap();
        assert_eq!(s.forces(&y).unwrap().0, vec![[0.; 2]; 3]);
    }
    #[test]
    fn bounds_and_knn_ties() {
        let (idx, _) = exact_knn(&[0., 1., -1.], 3, 1, 2).unwrap();
        assert_eq!(&idx[..2], &[1, 2]);
        assert!(perplexity_rows(&[1., 0.], 1, 2, 1.).is_err());
        assert!(symmetric_blend(&[0, 1], &[1., 1.], 2, 1, 0.).is_err());
        assert!(repulsion_exact(&[[f32::NAN, 0.], [1., 0.]], 1.).is_err());
    }
    #[test]
    fn fit_is_deterministic_bounded() {
        let x = [0., 0., 1., 0., 0., 1., 2., 3., -1., 1., 3., 1.];
        let y = [
            [0., 0.],
            [0.1, 0.],
            [0., 0.1],
            [0.2, 0.3],
            [-0.1, 0.1],
            [0.3, 0.1],
        ];
        let p = SmallParams {
            neighbors: 4,
            local_neighbors: 3,
            perplexity: 2.,
            aff_top: 3,
            early_iters: 2,
            main_iters: 4,
            landmarks: 4,
            sample_points: 8,
            ..Default::default()
        };
        let f = fit_with_initial(&x, 6, 2, &y, &p).unwrap();
        assert_eq!(f, fit_with_initial(&x, 6, 2, &y, &p).unwrap());
        assert!(f.iter().map(|q| q[0]).sum::<f32>().abs() < 1e-5);
    }
}

#[cfg(test)]
mod tiled_knn_tests {
    use super::*;
    fn scalar(x: &[f32], n: usize, d: usize, k: usize) -> Result<(Vec<usize>, Vec<f32>), Error> {
        let (mut ids, mut ds) = (Vec::new(), Vec::new());
        for i in 0..n {
            let mut row = Vec::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let v = distance_sq(&x[i * d..(i + 1) * d], &x[j * d..(j + 1) * d]);
                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }
                row.push((v, j));
            }
            row.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for &(v, j) in &row[..k] {
                ids.push(j);
                ds.push(v.sqrt());
            }
        }
        Ok((ids, ds))
    }
    #[test]
    fn exact_tiles_keep_scalar_feature_order_and_tie_breaks() {
        let mut rng = SplitMix64::new(91872);
        for n in [2, 7, 8, 9, 16, 17, 33, 65] {
            for d in [1, 3, 8, 31, 64, 129] {
                let mut x: Vec<f32> = (0..n * d)
                    .map(|i| {
                        if i % 13 == 0 {
                            -0.0
                        } else {
                            (rng.next_u64() % 1000) as f32 * 0.12345 - 50.
                        }
                    })
                    .collect();
                if n > 2 {
                    let row = x[..d].to_vec();
                    x[d..2 * d].copy_from_slice(&row);
                }
                let k = (n / 2).max(1);
                let (i, a) = scalar(&x, n, d, k).unwrap();
                let (j, b) = exact_knn(&x, n, d, k).unwrap();
                assert_eq!(i, j);
                assert_eq!(
                    a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }
    #[test]
    fn refused_overflow_and_nonfinite_remain_refused() {
        assert_eq!(
            exact_knn(&[f32::MAX, -f32::MAX], 2, 1, 1),
            Err(Error::NonFinite)
        );
        assert_eq!(exact_knn(&[0., f32::NAN], 2, 1, 1), Err(Error::Shape));
        assert_eq!(exact_knn(&[0., 1.], 2, 1, 2), Err(Error::Shape));
    }
}
