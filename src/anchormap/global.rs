//! Native global target and cluster-force stages, adapted from AnchorMap
//! revision 3739f4a4a420c603f40defa75b276526e3e6fa11 (BSD-3-Clause,
//! original copyright and license in LICENSE-ANCHORMAP).
use super::init::centre_distances;
use super::{distance_sq, finite, points, Error, LmcSample, MAX_D, MAX_N, MAX_PAIRS};
const MAX_CENTRES: usize = 256;
const HIST: usize = 1 << 18;
const LUT: usize = 16385;

/// Source's symmetric union kNN centre graph, all-pairs Dijkstra and median
/// path/straight-line fallback for disconnected components. Tie order is
/// canonical row identity; never treats a disconnected path as zero length.
pub fn centre_geodesic(c: &[f32], k: usize, d: usize, neighbors: usize) -> Result<Vec<f64>, Error> {
    if neighbors == 0 {
        return Err(Error::Parameter);
    }
    let dist = centre_distances(c, k, d)?;
    let mut adj = vec![Vec::<(usize, f64)>::new(); k];
    let kg = neighbors.min(k - 1);
    let mut seen = vec![false; k * k];
    for i in 0..k {
        let mut ids: Vec<_> = (0..k).filter(|&j| j != i).collect();
        ids.sort_unstable_by(|&a, &b| dist[i * k + a].total_cmp(&dist[i * k + b]).then(a.cmp(&b)));
        for &j in &ids[..kg] {
            if !seen[i * k + j] {
                seen[i * k + j] = true;
                seen[j * k + i] = true;
                adj[i].push((j, dist[i * k + j]));
                adj[j].push((i, dist[i * k + j]));
            }
        }
    }
    let mut out = vec![f64::INFINITY; k * k];
    let mut done = vec![false; k];
    for s in 0..k {
        let row = &mut out[s * k..(s + 1) * k];
        row[s] = 0.;
        done.fill(false);
        for _ in 0..k {
            let i = match (0..k)
                .filter(|&j| !done[j] && row[j].is_finite())
                .min_by(|&a, &b| row[a].total_cmp(&row[b]).then(a.cmp(&b)))
            {
                Some(i) => i,
                None => break,
            };
            done[i] = true;
            for &(j, w) in &adj[i] {
                let v = row[i] + w;
                if v < row[j] {
                    row[j] = v;
                }
            }
        }
    }
    let mut ratio: Vec<_> = out
        .iter()
        .zip(&dist)
        .filter_map(|(&g, &x)| {
            if g.is_finite() && x > 0. {
                Some(g / x)
            } else {
                None
            }
        })
        .collect();
    ratio.sort_unstable_by(f64::total_cmp);
    let m = ratio.len();
    let median = if m == 0 {
        1.
    } else if m % 2 == 1 {
        ratio[m / 2]
    } else {
        (ratio[m / 2 - 1] + ratio[m / 2]) * 0.5
    };
    for (g, &x) in out.iter_mut().zip(&dist) {
        if !g.is_finite() {
            *g = x * median;
        }
    }
    Ok(out)
}
#[derive(Clone, Copy)]
pub struct GeoTarget<'a> {
    pub groups: &'a [usize],
    pub centres: usize,
    pub distances: &'a [f64],
    pub weight: f32,
}
impl GeoTarget<'_> {
    fn valid(self, n: usize) -> bool {
        let k = self.centres;
        k > 0
            && k <= MAX_CENTRES
            && self.groups.len() == n
            && self.groups.iter().all(|&j| j < k)
            && self.distances.len() == k * k
            && self.distances.iter().all(|v| v.is_finite() && *v >= 0.)
            && self.weight.is_finite()
            && (0. ..=1.).contains(&self.weight)
    }
    fn target(self, i: usize, j: usize, dh: f32) -> f32 {
        (1. - self.weight) * dh
            + self.weight
                * dh.max(self.distances[self.groups[i] * self.centres + self.groups[j]] as f32)
    }
}
/// Frozen upstream histogram rank transform: H=2^18 bins over all fixed
/// bank point-landmark pairs, linear CDF, 16,385-entry table through .9999
/// quantile. Constant targets have no rank preference; return explicit
/// neutral midrank instead of the reference's division-by-zero.
pub fn rank_targets(b: &mut [f32]) -> Result<(), Error> {
    if b.is_empty() || b.len() > MAX_PAIRS || !finite(b) || b.iter().any(|v| *v < 0.) {
        return Err(Error::Shape);
    }
    let lo = b.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = b.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if hi == lo {
        b.fill(0.5);
        return Ok(());
    }
    let hs = HIST as f64 / (hi as f64 - lo as f64);
    let mut hist = vec![0u32; HIST];
    for &v in b.iter() {
        let bin = (((v as f64 - lo as f64) * hs) as usize).min(HIST - 1);
        hist[bin] += 1;
    }
    let mut cum = vec![0.; HIST + 1];
    for h in 0..HIST {
        cum[h + 1] = cum[h] + hist[h] as f64;
    }
    for v in &mut cum {
        *v /= b.len() as f64;
    }
    let cdf = |v: f64| {
        let u = ((v - lo as f64) * hs).clamp(0., HIST as f64);
        let h = (u as usize).min(HIST - 1);
        cum[h] + (u - h as f64) * (cum[h + 1] - cum[h])
    };
    let mut hq = 0;
    while hq + 1 < HIST && cum[hq + 1] < 0.9999 {
        hq += 1;
    }
    let hi = (lo as f64 + (hq + 1) as f64 / hs) as f32;
    let inv = if hi > lo {
        (LUT - 1) as f32 / (hi - lo)
    } else {
        0.
    };
    let lt: Vec<_> = (0..LUT)
        .map(|j| cdf(lo as f64 + (hi as f64 - lo as f64) * j as f64 / (LUT - 1) as f64) as f32)
        .collect();
    for v in b {
        let u = ((*v - lo) * inv).clamp(0., (LUT - 1) as f32 - 1e-3);
        let j = (u as usize).min(LUT - 2);
        let f = u - j as f32;
        *v = lt[j] + f * (lt[j + 1] - lt[j]);
    }
    Ok(())
}
#[derive(Debug, Clone)]
pub struct LandmarkBank {
    n: usize,
    landmarks: Vec<usize>,
    targets: Vec<f32>,
}
impl LandmarkBank {
    /// Native data-distance transform and global rank target for fixed
    /// source landmark identities. Source transposed norm-dot bank with exact
    /// close-pair cancellation repair. Caller controls source draw order.
    pub fn ranked(
        x: &[f32],
        n: usize,
        d: usize,
        landmarks: &[usize],
        geo: Option<GeoTarget<'_>>,
    ) -> Result<Self, Error> {
        if n < 2
            || n > MAX_N
            || d == 0
            || d > MAX_D
            || n.checked_mul(d) != Some(x.len())
            || !finite(x)
            || landmarks.is_empty()
            || landmarks.len() > 1024
            || n.checked_mul(landmarks.len()).is_none_or(|m| m > MAX_PAIRS)
            || landmarks.iter().any(|&j| j >= n)
            || geo.is_some_and(|g| !g.valid(n))
        {
            return Err(Error::Shape);
        }
        // Same columnar layout as upstream build_bank: one feature-major
        // landmark block and borrowed input rows; no repeated feature copies.
        let bl = landmarks.len();
        let mut lt = vec![0f32; d * bl];
        let mut lsq = vec![0f32; bl];
        for (j, &id) in landmarks.iter().enumerate() {
            for h in 0..d {
                let v = x[id * d + h];
                lt[h * bl + j] = v;
                lsq[j] += v * v;
            }
        }
        let mut b = vec![0f32; n * bl];
        let mut acc = vec![0f32; bl];
        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            let xsq = row.iter().map(|q| q * q).sum::<f32>();
            acc.fill(0.);
            if !xsq.is_finite() {
                return Err(Error::NonFinite);
            }
            for (h, &v) in row.iter().enumerate() {
                for (a, &l) in acc.iter_mut().zip(&lt[h * bl..(h + 1) * bl]) {
                    *a += v * l;
                }
            }
            for (j, &id) in landmarks.iter().enumerate() {
                let ss = xsq + lsq[j];
                let mut ds = ss - 2. * acc[j];
                if ds < 1e-3 * ss {
                    ds = distance_sq(row, &x[id * d..(id + 1) * d]);
                }
                if !ds.is_finite() {
                    return Err(Error::NonFinite);
                }
                let dh = ds.max(0.).sqrt() + 1e-6;
                let v = geo.map_or(dh, |g| g.target(i, id, dh));
                b[i * bl + j] = v.sqrt();
            }
        }
        rank_targets(&mut b)?;
        Ok(Self {
            n,
            landmarks: landmarks.to_vec(),
            targets: b,
        })
    }
    pub fn targets(&self) -> &[f32] {
        &self.targets
    }
    pub fn sample(&self, pts: &[usize], start: usize, l: usize) -> Result<LmcSample, Error> {
        let bl = self.landmarks.len();
        if start >= bl
            || l == 0
            || l > bl
            || l > 256
            || pts.is_empty()
            || pts.iter().any(|&i| i >= self.n)
            || pts.len().checked_mul(l).is_none_or(|m| m > MAX_PAIRS)
        {
            return Err(Error::Shape);
        }
        let lm: Vec<_> = (0..l).map(|j| self.landmarks[(start + j) % bl]).collect();
        let mut b = Vec::with_capacity(pts.len() * l);
        for &i in pts {
            for j in 0..l {
                b.push(self.targets[i * bl + (start + j) % bl]);
            }
        }
        LmcSample::from_targets(self.n, pts, &lm, &b)
    }
}
/// Source group coherence (far_own disabled): per-point gradient blended with
/// the group average. f64 scatter is retained until the original f32 cast.
pub fn coherent_forces(
    f: &[[f64; 2]],
    groups: &[usize],
    k: usize,
    mix: f32,
) -> Result<Vec<[f32; 2]>, Error> {
    let wide = coherent_wide(f, groups, k, mix, None)?;
    let out: Vec<_> = wide
        .into_iter()
        .map(|p| [p[0] as f32, p[1] as f32])
        .collect();
    if !points(&out) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
fn bulk(y: &[[f32; 2]], i: usize, far: f64) -> f64 {
    let p = y[i];
    let r2 = p[0] as f64 * p[0] as f64 + p[1] as f64 * p[1] as f64;
    ((4. - (r2 * far).sqrt()) / 1.5).clamp(0., 1.)
}
fn far_scale(y: &[[f32; 2]]) -> f64 {
    y.len() as f64
        / y.iter()
            .flatten()
            .map(|&v| v as f64 * v as f64)
            .sum::<f64>()
            .max(1e-12)
}
fn coherent_wide(
    f: &[[f64; 2]],
    groups: &[usize],
    k: usize,
    mix: f32,
    far_y: Option<&[[f32; 2]]>,
) -> Result<Vec<[f64; 2]>, Error> {
    if f.len() != groups.len()
        || f.is_empty()
        || f.len() > MAX_N
        || k == 0
        || k > MAX_CENTRES
        || groups.iter().any(|&i| i >= k)
        || !mix.is_finite()
        || !(0. ..=1.).contains(&mix)
        || f.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error::Shape);
    }
    let mut gm = vec![[0.; 2]; k];
    let mut counts = vec![0usize; k];
    for (&p, &j) in f.iter().zip(groups) {
        gm[j][0] += p[0];
        gm[j][1] += p[1];
        counts[j] += 1;
    }
    let mix = mix as f64;
    if far_y.is_some_and(|y| y.len() != f.len() || !points(y)) {
        return Err(Error::Shape);
    }
    let far = far_y.map_or(0., far_scale);
    let out: Vec<_> = f
        .iter()
        .zip(groups)
        .enumerate()
        .map(|(i, (p, &j))| {
            let mix = mix * far_y.map_or(1., |y| bulk(y, i, far));
            [
                (1. - mix) * p[0] + mix * gm[j][0] / counts[j] as f64,
                (1. - mix) * p[1] + mix * gm[j][1] / counts[j] as f64,
            ]
        })
        .collect();
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
#[derive(Debug, Clone)]
pub struct ClusterSample {
    labels: Vec<usize>,
    counts: Vec<f32>,
    live: Vec<usize>,
    pairs: Vec<(usize, usize)>,
    targets: Vec<f64>,
}
impl ClusterSample {
    /// Groups and data-side targets from a frozen grouping of source rows,
    /// identical upper-triangle order to np.triu_indices.
    pub fn from_labels(
        x: &[f32],
        n: usize,
        d: usize,
        labels: &[usize],
        k: usize,
    ) -> Result<Self, Error> {
        if n < 2
            || n > MAX_N
            || d == 0
            || d > MAX_D
            || n.checked_mul(d) != Some(x.len())
            || !finite(x)
            || labels.len() != n
            || k < 2
            || k > MAX_CENTRES
            || labels.iter().any(|&j| j >= k)
        {
            return Err(Error::Shape);
        }
        let mut counts = vec![0f32; k];
        let mut sums = vec![0f64; k * d];
        for (i, &j) in labels.iter().enumerate() {
            counts[j] += 1.;
            for t in 0..d {
                sums[j * d + t] += x[i * d + t] as f64;
            }
        }
        let live: Vec<_> = (0..k).filter(|&j| counts[j] > 0.).collect();
        if live.len() < 2 {
            return Err(Error::Parameter);
        }
        for &j in &live {
            for t in 0..d {
                sums[j * d + t] /= counts[j] as f64;
            }
        }
        let mut pairs = Vec::new();
        let mut targets = Vec::new();
        for i in 0..live.len() {
            for j in i + 1..live.len() {
                let a = live[i];
                let b = live[j];
                let ds = (0..d)
                    .map(|t| (sums[a * d + t] - sums[b * d + t]).powi(2))
                    .sum::<f64>();
                pairs.push((i, j));
                targets.push(ds.sqrt().sqrt());
            }
        }
        Ok(Self {
            labels: labels.to_vec(),
            counts,
            live,
            pairs,
            targets,
        })
    }
    /// Reference cluster LMC map-space correlation gradient, both endpoints.
    /// The same group count division and scalar weight (far_own disabled).
    pub fn forces(
        &self,
        y: &[[f32; 2]],
        weight: f32,
        scale: f32,
    ) -> Result<(Vec<[f32; 2]>, f64), Error> {
        self.forces_far(y, weight, scale, false)
    }
    fn forces_far(
        &self,
        y: &[[f32; 2]],
        weight: f32,
        scale: f32,
        far_own: bool,
    ) -> Result<(Vec<[f32; 2]>, f64), Error> {
        if y.len() != self.labels.len()
            || !points(y)
            || !weight.is_finite()
            || weight < 0.
            || !scale.is_finite()
            || scale < 0.
        {
            return Err(Error::Shape);
        }
        let k = self.counts.len();
        let mut mu = vec![[0f64; 2]; k];
        for (&p, &j) in y.iter().zip(&self.labels) {
            mu[j][0] += p[0] as f64;
            mu[j][1] += p[1] as f64;
        }
        let g2: Vec<_> = self
            .live
            .iter()
            .map(|&j| {
                [
                    mu[j][0] / self.counts[j] as f64,
                    mu[j][1] / self.counts[j] as f64,
                ]
            })
            .collect();
        let mut s2 = Vec::with_capacity(self.pairs.len());
        let mut av = Vec::with_capacity(self.pairs.len());
        let (mut sa, mut sb) = (0., 0.);
        for (e, &(i, j)) in self.pairs.iter().enumerate() {
            let dx = g2[i][0] - g2[j][0];
            let dy = g2[i][1] - g2[j][1];
            let v = dx * dx + dy * dy + 1e-8;
            let a = v.powf(0.25);
            s2.push(v);
            av.push(a);
            sa += a;
            sb += self.targets[e];
        }
        let ma = sa / av.len() as f64;
        let mb = sb / av.len() as f64;
        let (mut saa, mut sbb, mut sab) = (0., 0., 0.);
        for (&a, &b) in av.iter().zip(&self.targets) {
            let ac = a - ma;
            let bc = b - mb;
            saa += ac * ac;
            sbb += bc * bc;
            sab += ac * bc;
        }
        let na = saa.sqrt() + 1e-12;
        let nb = sbb.sqrt() + 1e-12;
        let r = sab / (na * nb);
        let mut gk = vec![[0f64; 2]; self.live.len()];
        for (e, &(i, j)) in self.pairs.iter().enumerate() {
            let gdl = -((self.targets[e] - mb) / nb - r * (av[e] - ma) / na) / na;
            let coef = gdl * 0.5 * s2[e].powf(-0.75);
            let dx = g2[i][0] - g2[j][0];
            let dy = g2[i][1] - g2[j][1];
            gk[i][0] += coef * dx;
            gk[i][1] += coef * dy;
            gk[j][0] -= coef * dx;
            gk[j][1] -= coef * dy;
        }
        let mut gc = vec![[0.; 2]; k];
        for (u, &j) in self.live.iter().enumerate() {
            gc[j] = [
                ((weight * scale) as f64 * gk[u][0] / self.counts[j] as f64) as f32,
                ((weight * scale) as f64 * gk[u][1] / self.counts[j] as f64) as f32,
            ];
        }
        let far = if far_own { far_scale(y) } else { 0. };
        let out: Vec<_> = self
            .labels
            .iter()
            .enumerate()
            .map(|(i, &j)| {
                let w = bulk(y, i, far) as f32;
                [w * gc[j][0], w * gc[j][1]]
            })
            .collect();
        if !r.is_finite() || !points(&out) {
            return Err(Error::NonFinite);
        }
        Ok((out, r))
    }
    pub fn targets(&self) -> &[f64] {
        &self.targets
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disconnected_paths_and_duplicate_points() {
        let c = [0., 1., 10., 11.];
        let g = centre_geodesic(&c, 4, 1, 1).unwrap();
        assert_eq!(g[1], 1.);
        assert_eq!(g[2], 10.);
        assert_eq!(g[3], 11.);
        assert_eq!(g[0], 0.);
        let g = centre_geodesic(&[0., 0., 1., 1.], 4, 1, 1).unwrap();
        assert_eq!(g[1], 0.);
    }
    #[test]
    fn rank_and_circular_sample() {
        let mut b = [1., 1., 1.];
        rank_targets(&mut b).unwrap();
        assert_eq!(b, [0.5; 3]);
        let x = [0., 1., 2., 4.];
        let bank = LandmarkBank::ranked(&x, 4, 1, &[0, 1, 3], None).unwrap();
        assert!(bank.targets().iter().all(|v| (0. ..=1.).contains(v)));
        let sample = bank.sample(&[0, 0, 3], 2, 2).unwrap();
        assert_eq!(sample.landmarks, vec![3, 0]);
        assert_eq!(
            sample.b,
            vec![
                bank.targets()[2],
                bank.targets()[0],
                bank.targets()[2],
                bank.targets()[0],
                bank.targets()[11],
                bank.targets()[9]
            ]
        );
    }
    #[test]
    fn group_coherence_preserves_total() {
        let p = [[1., 3.], [3., 5.], [-4., -8.]];
        let g = coherent_forces(&p, &[0, 0, 1], 2, 0.7).unwrap();
        assert!((g.iter().map(|x| x[0]).sum::<f32>()).abs() < 1e-6);
        assert!((g.iter().map(|x| x[1]).sum::<f32>()).abs() < 1e-6);
        assert_eq!(g[2], [-4., -8.]);
    }
    #[test]
    fn cluster_force_same_group_and_empty() {
        let x = [0., 0., 0., 1., 2., 0., 2., 1., 1., 3.];
        let y = [[0., 0.], [0., 1.], [1., 0.], [1., 1.], [0., 3.]];
        let c = ClusterSample::from_labels(&x, 5, 2, &[0, 0, 1, 1, 3], 4).unwrap();
        let (g, r) = c.forces(&y, 0.5, 1.).unwrap();
        assert!(r.is_finite());
        assert_eq!(g[0], g[1]);
        assert_eq!(g[2], g[3]);
        assert_eq!(c.targets().len(), 3);
        assert!(g.iter().map(|p| p[0]).sum::<f32>().abs() < 1e-5);
    }
}

/// Bounded native ranked/global exact-pair variant. It includes the source
/// sheet target test, source centre-first init, global rank bank, rotating
/// coherent groups, sampled nested cluster pool and source phase reset.
/// Limitations: no PCA dimension reduction (requires d<=256), bounded 256
/// micro-centres, native SplitMix64 for setup draws rather than NumPy PCG64,
/// exact repulsion, one-off source teleport, no rigid/snap, no final overlapping-window polish.
/// This is NOT equivalent to the complete default AnchorMap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RepulsionReceipt {
    pub exact_steps: usize,
    pub grid_steps: usize,
    pub split_steps: usize,
    pub outlier_steps: usize,
    pub max_grid: usize,
}
pub fn fit_ranked_small(
    x: &[f32],
    n: usize,
    d: usize,
    p: &super::SmallParams,
) -> Result<Vec<[f32; 2]>, Error> {
    fit_ranked_impl(x, n, d, p, false, false, super::init::classical_mds).map(|v| v.0)
}
/// Explicit source CPU geometry selector, retaining a per-fit cache and
/// repulsion mode receipt. Unsupported bounded geometry returns Error;
/// it never silently falls back to a different approximate kernel.
pub fn fit_ranked_selected(
    x: &[f32],
    n: usize,
    d: usize,
    p: &super::SmallParams,
) -> Result<(Vec<[f32; 2]>, RepulsionReceipt), Error> {
    fit_ranked_impl(x, n, d, p, true, false, super::init::classical_mds)
}
/// Per-MDS invocation disposition: quality geometry probes and centre seed.
#[derive(Debug, Clone, PartialEq)]
pub struct LeadingFitReceipt {
    pub repulsion: RepulsionReceipt,
    pub mds: Vec<super::init::leading::LeadingPath>,
}
/// Explicit experimental leading MDS; every fallback is reported. The
/// separate existing exact selected fit is unchanged.
pub fn fit_ranked_selected_leading(
    x: &[f32],
    n: usize,
    d: usize,
    p: &super::SmallParams,
) -> Result<(Vec<[f32; 2]>, LeadingFitReceipt), Error> {
    let mut paths = Vec::with_capacity(3);
    let (y, repulsion) = fit_ranked_impl(x, n, d, p, true, false, |mat, k| {
        let result = super::init::leading::classical_mds_leading(mat, k)?;
        paths.push(result.path);
        Ok(result.coordinates)
    })?;
    Ok((
        y,
        LeadingFitReceipt {
            repulsion,
            mds: paths,
        },
    ))
}
/// Explicit source NumPy PCG64 setup stream for E-means and cluster sampling;
/// the existing iterative optimizer and polish RNG semantics remain unchanged.
pub fn fit_ranked_selected_leading_numpy_setup(
    x: &[f32],
    n: usize,
    d: usize,
    p: &super::SmallParams,
) -> Result<(Vec<[f32; 2]>, LeadingFitReceipt), Error> {
    // Source setup adds bounded child seeds; never wrap the declared seed.
    if p.seed.checked_add(3000).is_none() {
        return Err(Error::Parameter);
    }
    let mut paths = Vec::with_capacity(3);
    let (y, repulsion) = fit_ranked_impl(x, n, d, p, true, true, |mat, k| {
        let result = super::init::leading::classical_mds_leading(mat, k)?;
        paths.push(result.path);
        Ok(result.coordinates)
    })?;
    Ok((
        y,
        LeadingFitReceipt {
            repulsion,
            mds: paths,
        },
    ))
}
fn fit_ranked_impl(
    x: &[f32],
    n: usize,
    d: usize,
    p: &super::SmallParams,
    selected: bool,
    numpy_setup: bool,
    mut mds: impl FnMut(&[f64], usize) -> Result<Vec<[f64; 2]>, Error>,
) -> Result<(Vec<[f32; 2]>, RepulsionReceipt), Error> {
    if d > 256 {
        let (projected, nd) = super::init::pca_scores(x, n, d, 256)?;
        return fit_ranked_impl(&projected, n, nd, p, selected, numpy_setup, mds);
    }

    use super::init::{
        centre_initial_with, emeans as native_emeans, emeans_numpy, emeans_numpy_repeated,
        emeans_repeated as native_repeated, weighted_smacof,
    };
    let emeans = if numpy_setup {
        emeans_numpy
    } else {
        native_emeans
    };
    let emeans_repeated = if numpy_setup {
        emeans_numpy_repeated
    } else {
        native_repeated
    };
    use super::{build_affinity, repulsion_exact, step, AdmittedCsr, SmallParams};
    use crate::rng::SplitMix64;
    if n < 4
        || n > MAX_N
        || d == 0
        || d > 256
        || n.checked_mul(d) != Some(x.len())
        || !finite(x)
        || p.main_iters == 0
        || p.early_iters
            .checked_add(p.main_iters)
            .is_none_or(|v| v > 2000)
        || p.reuse == 0
        || p.sample_points == 0
        || p.landmarks == 0
        || p.landmarks > 256
        || !p.global_weight.is_finite()
        || p.global_weight <= 0.
        || !p.local_mix.is_finite()
        || !(0. ..=1.).contains(&p.local_mix)
        || ![p.early_exaggeration, p.late_exaggeration]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
    {
        return Err(Error::Parameter);
    }
    let mut q: SmallParams = p.clone();
    q.neighbors = q.neighbors.min(n - 1).max(2);
    q.local_neighbors = q.local_neighbors.min(q.neighbors).max(2);
    q.aff_top = q.aff_top.min(q.neighbors);
    q.perplexity = q.perplexity.min(((q.neighbors - 1) as f64 / 3.).max(1.5));
    q.lr_div = 2.;
    if q.aff_top == 0 {
        return Err(Error::Parameter);
    }
    let mut xc = x.to_vec();
    for h in 0..d {
        let mu = (0..n).map(|i| x[i * d + h] as f64).sum::<f64>() / n as f64;
        for i in 0..n {
            xc[i * d + h] -= mu as f32;
        }
    }
    let k = (n / 4).clamp(2, MAX_CENTRES);
    let kc = k.min(((1.5 * (n as f64).sqrt()).round() as usize).max(2));
    let fine = emeans(&xc, n, d, k, 2, 4096, q.seed)?;
    let ds = centre_distances(&fine.values, k, d)?;
    let geo = centre_geodesic(&fine.values, k, d, 10)?;
    let mut quality = |mat: &[f64]| -> Result<f64, Error> {
        let mass: Vec<_> = fine.counts.iter().map(|&v| v as f64).collect();
        let y = weighted_smacof(mat, &mds(mat, k)?, &mass, 100)?;
        let (mut sw, mut sa, mut sb) = (0., 0., 0.);
        for i in 0..k {
            for j in 0..k {
                if i == j {
                    continue;
                }
                let w = mass[i] * mass[j];
                let dx = y[i][0] - y[j][0];
                let dy = y[i][1] - y[j][1];
                sw += w;
                sa += w * mat[i * k + j];
                sb += w * (dx * dx + dy * dy).sqrt();
            }
        }
        if sw <= 0. {
            return Err(Error::Parameter);
        }
        let ma = sa / sw;
        let mb = sb / sw;
        let (mut aa, mut bb, mut ab) = (0., 0., 0.);
        for i in 0..k {
            for j in 0..k {
                if i == j {
                    continue;
                }
                let w = mass[i] * mass[j] / sw;
                let a = mat[i * k + j] - ma;
                let dx = y[i][0] - y[j][0];
                let dy = y[i][1] - y[j][1];
                let b = (dx * dx + dy * dy).sqrt() - mb;
                aa += w * a * a;
                bb += w * b * b;
                ab += w * a * b;
            }
        }
        Ok(ab * ab / (aa * bb).max(1e-12))
    };
    let fg = quality(&geo)?;
    let mut sheet = ((fg - 0.99) / 0.009).clamp(0., 1.);
    if sheet > 0. && fg <= quality(&ds)? {
        sheet = 0.;
    }
    let geo_weight = sheet.max(0.07) as f32;
    let weight = q.global_weight * (1. + 3. * sheet as f32);
    let c = if sheet == 0. && kc < k {
        emeans(&xc, n, d, kc, 2, 4096, q.seed)?
    } else {
        fine.clone()
    };
    let target = if sheet > 0. {
        let ratio = ds.iter().sum::<f64>() / geo.iter().sum::<f64>().max(1e-12);
        ds.iter()
            .zip(&geo)
            .map(|(&a, &g)| (1. - geo_weight as f64) * a + geo_weight as f64 * g * ratio)
            .collect()
    } else {
        centre_distances(&c.values, c.counts.len(), d)?
    };
    let initial = centre_initial_with(&xc, n, d, &c, &target, 100, 16, 10., mds)?;
    let mut perm: Vec<_> = (0..n).collect();
    perm.sort_by_key(|&i| fine.assignment[i]);
    let x: Vec<_> = perm
        .iter()
        .flat_map(|&i| xc[i * d..(i + 1) * d].iter().copied())
        .collect();
    let mut y: Vec<_> = perm.iter().map(|&i| initial[i]).collect();
    let fine_groups: Vec<_> = perm.iter().map(|&i| fine.assignment[i]).collect();
    let groups: Vec<_> = perm.iter().map(|&i| c.assignment[i]).collect();
    let mut rotations = vec![(groups.clone(), c.counts.len())];
    if sheet == 0. {
        for (j, mul) in [0.75, 3., 6.].into_iter().enumerate() {
            let kj = ((mul * (n as f64).sqrt()).round() as usize).max(2);
            if kj as f64 >= 0.9 * k as f64 {
                rotations.push((fine_groups.clone(), k));
            } else {
                let cc = emeans(
                    &fine.values,
                    k,
                    d,
                    kj,
                    3,
                    4096,
                    q.seed + 1000 * (j as u64 + 1),
                )?;
                rotations.push((fine_groups.iter().map(|&a| cc.assignment[a]).collect(), kj));
            }
        }
    }
    // Source nested cluster pool (sampled repeated centre rows, not expanded).
    let mut setup_rng = SplitMix64::new(q.seed);
    let mut source_rng = super::init::numpy_rng::NumpyPcg64::new(q.seed);
    let rows: Vec<_> = if numpy_setup {
        (0..n)
            .map(|_| source_rng.below(n).map(|i| groups[i]))
            .collect::<Result<_, _>>()?
    } else {
        (0..n)
            .map(|_| groups[setup_rng.below(n as u64) as usize])
            .collect()
    };
    let kmax = (c.counts.len() / 2).clamp(2, MAX_CENTRES);
    let kmin = 8.min(kmax);
    let mut pool = Vec::new();
    for j in 0..16 {
        let kl = ((kmin as f64).ln()
            + (if numpy_setup {
                source_rng.unit()
            } else {
                setup_rng.unit()
            }) * ((kmax as f64).ln() - (kmin as f64).ln()))
        .exp();
        let kl = if numpy_setup {
            kl.round_ties_even()
        } else {
            kl.round()
        } as usize;
        let cc = emeans_repeated(
            &c.values,
            c.counts.len(),
            d,
            &rows,
            kl,
            3,
            4096,
            q.seed + 100 + j,
        )?;
        let assign: Vec<_> = c
            .values
            .chunks_exact(d)
            .map(|r| {
                cc.values
                    .chunks_exact(d)
                    .enumerate()
                    .min_by(|a, b| {
                        distance_sq(r, a.1)
                            .total_cmp(&distance_sq(r, b.1))
                            .then(a.0.cmp(&b.0))
                    })
                    .unwrap()
                    .0
            })
            .collect();
        let lab: Vec<_> = groups.iter().map(|&a| assign[a]).collect();
        if let Ok(s) = ClusterSample::from_labels(&x, n, d, &lab, kl) {
            pool.push(s);
        }
    }
    let graph = build_affinity(&x, n, d, &q)?;
    let admitted_graph = AdmittedCsr::new(&graph, n)?;
    let mut rng = SplitMix64::new(
        q.seed
            .wrapping_add(7)
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(1),
    );
    let mut bank = None;
    let mut sample = None;
    let mut calls = 0usize;
    use super::fft_grid::selector::{Mode, Selector, SelectorParams};
    let mut selector = if selected {
        Some(Selector::new(SelectorParams::default())?)
    } else {
        None
    };
    let mut receipt = RepulsionReceipt::default();
    let (mut upd, mut gains) = (vec![[0.; 2]; n], vec![[1.; 2]; n]);
    let total = q.early_iters + q.main_iters;
    let start = ((q.early_iters as f64 / total as f64 - 0.001).max(0.) * 1e4).round() / 1e4;
    let full = (((q.early_iters + q.main_iters.min(50)) as f64 / total as f64).min(1.) * 1e4)
        .round()
        / 1e4;
    for it in 0..total {
        let early = it < q.early_iters;
        if it == q.early_iters + ((q.main_iters as f64 * 2. / 7.).round() as usize) {
            let (lab, _) = &rotations[1 % rotations.len()];
            teleport(&x, n, d, &mut y, lab, 10, 0.5, 3, Some(&mut upd))?;
        }
        if it == q.early_iters {
            upd.fill([0.; 2]);
            gains.fill([1.; 2]);
        }
        let exag = if early {
            q.early_exaggeration
        } else {
            q.late_exaggeration
        };
        let m = it.saturating_sub(q.early_iters) as f32;
        let mom = if it < q.early_iters + 25 {
            0.5
        } else {
            0.8 + 0.1
                * ((m - 50.) / 50.)
                    .min((q.main_iters as f32 - 60. - m) / 60.)
                    .clamp(0., 1.)
        };
        let lr = (n as f32 / exag.max(if early { 1. } else { 2. })).max(50.);
        let a = admitted_graph.forces(&y, 1.)?;
        let r = if let Some(ref mut sel) = selector {
            if it == ((0.9 * total as f64) as usize) {
                sel.set_cell(0.75)?;
            }
            let (r, _, mode) = sel.repulsion(&y)?;
            match mode {
                Mode::Exact => receipt.exact_steps += 1,
                Mode::Grid {
                    size,
                    split,
                    outliers,
                } => {
                    receipt.grid_steps += 1;
                    receipt.split_steps += usize::from(split);
                    receipt.outlier_steps += usize::from(outliers > 0);
                    receipt.max_grid = receipt.max_grid.max(size);
                }
            }
            r
        } else {
            receipt.exact_steps += 1;
            repulsion_exact(&y, 1.)?.0
        };
        let f = it as f64 / (total - 1).max(1) as f64;
        let ramp = if full <= start {
            0.
        } else {
            ((f - start) / (full - start)).clamp(0., 1.) as f32
        };
        let mut extra = vec![[0.; 2]; n];
        if ramp > 0. {
            if sample.is_none() || calls % q.reuse == 0 {
                let mut draw = || ((rng.next_u64() as u128 * n as u128) >> 64) as usize;
                let pts: Vec<_> = (0..n.min(q.sample_points.max(n / 2)))
                    .map(|_| draw())
                    .collect();
                if bank.is_none() {
                    let lm: Vec<_> = (0..512).map(|_| draw()).collect();
                    bank = Some(LandmarkBank::ranked(
                        &x,
                        n,
                        d,
                        &lm,
                        Some(GeoTarget {
                            groups: &fine_groups,
                            centres: k,
                            distances: &geo,
                            weight: geo_weight,
                        }),
                    )?);
                }
                let off = ((rng.next_u64() as u128 * 512) >> 64) as usize;
                sample = Some(bank.as_ref().unwrap().sample(&pts, off, q.landmarks)?);
            }
            calls += 1;
            let (f, _) = sample.as_ref().unwrap().forces_wide(&y)?;
            let (lab, k) = &rotations[(it / 2) % rotations.len()];
            let g = coherent_wide(&f, lab, *k, 0.7, Some(&y))?;
            let w = (weight * ramp) as f64;
            for (i, v) in g.iter().enumerate() {
                extra[i] = [(w * v[0]) as f32, (w * v[1]) as f32];
            }
        }
        if !early && !pool.is_empty() {
            let (g, _) = pool[it % pool.len()].forces_far(&y, 0.5, ramp, true)?;
            for (i, p) in g.iter().enumerate() {
                extra[i][0] += p[0];
                extra[i][1] += p[1];
            }
        }
        step(
            &mut y,
            &mut upd,
            &mut gains,
            &a,
            &r,
            Some(&extra),
            exag,
            mom,
            lr,
        )?;
    }
    let mut out = vec![[0.; 2]; n];
    for (i, &j) in perm.iter().enumerate() {
        out[j] = y[i];
    }
    Ok((out, receipt))
}
#[cfg(test)]
mod ranked_tests {
    use super::*;
    #[test]
    fn ranked_path_mounted_and_deterministic() {
        let (n, d) = (32usize, 4usize);
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                (0..d).map(move |j| (((i * 31 + j * 19 + i * j * 3) % 79) as f32 - 39.) / 31.)
            })
            .collect();
        let p = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let a = fit_ranked_small(&x, n, d, &p).unwrap();
        assert_eq!(a, fit_ranked_small(&x, n, d, &p).unwrap());
        assert!(points(&a));
        assert_eq!(a.len(), n);
    }
}
/// Source one-off group relocation; no per-dataset tuning. The choice uses
/// only source/map group centroids and current neighbor intersection.
/// Groups with fewer than five points never move. No live graph mutation.
pub fn teleport(
    x: &[f32],
    n: usize,
    d: usize,
    y: &mut [[f32; 2]],
    labels: &[usize],
    k: usize,
    frac: f64,
    win: usize,
    mut upd: Option<&mut [[f32; 2]]>,
) -> Result<usize, Error> {
    if n == 0
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || n.checked_mul(d) != Some(x.len())
        || !finite(x)
        || y.len() != n
        || !points(y)
        || labels.len() != n
        || labels.iter().any(|&j| j >= MAX_CENTRES)
        || k == 0
        || win == 0
        || k.checked_mul(win).is_none_or(|m| m > MAX_CENTRES)
        || !frac.is_finite()
        || !(0. ..=1.).contains(&frac)
        || upd.as_ref().is_some_and(|u| u.len() != n || !points(u))
    {
        return Err(Error::Shape);
    }
    let g = labels.iter().copied().max().unwrap() + 1;
    let kk = if frac > 0. { win * k } else { k };
    if g < (2 * k).max(win * k) + 2 {
        return Ok(0);
    }
    let mut cnt = vec![0usize; g];
    let mut cx = vec![0f32; g * d];
    let mut cy = vec![[0f32; 2]; g];
    for (i, &j) in labels.iter().enumerate() {
        cnt[j] += 1;
        for h in 0..d {
            cx[j * d + h] += x[i * d + h];
        }
        cy[j][0] += y[i][0];
        cy[j][1] += y[i][1];
    }
    let cy: Vec<_> = cy
        .iter()
        .zip(&cnt)
        .map(|(p, &c)| [p[0] as f64 / c.max(1) as f64, p[1] as f64 / c.max(1) as f64])
        .collect();
    let cx: Vec<_> = cx
        .iter()
        .enumerate()
        .map(|(i, &v)| v as f64 / cnt[i / d].max(1) as f64)
        .collect();
    let mut nx = vec![vec![]; g];
    let mut ny = vec![vec![]; g];
    for i in 0..g {
        let mut dx: Vec<_> = (0..g)
            .filter(|&j| j != i)
            .map(|j| {
                (
                    (0..d)
                        .map(|h| (cx[i * d + h] - cx[j * d + h]).powi(2))
                        .sum::<f64>(),
                    j,
                )
            })
            .collect();
        let mut dy: Vec<_> = (0..g)
            .filter(|&j| j != i)
            .map(|j| {
                (
                    (cy[i][0] - cy[j][0]).powi(2) + (cy[i][1] - cy[j][1]).powi(2),
                    j,
                )
            })
            .collect();
        let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        dx.sort_unstable_by(order);
        dy.sort_unstable_by(order);
        nx[i] = dx[..k].iter().map(|v| v.1).collect();
        ny[i] = dy[..kk].iter().map(|v| v.1).collect();
    }
    let bad: Vec<_> = (0..g)
        .map(|i| {
            let hits = nx[i].iter().filter(|j| ny[i].contains(j)).count();
            cnt[i] >= 5
                && if frac > 0. {
                    (hits as f64 / k as f64) < frac
                } else {
                    hits == 0
                }
        })
        .collect();
    let moved = bad.iter().filter(|&&v| v).count();
    if moved == 0 {
        return Ok(0);
    }
    let mut r = vec![0f64; g];
    for (i, &j) in labels.iter().enumerate() {
        r[j] += (y[i][0] as f64 - cy[j][0]).powi(2) + (y[i][1] as f64 - cy[j][1]).powi(2);
    }
    let mean = [
        cy.iter().map(|p| p[0]).sum::<f64>() / g as f64,
        cy.iter().map(|p| p[1]).sum::<f64>() / g as f64,
    ];
    let mut shift = vec![[0f32; 2]; g];
    for i in 0..g {
        if !bad[i] {
            continue;
        }
        let tgt = [
            nx[i].iter().map(|&j| cy[j][0]).sum::<f64>() / k as f64,
            nx[i].iter().map(|&j| cy[j][1]).sum::<f64>() / k as f64,
        ];
        let away = [tgt[0] - mean[0], tgt[1] - mean[1]];
        let norm = away[0].hypot(away[1]).max(1e-12);
        let r = (r[i] / cnt[i].max(1) as f64).sqrt() * 2.;
        shift[i] = [
            (tgt[0] + away[0] / norm * r - cy[i][0]) as f32,
            (tgt[1] + away[1] / norm * r - cy[i][1]) as f32,
        ];
    }
    for (i, &j) in labels.iter().enumerate() {
        y[i][0] += shift[j][0];
        y[i][1] += shift[j][1];
        if bad[j] {
            if let Some(ref mut u) = upd {
                u[i] = [0.; 2];
            }
        }
    }
    if !points(y) {
        return Err(Error::NonFinite);
    }
    Ok(moved)
}
#[cfg(test)]
mod teleport_tests {
    use super::*;
    #[test]
    fn no_small_group_or_too_few_groups_move() {
        let x = [0., 1., 2., 3.];
        let mut y = [[0., 0.], [1., 0.], [2., 0.], [3., 0.]];
        let mut u = [[1., 1.]; 4];
        assert_eq!(
            teleport(&x, 4, 1, &mut y, &[0, 1, 2, 3], 10, 0.5, 3, Some(&mut u)).unwrap(),
            0
        );
        assert_eq!(u, [[1., 1.]; 4]);
    }
}
#[cfg(test)]
mod selector_mount_tests {
    use super::*;
    #[test]
    fn small_selector_exact_and_receipts_match_full_path() {
        let (n, d) = (32usize, 4usize);
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                (0..d).map(move |j| (((i * 31 + j * 19 + i * j * 3) % 79) as f32 - 39.) / 31.)
            })
            .collect();
        let p = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let a = fit_ranked_small(&x, n, d, &p).unwrap();
        let (b, receipt) = fit_ranked_selected(&x, n, d, &p).unwrap();
        assert_eq!(a, b);
        assert_eq!(receipt.exact_steps, 13);
        assert_eq!(receipt.grid_steps, 0);
        let (c, receipt2) = fit_ranked_selected(&x, n, d, &p).unwrap();
        assert_eq!(b, c);
        assert_eq!(receipt, receipt2);
    }
}
#[cfg(test)]
mod numpy_setup_mount {
    use super::*;
    #[test]
    fn deterministic_explicit_source_setup() {
        let (n, d) = (37, 5);
        let x: Vec<_> = (0..n)
            .flat_map(|i| {
                (0..d).map(move |j| (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.)
            })
            .collect();
        let p = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let a = fit_ranked_selected_leading_numpy_setup(&x, n, d, &p).unwrap();
        assert_eq!(a.0.len(), n);
        assert_eq!(a.1.repulsion.exact_steps, 13);
        assert_eq!(
            a,
            fit_ranked_selected_leading_numpy_setup(&x, n, d, &p).unwrap()
        );
    }
}
