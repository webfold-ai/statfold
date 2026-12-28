//! Native bounded 2D centre-initialization stages adapted from AnchorMap
//! (BSD-3-Clause; original LICENSE-ANCHORMAP). Exact product-weight SMACOF
//! uses the analytic weighted graph Laplacian inverse on its zero-sum RHS.
//! No arbitrary weighting matrix or hidden approximation is accepted.
use super::{distance_sq, finite, points, Error, MAX_D, MAX_N};
use crate::gram::{chol_solve, cholesky};
use crate::rng::SplitMix64;
pub mod leading;
pub mod numpy_rng;
const MAX_CENTRES: usize = 256;
fn f64_finite(x: &[f64]) -> bool {
    x.iter().all(|x| x.is_finite())
}
fn valid_dist(d: &[f64], n: usize) -> bool {
    n >= 2
        && n <= MAX_CENTRES
        && n * n == d.len()
        && f64_finite(d)
        && (0..n).all(|i| {
            d[i * n + i] == 0.
                && (0..n).all(|j| {
                    d[i * n + j] >= 0.
                        && (d[i * n + j] - d[j * n + i]).abs() <= 1e-12 * (1. + d[i * n + j])
                })
        })
}
fn finite2(y: &[[f64; 2]]) -> bool {
    y.iter().all(|p| f64_finite(p))
}
/// Pairwise Euclidean f64 distances, computed from actual source rows.
pub fn centre_distances(c: &[f32], k: usize, d: usize) -> Result<Vec<f64>, Error> {
    if k < 2
        || k > MAX_CENTRES
        || d == 0
        || d > MAX_D
        || k.checked_mul(d) != Some(c.len())
        || !finite(c)
    {
        return Err(Error::Shape);
    }
    let mut out = vec![0.; k * k];
    for i in 0..k {
        for j in 0..i {
            let v = c[i * d..(i + 1) * d]
                .iter()
                .zip(&c[j * d..(j + 1) * d])
                .map(|(&a, &b)| {
                    let e = a as f64 - b as f64;
                    e * e
                })
                .sum::<f64>()
                .sqrt();
            out[i * k + j] = v;
            out[j * k + i] = v;
        }
    }
    Ok(out)
}
/// Source-compatible classical MDS, double-centering then leading positive
/// eigenvalues. Deterministic dense Jacobi for bounded centre count. Rotation
/// of equal eigenvalue subspaces is not uniquely identifiable.
pub fn classical_mds(d: &[f64], n: usize) -> Result<Vec<[f64; 2]>, Error> {
    if !valid_dist(d, n) {
        return Err(Error::Shape);
    }
    let row: Vec<f64> = d
        .chunks_exact(n)
        .map(|r| r.iter().map(|v| v * v).sum::<f64>() / n as f64)
        .collect();
    let mean = row.iter().sum::<f64>() / n as f64;
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = -0.5 * (d[i * n + j] * d[i * n + j] - row[i] - row[j] + mean);
        }
    }
    let (a, v) = symmetric_eigen(a, n)?;
    let mut ids: Vec<_> = (0..n).collect();
    ids.sort_unstable_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]).then(i.cmp(&j)));
    let mut out = vec![[0.; 2]; n];
    for h in 0..2 {
        let j = ids[h];
        let s = a[j * n + j].max(0.).sqrt();
        let r = (0..n)
            .max_by(|&i, &k| v[i * n + j].abs().total_cmp(&v[k * n + j].abs()))
            .unwrap();
        let sign = if v[r * n + j] < 0. { -1. } else { 1. };
        for i in 0..n {
            out[i][h] = v[i * n + j] * s * sign;
        }
    }
    if !finite2(&out) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
/// Bounded deterministic Jacobi eigensolve (full symmetric matrix, eigenvector columns).
pub(super) fn symmetric_eigen(mut a: Vec<f64>, n: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if n == 0 || n > MAX_CENTRES || a.len() != n * n || !f64_finite(&a) {
        return Err(Error::Shape);
    }
    let mut v = vec![0.; n * n];
    for i in 0..n {
        v[i * n + i] = 1.;
    }
    let scale = a.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale == 0. {
        return Ok((a, v));
    }
    let tol = scale * 1e-13;
    // Keep logical matrix and eigenvectors in column-major working layout.
    // Rotate two contiguous columns, then refresh the mirrored cells. The
    // original row-major inputs (including tiny initial asymmetry) and
    // final outputs are transposed exactly, with no arithmetic change.
    let transpose = |m: &mut [f64]| {
        for i in 0..n {
            for j in i + 1..n {
                m.swap(i * n + j, j * n + i);
            }
        }
    };
    transpose(&mut a);
    let mut converged = false;
    for _ in 0..64 {
        let mut maxoff = 0f64;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[q * n + p];
                maxoff = maxoff.max(apq.abs());
                if apq.abs() <= tol {
                    continue;
                }
                let tau = (a[q * n + q] - a[p * n + p]) / (2. * apq);
                let t = if tau >= 0. {
                    1. / (tau + tau.hypot(1.))
                } else {
                    -1. / (-tau + tau.hypot(1.))
                };
                let c = 1. / (1. + t * t).sqrt();
                let s = t * c;
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.;
                a[q * n + p] = 0.;
                // Borrow columns disjointly; the original row indices
                // p and q are excluded from a's off-diagonal rotation.
                {
                    let (left, right) = a.split_at_mut(q * n);
                    let ap = &mut left[p * n..(p + 1) * n];
                    let aq = &mut right[..n];
                    for range in [0..p, p + 1..q, q + 1..n] {
                        for (x, y) in ap[range.clone()].iter_mut().zip(&mut aq[range]) {
                            let u = *x;
                            let v = *y;
                            *x = c * u - s * v;
                            *y = s * u + c * v;
                        }
                    }
                }
                // No mirrored write aliases a rotated column element for
                // r != p,q; flushing after the column pair is equivalent.
                for range in [0..p, p + 1..q, q + 1..n] {
                    for r in range {
                        a[r * n + p] = a[p * n + r];
                        a[r * n + q] = a[q * n + r];
                    }
                }
                {
                    let (left, right) = v.split_at_mut(q * n);
                    let vp = &mut left[p * n..(p + 1) * n];
                    let vq = &mut right[..n];
                    for (x, y) in vp.iter_mut().zip(vq) {
                        let u = *x;
                        let v = *y;
                        *x = c * u - s * v;
                        *y = s * u + c * v;
                    }
                }
            }
        }
        if maxoff <= tol {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(Error::Parameter);
    }
    transpose(&mut a);
    transpose(&mut v);
    Ok((a, v))
}
/// Exact analytic product-weight Guttman update.
///
/// V = S diag(w) - w wᵀ for active w and S=sum(w). B(y)y has
/// zero sum, so the minimum-norm solution is b_i/(S*w_i) minus its
/// ordinary active-set mean. Cancel w_i algebraically before the
/// division, avoiding dense V pseudoinverse and second O(k²) matmul.
/// Empty centres are excluded as in the source; no generic V is accepted.
pub fn weighted_smacof(
    d: &[f64],
    initial: &[[f64; 2]],
    weights: &[f64],
    iters: usize,
) -> Result<Vec<[f64; 2]>, Error> {
    let n = initial.len();
    if !valid_dist(d, n)
        || weights.len() != n
        || !finite2(initial)
        || !f64_finite(weights)
        || weights.iter().any(|&x| x < 0.)
        || iters > 2000
    {
        return Err(Error::Shape);
    }
    let live: Vec<_> = (0..n).filter(|&i| weights[i] > 0.).collect();
    if live.len() < 2 {
        return Err(Error::Parameter);
    }
    let mass = weights.iter().sum::<f64>();
    let floor = if live.len() < n && live.len() > 2 {
        1e-6 * live
            .iter()
            .flat_map(|&i| live.iter().map(move |&j| d[i * n + j]))
            .sum::<f64>()
            / (live.len() * live.len()) as f64
    } else {
        1e-6 * d.iter().sum::<f64>() / (n * n) as f64
    };
    if !mass.is_finite() || !floor.is_finite() {
        return Err(Error::NonFinite);
    }
    if floor <= 0. {
        return Ok(vec![[0.; 2]; n]);
    }
    let mut y = initial.to_vec();
    let mut next = vec![[0.; 2]; n];
    for _ in 0..iters {
        let mut mean = [0.; 2];
        for &i in &live {
            let mut b = [0.; 2];
            for &j in &live {
                if i == j {
                    continue;
                }
                let a = y[i][0] - y[j][0];
                let c = y[i][1] - y[j][1];
                let s = weights[j] * d[i * n + j] / (a * a + c * c).sqrt().max(floor);
                b[0] += s * a;
                b[1] += s * c;
            }
            next[i] = [b[0] / mass, b[1] / mass];
            mean[0] += next[i][0];
            mean[1] += next[i][1];
        }
        for &i in &live {
            next[i][0] -= mean[0] / live.len() as f64;
            next[i][1] -= mean[1] / live.len() as f64;
        }
        std::mem::swap(&mut y, &mut next);
        next.fill([0.; 2]);
    }
    if !finite2(&y) {
        return Err(Error::NonFinite);
    }
    Ok(y)
}
/// Local ridge offsets using the existing Statfold Cholesky primitive, not
/// the regression Gram::fit axis because the reference fit has no intercept.
pub fn local_offsets(
    x: &[f32],
    n: usize,
    d: usize,
    c: &[f32],
    cy: &[[f64; 2]],
    assignment: &[usize],
    m: usize,
) -> Result<Vec<[f32; 2]>, Error> {
    let k = cy.len();
    if n == 0
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || n.checked_mul(d) != Some(x.len())
        || k < 2
        || k > MAX_CENTRES
        || k * d != c.len()
        || assignment.len() != n
        || assignment.iter().any(|&j| j >= k)
        || m == 0
        || m > 64
        || !finite(x)
        || !finite(c)
        || !finite2(cy)
    {
        return Err(Error::Shape);
    }
    let m = m.min(k);
    let dist = centre_distances(c, k, d)?;
    let mut transforms = vec![vec![[0.; 2]; d]; k];
    for i in 0..k {
        let mut nb: Vec<_> = (0..k).collect();
        nb.sort_unstable_by(|&a, &b| dist[i * k + a].total_cmp(&dist[i * k + b]).then(a.cmp(&b)));
        let dx: Vec<Vec<f64>> = nb[..m]
            .iter()
            .map(|&j| {
                c[j * d..(j + 1) * d]
                    .iter()
                    .zip(&c[i * d..(i + 1) * d])
                    .map(|(&a, &b)| (a - b) as f64)
                    .collect()
            })
            .collect();
        let mut gram = vec![0.; m * m];
        for a in 0..m {
            for b in 0..m {
                gram[a * m + b] = dx[a].iter().zip(&dx[b]).map(|(a, b)| a * b).sum();
            }
        }
        let lam = 0.01 * (0..m).map(|j| gram[j * m + j]).sum::<f64>() / d as f64 + 1e-6;
        for j in 0..m {
            gram[j * m + j] += lam;
        }
        let l = cholesky(&gram, m).ok_or(Error::Parameter)?;
        for h in 0..2 {
            let rhs: Vec<_> = nb[..m].iter().map(|&j| cy[j][h] - cy[i][h]).collect();
            let beta = chol_solve(&l, m, &rhs);
            for t in 0..d {
                transforms[i][t][h] = dx.iter().zip(&beta).map(|(r, &b)| r[t] * b).sum();
            }
        }
    }
    let mut out = vec![[0.; 2]; n];
    for i in 0..n {
        let j = assignment[i];
        for h in 0..2 {
            out[i][h] = (0..d)
                .map(|t| (x[i * d + t] - c[j * d + t]) as f64 * transforms[j][t][h])
                .sum::<f64>() as f32;
        }
    }
    if !points(&out) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
#[derive(Debug, Clone)]
pub struct Centres {
    pub values: Vec<f32>,
    pub assignment: Vec<usize>,
    pub counts: Vec<usize>,
}
struct AssignIndex {
    norms: Vec<f32>,
    transposed: Vec<f32>,
    k: usize,
}
impl AssignIndex {
    fn new(c: &[f32], d: usize) -> Self {
        let k = c.len() / d;
        let mut norms = vec![0.; k];
        let mut transposed = vec![0.; c.len()];
        for j in 0..k {
            for t in 0..d {
                let v = c[j * d + t];
                norms[j] += v * v;
                transposed[t * k + j] = v;
            }
        }
        Self {
            norms,
            transposed,
            k,
        }
    }
    fn assign(&self, row: &[f32], acc: &mut [f32]) -> usize {
        acc.fill(0.);
        for (t, &v) in row.iter().enumerate() {
            for (j, a) in acc.iter_mut().enumerate() {
                *a += v * self.transposed[t * self.k + j];
            }
        }
        let (mut best, mut bj) = (f32::INFINITY, 0);
        for (j, (&n, &a)) in self.norms.iter().zip(acc.iter()).enumerate() {
            let v = n - 2. * a;
            if v < best {
                best = v;
                bj = j;
            }
        }
        bj
    }
}
fn permutation(indices: &[usize], n: usize) -> bool {
    if indices.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    indices
        .iter()
        .all(|&j| j < n && !std::mem::replace(&mut seen[j], true))
}
/// Source E-means EMA algorithm, explicit first and epoch permutations for
/// exact native reference comparison. The default native RNG wrapper below
/// intentionally uses Statfold SplitMix64, not NumPy's PCG64 permutations.
pub fn emeans_with_permutations(
    x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    first: &[usize],
    epochs: &[Vec<usize>],
    batch: usize,
) -> Result<Centres, Error> {
    emeans_indexed(x, n, d, None, k, first, epochs, batch)
}
fn emeans_indexed(
    x: &[f32],
    nb: usize,
    d: usize,
    rows: Option<&[usize]>,
    k: usize,
    first: &[usize],
    epochs: &[Vec<usize>],
    batch: usize,
) -> Result<Centres, Error> {
    let n = rows.map_or(nb, |r| r.len());
    if nb == 0
        || nb > MAX_N
        || rows.is_some_and(|r| r.iter().any(|&j| j >= nb))
        || n == 0
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || nb.checked_mul(d) != Some(x.len())
        || k < 2
        || k > MAX_CENTRES
        || k > n
        || !finite(x)
        || batch == 0
        || epochs.is_empty()
        || epochs.len() > 32
        || !permutation(first, n)
        || epochs.iter().any(|p| !permutation(p, n))
    {
        return Err(Error::Shape);
    }
    let row = |i: usize| {
        let j = rows.map_or(i, |r| r[i]);
        &x[j * d..(j + 1) * d]
    };
    let mut c: Vec<f32> = first[..k]
        .iter()
        .flat_map(|&i| row(i).iter().copied())
        .collect();
    let mut mass = vec![1e-10f32; k];
    let mut sums: Vec<f32> = c.iter().map(|v| v * 1e-10).collect();
    let steps = epochs.len() * (n / batch).max(1);
    let mut t = 0;
    let stop = if n >= batch { n - batch + 1 } else { 1 };
    let mut cnt = vec![0f32; k];
    let mut sm = vec![0f32; k * d];
    for p in epochs {
        for s in (0..stop).step_by(batch) {
            cnt.fill(0.);
            sm.fill(0.);
            let index = AssignIndex::new(&c, d);
            let mut acc = vec![0.; k];
            let base_labels = rows.map(|_| {
                x.chunks_exact(d)
                    .map(|r| index.assign(r, &mut acc))
                    .collect::<Vec<_>>()
            });
            for &i in &p[s..(s + batch).min(n)] {
                let raw = row(i);
                let j = if let Some(ref a) = base_labels {
                    a[rows.unwrap()[i]]
                } else {
                    index.assign(raw, &mut acc)
                };
                cnt[j] += 1.;
                for h in 0..d {
                    sm[j * d + h] += raw[h];
                }
            }
            let alpha = 0.5
                * (0.1 + 0.9 * 0.5 * (1. + (std::f64::consts::PI * t as f64 / steps as f64).cos()));
            t += 1;
            let alpha = alpha as f32;
            for j in 0..k {
                mass[j] = (1. - alpha) * mass[j] + alpha * cnt[j];
                for h in 0..d {
                    let i = j * d + h;
                    sums[i] = (1. - alpha) * sums[i] + alpha * sm[i];
                    c[i] = sums[i] / mass[j].max(1e-10);
                }
            }
        }
    }
    let labels = |c: &[f32]| {
        let index = AssignIndex::new(c, d);
        let mut acc = vec![0.; k];
        let base = x
            .chunks_exact(d)
            .map(|r| index.assign(r, &mut acc))
            .collect::<Vec<_>>();
        if let Some(rows) = rows {
            rows.iter().map(|&j| base[j]).collect()
        } else {
            base
        }
    };
    let mut a = labels(&c);
    let mut counts = vec![0usize; k];
    for &j in &a {
        counts[j] += 1;
    }
    if counts.contains(&0) {
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&i, &j| {
            distance_sq(row(j), &c[a[j] * d..(a[j] + 1) * d])
                .total_cmp(&distance_sq(row(i), &c[a[i] * d..(a[i] + 1) * d]))
                .then(i.cmp(&j))
        });
        for (&i, j) in order.iter().zip((0..k).filter(|&j| counts[j] == 0)) {
            c[j * d..(j + 1) * d].copy_from_slice(row(i));
        }
        a = labels(&c);
        counts.fill(0);
        for &j in &a {
            counts[j] += 1;
        }
    }
    let mut sm = vec![0f64; k * d];
    for (i, &j) in a.iter().enumerate() {
        for h in 0..d {
            sm[j * d + h] += row(i)[h] as f64;
        }
    }
    for j in 0..k {
        for h in 0..d {
            c[j * d + h] = (sm[j * d + h] / counts[j].max(1) as f64) as f32;
        }
    }
    if !finite(&c) {
        return Err(Error::NonFinite);
    }
    Ok(Centres {
        values: c,
        assignment: a,
        counts,
    })
}
fn shuffle(n: usize, rng: &mut SplitMix64) -> Vec<usize> {
    let mut p: Vec<_> = (0..n).collect();
    for j in (1..n).rev() {
        p.swap(j, rng.below((j + 1) as u64) as usize);
    }
    p
}
pub fn emeans(
    x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    epochs: usize,
    batch: usize,
    seed: u64,
) -> Result<Centres, Error> {
    if n > MAX_N || n == 0 || epochs > 32 || epochs == 0 {
        return Err(Error::Parameter);
    }
    let mut rng = SplitMix64::new(seed);
    let first = shuffle(n, &mut rng);
    let perms: Vec<_> = (0..epochs).map(|_| shuffle(n, &mut rng)).collect();
    emeans_with_permutations(x, n, d, k, &first, &perms, batch)
}
/// Explicit exact NumPy setup permutation stream (scalar u64 seed).
pub fn emeans_numpy(
    x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    epochs: usize,
    batch: usize,
    seed: u64,
) -> Result<Centres, Error> {
    emeans_numpy_indexed(x, n, d, None, k, epochs, batch, seed)
}
/// Repeated row indices, preserving source NumPy setup without expansion.
pub fn emeans_numpy_repeated(
    x: &[f32],
    nb: usize,
    d: usize,
    rows: &[usize],
    k: usize,
    epochs: usize,
    batch: usize,
    seed: u64,
) -> Result<Centres, Error> {
    emeans_numpy_indexed(x, nb, d, Some(rows), k, epochs, batch, seed)
}
fn emeans_numpy_indexed(
    x: &[f32],
    nb: usize,
    d: usize,
    rows: Option<&[usize]>,
    k: usize,
    epochs: usize,
    batch: usize,
    seed: u64,
) -> Result<Centres, Error> {
    let n = rows.map_or(nb, |r| r.len());
    if n == 0 || n > MAX_N || epochs == 0 || epochs > 32 {
        return Err(Error::Parameter);
    }
    let mut rng = numpy_rng::NumpyPcg64::new(seed);
    let first = rng.permutation(n)?;
    let perms = (0..epochs)
        .map(|_| rng.permutation(n))
        .collect::<Result<Vec<_>, _>>()?;
    emeans_indexed(x, nb, d, rows, k, &first, &perms, batch)
}
/// E-means over repeated source-row identifiers, without expanding them.
pub fn emeans_repeated(
    x: &[f32],
    nb: usize,
    d: usize,
    rows: &[usize],
    k: usize,
    epochs: usize,
    batch: usize,
    seed: u64,
) -> Result<Centres, Error> {
    let n = rows.len();
    if n > MAX_N || n == 0 || epochs > 32 || epochs == 0 {
        return Err(Error::Parameter);
    }
    let mut rng = SplitMix64::new(seed);
    let first = shuffle(n, &mut rng);
    let perms: Vec<_> = (0..epochs).map(|_| shuffle(n, &mut rng)).collect();
    emeans_indexed(x, nb, d, Some(rows), k, &first, &perms, batch)
}
/// Source initialization once the chosen centre target matrix is supplied.
/// The caller may use straight-line or separately computed geodesic target.
pub fn centre_initial(
    x: &[f32],
    n: usize,
    d: usize,
    c: &Centres,
    target: &[f64],
    iters: usize,
    neighbors: usize,
    scale: f64,
) -> Result<Vec<[f32; 2]>, Error> {
    centre_initial_with(x, n, d, c, target, iters, neighbors, scale, classical_mds)
}
/// Shared centre initializer; only the source MDS seed is substitutable.
pub(super) fn centre_initial_with(
    x: &[f32],
    n: usize,
    d: usize,
    c: &Centres,
    target: &[f64],
    iters: usize,
    neighbors: usize,
    scale: f64,
    mut mds: impl FnMut(&[f64], usize) -> Result<Vec<[f64; 2]>, Error>,
) -> Result<Vec<[f32; 2]>, Error> {
    let k = c.counts.len();
    if !scale.is_finite() || scale <= 0. {
        return Err(Error::Parameter);
    }
    let weights: Vec<_> = c.counts.iter().map(|&x| x as f64).collect();
    let mut cy = weighted_smacof(target, &mds(target, k)?, &weights, iters)?;
    let mean = cy.iter().flatten().sum::<f64>() / (2 * k) as f64;
    let std = (cy
        .iter()
        .flatten()
        .map(|v| (v - mean) * (v - mean))
        .sum::<f64>()
        / (2 * k) as f64)
        .sqrt();
    if !std.is_finite() || std <= 0. {
        return Err(Error::Parameter);
    }
    for q in &mut cy {
        for v in q {
            *v = *v / std * scale / 3.;
        }
    }
    let local = local_offsets(x, n, d, &c.values, &cy, &c.assignment, neighbors)?;
    let mut y: Vec<_> = local
        .iter()
        .zip(&c.assignment)
        .map(|(p, &i)| [p[0] + cy[i][0] as f32, p[1] + cy[i][1] as f32])
        .collect();
    let mu = y.iter().map(|p| p[0] as f64).sum::<f64>() / n as f64;
    let std = (y.iter().map(|p| (p[0] as f64 - mu).powi(2)).sum::<f64>() / n as f64).sqrt();
    if !std.is_finite() || std <= 0. {
        return Err(Error::Parameter);
    }
    for p in &mut y {
        p[0] = (p[0] as f64 / std * 1e-2) as f32;
        p[1] = (p[1] as f64 / std * 1e-2) as f32;
    }
    Ok(y)
}
/// Actual centre-first Euclidean small-map variant. Source's no-PCA-needed
/// input branch (d <= 256) is centered; the native exact small optimizer is
/// called with this initializer. No claim of full default AnchorMap, which
/// also changes geodesic/rank, coherence, cluster and polish stages.
pub fn fit_euclidean_small(
    x: &[f32],
    n: usize,
    d: usize,
    p: &super::SmallParams,
) -> Result<Vec<[f32; 2]>, Error> {
    if n < 4 || n > MAX_N || d == 0 || d > 256 || n.checked_mul(d) != Some(x.len()) || !finite(x) {
        return Err(Error::Shape);
    }
    let mut centered = x.to_vec();
    for h in 0..d {
        let mean = (0..n).map(|i| x[i * d + h] as f64).sum::<f64>() / n as f64;
        for i in 0..n {
            centered[i * d + h] -= mean as f32;
        }
    }
    // upstream CPU micro-centre cap then coarse Euclidean n^1/2 rule
    let k = (n / 4)
        .clamp(2, MAX_CENTRES)
        .min(((1.5 * (n as f64).sqrt()).round() as usize).max(2));
    let centres = emeans(&centered, n, d, k, 2, 4096, p.seed)?;
    let ds = centre_distances(&centres.values, k, d)?;
    let y = centre_initial(&centered, n, d, &centres, &ds, 100, 16, 10.)?;
    super::fit_with_initial(&centered, n, d, &y, p)
}

#[cfg(test)]
mod layout_oracle_tests {
    use super::*;
    fn symmetric_eigen_scalar(mut a: Vec<f64>, n: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
        if n == 0 || n > MAX_CENTRES || a.len() != n * n || !f64_finite(&a) {
            return Err(Error::Shape);
        }
        let mut v = vec![0.; n * n];
        for i in 0..n {
            v[i * n + i] = 1.;
        }
        let scale = a.iter().map(|x| x.abs()).fold(0., f64::max);
        if scale == 0. {
            return Ok((a, v));
        }
        let tol = scale * 1e-13;
        let mut converged = false;
        for _ in 0..64 {
            let mut maxoff = 0f64;
            for p in 0..n {
                for q in p + 1..n {
                    let apq = a[p * n + q];
                    maxoff = maxoff.max(apq.abs());
                    if apq.abs() <= tol {
                        continue;
                    }
                    let tau = (a[q * n + q] - a[p * n + p]) / (2. * apq);
                    let t = if tau >= 0. {
                        1. / (tau + tau.hypot(1.))
                    } else {
                        -1. / (-tau + tau.hypot(1.))
                    };
                    let c = 1. / (1. + t * t).sqrt();
                    let s = t * c;
                    let app = a[p * n + p];
                    let aqq = a[q * n + q];
                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.;
                    a[q * n + p] = 0.;
                    for r in 0..n {
                        if r != p && r != q {
                            let x = a[r * n + p];
                            let y = a[r * n + q];
                            let xp = c * x - s * y;
                            let xq = s * x + c * y;
                            a[r * n + p] = xp;
                            a[p * n + r] = xp;
                            a[r * n + q] = xq;
                            a[q * n + r] = xq;
                        }
                        let x = v[r * n + p];
                        let y = v[r * n + q];
                        v[r * n + p] = c * x - s * y;
                        v[r * n + q] = s * x + c * y;
                    }
                }
            }
            if maxoff <= tol {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(Error::Parameter);
        }
        Ok((a, v))
    }

    #[test]
    fn column_major_preserves_scalar_eigen_bits() {
        for n in [1usize, 2, 3, 8, 17, 64, 128] {
            for asymmetric in [false, true] {
                let mut a = vec![0f64; n * n];
                for i in 0..n {
                    for j in i..n {
                        let v = (((i * 31 + j * 17 + i * j * 7) % 509) as f64 - 254.) / 17.;
                        a[i * n + j] = v;
                        a[j * n + i] = if asymmetric && i != j { v + 1e-14 } else { v };
                    }
                }
                let old = symmetric_eigen_scalar(a.clone(), n);
                let new = symmetric_eigen(a, n);
                match (old, new) {
                    (Ok((a, v)), Ok((b, w))) => {
                        assert_eq!(
                            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                        );
                        assert_eq!(
                            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            w.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                        );
                    }
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    other => panic!("n={n} asymmetric={asymmetric} {other:?}"),
                }
            }
        }
        let (a, v) = symmetric_eigen(vec![0.; 16], 4).unwrap();
        assert_eq!(a, vec![0.; 16]);
        assert_eq!(
            v,
            [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
        );
        assert!(symmetric_eigen(vec![f64::NAN], 1).is_err());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mds_and_smacof_exact_simple_plane() {
        let x = [0., 0., 1., 0., 0., 1., 1., 1.];
        let ds = centre_distances(&x, 4, 2).unwrap();
        let y = classical_mds(&ds, 4).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    ((y[i][0] - y[j][0]).hypot(y[i][1] - y[j][1]) - ds[4 * i + j]).abs() < 1e-9
                );
            }
        }
        let z = weighted_smacof(&ds, &y, &[1., 2., 3., 4.], 25).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    ((z[i][0] - z[j][0]).hypot(z[i][1] - z[j][1]) - ds[4 * i + j]).abs() < 1e-9
                );
            }
        }
    }
    #[test]
    fn weighted_update_exact_against_two_vertex_solution() {
        let d = [0., 2., 2., 0.];
        let y = weighted_smacof(&d, &[[0., 0.], [1., 0.]], &[5., 1.], 1).unwrap();
        assert_eq!(y, [[-1., 0.], [1., 0.]]);
    }
    #[test]
    fn zero_weight_stays_empty() {
        let x = [0., 0., 1., 0., 0., 1., 1., 1.];
        let ds = centre_distances(&x, 4, 2).unwrap();
        let y = classical_mds(&ds, 4).unwrap();
        let z = weighted_smacof(&ds, &y, &[1., 2., 3., 0.], 10).unwrap();
        assert_eq!(z[3], [0., 0.]);
    }
    #[test]
    fn emeans_and_initial_native() {
        let x = [0., 0., 0.1, 0., 1., 0., 1.1, 0., 0., 1., 0., 1.1];
        let c = emeans(&x, 6, 2, 3, 2, 6, 9).unwrap();
        assert_eq!(c.counts.iter().sum::<usize>(), 6);
        let ds = centre_distances(&c.values, 3, 2).unwrap();
        let y = centre_initial(&x, 6, 2, &c, &ds, 10, 3, 10.).unwrap();
        assert!(points(&y));
        assert_eq!(y.len(), 6);
    }
    #[test]
    fn repeated_source_rows_exactly_match_expanded_emeans() {
        let x = [0., 0., 1., 0., 0., 1., 2., 3.];
        let ids = [0, 0, 1, 1, 2, 3, 3, 1, 0, 2, 3];
        let expanded: Vec<_> = ids
            .iter()
            .flat_map(|&j| x[j * 2..(j + 1) * 2].iter().copied())
            .collect();
        let a = emeans(&expanded, ids.len(), 2, 3, 3, 5, 19).unwrap();
        let b = emeans_repeated(&x, 4, 2, &ids, 3, 3, 5, 19).unwrap();
        assert_eq!(a.values, b.values);
        assert_eq!(a.assignment, b.assignment);
        assert_eq!(a.counts, b.counts);
    }
}

/// Exact bounded PCA score projection using the original source covariance
/// or dual row-Gram form (n<d). For no reduction the source simply centers.
/// This supports high-feature, small-row inputs without d×d allocation;
/// requests with both axes above the native dense-eigen cap refuse rather
/// than silently truncate or substitute an approximate solver.
pub fn pca_scores(x: &[f32], n: usize, d: usize, dim: usize) -> Result<(Vec<f32>, usize), Error> {
    if n == 0
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || dim == 0
        || dim > MAX_CENTRES
        || n.checked_mul(d) != Some(x.len())
        || !finite(x)
    {
        return Err(Error::Shape);
    }
    let mut xc = x.to_vec();
    for j in 0..d {
        let mean = ((0..n).map(|i| x[i * d + j] as f64).sum::<f64>() / n as f64) as f32;
        for i in 0..n {
            xc[i * d + j] -= mean;
        }
    }
    if d <= dim {
        return Ok((xc, d));
    }
    let dual = n < d;
    let k = if dual { n } else { d };
    if k > MAX_CENTRES {
        return Err(Error::Bounds);
    }
    let outdim = dim.min(k);
    let mut gram = vec![0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let v = if dual {
                xc[i * d..(i + 1) * d]
                    .iter()
                    .zip(&xc[j * d..(j + 1) * d])
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
            } else {
                (0..n).map(|r| xc[r * d + i] * xc[r * d + j]).sum::<f32>()
            };
            gram[i * k + j] = v as f64;
            gram[j * k + i] = v as f64;
        }
    }
    let (a, v) = symmetric_eigen(gram, k)?;
    let mut ids: Vec<_> = (0..k).collect();
    ids.sort_unstable_by(|&i, &j| a[j * k + j].total_cmp(&a[i * k + i]).then(i.cmp(&j)));
    let mut score = vec![0f32; n * outdim];
    for (h, &j) in ids[..outdim].iter().enumerate() {
        let row = (0..k)
            .max_by(|&i, &r| v[i * k + j].abs().total_cmp(&v[r * k + j].abs()))
            .unwrap();
        let sign = if v[row * k + j] < 0. { -1. } else { 1. };
        if dual {
            let s = a[j * k + j].max(0.).sqrt() * sign;
            for i in 0..n {
                score[i * outdim + h] = (v[i * k + j] * s) as f32;
            }
        } else {
            for i in 0..n {
                score[i * outdim + h] = (0..d)
                    .map(|t| xc[i * d + t] * (v[t * k + j] * sign) as f32)
                    .sum();
            }
        }
    }
    if !finite(&score) {
        return Err(Error::NonFinite);
    }
    Ok((score, outdim))
}
#[cfg(test)]
mod pca_tests {
    use super::*;
    #[test]
    fn dual_small_retains_rank_and_bounds() {
        let (n, d) = (17usize, 300usize);
        let x: Vec<_> = (0..n)
            .flat_map(|i| (0..d).map(move |j| ((i * 11 + j * 7 + i * j) % 47) as f32 / 17.))
            .collect();
        let (z, k) = pca_scores(&x, n, d, 256).unwrap();
        assert_eq!(k, n);
        for i in 1..n {
            let a = distance_sq(&x[..d], &x[i * d..(i + 1) * d]);
            let b = distance_sq(&z[..k], &z[i * k..(i + 1) * k]);
            assert!((a - b).abs() < 1e-2);
        }
        assert!(pca_scores(&vec![0.; 257 * 300], 257, 300, 256).is_err());
    }
    #[test]
    fn covariance_scores_preserve_top_axis() {
        let x = [-2., 0.1, -1., -0.1, 0., 0.1, 1., -0.1, 2., 0.1];
        let (z, k) = pca_scores(&x, 5, 2, 1).unwrap();
        assert_eq!(k, 1);
        assert!(z.iter().map(|v| v * v).sum::<f32>() > 9.99);
    }
}
#[cfg(test)]
mod numpy_emeans_oracle {
    use super::*;
    #[test]
    fn exact_cpp_seeded_centres() {
        let x: Vec<f32> = (0..37)
            .flat_map(|i| {
                (0..5).map(move |j| (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.)
            })
            .collect();
        let rows: Vec<usize> = (0..61).map(|i| (i * 13 + i / 7) % 37).collect();
        let c = emeans_numpy(&x, 37, 5, 7, 3, 16, 0).unwrap();
        assert_eq!(
            c.assignment,
            vec![
                3, 3, 4, 5, 0, 4, 1, 2, 4, 2, 6, 4, 2, 6, 1, 3, 5, 4, 3, 5, 2, 1, 4, 3, 1, 4, 3, 2,
                1, 3, 2, 1, 2, 2, 1, 6, 3
            ]
        );
        assert_eq!(c.counts, vec![1, 7, 8, 8, 7, 3, 3]);
        assert_eq!(
            c.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                3222350773, 3209972461, 1058806010, 1073946424, 3224499075, 1074341010, 1068539133,
                1058922924, 3189103240, 1071871194, 1047757600, 3181533031, 3214345791, 1032821788,
                3219665395, 3217235768, 3208540260, 3217286918, 1070391496, 1062233063, 3209914004,
                1067282303, 1075378626, 3211609263, 3207166516, 1059078810, 3224260375, 1044893197,
                3213382464, 1072514223, 1073946424, 3222282573, 3197219049, 3223305574, 3204925657
            ]
        );
        let c = emeans_numpy_repeated(&x, 37, 5, &rows, 7, 3, 16, 0).unwrap();
        assert_eq!(
            c.assignment,
            vec![
                6, 1, 6, 5, 0, 3, 0, 0, 3, 3, 2, 6, 0, 0, 6, 0, 0, 4, 3, 2, 2, 5, 2, 3, 1, 6, 4, 1,
                2, 4, 1, 6, 1, 6, 5, 1, 6, 5, 0, 3, 3, 2, 3, 1, 2, 6, 0, 0, 4, 0, 3, 0, 5, 2, 3, 1,
                6, 0, 0, 2, 4
            ]
        );
        assert_eq!(c.counts, vec![14, 8, 9, 10, 5, 5, 10]);
        assert_eq!(
            c.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                3216928868, 1072309623, 3194481304, 1067866876, 3218302612, 1065915867, 3217568244,
                1057066908, 3221749760, 1069649820, 1067831152, 3216019534, 3220929938, 3203129720,
                3213223331, 1074703445, 1067440138, 1063593654, 1066764958, 1062243293, 3219179470,
                1035849867, 1073250784, 1022346266, 1072718822, 1063798254, 1059051530, 1077301867,
                3214473665, 3216847028, 3218565669, 3218340609, 3218115549, 1049517160, 1050417402
            ]
        );
        let c = emeans_numpy(&x, 37, 5, 7, 3, 16, 20261228).unwrap();
        assert_eq!(
            c.assignment,
            vec![
                4, 4, 0, 1, 5, 0, 3, 6, 2, 5, 1, 2, 5, 1, 3, 5, 1, 0, 5, 4, 4, 1, 5, 4, 1, 5, 4, 1,
                3, 4, 1, 3, 1, 4, 3, 1, 4
            ]
        );
        assert_eq!(c.counts, vec![3, 10, 2, 5, 9, 7, 1]);
        assert_eq!(
            c.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                1059897210, 1060442811, 1077220027, 3215496666, 3215223866, 1067235538, 3215455746,
                3208049220, 3221205012, 3189103242, 3220202470, 1056964608, 1077424628, 3212939164,
                1068422219, 1073803204, 1070509141, 1067153698, 1062243293, 1070959261, 3212018463,
                3217224402, 3216178667, 1062261480, 1064352948, 3216928868, 1072309623, 3194481304,
                1067866876, 3218302612, 1078243028, 3214882866, 1060442811, 1076503927, 3218361069
            ]
        );
        let c = emeans_numpy_repeated(&x, 37, 5, &rows, 7, 3, 16, 20261228).unwrap();
        assert_eq!(
            c.assignment,
            vec![
                0, 2, 0, 3, 1, 4, 1, 1, 4, 4, 1, 0, 1, 3, 0, 1, 3, 5, 5, 2, 2, 4, 2, 6, 5, 0, 3, 2,
                2, 3, 2, 0, 2, 0, 3, 5, 0, 3, 1, 4, 4, 1, 5, 2, 0, 0, 1, 3, 5, 1, 4, 1, 4, 2, 6, 5,
                0, 1, 3, 2, 3
            ]
        );
        assert_eq!(c.counts, vec![11, 12, 11, 10, 8, 7, 2]);
        assert_eq!(
            c.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                3217114868, 3218119269, 3219123670, 1053951405, 1049933802, 3210654462, 1065864717,
                3214405466, 1071968622, 3217065268, 1071193622, 3214641066, 3207926459, 3220462871,
                3196450249, 3216028627, 1070775121, 1074437465, 3213471125, 3205389417, 1075762251,
                1057169208, 1071030871, 1067654968, 3207721859, 1028115978, 3213976780, 1067545361,
                1033698647, 1075729369, 1067808418, 1078243028, 3216315067, 1052463404, 1074355625
            ]
        );
        let c = emeans_numpy(&x, 37, 5, 7, 3, 16, 4294967313).unwrap();
        assert_eq!(
            c.assignment,
            vec![
                4, 1, 3, 6, 1, 3, 5, 5, 3, 6, 2, 3, 1, 2, 5, 1, 2, 5, 1, 2, 6, 2, 3, 0, 2, 3, 0, 6,
                5, 0, 6, 5, 4, 6, 5, 6, 1
            ]
        );
        assert_eq!(c.counts, vec![3, 6, 6, 6, 2, 7, 7]);
        assert_eq!(
            c.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                3207926459, 3219384070, 3224805975, 1075174025, 1067603818, 3218122369, 1057442008,
                3202675054, 1071320722, 3198037450, 1068081219, 3214985166, 1051645003, 3222231423,
                1069104219, 3215428466, 1069752120, 1074867125, 3214234965, 3201856654, 3224754825,
                3223271474, 3221788123, 3219384070, 3216417367, 1074472539, 1063657957, 1068831419,
                1065645502, 1059565954, 1065236302, 3207634173, 3216841182, 3203571397, 3215029009
            ]
        );
        let c = emeans_numpy_repeated(&x, 37, 5, &rows, 7, 3, 16, 4294967313).unwrap();
        assert_eq!(
            c.assignment,
            vec![
                6, 4, 3, 1, 5, 2, 5, 5, 2, 2, 3, 6, 5, 1, 6, 5, 1, 0, 2, 4, 4, 2, 6, 2, 0, 6, 1, 4,
                4, 1, 4, 6, 4, 3, 1, 0, 3, 1, 5, 2, 2, 3, 2, 4, 3, 6, 5, 1, 0, 5, 2, 5, 2, 6, 2, 0,
                6, 5, 1, 4, 1
            ]
        );
        assert_eq!(c.counts, vec![5, 10, 12, 6, 9, 10, 9]);
        assert_eq!(
            c.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                3208335660, 3219752351, 1062734334, 3195977805, 1075501385, 3216028627, 1070775121,
                1074437465, 3213471125, 3205389417, 1074594325, 1064534815, 1067586768, 1065847667,
                1051235804, 3182897035, 3217065268, 3225078776, 1073196223, 1057305608, 1073912324,
                3216451467, 3208199259, 3221668772, 3148978901, 3215128386, 1069240620, 3209726941,
                1073087103, 3217951869, 3217019801, 3214973799, 3212927798, 3208926727, 3204834723
            ]
        );
    }
}
