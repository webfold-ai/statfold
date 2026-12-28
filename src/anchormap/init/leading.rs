//! Explicit bounded f64 leading Krylov/Ritz MDS experiment, motivated by
//! AnchorMap CPU eigsh above 64 centres (pinned source 3739f4a4).
//! Small projected problem reuses the existing dense native eigensolver.
//! No default fit mount; residual/orthogonality/gap and independent start
//! agreement are local numerical guards, NOT a universal leading certificate.
//! Ambiguous/nonconvergent problems explicitly report full dense fallback.
use super::{classical_mds, symmetric_eigen, valid_dist, Error};
use crate::rng::SplitMix64;
const RESIDUAL: f64 = 1e-10;
const ORTHOGONALITY: f64 = 1e-10;
const SEPARATION: f64 = 1e-8;
const MAX_BASIS: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LeadingPath {
    DenseSmall,
    Krylov {
        basis: usize,
        relative_residual: f64,
        relative_gap: f64,
    },
    DenseFallback,
}
#[derive(Debug)]
pub struct LeadingMds {
    pub coordinates: Vec<[f64; 2]>,
    pub path: LeadingPath,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}
fn matvec(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}
fn normalize(x: &mut [f64]) -> bool {
    let n = dot(x, x).sqrt();
    if !n.is_finite() || n <= 1e-14 {
        return false;
    }
    for v in x {
        *v /= n;
    }
    true
}
fn reorthogonalize(v: &mut [f64], q: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in q {
            let t = dot(v, b);
            for (x, &w) in v.iter_mut().zip(b) {
                *x -= t * w;
            }
        }
    }
}
fn projected(a: &[f64], q: &[Vec<f64>], aq: &[Vec<f64>], scale: f64) -> Option<LeadingMds> {
    let m = q.len();
    let n = q[0].len();
    if m < 3 {
        return None;
    }
    let mut h = vec![0.; m * m];
    for i in 0..m {
        for j in 0..=i {
            let z = 0.5 * (dot(&q[i], &aq[j]) + dot(&q[j], &aq[i]));
            h[i * m + j] = z;
            h[j * m + i] = z;
        }
    }
    let (diag, v) = symmetric_eigen(h, m).ok()?;
    let mut ids: Vec<_> = (0..m).collect();
    ids.sort_unstable_by(|&i, &j| diag[j * m + j].total_cmp(&diag[i * m + i]).then(i.cmp(&j)));
    let lambda = [
        diag[ids[0] * m + ids[0]],
        diag[ids[1] * m + ids[1]],
        diag[ids[2] * m + ids[2]],
    ];
    if lambda[1] <= 0. || (lambda[1] - lambda[2]) / scale <= SEPARATION {
        return None;
    }
    let mut cols = [vec![0.; n], vec![0.; n]];
    for (j, c) in cols.iter_mut().enumerate() {
        for k in 0..m {
            for (x, &b) in c.iter_mut().zip(&q[k]) {
                *x += b * v[k * m + ids[j]];
            }
        }
    }
    let mut residual = 0f64;
    for j in 0..2 {
        if (dot(&cols[j], &cols[j]) - 1.).abs() > ORTHOGONALITY {
            return None;
        }
        let av = matvec(a, &cols[j]);
        let err = av
            .iter()
            .zip(&cols[j])
            .map(|(&v, &x)| (v - lambda[j] * x).powi(2))
            .sum::<f64>()
            .sqrt()
            / scale;
        if !err.is_finite() || err > RESIDUAL {
            return None;
        }
        residual = residual.max(err);
    }
    if dot(&cols[0], &cols[1]).abs() > ORTHOGONALITY {
        return None;
    }
    let mut coordinates = vec![[0.; 2]; n];
    for j in 0..2 {
        let pivot = (0..n).max_by(|&i, &k| cols[j][i].abs().total_cmp(&cols[j][k].abs()))?;
        let size = lambda[j].sqrt() * if cols[j][pivot] < 0. { -1. } else { 1. };
        for (i, p) in coordinates.iter_mut().enumerate() {
            p[j] = cols[j][i] * size;
        }
    }
    Some(LeadingMds {
        coordinates,
        path: LeadingPath::Krylov {
            basis: m,
            relative_residual: residual,
            relative_gap: (lambda[1] - lambda[2]) / scale,
        },
    })
}
fn gram_relative(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let (mut diff, mut scale) = (0., 0.);
    for i in 0..a.len() {
        for j in 0..a.len() {
            let x = a[i][0] * a[j][0] + a[i][1] * a[j][1];
            let y = b[i][0] * b[j][0] + b[i][1] * b[j][1];
            diff += (x - y) * (x - y);
            scale += x * x + y * y;
        }
    }
    (diff / scale.max(1e-300)).sqrt()
}
fn attempt(a: &[f64], n: usize, scale: f64, seed: u64) -> Option<LeadingMds> {
    if scale <= 0. {
        return None;
    }
    let mut rng = SplitMix64::new(seed);
    let mut q = Vec::new();
    let mut aq = Vec::new();
    let mut start: Vec<_> = (0..n).map(|_| rng.unit() - 0.5).collect();
    if !normalize(&mut start) {
        return None;
    }
    q.push(start);
    for j in 0..MAX_BASIS.min(n) {
        if j >= q.len() {
            break;
        }
        let product = matvec(a, &q[j]);
        aq.push(product.clone());
        if (j + 1 == 16 || j + 1 == 32 || j + 1 == MAX_BASIS.min(n)) && aq.len() >= 3 {
            if let Some(out) = projected(a, &q, &aq, scale) {
                return Some(out);
            }
        }
        if j + 1 == MAX_BASIS.min(n) {
            break;
        }
        let mut next = product;
        for x in &mut next {
            *x /= scale;
        }
        reorthogonalize(&mut next, &q);
        if !normalize(&mut next) {
            if let Some(out) = projected(a, &q, &aq, scale) {
                return Some(out);
            }
            next = (0..n).map(|_| rng.unit() - 0.5).collect();
            reorthogonalize(&mut next, &q);
            if !normalize(&mut next) {
                break;
            }
        }
        q.push(next);
    }
    None
}
/// Explicit leading candidate with two deterministic nonconstant starts.
/// Relative residual <=1e-10 matrix infinity norm, orthogonality <=1e-10,
/// projected second/third gap >1e-8 norm, coordinate Gram consensus <=1e-7.
/// Shape/error contract starts with original dense validation.
pub fn classical_mds_leading(d: &[f64], n: usize) -> Result<LeadingMds, Error> {
    if !valid_dist(d, n) {
        return Err(Error::Shape);
    }
    if n <= 64 {
        return Ok(LeadingMds {
            coordinates: classical_mds(d, n)?,
            path: LeadingPath::DenseSmall,
        });
    }
    let row: Vec<_> = d
        .chunks_exact(n)
        .map(|r| r.iter().map(|v| v * v).sum::<f64>() / n as f64)
        .collect();
    let mean = row.iter().sum::<f64>() / n as f64;
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in i..n {
            let p = -0.5 * (d[i * n + j] * d[i * n + j] - row[i] - row[j] + mean);
            let q = -0.5 * (d[j * n + i] * d[j * n + i] - row[j] - row[i] + mean);
            let x = 0.5 * (p + q);
            a[i * n + j] = x;
            a[j * n + i] = x;
        }
    }
    let scale = a
        .chunks_exact(n)
        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0., f64::max);
    if !scale.is_finite() {
        return Err(Error::NonFinite);
    }
    if let Some(first) = attempt(&a, n, scale, 0) {
        if let Some(second) = attempt(&a, n, scale, 1) {
            if gram_relative(&first.coordinates, &second.coordinates) <= 1e-7 {
                return Ok(first);
            }
        }
    }
    Ok(LeadingMds {
        coordinates: classical_mds(d, n)?,
        path: LeadingPath::DenseFallback,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::anchormap::init::centre_distances;
    fn euclidean(n: usize, d: usize) -> Vec<f64> {
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                (0..d).map(move |j| {
                    (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.
                        + ((i % 11) as f32) / 39.
                })
            })
            .collect();
        centre_distances(&x, n, d).unwrap()
    }
    fn cycle(n: usize) -> Vec<f64> {
        (0..n)
            .flat_map(|i| {
                (0..n).map(move |j| {
                    let v = i.abs_diff(j);
                    v.min(n - v) as f64
                })
            })
            .collect()
    }
    fn check(d: &[f64], n: usize) -> LeadingPath {
        let oracle = classical_mds(d, n).unwrap();
        let candidate = classical_mds_leading(d, n).unwrap();
        let error = gram_relative(&candidate.coordinates, &oracle);
        assert!(
            error <= 1e-7,
            "n={n}, path={:?}, Gram error={error}",
            candidate.path
        );
        let eig = |x: &[[f64; 2]], j| x.iter().map(|p| p[j] * p[j]).sum::<f64>();
        for j in 0..2 {
            let a = eig(&oracle, j);
            let b = eig(&candidate.coordinates, j);
            assert!((a - b).abs() <= 1e-7 * a.max(1.));
        }
        if let LeadingPath::Krylov {
            relative_residual,
            relative_gap,
            ..
        } = candidate.path
        {
            assert!(relative_residual <= RESIDUAL && relative_gap > SEPARATION);
        }
        println!(
            "n={n} path={:?} relative Gram error={error:.3e}",
            candidate.path
        );
        candidate.path
    }
    #[test]
    fn fixed_euclidean_indefinite_geodesic_match_dense() {
        let mut admitted = 0;
        for &(n, d) in &[(96, 3), (128, 8), (256, 64)] {
            if matches!(check(&euclidean(n, d), n), LeadingPath::Krylov { .. }) {
                admitted += 1;
            }
        }
        for n in [96, 128, 256] {
            if matches!(check(&cycle(n), n), LeadingPath::Krylov { .. }) {
                admitted += 1;
            }
        }
        assert!(admitted >= 2, "admitted {admitted}/6");
    }
    #[test]
    fn ambiguous_boundary_and_small_problem_explicit() {
        let n = 96;
        let d: Vec<_> = (0..n)
            .flat_map(|i| (0..n).map(move |j| if i == j { 0. } else { 1. }))
            .collect();
        assert_eq!(check(&d, n), LeadingPath::DenseFallback);
        assert_eq!(
            classical_mds_leading(&euclidean(32, 3), 32).unwrap().path,
            LeadingPath::DenseSmall
        );
        assert!(matches!(
            classical_mds_leading(&[0., 1., 2., 0.], 2),
            Err(Error::Shape)
        ));
    }
}
