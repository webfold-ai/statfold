//! Bounded source-compatible native 2-D window polish, adapted from AnchorMap
//! polish.inc at 3739f4a4a420c603f40defa75b276526e3e6fa11. BSD-3-Clause,
//! original copyright and terms in LICENSE-ANCHORMAP.
//! Explicit angles and row window allow matching original native kernels.
//! Above 32 dimensions the input must already be in descending-variance PCA
//! axes, as in the upstream Python wrapper.
use super::{distance_sq, finite, points, Error, MAX_D, MAX_N};
use crate::rng::SplitMix64;

fn log2_approx(x: f32) -> f32 {
    let bits = x.to_bits() as i32;
    let e = (bits - 0x3f3504f3) >> 23;
    let v = f32::from_bits((bits - e * (1 << 23)) as u32);
    let t = (v - 1.) / (v + 1.);
    let t2 = t * t;
    e as f32 + t * (2.885390082 + t2 * (0.9617966939 + t2 * (0.5770780164 + t2 * 0.4121985831)))
}
fn exp2_approx(x: f32) -> f32 {
    let x = x.clamp(-126., 126.);
    let e = (x + if x < 0. { -0.5 } else { 0.5 }) as i32;
    let f = x - e as f32;
    let p = 1.
        + f * (0.6931471806
            + f * (0.2402265070
                + f * (0.0555041087 + f * (0.0096181291 + f * (0.0013333558 + f * 0.0001540353)))));
    p * f32::from_bits(((e + 127) as u32) << 23)
}
#[derive(Clone, Copy, Debug)]
pub struct PolishParams {
    pub neighbors: usize,
    pub steps: usize,
    pub size: usize,
    pub passes: usize,
    pub tether: f32,
    pub lr: f32,
    pub rep_weight: f32,
    pub calibration_steps: usize,
    pub far: f32,
    pub seed: u64,
}
impl Default for PolishParams {
    fn default() -> Self {
        Self {
            neighbors: 15,
            steps: 8,
            size: 512,
            passes: 4,
            tether: 0.7,
            lr: 0.08,
            rep_weight: 1.5,
            calibration_steps: 8,
            far: 1.,
            seed: 0,
        }
    }
}
impl PolishParams {
    fn valid(self) -> bool {
        self.neighbors >= 2
            && self.neighbors <= 64
            && self.steps <= 100
            && self.size > self.neighbors
            && self.size <= 1024
            && self.passes <= 32
            && self.calibration_steps > 0
            && self.calibration_steps <= 64
            && [self.tether, self.lr, self.rep_weight, self.far]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.)
    }
}
/// One exact source window from explicit ordered row IDs. Input data rows
/// are borrowed; distance matrices are bounded by at most 2048 window rows.
pub fn window(
    x: &[f32],
    n: usize,
    d: usize,
    y: &mut [[f32; 2]],
    id: &[usize],
    p: PolishParams,
) -> Result<(), Error> {
    let s = id.len();
    let k = p.neighbors;
    if !p.valid()
        || n == 0
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || n.checked_mul(d) != Some(x.len())
        || !finite(x)
        || y.len() != n
        || !points(y)
        || s <= k
        || s > 2048
        || id.iter().any(|&i| i >= n)
    {
        return Err(Error::Shape);
    }
    let mut seen = vec![false; n];
    if id.iter().any(|&i| std::mem::replace(&mut seen[i], true)) {
        return Err(Error::Shape);
    }
    let d0 = d.min(32);
    let sl = if d0 < d { (s - 1).min(4 * k) } else { k };
    let row = |i: usize| &x[id[i] * d..(id[i] + 1) * d];
    let mut dist = vec![0f32; s * s];
    for i in 0..s {
        dist[i * s + i] = f32::INFINITY;
        for j in 0..i {
            let q = distance_sq(&row(i)[..d0], &row(j)[..d0]);
            if !q.is_finite() {
                return Err(Error::NonFinite);
            }
            dist[i * s + j] = q;
            dist[j * s + i] = q;
        }
    }
    let mut rw = vec![1f32; s * s];
    if p.far > 0. {
        for i in 0..s {
            let (mut a, mut q) = (0., 0.);
            for j in 0..s {
                let v = if j == i { 0. } else { dist[i * s + j] };
                rw[i * s + j] = v.sqrt();
                a += rw[i * s + j];
                q += v;
            }
            let mu = a / (s - 1) as f32;
            let inv = p.far / (q / (s - 1) as f32 - mu * mu).max(1e-20).sqrt();
            for j in 0..s {
                rw[i * s + j] = 1. + ((rw[i * s + j] - mu) * inv).clamp(0., 3.);
            }
        }
    }
    let mut nb = vec![0usize; s * k];
    let mut weights = vec![0f32; s * k];
    let mut flat = 0f64;
    let mut h = Vec::with_capacity(s);
    for i in 0..s {
        h.clear();
        h.extend((0..s).map(|j| (dist[i * s + j], j)));
        let order = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if d0 < d {
            h.select_nth_unstable_by(sl, &order);
            h[..sl].sort_unstable_by(order);
            let mut best = vec![];
            for j in 0..sl {
                let mut r = h[j].0;
                let mut t = d0;
                let kth = if best.len() == k {
                    best[k - 1]
                } else {
                    f32::INFINITY
                };
                while t < d && r <= kth {
                    let e = (t + 64).min(d);
                    r += distance_sq(&row(i)[t..e], &row(h[j].1)[t..e]);
                    t = e;
                }
                if r > kth {
                    h[j].0 = f32::INFINITY;
                    continue;
                }
                h[j].0 = r;
                let q = best.partition_point(|&v| v < r);
                best.insert(q, r);
                if best.len() > k {
                    best.pop();
                }
            }
            h[..sl].sort_unstable_by(order);
        } else {
            h.select_nth_unstable_by(k, &order);
            h[..k].sort_unstable_by(order);
        }
        let dk: Vec<_> = h[..k].iter().map(|x| x.0.sqrt()).collect();
        if !finite(&dk) {
            return Err(Error::NonFinite);
        }
        for j in 0..k {
            nb[i * k + j] = h[j].1;
        }
        let tgt = (k as f32).log2();
        let (mut lo, mut hi) = (1e-6, 8. * (dk[k - 1] - dk[0]).max(1e-3));
        for _ in 0..16 {
            let mid = (lo + hi) / 2.;
            let im = -1.4426950409f32 / mid;
            let val = dk
                .iter()
                .map(|v| exp2_approx((v - dk[0]) * im))
                .sum::<f32>();
            if val < tgt {
                lo = mid
            } else {
                hi = mid
            }
        }
        let sg = (lo + hi) / 2.;
        let mut sum = 0.;
        for j in 0..k {
            weights[i * k + j] = (-(dk[j] - dk[0]) / sg).exp();
            sum += weights[i * k + j];
        }
        for j in 0..k {
            weights[i * k + j] /= sum;
        }
        let last = dk[k - 1].max(1e-12);
        let (mut lg, mut ok) = (0., 0);
        for &v in &dk[..k - 1] {
            if v > 2e-3 * dk[k - 1] {
                lg += (last / v.max(1e-12)).ln().max(0.);
                ok += 1;
            }
        }
        let dim = (ok as f32 / lg.max(1e-9)).max(2.);
        flat += ((2. / dim) * (2. / dim)).min(1.) as f64;
    }
    let nu = 1. + (flat / s as f64) as f32;
    let center = [
        (id.iter().map(|&i| y[i][0] as f64).sum::<f64>() / s as f64) as f32,
        (id.iter().map(|&i| y[i][1] as f64).sum::<f64>() / s as f64) as f32,
    ];
    let mut z: Vec<_> = id
        .iter()
        .map(|&i| [y[i][0] - center[0], y[i][1] - center[1]])
        .collect();
    let r2 = z
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1]) as f64)
        .sum::<f64>();
    let lh = 0.5 * (r2 / s as f64 * k as f64 / s as f64).max(1e-12).ln() as f32;
    let spread = if p.calibration_steps >= 20 { 6. } else { 3. };
    let (mut lo, mut hi) = (lh - spread, lh + spread);
    for _ in 0..p.calibration_steps {
        let mid = (lo + hi) / 2.;
        let sc = (-2. * mid).exp();
        let mut mass = 0f64;
        for i in 1..s {
            let mut q = 0f32;
            for j in 0..i {
                let dx = z[i][0] - z[j][0];
                let dy = z[i][1] - z[j][1];
                q += 1. / (1. + (dx * dx + dy * dy) * sc);
            }
            mass += q as f64;
        }
        if 2. * mass / s as f64 > k as f64 {
            hi = mid
        } else {
            lo = mid
        }
    }
    let h = ((lo + hi) / 2.).exp();
    for p in &mut z {
        p[0] /= h;
        p[1] /= h;
    }
    let orig = z.clone();
    let mut m = vec![[0.; 2]; s];
    let mut v = vec![0.; s];
    let mut force = vec![[0.; 2]; s];
    let mut qmass = vec![0.; s];
    let e = nu - 1.;
    for t in 0..p.steps {
        force.fill([0.; 2]);
        qmass.fill(0.);
        for i in 1..s {
            let (mut q, mut gx, mut gy) = (0., 0., 0.);
            for j in 0..i {
                let dx = z[i][0] - z[j][0];
                let dy = z[i][1] - z[j][1];
                let r = (dx * dx + dy * dy).max(1e-12);
                let a = exp2_approx(e * log2_approx(r));
                let qq = 1. / (1. + a * r);
                let g0 = nu * a * qq * qq;
                let g = g0 * rw[i * s + j];
                let gt = g0 * rw[j * s + i];
                q += qq;
                gx += g * dx;
                gy += g * dy;
                qmass[j] += qq;
                force[j][0] -= gt * dx;
                force[j][1] -= gt * dy;
            }
            qmass[i] += q;
            force[i][0] += gx;
            force[i][1] += gy;
        }
        let zz = qmass.iter().map(|x| *x as f64).sum::<f64>();
        let zi = 1. / ((zz / s as f64) as f32).max(1e-6);
        for i in 0..s {
            force[i][0] = force[i][0] * (-p.rep_weight) * zi + p.tether * (z[i][0] - orig[i][0]);
            force[i][1] = force[i][1] * (-p.rep_weight) * zi + p.tether * (z[i][1] - orig[i][1]);
        }
        for i in 0..s {
            for c in 0..k {
                let j = nb[i * k + c];
                let dx = z[i][0] - z[j][0];
                let dy = z[i][1] - z[j][1];
                let r = (dx * dx + dy * dy).max(1e-12);
                let a = exp2_approx(e * log2_approx(r));
                let g = weights[i * k + c] * nu * a / (1. + a * r);
                force[i][0] += g * dx;
                force[i][1] += g * dy;
                force[j][0] -= g * dx;
                force[j][1] -= g * dy;
            }
        }
        let u = t as f32 / p.steps as f32;
        let st = p.lr * (1. - u * u);
        for i in 0..s {
            m[i][0] = 0.8 * m[i][0] + 0.2 * force[i][0];
            m[i][1] = 0.8 * m[i][1] + 0.2 * force[i][1];
            v[i] = 0.95 * v[i] + 0.05 * (force[i][0] * force[i][0] + force[i][1] * force[i][1]);
            let c = st / (v[i].sqrt() + 1e-6);
            z[i][0] -= c * m[i][0];
            z[i][1] -= c * m[i][1];
        }
    }
    if !points(&z) {
        return Err(Error::NonFinite);
    }
    for (i, &j) in id.iter().enumerate() {
        y[j] = [z[i][0] * h + center[0], z[i][1] * h + center[1]];
    }
    Ok(())
}
fn kd_order(y: &[[f32; 2]], o: &mut [usize], level: usize, levels: usize) {
    if level == levels || o.len() < 2 {
        return;
    }
    let axis = level & 1;
    let h = (o.len() + 1) / 2;
    let order = |a: &usize, b: &usize| y[*a][axis].total_cmp(&y[*b][axis]).then(a.cmp(b));
    o.select_nth_unstable_by(h, order);
    let (a, b) = o.split_at_mut(h);
    kd_order(y, a, level + 1, levels);
    kd_order(y, b, level + 1, levels);
}
/// Source overlapping-window schedule. Canonical Rust partitioning chooses
/// a deterministic kd ordering (C++ nth_element within-partition order isn't
/// portable); explicit window tests compare matched order. Angles supplied
/// by caller preserve original NumPy orientation draws when desired.
pub fn polish_with_angles(
    x: &[f32],
    n: usize,
    d: usize,
    y: &[[f32; 2]],
    angles: &[f32],
    p: PolishParams,
) -> Result<Vec<[f32; 2]>, Error> {
    if !p.valid()
        || n == 0
        || n > MAX_N
        || d == 0
        || d > MAX_D
        || n.checked_mul(d) != Some(x.len())
        || !finite(x)
        || y.len() != n
        || !points(y)
        || angles.len() != p.passes
        || !finite(angles)
    {
        return Err(Error::Shape);
    }
    let mut out = y.to_vec();
    if p.steps == 0 || n < 2 * p.neighbors + 2 {
        return Ok(out);
    }
    let one = n < 2 * p.size;
    let size = if one { n } else { p.size };
    let w = if one { 1 } else { n / p.size };
    let tail = !one && w * p.size < n;
    let mut levels = 1;
    while (p.size << levels) < n {
        levels += 1;
    }
    for &a in angles {
        let (c, q) = (a.cos(), a.sin());
        let yr: Vec<_> = out
            .iter()
            .map(|p| [c * p[0] + q * p[1], -q * p[0] + c * p[1]])
            .collect();
        let mut o: Vec<_> = (0..n).collect();
        if !one {
            kd_order(&yr, &mut o, 0, levels);
        }
        for j in 0..w {
            window(x, n, d, &mut out, &o[j * size..(j + 1) * size], p)?;
        }
        if tail {
            window(x, n, d, &mut out, &o[n - size..], p)?;
        }
    }
    Ok(out)
}
/// Source polish rotation: all axes retained, ordered by descending variance.
/// f32 block covariance accumulation then f64 Jacobi; orientation signs are
/// canonical, ties inherently non-identifiable. This does not reduce rank.
pub fn principal_axes(x: &[f32], n: usize, d: usize) -> Result<Vec<f32>, Error> {
    if n == 0 || n > MAX_N || d == 0 || d > 256 || n.checked_mul(d) != Some(x.len()) || !finite(x) {
        return Err(Error::Shape);
    }
    let mut xc = x.to_vec();
    for j in 0..d {
        let mean = ((0..n).map(|i| x[i * d + j] as f64).sum::<f64>() / n as f64) as f32;
        for i in 0..n {
            xc[i * d + j] -= mean;
        }
    }
    let mut cov = vec![0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let v = (0..n).map(|r| xc[r * d + i] * xc[r * d + j]).sum::<f32>() as f64;
            cov[i * d + j] = v;
            cov[j * d + i] = v;
        }
    }
    let (a, v) = super::init::symmetric_eigen(cov, d)?;
    let mut ids: Vec<_> = (0..d).collect();
    ids.sort_unstable_by(|&i, &j| a[j * d + j].total_cmp(&a[i * d + i]).then(i.cmp(&j)));
    let mut out = vec![0f32; n * d];
    for i in 0..n {
        for (h, &j) in ids.iter().enumerate() {
            out[i * d + h] = (0..d).map(|t| xc[i * d + t] * v[t * d + j] as f32).sum();
        }
    }
    if !finite(&out) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
pub fn polish(
    x: &[f32],
    n: usize,
    d: usize,
    y: &[[f32; 2]],
    p: PolishParams,
) -> Result<Vec<[f32; 2]>, Error> {
    let mut rng = SplitMix64::new(p.seed);
    let angles: Vec<_> = (0..p.passes)
        .map(|i| {
            (std::f64::consts::PI * i as f64 / (2 * p.passes) as f64
                + if i > 0 { rng.unit() * 0.2 } else { 0. }) as f32
        })
        .collect();
    if d > 32 {
        let rotated = principal_axes(x, n, d)?;
        polish_with_angles(&rotated, n, d, y, &angles, p)
    } else {
        polish_with_angles(x, n, d, y, &angles, p)
    }
}
/// Explicit ranked native fit followed by source-like local polish.
pub fn fit_ranked_polished(
    x: &[f32],
    n: usize,
    d: usize,
    fit: &super::SmallParams,
    p: PolishParams,
) -> Result<Vec<[f32; 2]>, Error> {
    if d > 256 {
        let (projected, nd) = super::init::pca_scores(x, n, d, 256)?;
        return fit_ranked_polished(&projected, n, nd, fit, p);
    }

    let y = super::global::fit_ranked_small(x, n, d, fit)?;
    polish(x, n, d, &y, p)
}
/// Explicit source-selected ranked+polish fit. Mode receipt kept across the
/// optimizer; exact legacy variant remains separately callable.
pub fn fit_ranked_polished_selected(
    x: &[f32],
    n: usize,
    d: usize,
    fit: &super::SmallParams,
    p: PolishParams,
) -> Result<(Vec<[f32; 2]>, super::global::RepulsionReceipt), Error> {
    if d > 256 {
        let (projected, nd) = super::init::pca_scores(x, n, d, 256)?;
        return fit_ranked_polished_selected(&projected, n, nd, fit, p);
    }

    let (y, receipt) = super::global::fit_ranked_selected(x, n, d, fit)?;
    Ok((polish(x, n, d, &y, p)?, receipt))
}
/// Explicit selected fit with independent leading-MDS admission receipt.
pub fn fit_ranked_polished_selected_leading(
    x: &[f32],
    n: usize,
    d: usize,
    fit: &super::SmallParams,
    p: PolishParams,
) -> Result<(Vec<[f32; 2]>, super::global::LeadingFitReceipt), Error> {
    if d > 256 {
        let (projected, nd) = super::init::pca_scores(x, n, d, 256)?;
        return fit_ranked_polished_selected_leading(&projected, n, nd, fit, p);
    }
    let (y, r) = super::global::fit_ranked_selected_leading(x, n, d, fit)?;
    Ok((polish(x, n, d, &y, p)?, r))
}
/// Explicit selected/leading fit with NumPy-compatible setup draws.
/// Local polish retains the existing native RNG; no complete source RNG parity claim.
pub fn fit_ranked_polished_selected_leading_numpy_setup(
    x: &[f32],
    n: usize,
    d: usize,
    fit: &super::SmallParams,
    p: PolishParams,
) -> Result<(Vec<[f32; 2]>, super::global::LeadingFitReceipt), Error> {
    if d > 256 {
        let (projected, nd) = super::init::pca_scores(x, n, d, 256)?;
        return fit_ranked_polished_selected_leading_numpy_setup(&projected, n, nd, fit, p);
    }
    let (y, r) = super::global::fit_ranked_selected_leading_numpy_setup(x, n, d, fit)?;
    Ok((polish(x, n, d, &y, p)?, r))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_window_repeat_and_bounds() {
        let (n, d) = (33, 3);
        let x: Vec<_> = (0..n)
            .flat_map(|i| (0..d).map(move |j| ((i * 11 + j * 7) % 47) as f32 / 17.))
            .collect();
        let y: Vec<_> = (0..n).map(|i| [x[i * d], x[i * d + 1]]).collect();
        let p = PolishParams::default();
        let a = polish(&x, n, d, &y, p).unwrap();
        assert_eq!(a, polish(&x, n, d, &y, p).unwrap());
        assert!(points(&a));
        assert!(window(&x, n, d, &mut a.clone(), &[0, 1], p).is_err());
    }
    #[test]
    fn duplicate_coordinates_are_finite() {
        let n = 32;
        let x = vec![0.; n * 2];
        let y = vec![[0., 0.]; n];
        let out = polish(&x, n, 2, &y, PolishParams::default()).unwrap();
        assert_eq!(out, y);
    }
    #[test]
    fn principal_rotation_preserves_distances_and_native_polish_mount() {
        let (n, d) = (34, 33);
        let x: Vec<_> = (0..n)
            .flat_map(|i| (0..d).map(move |j| ((i * 11 + j * 7 + i * j) % 47) as f32 / 17.))
            .collect();
        let r = principal_axes(&x, n, d).unwrap();
        for j in 1..n {
            assert!(
                (distance_sq(&x[..d], &x[j * d..(j + 1) * d])
                    - distance_sq(&r[..d], &r[j * d..(j + 1) * d]))
                .abs()
                    < 2e-4
            );
        }
        let fit = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let p = PolishParams {
            passes: 2,
            steps: 3,
            ..Default::default()
        };
        let y = fit_ranked_polished(&x, n, d, &fit, p).unwrap();
        assert_eq!(y, fit_ranked_polished(&x, n, d, &fit, p).unwrap());
        assert!(points(&y));
    }
}
#[cfg(test)]
mod high_feature_mount {
    use super::*;
    #[test]
    fn bounded_dual_pca_is_mounted_in_selected_polish() {
        let (n, d) = (34usize, 300usize);
        let x: Vec<_> = (0..n)
            .flat_map(|i| (0..d).map(move |j| ((i * 11 + j * 7 + i * j) % 47) as f32 / 17.))
            .collect();
        let fit = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let p = PolishParams {
            steps: 3,
            passes: 2,
            ..Default::default()
        };
        let (y, r) = fit_ranked_polished_selected(&x, n, d, &fit, p).unwrap();
        assert!(points(&y));
        assert_eq!(y.len(), n);
        assert_eq!(r.exact_steps, 13);
        assert_eq!(
            (y, r),
            fit_ranked_polished_selected(&x, n, d, &fit, p).unwrap()
        );
    }
}
#[cfg(test)]
mod leading_fit_tests {
    use super::super::init::leading::LeadingPath;
    use super::*;
    #[test]
    fn explicit_small_path_retains_dense_fit_bits() {
        let (n, d) = (34, 3);
        let x: Vec<_> = (0..n)
            .flat_map(|i| (0..d).map(move |j| ((i * 11 + j * 7 + i * j) % 47) as f32 / 17.))
            .collect();
        let fit = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let p = PolishParams {
            steps: 3,
            passes: 2,
            ..Default::default()
        };
        let (a, ar) = fit_ranked_polished_selected(&x, n, d, &fit, p).unwrap();
        let (b, br) = fit_ranked_polished_selected_leading(&x, n, d, &fit, p).unwrap();
        assert_eq!(a, b);
        assert_eq!(ar, br.repulsion);
        assert!((2..=3).contains(&br.mds.len()));
        assert!(br.mds.iter().all(|v| *v == LeadingPath::DenseSmall));
    }
    #[test]
    fn larger_mds_probes_report_path_and_repeat() {
        let (n, d) = (288, 3);
        let x: Vec<_> = (0..n)
            .flat_map(|i| {
                (0..d).map(move |j| {
                    (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.
                        + (i % 11) as f32 / 39.
                })
            })
            .collect();
        let fit = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let p = PolishParams {
            steps: 3,
            passes: 2,
            ..Default::default()
        };
        let a = fit_ranked_polished_selected_leading(&x, n, d, &fit, p).unwrap();
        assert!(points(&a.0));
        assert_eq!(a.0.len(), n);
        assert!((2..=3).contains(&a.1.mds.len()));
        assert!(matches!(
            a.1.mds[0],
            LeadingPath::Krylov { .. } | LeadingPath::DenseFallback
        ));
        assert_eq!(
            a,
            fit_ranked_polished_selected_leading(&x, n, d, &fit, p).unwrap()
        );
    }
}

#[cfg(test)]
mod numpy_setup_polish_mount {
    use super::*;
    #[test]
    fn explicit_polish_and_seed_bounds() {
        let (n, d) = (37, 5);
        let x: Vec<_> = (0..n)
            .flat_map(|i| {
                (0..d).map(move |j| (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.)
            })
            .collect();
        let mut fit = super::super::SmallParams {
            neighbors: 12,
            local_neighbors: 6,
            perplexity: 3.,
            aff_top: 8,
            landmarks: 8,
            early_iters: 3,
            main_iters: 10,
            ..Default::default()
        };
        let p = PolishParams {
            steps: 3,
            passes: 2,
            ..Default::default()
        };
        let a = fit_ranked_polished_selected_leading_numpy_setup(&x, n, d, &fit, p).unwrap();
        assert_eq!(
            a,
            fit_ranked_polished_selected_leading_numpy_setup(&x, n, d, &fit, p).unwrap()
        );
        fit.seed = u64::MAX;
        assert!(fit_ranked_polished_selected_leading_numpy_setup(&x, n, d, &fit, p).is_err());
    }
}
