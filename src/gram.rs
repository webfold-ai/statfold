//! Linear regression as a fold. Accumulates the sufficient statistics
//! (n, Σx, Σy, XᵀX, Xᵀy, yᵀy); `merge` and `unmerge` are exact up to rounding,
//! so leave-one-out, k-fold and walk-forward fits never touch the rows again.
//!
//! Centring is done at solve time from the raw sums (intercept handled
//! analytically). Raw sums square the condition number: keep predictors at a
//! sane scale. A non-positive-definite system is an error, never silently
//! jittered.

use crate::special::t_cdf;

#[derive(Clone, Debug, PartialEq)]
pub struct Gram {
    d: usize,
    n: u64,
    sx: Vec<f64>,
    xy: Vec<f64>,
    /// Upper triangle (row-major, full d*d storage) of XᵀX.
    xx: Vec<f64>,
    sy: f64,
    yy: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum GramError {
    DimMismatch,
    NotEnoughRows,
    NotPositiveDefinite,
    NotContained,
}

#[derive(Clone, Debug)]
pub struct Fit {
    pub coef: Vec<f64>,
    pub intercept: f64,
    pub n: u64,
    /// Residual sum of squares (exact for lambda = 0; ridge value is the penalised-fit RSS).
    pub rss: f64,
    pub r2: f64,
    pub df_resid: f64,
    /// Standard errors of `coef` (only when lambda = 0 and df_resid > 0).
    pub se: Option<Vec<f64>>,
}

impl Fit {
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.intercept + self.coef.iter().zip(x).map(|(c, v)| c * v).sum::<f64>()
    }
    /// Two-sided p-values for H0: coef_j = 0 (needs `se`).
    pub fn p_values(&self) -> Option<Vec<f64>> {
        let se = self.se.as_ref()?;
        Some(
            self.coef
                .iter()
                .zip(se)
                .map(|(c, s)| 2.0 * (1.0 - t_cdf((c / s).abs(), self.df_resid)))
                .collect(),
        )
    }
}

impl Gram {
    pub fn new(d: usize) -> Self {
        Gram {
            d,
            n: 0,
            sx: vec![0.0; d],
            xy: vec![0.0; d],
            xx: vec![0.0; d * d],
            sy: 0.0,
            yy: 0.0,
        }
    }
    pub fn dim(&self) -> usize {
        self.d
    }
    pub fn n(&self) -> u64 {
        self.n
    }

    /// Fold one row. Rows with any non-finite value are rejected (returns false).
    pub fn push(&mut self, x: &[f64], y: f64) -> bool {
        if x.len() != self.d || !y.is_finite() || x.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let d = self.d;
        for i in 0..d {
            let xi = x[i];
            self.sx[i] += xi;
            self.xy[i] += xi * y;
            let row = &mut self.xx[i * d + i..(i + 1) * d];
            for (r, &xj) in row.iter_mut().zip(&x[i..]) {
                *r += xi * xj;
            }
        }
        self.n += 1;
        self.sy += y;
        self.yy += y * y;
        true
    }

    /// Fold a row-major batch using an upper-triangle rank-k backend such as
    /// `apeiron::gram::add_upper`. The backend must add in row order and
    /// preserve the lower triangle. Reject malformed batches atomically.
    pub fn push_batch_with(
        &mut self,
        x: &[f64],
        y: &[f64],
        workers: usize,
        add_upper: impl FnOnce(&[f64], usize, &mut [f64], usize) -> bool,
    ) -> bool {
        if self.d == 0
            || workers == 0
            || y.len().checked_mul(self.d) != Some(x.len())
            || self.n.checked_add(y.len() as u64).is_none()
            || !x.iter().chain(y).all(|v| v.is_finite())
        {
            return false;
        }
        if y.is_empty() {
            return true;
        }
        let mut xx = self.xx.clone();
        if !add_upper(x, self.d, &mut xx, workers) || !xx.iter().all(|v| v.is_finite()) {
            return false;
        }
        self.xx = xx;
        for (row, &target) in x.chunks_exact(self.d).zip(y) {
            for ((sum, cross), xi) in self.sx.iter_mut().zip(&mut self.xy).zip(row) {
                *sum += xi;
                *cross += xi * target;
            }
            self.sy += target;
            self.yy += target * target;
        }
        self.n += y.len() as u64;
        true
    }
    pub fn merge(&mut self, o: &Gram) -> Result<(), GramError> {
        if o.d != self.d {
            return Err(GramError::DimMismatch);
        }
        self.n += o.n;
        self.sy += o.sy;
        self.yy += o.yy;
        for (a, b) in self.sx.iter_mut().zip(&o.sx) {
            *a += b;
        }
        for (a, b) in self.xy.iter_mut().zip(&o.xy) {
            *a += b;
        }
        for (a, b) in self.xx.iter_mut().zip(&o.xx) {
            *a += b;
        }
        Ok(())
    }

    pub fn unmerge(&self, part: &Gram) -> Result<Gram, GramError> {
        if part.d != self.d {
            return Err(GramError::DimMismatch);
        }
        if part.n > self.n {
            return Err(GramError::NotContained);
        }
        let mut g = self.clone();
        g.n -= part.n;
        g.sy -= part.sy;
        g.yy -= part.yy;
        for (a, b) in g.sx.iter_mut().zip(&part.sx) {
            *a -= b;
        }
        for (a, b) in g.xy.iter_mut().zip(&part.xy) {
            *a -= b;
        }
        for (a, b) in g.xx.iter_mut().zip(&part.xx) {
            *a -= b;
        }
        Ok(g)
    }

    /// Ordinary (lambda = 0) or ridge least squares with an unpenalised intercept.
    pub fn fit(&self, lambda: f64) -> Result<Fit, GramError> {
        let d = self.d;
        if self.n as usize <= d {
            return Err(GramError::NotEnoughRows);
        }
        let nf = self.n as f64;
        let mut sxx = vec![0.0; d * d];
        for i in 0..d {
            for j in i..d {
                let v = self.xx[i * d + j] - self.sx[i] * self.sx[j] / nf;
                sxx[i * d + j] = v;
                sxx[j * d + i] = v;
            }
        }
        let sxy: Vec<f64> = (0..d)
            .map(|i| self.xy[i] - self.sx[i] * self.sy / nf)
            .collect();
        let syy = self.yy - self.sy * self.sy / nf;
        let mut a = sxx.clone();
        for i in 0..d {
            a[i * d + i] += lambda;
        }
        let l = cholesky(&a, d).ok_or(GramError::NotPositiveDefinite)?;
        let coef = chol_solve(&l, d, &sxy);
        let intercept = (self.sy - coef.iter().zip(&self.sx).map(|(c, s)| c * s).sum::<f64>()) / nf;
        let rss = (syy - coef.iter().zip(&sxy).map(|(c, s)| c * s).sum::<f64>()).max(0.0);
        let r2 = if syy > 0.0 { 1.0 - rss / syy } else { f64::NAN };
        let df_resid = nf - d as f64 - 1.0;
        let se = (lambda == 0.0 && df_resid > 0.0).then(|| {
            let s2 = rss / df_resid;
            (0..d)
                .map(|k| {
                    let mut e = vec![0.0; d];
                    e[k] = 1.0;
                    (s2 * chol_solve(&l, d, &e)[k]).max(0.0).sqrt()
                })
                .collect()
        });
        Ok(Fit {
            coef,
            intercept,
            n: self.n,
            rss,
            r2,
            df_resid,
            se,
        })
    }
}

/// Lower Cholesky factor of a symmetric matrix, or None if not positive definite.
fn cholesky(a: &[f64], d: usize) -> Option<Vec<f64>> {
    // Right-looking factorisation. Each trailing entry sees the same
    // sequence of subtractions as the scalar dot product. Walking across
    // independent entries permits SIMD without reassociating any sum.
    let mut l = a.to_vec();
    let scale = (0..d).map(|i| a[i * d + i].abs()).fold(0.0, f64::max);
    for k in 0..d {
        let pivot = l[k * d + k];
        if !pivot.is_finite() || pivot <= scale * 1e-13 {
            return None;
        }
        let diag = pivot.sqrt();
        l[k * d + k] = diag;
        let (above, below) = l.split_at_mut((k + 1) * d);
        let factors = &mut above[k * d + k + 1..];
        for (row, factor) in below.chunks_exact_mut(d).zip(factors.iter_mut()) {
            row[k] /= diag;
            *factor = row[k];
        }
        for (i, row) in below.chunks_exact_mut(d).enumerate() {
            let v = row[k];
            for (dst, w) in row[k + 1..=k + 1 + i].iter_mut().zip(factors.iter()) {
                *dst -= v * w;
            }
        }
        factors.fill(0.);
    }
    Some(l)
}

fn chol_solve(l: &[f64], d: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0.0; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in i + 1..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    fn rows(n: usize, seed: u64) -> Vec<([f64; 3], f64)> {
        let mut r = SplitMix64::new(seed);
        (0..n)
            .map(|_| {
                let x = [r.unit() * 4.0, r.unit() * 2.0 - 1.0, r.unit() * 10.0];
                let noise = (r.unit() - 0.5) * 0.2;
                (x, 5.0 + 2.0 * x[0] - 3.0 * x[1] + 0.5 * x[2] + noise)
            })
            .collect()
    }
    fn build(rs: &[([f64; 3], f64)]) -> Gram {
        let mut g = Gram::new(3);
        rs.iter().for_each(|(x, y)| {
            g.push(x, *y);
        });
        g
    }

    #[test]
    fn recovers_exact_linear_model() {
        let mut g = Gram::new(3);
        let mut r = SplitMix64::new(1);
        for _ in 0..200 {
            let x = [r.unit(), r.unit() * 3.0, r.unit() * 5.0];
            g.push(&x, 1.5 - 2.0 * x[0] + 4.0 * x[1] + 0.25 * x[2]);
        }
        let f = g.fit(0.0).unwrap();
        for (c, t) in f.coef.iter().zip([-2.0, 4.0, 0.25]) {
            assert!((c - t).abs() < 1e-8, "{:?}", f.coef);
        }
        assert!((f.intercept - 1.5).abs() < 1e-8);
        assert!(f.r2 > 1.0 - 1e-12);
    }

    #[test]
    fn noisy_fit_has_sensible_inference() {
        let g = build(&rows(500, 11));
        let f = g.fit(0.0).unwrap();
        for (c, t) in f.coef.iter().zip([2.0, -3.0, 0.5]) {
            assert!((c - t).abs() < 0.05, "{:?}", f.coef);
        }
        let se = f.se.as_ref().unwrap();
        assert!(se.iter().all(|s| *s > 0.0 && *s < 0.05));
        // true coefficients are non-zero, so all p-values are tiny
        assert!(f.p_values().unwrap().iter().all(|p| *p < 1e-10));
        assert!(f.r2 > 0.999);
    }

    #[test]
    fn merge_equals_batch_and_unmerge_is_loo() {
        let rs = rows(900, 3);
        let whole = build(&rs);
        let mut merged = Gram::new(3);
        for c in rs.chunks(100) {
            merged.merge(&build(c)).unwrap();
        }
        let (a, b) = (whole.fit(0.0).unwrap(), merged.fit(0.0).unwrap());
        for (x, y) in a.coef.iter().zip(&b.coef) {
            assert!((x - y).abs() < 1e-9);
        }
        // remove the last 100 rows exactly == fit on the first 800
        let held = build(&rs[800..]);
        let loo = whole.unmerge(&held).unwrap().fit(0.0).unwrap();
        let direct = build(&rs[..800]).fit(0.0).unwrap();
        for (x, y) in loo.coef.iter().zip(&direct.coef) {
            assert!((x - y).abs() < 1e-8, "{x} {y}");
        }
    }

    #[test]
    fn rejects_bad_input_and_singular_systems() {
        let mut g = Gram::new(2);
        assert!(!g.push(&[1.0], 1.0));
        assert!(!g.push(&[f64::NAN, 1.0], 1.0));
        assert!(!g.push(&[1.0, 1.0], f64::INFINITY));
        for i in 0..20 {
            let v = i as f64;
            g.push(&[v, 2.0 * v], v); // perfectly collinear
        }
        assert_eq!(g.fit(0.0).unwrap_err(), GramError::NotPositiveDefinite);
        assert!(
            g.fit(1e-6).is_ok(),
            "ridge resolves collinearity explicitly"
        );
        assert_eq!(Gram::new(3).fit(0.0).unwrap_err(), GramError::NotEnoughRows);
        assert_eq!(
            Gram::new(2).merge(&Gram::new(3)),
            Err(GramError::DimMismatch)
        );
    }
}
/// Solve a row-major, multi-target ridge problem with one Gram and one
/// Cholesky factor. The input's final column may be a constant for a
/// regularised intercept. Output is feature-major, then target.
/// The backend must add XᵀX to the upper triangle.
pub fn ridge_many_with(
    x: &[f64],
    d: usize,
    y: &[f64],
    outputs: usize,
    lambda: f64,
    workers: usize,
    add_upper: impl FnOnce(&[f64], usize, &mut [f64], usize) -> bool,
) -> Result<Vec<f64>, GramError> {
    if d == 0
        || outputs == 0
        || workers == 0
        || x.is_empty()
        || !x.len().is_multiple_of(d)
        || (x.len() / d).checked_mul(outputs) != Some(y.len())
        || !x.iter().chain(y).all(|v| v.is_finite())
    {
        return Err(GramError::DimMismatch);
    }
    if !lambda.is_finite() || lambda < 0. {
        return Err(GramError::NotPositiveDefinite);
    }
    let mut matrix = vec![0.; d.checked_mul(d).ok_or(GramError::DimMismatch)?];
    if !add_upper(x, d, &mut matrix, workers) {
        return Err(GramError::DimMismatch);
    }
    for i in 0..d {
        matrix[i * d + i] += lambda;
        for j in 0..i {
            matrix[i * d + j] = matrix[j * d + i];
        }
    }
    let factor = cholesky(&matrix, d).ok_or(GramError::NotPositiveDefinite)?;
    let mut weights = vec![0.; d.checked_mul(outputs).ok_or(GramError::DimMismatch)?];
    for (row, targets) in x.chunks_exact(d).zip(y.chunks_exact(outputs)) {
        for (v, w) in row.iter().zip(weights.chunks_exact_mut(outputs)) {
            for (t, c) in targets.iter().zip(w) {
                *c += v * t;
            }
        }
    }
    for j in 0..outputs {
        let rhs: Vec<_> = weights[j..].iter().step_by(outputs).copied().collect();
        for (w, v) in weights[j..]
            .iter_mut()
            .step_by(outputs)
            .zip(chol_solve(&factor, d, &rhs))
        {
            *w = v;
        }
    }
    if weights.iter().all(|v| v.is_finite()) {
        Ok(weights)
    } else {
        Err(GramError::NotPositiveDefinite)
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    fn scalar(x: &[f64], d: usize, out: &mut [f64], _: usize) -> bool {
        for r in x.chunks_exact(d) {
            for i in 0..d {
                for j in i..d {
                    out[i * d + j] += r[i] * r[j];
                }
            }
        }
        true
    }
    #[test]
    fn batch_transaction() {
        let mut a = Gram::new(2);
        a.push(&[1., 2.], 3.);
        let mut expected = a.clone();
        assert!(!a.push_batch_with(&[1., 2.], &[1.], 1, |_, _, m, _| {
            m.fill(7.);
            false
        }));
        assert!(!a.push_batch_with(&[1., f64::NAN], &[1.], 1, scalar));
        assert_eq!(a, expected);
        assert!(a.push_batch_with(&[3., 4., 5., 6.], &[2., 1.], 1, scalar));
        expected.push(&[3., 4.], 2.);
        expected.push(&[5., 6.], 1.);
        assert_eq!(a, expected);
    }
    #[test]
    fn multi_target_layout() {
        let x = [1., 0., 0., 1., 1., 1.];
        let w = ridge_many_with(&x, 2, &[2., 3., 4., 5., 6., 8.], 2, 0., 1, scalar).unwrap();
        for (v, t) in w.iter().zip([2., 3., 4., 5.]) {
            assert!((v - t).abs() < 1e-12);
        }
        assert!(ridge_many_with(&x, 2, &[1.], 2, 0., 1, scalar).is_err());
    }
}
