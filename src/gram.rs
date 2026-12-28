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
pub(crate) fn cholesky(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    let scale = (0..d).map(|i| a[i * d + i].abs()).fold(0.0, f64::max);
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !s.is_finite() || s <= scale * 1e-13 {
                    return None;
                }
                l[i * d + i] = s.sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    Some(l)
}

pub(crate) fn chol_solve(l: &[f64], d: usize, b: &[f64]) -> Vec<f64> {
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

