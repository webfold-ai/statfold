//! Inference built on the accumulators. Every result carries n, the method and
//! an interval; nothing here returns a bare point estimate.

use crate::moments::Moments;
use crate::rng::SplitMix64;
use crate::special::{beta_inc, chi2_sf, norm_ppf, t_ppf};

#[derive(Clone, Copy, Debug)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
    pub level: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TTest {
    pub diff: f64,
    pub t: f64,
    pub df: f64,
    pub p: f64,
    pub ci: Interval,
    pub n_a: u64,
    pub n_b: u64,
}

fn two_sided_p(t: f64, df: f64) -> f64 {
    beta_inc(df / 2.0, 0.5, df / (df + t * t))
}

/// Welch's unequal-variance t-test straight from two `Moments` accumulators.
pub fn welch_t(a: &Moments, b: &Moments, level: f64) -> Option<TTest> {
    let (na, nb) = (a.n() as f64, b.n() as f64);
    if a.n() < 2 || b.n() < 2 {
        return None;
    }
    let (va, vb) = (a.variance()? / na, b.variance()? / nb);
    let se2 = va + vb;
    if se2.is_nan() || se2 <= 0.0 {
        return None;
    }
    let se = se2.sqrt();
    let diff = a.mean()? - b.mean()?;
    let df = se2 * se2 / (va * va / (na - 1.0) + vb * vb / (nb - 1.0));
    let t = diff / se;
    let crit = t_ppf(1.0 - (1.0 - level) / 2.0, df);
    Some(TTest {
        diff,
        t,
        df,
        p: two_sided_p(t, df),
        ci: Interval {
            lo: diff - crit * se,
            hi: diff + crit * se,
            level,
        },
        n_a: a.n(),
        n_b: b.n(),
    })
}

/// One-sample (or paired, on differences) t-test against `mu0`.
pub fn t_one_sample(m: &Moments, mu0: f64, level: f64) -> Option<TTest> {
    if m.n() < 2 {
        return None;
    }
    let se = m.sem()?;
    if se.is_nan() || se <= 0.0 {
        return None;
    }
    let df = (m.n() - 1) as f64;
    let diff = m.mean()? - mu0;
    let t = diff / se;
    let crit = t_ppf(1.0 - (1.0 - level) / 2.0, df);
    Some(TTest {
        diff,
        t,
        df,
        p: two_sided_p(t, df),
        ci: Interval {
            lo: diff - crit * se,
            hi: diff + crit * se,
            level,
        },
        n_a: m.n(),
        n_b: 0,
    })
}

/// Wilson score interval for a binomial proportion.
pub fn wilson(k: u64, n: u64, level: f64) -> Option<Interval> {
    if n == 0 || k > n {
        return None;
    }
    let z = norm_ppf(1.0 - (1.0 - level) / 2.0);
    let (nf, p) = (n as f64, k as f64 / n as f64);
    let denom = 1.0 + z * z / nf;
    let center = (p + z * z / (2.0 * nf)) / denom;
    let half = z * (p * (1.0 - p) / nf + z * z / (4.0 * nf * nf)).sqrt() / denom;
    Some(Interval {
        lo: (center - half).max(0.0),
        hi: (center + half).min(1.0),
        level,
    })
}

/// Exact McNemar test on discordant pair counts (b = A right/B wrong, c = the reverse).
/// Returns the two-sided p-value, or None when there are no discordant pairs.
pub fn mcnemar_exact(b: u64, c: u64) -> Option<f64> {
    let n = b + c;
    if n == 0 {
        return None;
    }
    let k = b.min(c);
    // P(X <= k) for X ~ Binomial(n, 0.5) is I_{1/2}(n-k, k+1)
    let tail = if k >= n {
        1.0
    } else {
        beta_inc((n - k) as f64, (k + 1) as f64, 0.5)
    };
    Some((2.0 * tail).min(1.0))
}

#[derive(Clone, Copy, Debug)]
pub struct Chi2 {
    pub stat: f64,
    pub df: f64,
    pub p: f64,
    pub n: u64,
}

/// Pearson chi-square test of independence on a row-major contingency table.
/// None if a row or column is empty (expected count would be zero).
pub fn chi2_independence(counts: &[u64], rows: usize, cols: usize) -> Option<Chi2> {
    if rows < 2 || cols < 2 || counts.len() != rows * cols {
        return None;
    }
    let total: u64 = counts.iter().sum();
    let rt: Vec<u64> = (0..rows)
        .map(|r| counts[r * cols..(r + 1) * cols].iter().sum())
        .collect();
    let ct: Vec<u64> = (0..cols)
        .map(|c| (0..rows).map(|r| counts[r * cols + c]).sum())
        .collect();
    if total == 0 || rt.contains(&0) || ct.contains(&0) {
        return None;
    }
    let mut stat = 0.0;
    for r in 0..rows {
        for c in 0..cols {
            let e = rt[r] as f64 * ct[c] as f64 / total as f64;
            let d = counts[r * cols + c] as f64 - e;
            stat += d * d / e;
        }
    }
    let df = ((rows - 1) * (cols - 1)) as f64;
    Some(Chi2 {
        stat,
        df,
        p: chi2_sf(stat, df),
        n: total,
    })
}

/// Percentile bootstrap CI for any statistic. Seeded (reproducible); the
/// resample statistics are sorted exactly once; index draws are unbiased.
pub fn bootstrap_ci(
    xs: &[f64],
    stat: impl Fn(&[f64]) -> f64,
    resamples: usize,
    level: f64,
    seed: u64,
) -> Option<Interval> {
    if xs.is_empty() || resamples < 20 {
        return None;
    }
    let mut rng = SplitMix64::new(seed);
    let mut buf = vec![0.0; xs.len()];
    let mut stats = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        for slot in buf.iter_mut() {
            *slot = xs[rng.below(xs.len() as u64) as usize];
        }
        let s = stat(&buf);
        if s.is_finite() {
            stats.push(s);
        }
    }
    if stats.len() < 20 {
        return None;
    }
    stats.sort_by(f64::total_cmp);
    let alpha = (1.0 - level) / 2.0;
    let at = |q: f64| {
        let pos = q * (stats.len() - 1) as f64;
        let (i, f) = (pos.floor() as usize, pos.fract());
        let j = (i + 1).min(stats.len() - 1);
        stats[i] * (1.0 - f) + stats[j] * f
    };
    Some(Interval {
        lo: at(alpha),
        hi: at(1.0 - alpha),
        level,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
    }

    #[test]
    fn wilson_known_values() {
        let w = wilson(8, 10, 0.95).unwrap();
        near(w.lo, 0.4901625, 1e-6);
        near(w.hi, 0.9433178, 1e-6);
        let z = wilson(0, 20, 0.95).unwrap();
        near(z.lo, 0.0, 1e-12);
        assert!(z.hi > 0.15 && z.hi < 0.17, "{}", z.hi);
        assert!(wilson(0, 0, 0.95).is_none() && wilson(5, 4, 0.95).is_none());
    }

    #[test]
    fn mcnemar_exact_known() {
        // n=13, k=3: P(X<=3) = 378/8192, two-sided 0.0922852
        near(mcnemar_exact(3, 10).unwrap(), 2.0 * 378.0 / 8192.0, 1e-12);
        near(mcnemar_exact(5, 5).unwrap(), 1.0, 1e-12);
        assert!(mcnemar_exact(0, 0).is_none());
    }

    #[test]
    fn chi2_known_2x2() {
        let r = chi2_independence(&[10, 20, 30, 40], 2, 2).unwrap();
        near(r.stat, 0.7936507936507936, 1e-12);
        near(r.df, 1.0, 0.0);
        near(r.p, 0.37290, 1e-3);
        assert!(chi2_independence(&[5, 0, 5, 0], 2, 2).is_none());
        let strong = chi2_independence(&[90, 10, 10, 90], 2, 2).unwrap();
        assert!(strong.p < 1e-20);
    }

    #[test]
    fn welch_matches_independent_reference() {
        // Reference values computed independently with Python's stdlib:
        // Welch formulas, and the p-value by Simpson integration of the t density.
        let a = Moments::from_slice(&[
            27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7,
            21.4,
        ]);
        let b = Moments::from_slice(&[
            27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 20.5,
            24.4,
        ]);
        let t = welch_t(&a, &b, 0.95).unwrap();
        near(t.diff, -2.166666666666668, 1e-12);
        near(t.t, -2.455356398286006, 1e-10);
        near(t.df, 24.98852929023142, 1e-9);
        near(t.p, 0.02137800168523579, 1e-8);
        assert!(t.ci.lo < t.diff && t.diff < t.ci.hi && t.ci.hi < 0.0);
        // symmetric under swapping groups
        let s = welch_t(&b, &a, 0.95).unwrap();
        near(s.p, t.p, 1e-12);
        near(s.t, -t.t, 1e-12);
    }

    #[test]
    fn one_sample_null_has_large_p() {
        let m = Moments::from_slice(&[1.0, -1.0, 0.5, -0.5, 0.2, -0.2, 0.9, -0.9]);
        let t = t_one_sample(&m, 0.0, 0.95).unwrap();
        assert!(t.p > 0.9);
        assert!(t.ci.lo < 0.0 && t.ci.hi > 0.0);
    }

    #[test]
    fn bootstrap_is_reproducible_and_covers_mean() {
        let xs: Vec<f64> = (0..400).map(|i| (i % 37) as f64).collect();
        let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
        let a = bootstrap_ci(&xs, mean, 2000, 0.95, 9).unwrap();
        let b = bootstrap_ci(&xs, mean, 2000, 0.95, 9).unwrap();
        assert_eq!((a.lo, a.hi), (b.lo, b.hi));
        let m = mean(&xs);
        assert!(a.lo < m && m < a.hi);
        assert!(a.hi - a.lo < 3.0);
        assert!(bootstrap_ci(&[], mean, 2000, 0.95, 1).is_none());
    }
}
