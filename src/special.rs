//! Special functions needed by the inference layer: ln-gamma, regularised
//! incomplete gamma and beta, erf/erfc, normal cdf and quantile, Student t and
//! chi-square tails.
//!
//! # Provenance
//!
//! Written from published mathematics; no third-party source code was copied
//! or consulted while writing it. Every formula below cites where it comes from.
//!
//! * **ln-gamma**: Stirling series with Bernoulli-number coefficients, NIST DLMF
//!   (<https://dlmf.nist.gov>) 5.11.1 and 5.11.2, evaluated after shifting the
//!   argument up with the recurrence Γ(z+1) = zΓ(z) (DLMF 5.5.1); reflection for
//!   x < 1/2 from DLMF 5.5.3. The coefficients are the exact rationals
//!   B₂ₖ / (2k(2k−1)) with B₂ₖ the Bernoulli numbers (DLMF 24.2). The Lanczos
//!   (1964) approximation was *not* used: no coefficient table with verifiable,
//!   permissive provenance was available, and computing one in `f64` is
//!   numerically unsound.
//! * **Incomplete gamma**: power series DLMF 8.7.1 / 8.2.4 for small `x`, the
//!   Legendre continued fraction DLMF 8.9.2 for large `x`.
//! * **Incomplete beta**: continued fraction DLMF 8.17.22 (convergent for
//!   x < (a+1)/(a+b+2), DLMF 8.17(v)) with the symmetry DLMF 8.17.4
//!   I_x(a,b) = 1 − I_{1−x}(b,a) outside that region.
//! * **Continued-fraction evaluation**: the modified Lentz method. Lentz,
//!   "Generating Bessel functions in Mie scattering calculations using
//!   continued fractions", Applied Optics 15(3), 668–671 (1976); the guard
//!   against a vanishing denominator is the modification of Thompson & Barnett,
//!   J. Comput. Phys. 64, 490–509 (1986).
//! * **Normal quantile**: Peter J. Acklam's rational approximation (2003,
//!   author's web page, free to use without restriction; treated here as
//!   public domain) refined with one Halley step (Halley 1694; see e.g.
//!   DLMF 3.8(ii) for the iteration).
//!
//! Cephes, Boost.Math and similar libraries were used only as sources of
//! *reference values* for tests, never as code.

use std::f64::consts::PI;

/// Relative convergence tolerance for series and continued fractions.
const TOL: f64 = 1e-16;
/// Stand-in for an exact zero in the Lentz recurrences (Thompson & Barnett).
const TINY: f64 = 1e-300;
/// Hard cap on terms; reached only at the edge of the representable range.
const MAX_TERMS: usize = 50_000;

/// ln √(2π).
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

/// Stirling coefficients B₂ₖ / (2k(2k−1)) as exact rationals (numerator,
/// denominator), k = 1..=8: 1/12, −1/360, 1/1260, −1/1680, 1/1188,
/// −691/360360, 1/156, −3617/122400 (DLMF 5.11.1, 24.2).
const STIRLING: [(f64, f64); 8] = [
    (1.0, 12.0),
    (-1.0, 360.0),
    (1.0, 1260.0),
    (-1.0, 1680.0),
    (1.0, 1188.0),
    (-691.0, 360_360.0),
    (1.0, 156.0),
    (-3617.0, 122_400.0),
];

/// Stirling series for ln Γ(x), x ≥ 15 (DLMF 5.11.1):
/// ln Γ(x) ≈ (x − ½) ln x − x + ½ ln 2π + Σ B₂ₖ / (2k(2k−1) x^{2k−1}).
fn ln_gamma_stirling(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // Horner in 1/x²; terms are tiny, so summing smallest-first is exact enough.
    let mut tail = 0.0;
    for &(n, d) in STIRLING.iter().rev() {
        tail = tail * inv2 + n / d;
    }
    (x - 0.5) * x.ln() - x + LN_SQRT_2PI + tail * inv
}

/// Natural log of |Γ(x)| (Stirling series with upward recurrence).
///
/// Poles at x = 0, −1, −2, … return +∞; NaN propagates.
pub fn ln_gamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x < 0.5 {
        // Reflection, DLMF 5.5.3: Γ(x)Γ(1−x) = π / sin(πx).
        // sin(πx) is not exactly 0 in floating point at negative integers, so test x itself.
        let s = (PI * x).sin().abs();
        if x == x.floor() || s == 0.0 {
            return f64::INFINITY;
        }
        return (PI / s).ln() - ln_gamma(1.0 - x);
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x >= 15.0 {
        return ln_gamma_stirling(x);
    }
    // Shift up: Γ(x) = Γ(x + n) / (x (x+1) ... (x+n−1)), DLMF 5.5.1.
    let mut shifted = x;
    let mut prod = 1.0;
    while shifted < 15.0 {
        prod *= shifted;
        shifted += 1.0;
    }
    ln_gamma_stirling(shifted) - prod.ln()
}

/// Modified Lentz evaluation of the continued fraction
/// `b0 + a1/(b1 + a2/(b2 + …))`, with `term(j)` returning `(a_j, b_j)` for j ≥ 1.
///
/// Returns `None` if it has not converged within [`MAX_TERMS`] terms.
fn lentz(b0: f64, term: impl Fn(usize) -> (f64, f64)) -> Option<f64> {
    let mut f = if b0 == 0.0 { TINY } else { b0 };
    let mut c = f;
    let mut d = 0.0;
    for j in 1..=MAX_TERMS {
        let (a, b) = term(j);
        d = b + a * d;
        if d == 0.0 {
            d = TINY;
        }
        c = b + a / c;
        if c == 0.0 {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < TOL {
            return Some(f);
        }
    }
    None
}

/// Regularised incomplete gamma: returns `(P(a,x), Q(a,x))` with P + Q = 1.
///
/// `a` must be positive; otherwise (or on NaN) both are NaN. `x ≤ 0` gives
/// `(0, 1)` and `x = +∞` gives `(1, 0)`.
pub fn gamma_pq(a: f64, x: f64) -> (f64, f64) {
    if a.is_nan() || x.is_nan() || a <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if x == f64::INFINITY {
        return (1.0, 0.0);
    }
    // x^a e^{-x} / Γ(a), shared by both representations.
    let lead = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        // DLMF 8.7.1 with 8.2.4: P(a,x) = x^a e^{-x} / Γ(a+1) · Σ_k x^k / ((a+1)…(a+k)).
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut denom = a;
        for _ in 0..MAX_TERMS {
            denom += 1.0;
            term *= x / denom;
            sum += term;
            if term < sum * TOL {
                break;
            }
        }
        let p = (lead / a * sum).min(1.0);
        (p, 1.0 - p)
    } else {
        // DLMF 8.9.2: Γ(a,x) = x^a e^{-x} · 1/(x + (1−a)/(1 + 1/(x + (2−a)/(1 + 2/(x + …))))).
        // Numerators: a₁ = 1, then (m − a) for even j = 2m and m for odd j = 2m+1;
        // denominators alternate x, 1, x, 1, …
        let frac = lentz(0.0, |j| {
            let m = (j / 2) as f64;
            if j % 2 == 1 {
                (if j == 1 { 1.0 } else { m }, x)
            } else {
                (m - a, 1.0)
            }
        });
        let q = match frac {
            Some(f) => (lead * f).min(1.0),
            None => f64::NAN,
        };
        (1.0 - q, q)
    }
}

/// Regularised incomplete beta I_x(a, b) (DLMF 8.17.2).
///
/// `a` and `b` must be positive, otherwise NaN. `x ≤ 0` gives 0, `x ≥ 1` gives 1.
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    // x^a (1−x)^b / B(a,b), with B from ln-gamma (DLMF 5.12.1).
    let ln_lead = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (-x).ln_1p();
    let lead = ln_lead.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        lead * beta_fraction(a, b, x) / a
    } else {
        // DLMF 8.17.4: I_x(a,b) = 1 − I_{1−x}(b,a).
        1.0 - lead * beta_fraction(b, a, 1.0 - x) / b
    }
}

/// The continued fraction of DLMF 8.17.22, `1/(1 + d₁/(1 + d₂/(1 + …)))`, with
/// d_{2m+1} = −(a+m)(a+b+m)x / ((a+2m)(a+2m+1)) and
/// d_{2m}   =  m(b−m)x / ((a+2m−1)(a+2m)).
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let f = lentz(0.0, |j| {
        if j == 1 {
            return (1.0, 1.0);
        }
        let k = j - 1; // index of d_k
        let m = (k / 2) as f64;
        let d = if k % 2 == 1 {
            -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        } else {
            m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        };
        (d, 1.0)
    });
    f.unwrap_or(f64::NAN)
}

/// Complementary error function, erfc(x) = Q(½, x²) for x ≥ 0 (DLMF 7.11.2).
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let q = gamma_pq(0.5, x * x).1;
    if x >= 0.0 {
        q
    } else {
        2.0 - q
    }
}

/// Error function, erf(x) = sign(x) P(½, x²) (DLMF 7.11.1).
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let p = gamma_pq(0.5, x * x).0;
    if x >= 0.0 {
        p
    } else {
        -p
    }
}

/// Standard normal cdf.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// Standard normal quantile. Returns NaN outside (0, 1).
///
/// Initial estimate: Peter J. Acklam's rational approximation (2003, relative
/// error below 1.15e-9, author's page states it is free to use; treated as
/// public domain), then one Halley step on Φ(x) − p.
#[allow(clippy::excessive_precision)]
pub fn norm_ppf(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    // Acklam (2003) coefficients: central region numerator/denominator and
    // the tail numerator/denominator.
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    let x0 = if p < P_LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (-p).ln_1p()).sqrt())
    };
    // Halley step for f(x) = Φ(x) − p: x ← x − u / (1 + x u / 2), u = f / φ.
    let resid = norm_cdf(x0) - p;
    let u = resid * (2.0 * PI).sqrt() * (0.5 * x0 * x0).exp();
    x0 - u / (1.0 + 0.5 * x0 * u)
}

/// Student t cdf (via DLMF 8.17.2 and the standard identity
/// P(|T| > t) = I_{ν/(ν+t²)}(ν/2, ½)).
pub fn t_cdf(t: f64, df: f64) -> f64 {
    let two_sided = beta_inc(df / 2.0, 0.5, df / (df + t * t));
    if t >= 0.0 {
        1.0 - two_sided / 2.0
    } else {
        two_sided / 2.0
    }
}

/// Student t quantile by bracketed bisection (robust; used for interval widths).
pub fn t_ppf(p: f64, df: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    if p == 0.5 {
        return 0.0;
    }
    let (mut lo, mut hi) = (-1.0, 1.0);
    while t_cdf(lo, df) > p {
        lo *= 2.0;
        if lo < -1e15 {
            break;
        }
    }
    while t_cdf(hi, df) < p {
        hi *= 2.0;
        if hi > 1e15 {
            break;
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if t_cdf(mid, df) < p {
            lo = mid
        } else {
            hi = mid
        }
        if (hi - lo).abs() <= 1e-14 * mid.abs().max(1.0) {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Chi-square survival function P(X > x) with `k` degrees of freedom
/// (= Q(k/2, x/2), DLMF 8.2.4).
pub fn chi2_sf(x: f64, k: f64) -> f64 {
    gamma_pq(k / 2.0, x / 2.0).1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
    }

    fn rel(a: f64, b: f64, tol: f64) {
        let scale = a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
        assert!((a - b).abs() <= tol * scale, "{a} vs {b} (rel tol {tol})");
    }

    // ---- independent oracles written from exact finite formulas ----

    fn factorial(n: u32) -> f64 {
        (1..=n).fold(1.0, |acc, k| acc * k as f64) // exact in f64 up to 22!
    }

    /// Q(n, x) = e^{-x} Σ_{k<n} x^k/k!  (Poisson tail, DLMF 8.4.10), n a positive integer.
    fn q_integer(n: u32, x: f64) -> f64 {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..n {
            term *= x / k as f64;
            sum += term;
        }
        (-x).exp() * sum
    }

    /// Maclaurin series erf(x) = 2/√π Σ (−1)ⁿ x^{2n+1} / (n!(2n+1)) (DLMF 7.6.1).
    fn erf_series(x: f64) -> f64 {
        let (mut term, mut sum) = (x, x);
        for n in 1..200 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        2.0 / PI.sqrt() * sum
    }

    fn binom(n: u32, k: u32) -> f64 {
        (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
    }

    /// I_x(a,b) for integer a,b: binomial tail Σ_{j=a}^{a+b−1} C(a+b−1,j) xʲ(1−x)^{a+b−1−j}
    /// (DLMF 8.17.5 / the standard binomial identity).
    fn beta_integer(a: u32, b: u32, x: f64) -> f64 {
        let n = a + b - 1;
        (a..=n)
            .map(|j| binom(n, j) * x.powi(j as i32) * (1.0 - x).powi((n - j) as i32))
            .sum()
    }

    // ---- ln-gamma ----

    #[test]
    fn ln_gamma_known() {
        near(ln_gamma(1.0), 0.0, 1e-13);
        near(ln_gamma(5.0), 24f64.ln(), 1e-13);
        near(ln_gamma(0.5), PI.sqrt().ln(), 1e-13);
        near(ln_gamma(10.5), 13.940625219403763, 1e-11);
    }

    #[test]
    fn ln_gamma_integers_are_log_factorials() {
        for n in 1..=22u32 {
            let want = factorial(n - 1).ln();
            near(ln_gamma(n as f64), want, 1e-13 * want.abs().max(1.0));
        }
    }

    #[test]
    fn ln_gamma_half_integers() {
        // Γ(n + ½) = √π · Π_{i=0}^{n−1} (i + ½)   (DLMF 5.4.6)
        let mut prod = 1.0;
        for n in 0..40u32 {
            if n > 0 {
                prod *= n as f64 - 0.5;
            }
            let want = 0.5 * PI.ln() + prod.ln();
            near(ln_gamma(n as f64 + 0.5), want, 1e-13 * want.abs().max(1.0));
        }
    }

    #[test]
    fn ln_gamma_recurrence_across_stirling_seam() {
        // ln Γ(x+1) − ln Γ(x) = ln x, straddling the shift threshold at 15.
        for &x in &[0.3, 1.7, 7.25, 13.9, 14.5, 14.999, 15.0, 15.5, 40.0, 1e3, 1e6] {
            near(ln_gamma(x + 1.0) - ln_gamma(x), x.ln(), 1e-12 * ln_gamma(x + 1.0).abs().max(1.0));
        }
    }

    #[test]
    fn ln_gamma_duplication() {
        // Legendre: Γ(z)Γ(z+½) = 2^{1−2z} √π Γ(2z)   (DLMF 5.5.5)
        for &z in &[0.1, 0.5, 0.9, 2.3, 6.5, 11.1, 19.0, 120.7] {
            let lhs = ln_gamma(z) + ln_gamma(z + 0.5);
            let rhs = (1.0 - 2.0 * z) * 2f64.ln() + 0.5 * PI.ln() + ln_gamma(2.0 * z);
            near(lhs, rhs, 1e-12 * lhs.abs().max(1.0));
        }
    }

    #[test]
    fn ln_gamma_reflection_and_edges() {
        // Γ(−½) = −2√π, so ln|Γ(−½)| = ln 2 + ½ ln π.
        near(ln_gamma(-0.5), 2f64.ln() + 0.5 * PI.ln(), 1e-13);
        assert_eq!(ln_gamma(0.0), f64::INFINITY);
        assert_eq!(ln_gamma(-3.0), f64::INFINITY);
        assert_eq!(ln_gamma(f64::INFINITY), f64::INFINITY);
        assert!(ln_gamma(f64::NAN).is_nan());
        // Large argument: (x−½)ln x − x + ½ln 2π at x = 1e10 (tail terms ~1e-12).
        rel(ln_gamma(1e10), 220_258_509_288.810_58, 1e-14);
        // Tiny positive x: Γ(x) ≈ 1/x − γ, so ln Γ(x) ≈ −ln x − γ x.
        near(ln_gamma(1e-10), -(1e-10f64).ln() - 0.577_215_664_901_532_9e-10, 1e-9);
    }

    // ---- incomplete gamma ----

    #[test]
    fn gamma_pq_integer_shape_matches_poisson_tail() {
        for &n in &[1u32, 2, 3, 5, 8, 13, 20] {
            for &x in &[0.01, 0.5, 1.0, 3.0, 7.5, 12.0, 25.0, 40.0, 80.0] {
                let (p, q) = gamma_pq(n as f64, x);
                rel(q, q_integer(n, x), 1e-12);
                near(p + q, 1.0, 1e-15);
            }
        }
    }

    #[test]
    fn gamma_pq_shape_one_is_exponential() {
        for &x in &[1e-8, 0.1, 1.0, 5.0, 30.0] {
            let (p, q) = gamma_pq(1.0, x);
            rel(q, (-x).exp(), 1e-13);
            rel(p, -(-x).exp_m1(), 1e-12);
        }
    }

    #[test]
    fn erf_matches_maclaurin_series() {
        for i in 0..=25 {
            let x = i as f64 * 0.1;
            // The alternating series loses about e^{x²} ulps to cancellation.
            let tol = 2e-15 + 4e-16 * (x * x).exp();
            near(erf(x), erf_series(x), tol);
            near(erf(-x), -erf_series(x), tol);
            near(erfc(x), 1.0 - erf_series(x), tol);
        }
    }

    #[test]
    fn erfc_far_tail_reference_values() {
        // Reference values (Abramowitz & Stegun table 7.1, also Cephes/Boost output).
        rel(erfc(3.0), 2.209_049_699_858_544e-5, 1e-12);
        rel(erfc(5.0), 1.537_459_794_428_035e-12, 1e-12);
        rel(erfc(10.0), 2.088_487_583_762_545e-45, 1e-11);
        near(erfc(-3.0), 2.0 - 2.209_049_699_858_544e-5, 1e-15);
    }

    #[test]
    fn gamma_pq_edges() {
        assert_eq!(gamma_pq(2.0, 0.0), (0.0, 1.0));
        assert_eq!(gamma_pq(2.0, -1.0), (0.0, 1.0));
        assert_eq!(gamma_pq(2.0, f64::INFINITY), (1.0, 0.0));
        assert!(gamma_pq(0.0, 1.0).0.is_nan());
        assert!(gamma_pq(-1.0, 1.0).1.is_nan());
        assert!(gamma_pq(f64::NAN, 1.0).0.is_nan());
        assert!(gamma_pq(1.0, f64::NAN).0.is_nan());
        // Underflow in the far tail must give 0, not NaN or a negative number.
        let (p, q) = gamma_pq(3.0, 2000.0);
        assert_eq!((p, q), (1.0, 0.0));
        // Very small shape.
        let (p, q) = gamma_pq(1e-8, 1.0);
        assert!(p > 0.99999 && p <= 1.0 && q >= 0.0);
        near(p + q, 1.0, 1e-15);
    }

    #[test]
    fn gamma_pq_large_shape_near_median() {
        // P(a,a) = ½ + 1/(3√(2πa)) + O(a^{-3/2}) (DLMF 8.12 / Temme).
        for &a in &[1e3, 1e4, 1e5] {
            let want = 0.5 + 1.0 / (3.0 * (2.0 * PI * a).sqrt());
            near(gamma_pq(a, a).0, want, 5.0 / a.powf(1.5));
        }
    }

    #[test]
    fn gamma_pq_is_monotone_in_x() {
        for &a in &[0.3, 1.0, 4.5, 30.0] {
            let mut prev = 0.0;
            for i in 1..400 {
                let p = gamma_pq(a, i as f64 * 0.25).0;
                assert!(p >= prev - 1e-15, "a={a} i={i}: {p} < {prev}");
                prev = p;
            }
        }
    }

    #[test]
    fn chi2_known() {
        near(chi2_sf(3.841458820694124, 1.0), 0.05, 1e-10);
        near(chi2_sf(5.991464547107979, 2.0), 0.05, 1e-10);
        near(chi2_sf(18.307038053275146, 10.0), 0.05, 1e-10);
    }

    #[test]
    fn chi2_closed_forms() {
        for &x in &[0.1, 1.0, 4.0, 9.0, 25.0, 60.0] {
            rel(chi2_sf(x, 2.0), (-x / 2.0).exp(), 1e-12);
            rel(chi2_sf(x, 4.0), (-x / 2.0).exp() * (1.0 + x / 2.0), 1e-12);
            rel(chi2_sf(x, 1.0), erfc((x / 2.0).sqrt()), 1e-12);
        }
    }

    // ---- incomplete beta ----

    #[test]
    fn beta_inc_known() {
        near(beta_inc(2.0, 3.0, 0.4), 0.5248, 1e-10);
        near(beta_inc(0.5, 0.5, 0.5), 0.5, 1e-12);
        near(beta_inc(1.0, 1.0, 0.37), 0.37, 1e-14);
    }

    #[test]
    fn beta_inc_integer_parameters_match_binomial_tail() {
        for a in 1..=9u32 {
            for b in 1..=9u32 {
                for &x in &[0.01, 0.2, 0.5, 0.77, 0.99] {
                    near(beta_inc(a as f64, b as f64, x), beta_integer(a, b, x), 2e-14);
                }
            }
        }
    }

    #[test]
    fn beta_inc_closed_forms() {
        for &x in &[1e-6, 0.1, 0.5, 0.9, 0.999] {
            // I_x(a,1) = x^a and I_x(1,b) = 1 − (1−x)^b (direct from the integral, DLMF 8.17.2)
            rel(beta_inc(2.7, 1.0, x), x.powf(2.7), 1e-12);
            rel(beta_inc(1.0, 3.3, x), -(3.3 * (-x).ln_1p()).exp_m1(), 1e-12);
            // I_x(½,½) = (2/π) arcsin √x (arcsine distribution cdf)
            near(beta_inc(0.5, 0.5, x), 2.0 / PI * x.sqrt().asin(), 1e-13);
        }
    }

    #[test]
    fn beta_inc_symmetry_and_edges() {
        for &(a, b, x) in &[(0.7, 2.2, 0.3), (5.0, 1.5, 0.8), (30.0, 40.0, 0.4), (0.2, 0.2, 0.6)] {
            near(beta_inc(a, b, x) + beta_inc(b, a, 1.0 - x), 1.0, 1e-13);
        }
        assert_eq!(beta_inc(2.0, 3.0, 0.0), 0.0);
        assert_eq!(beta_inc(2.0, 3.0, -0.5), 0.0);
        assert_eq!(beta_inc(2.0, 3.0, 1.0), 1.0);
        assert_eq!(beta_inc(2.0, 3.0, 7.0), 1.0);
        assert!(beta_inc(0.0, 3.0, 0.5).is_nan());
        assert!(beta_inc(2.0, -1.0, 0.5).is_nan());
        assert!(beta_inc(2.0, 3.0, f64::NAN).is_nan());
        // Large parameters concentrate near the mean a/(a+b).
        near(beta_inc(500.0, 500.0, 0.5), 0.5, 1e-12);
        assert!(beta_inc(500.0, 500.0, 0.45) < 0.01);
        assert!(beta_inc(500.0, 500.0, 0.55) > 0.99);
    }

    // ---- Student t ----

    #[test]
    fn t_known() {
        near(t_cdf(2.0, 10.0), 0.9633059826146299, 1e-10);
        near(t_cdf(0.0, 3.0), 0.5, 1e-14);
        near(t_ppf(0.975, 10.0), 2.2281388519649385, 1e-8);
        near(t_ppf(0.975, 1.0), 12.706204736432095, 1e-6);
    }

    #[test]
    fn t_cdf_closed_forms() {
        for &t in &[-30.0, -2.0, -0.3, 0.0, 0.7, 3.0, 50.0] {
            // ν = 1: Cauchy; ν = 2: t / (2√(2+t²)) + ½.
            near(t_cdf(t, 1.0), 0.5 + t.atan() / PI, 1e-13);
            near(t_cdf(t, 2.0), 0.5 + t / (2.0 * (2.0 + t * t).sqrt()), 1e-13);
        }
    }

    // ---- normal ----

    #[test]
    fn normal_known() {
        near(norm_cdf(0.0), 0.5, 1e-15);
        near(norm_cdf(1.96), 0.9750021048517795, 1e-12);
        near(norm_cdf(-1.0), 0.15865525393145707, 1e-12);
        near(erf(1.0), 0.8427007929497149, 1e-12);
        near(norm_ppf(0.975), 1.959963984540054, 1e-9);
        near(norm_ppf(0.5), 0.0, 1e-12);
        near(norm_ppf(0.001), -3.090232306167813, 1e-8);
        for p in [1e-6, 0.01, 0.3, 0.7, 0.99, 1.0 - 1e-6] {
            near(norm_cdf(norm_ppf(p)), p, 1e-12);
        }
    }

    #[test]
    fn norm_ppf_reference_quantiles_and_symmetry() {
        // Standard table values.
        near(norm_ppf(0.9), 1.2815515655446004, 1e-12);
        near(norm_ppf(0.95), 1.6448536269514722, 1e-12);
        near(norm_ppf(0.995), 2.5758293035489004, 1e-12);
        near(norm_ppf(0.9999), 3.7190164854556804, 1e-11);
        // (1 − p) must be exactly representable to leave p intact, so keep p ≥ 1e-4.
        for &p in &[1e-4, 0.001, 0.02, 0.1, 0.3, 0.45] {
            near(norm_ppf(p), -norm_ppf(1.0 - p), 1e-9);
        }
        // Far tails stay finite and round-trip in relative terms.
        for &p in &[1e-15, 1e-100, 1e-300] {
            let x = norm_ppf(p);
            assert!(x.is_finite() && x < -7.0);
            rel(norm_cdf(x), p, 1e-9);
        }
    }

    #[test]
    fn norm_ppf_edges() {
        assert!(norm_ppf(0.0).is_nan());
        assert!(norm_ppf(1.0).is_nan());
        assert!(norm_ppf(-0.1).is_nan());
        assert!(norm_ppf(1.5).is_nan());
        assert!(norm_ppf(f64::NAN).is_nan());
        assert_eq!(norm_ppf(0.5), 0.0);
    }
}
