//! Streaming mean/variance (Welford) with Chan merge and an exact inverse.

/// Non-finite inputs are counted in `missing` and never mixed into the moments,
/// so a NaN can never silently become a "perfect" score.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moments {
    n: u64,
    mean: f64,
    m2: f64,
    missing: u64,
}

const CHUNK: usize = 256;

impl Moments {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold one observation. Returns false (counted as missing) if not finite.
    pub fn push(&mut self, x: f64) -> bool {
        if !x.is_finite() {
            self.missing += 1;
            return false;
        }
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
        true
    }

    /// Fast batch path. Each 256-element chunk is reduced with four independent
    /// accumulator lanes (two passes, no per-element division) and merged with
    /// the Chan formula. More accurate (pairwise-style) and faster than a push loop.
    pub fn push_slice(&mut self, xs: &[f64]) {
        for chunk in xs.chunks(CHUNK) {
            match finite_chunk(chunk) {
                Some(part) => self.merge(&part),
                None => {
                    for &x in chunk {
                        self.push(x);
                    }
                }
            }
        }
    }

    pub fn from_slice(xs: &[f64]) -> Self {
        let mut m = Self::new();
        m.push_slice(xs);
        m
    }

    /// Construct from summary statistics (n, mean, sample variance).
    /// Enables exact hypothesis testing (e.g. Welch's t-test) directly from pre-computed bench summaries.
    pub fn from_stats(n: u64, mean: f64, variance: f64) -> Option<Self> {
        if n == 0 || !mean.is_finite() || !variance.is_finite() || variance < 0.0 {
            return None;
        }
        let m2 = if n > 1 {
            variance * (n - 1) as f64
        } else {
            0.0
        };
        Some(Moments {
            n,
            mean,
            m2,
            missing: 0,
        })
    }

    /// Thread-parallel build: disjoint chunks, merged in order (deterministic).
    pub fn from_slice_par(xs: &[f64], threads: usize) -> Self {
        crate::par::par_fold(
            xs,
            threads,
            Moments::new,
            |a, c| a.push_slice(c),
            |a, b| a.merge(&b),
        )
    }

    /// Combine with another accumulator (associative; commutative up to rounding).
    pub fn merge(&mut self, o: &Moments) {
        self.missing += o.missing;
        if o.n == 0 {
            return;
        }
        if self.n == 0 {
            self.n = o.n;
            self.mean = o.mean;
            self.m2 = o.m2;
            return;
        }
        let (na, nb) = (self.n as f64, o.n as f64);
        let n = na + nb;
        let d = o.mean - self.mean;
        self.mean += d * nb / n;
        self.m2 += o.m2 + d * d * na * nb / n;
        self.n += o.n;
    }

    /// Exactly remove a part that was merged in. None if counts make that impossible.
    pub fn unmerge(&self, part: &Moments) -> Option<Moments> {
        if part.n > self.n || part.missing > self.missing {
            return None;
        }
        let missing = self.missing - part.missing;
        let n = self.n - part.n;
        if n == 0 {
            return Some(Moments {
                missing,
                ..Moments::default()
            });
        }
        if part.n == 0 {
            return Some(Moments { missing, ..*self });
        }
        let (nt, nb, na) = (self.n as f64, part.n as f64, n as f64);
        let mean = (nt * self.mean - nb * part.mean) / na;
        let d = part.mean - mean;
        let m2 = (self.m2 - part.m2 - d * d * na * nb / nt).max(0.0);
        Some(Moments {
            n,
            mean,
            m2,
            missing,
        })
    }

    pub fn n(&self) -> u64 {
        self.n
    }
    pub fn missing(&self) -> u64 {
        self.missing
    }
    pub fn mean(&self) -> Option<f64> {
        (self.n > 0).then_some(self.mean)
    }
    /// Sample variance (n-1 denominator).
    pub fn variance(&self) -> Option<f64> {
        (self.n > 1).then(|| self.m2 / (self.n - 1) as f64)
    }
    pub fn std_dev(&self) -> Option<f64> {
        self.variance().map(f64::sqrt)
    }
    /// Standard error of the mean.
    pub fn sem(&self) -> Option<f64> {
        self.variance().map(|v| (v / self.n as f64).sqrt())
    }
}

/// Four-lane two-pass reduction. A finite total proves every element was finite
/// (any NaN/inf, or overflow, makes the sum non-finite), so no extra scan is needed.
fn finite_chunk(c: &[f64]) -> Option<Moments> {
    let len = c.len();
    let mut s = [0.0f64; 4];
    let mut it = c.chunks_exact(4);
    for q in &mut it {
        for l in 0..4 {
            s[l] += q[l];
        }
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for &x in it.remainder() {
        sum += x;
    }
    if !sum.is_finite() {
        return None;
    }
    let mean = sum / len as f64;
    let mut v = [0.0f64; 4];
    let mut it = c.chunks_exact(4);
    for q in &mut it {
        for l in 0..4 {
            let d = q[l] - mean;
            v[l] += d * d;
        }
    }
    let mut m2 = (v[0] + v[1]) + (v[2] + v[3]);
    for &x in it.remainder() {
        let d = x - mean;
        m2 += d * d;
    }
    Some(Moments {
        n: len as u64,
        mean,
        m2,
        missing: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn data(n: usize, seed: u64, offset: f64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                offset + ((s >> 11) as f64 / (1u64 << 53) as f64) * 10.0
            })
            .collect()
    }
    fn acc(xs: &[f64]) -> Moments {
        let mut m = Moments::new();
        xs.iter().for_each(|&x| {
            m.push(x);
        });
        m
    }
    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    #[test]
    fn split_merge_equals_batch() {
        let xs = data(10_000, 1, 100.0);
        let whole = acc(&xs);
        let mut merged = Moments::new();
        for chunk in xs.chunks(137) {
            merged.merge(&acc(chunk));
        }
        assert_eq!(whole.n(), merged.n());
        assert!(close(whole.mean().unwrap(), merged.mean().unwrap(), 1e-12));
        assert!(close(
            whole.variance().unwrap(),
            merged.variance().unwrap(),
            1e-10
        ));
    }

    #[test]
    fn push_slice_matches_push_loop_and_parallel() {
        let xs = data(100_003, 5, 1e6);
        let a = acc(&xs);
        let b = Moments::from_slice(&xs);
        let c = Moments::from_slice_par(&xs, 4);
        for m in [b, c] {
            assert_eq!(a.n(), m.n());
            assert!(close(a.mean().unwrap(), m.mean().unwrap(), 1e-13));
            assert!(close(a.variance().unwrap(), m.variance().unwrap(), 1e-9));
        }
    }

    #[test]
    fn parallel_is_deterministic() {
        let xs = data(50_000, 3, 0.0);
        assert_eq!(
            Moments::from_slice_par(&xs, 4),
            Moments::from_slice_par(&xs, 4)
        );
    }

    #[test]
    fn unmerge_restores() {
        let a = acc(&data(2_000, 7, 50.0));
        let b = acc(&data(700, 9, 52.0));
        let mut t = a;
        t.merge(&b);
        let back = t.unmerge(&b).unwrap();
        assert_eq!(back.n(), a.n());
        assert!(close(back.mean().unwrap(), a.mean().unwrap(), 1e-10));
        assert!(close(back.variance().unwrap(), a.variance().unwrap(), 1e-8));
        assert!(a.unmerge(&t).is_none());
    }

    #[test]
    fn non_finite_counted_missing_in_both_paths() {
        let mut m = Moments::new();
        for x in [1.0, f64::NAN, 3.0, f64::INFINITY] {
            m.push(x);
        }
        assert_eq!((m.n(), m.missing()), (2, 2));
        let s = Moments::from_slice(&[1.0, f64::NAN, 3.0, f64::NEG_INFINITY, 5.0]);
        assert_eq!((s.n(), s.missing()), (3, 2));
        assert!(close(s.mean().unwrap(), 3.0, 1e-15));
    }

    /// NIST StRD NumAcc2-style: large offset, tiny spread.
    #[test]
    fn large_offset_is_stable() {
        let m = Moments::from_slice(&[1000000.2, 1000000.1, 1000000.3]);
        assert!(close(m.mean().unwrap(), 1000000.2, 1e-14));
        assert!(close(m.std_dev().unwrap(), 0.1, 1e-8));
    }

    #[test]
    fn empty_and_single() {
        let m = Moments::new();
        assert!(m.mean().is_none() && m.variance().is_none());
        let s = acc(&[4.0]);
        assert_eq!(s.mean(), Some(4.0));
        assert!(s.variance().is_none());
    }
}
