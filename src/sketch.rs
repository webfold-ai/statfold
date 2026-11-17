//! Mergeable, exactly removable quantile sketch with a relative-error
//! guarantee (log-bucketed, DDSketch-style).
//!
//! * `insert` is O(1) (one `ln`), memory is O(log(max/min) / alpha).
//! * `merge` adds bucket counts; `unmerge` subtracts them. Both are exact on
//!   the counts, so a merged-then-split sketch equals the original.
//! * Any quantile read back is within a relative error `alpha` of the true value.
//!
//! Min/max are deliberately not tracked: they are not removable.

const TINY: f64 = 1e-300;

#[derive(Clone, Debug, Default, PartialEq)]
struct Store {
    offset: i64,
    counts: Vec<u64>,
}

impl Store {
    fn add(&mut self, idx: i64, c: u64) {
        if self.counts.is_empty() {
            self.offset = idx;
            self.counts.push(c);
            return;
        }
        if idx < self.offset {
            let grow = (self.offset - idx) as usize;
            let mut v = vec![0u64; grow + self.counts.len()];
            v[grow..].copy_from_slice(&self.counts);
            self.counts = v;
            self.offset = idx;
        } else if idx >= self.offset + self.counts.len() as i64 {
            self.counts.resize((idx - self.offset) as usize + 1, 0);
        }
        self.counts[(idx - self.offset) as usize] += c;
    }

    fn merge(&mut self, o: &Store) {
        for (i, &c) in o.counts.iter().enumerate() {
            if c > 0 {
                self.add(o.offset + i as i64, c);
            }
        }
    }

    fn can_sub(&self, o: &Store) -> bool {
        o.counts.iter().enumerate().all(|(i, &c)| {
            c == 0 || {
                let idx = o.offset + i as i64 - self.offset;
                idx >= 0 && (idx as usize) < self.counts.len() && self.counts[idx as usize] >= c
            }
        })
    }

    fn sub(&mut self, o: &Store) {
        for (i, &c) in o.counts.iter().enumerate() {
            if c > 0 {
                self.counts[(o.offset + i as i64 - self.offset) as usize] -= c;
            }
        }
        while self.counts.last() == Some(&0) {
            self.counts.pop();
        }
        let lead = self.counts.iter().take_while(|&&c| c == 0).count();
        if lead > 0 {
            self.counts.drain(..lead);
            self.offset += lead as i64;
        }
        if self.counts.is_empty() {
            self.offset = 0;
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DdSketch {
    alpha: f64,
    gamma: f64,
    inv_ln_gamma: f64,
    pos: Store,
    neg: Store,
    zero: u64,
    n: u64,
    dropped: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SketchError {
    AlphaMismatch,
    NotContained,
}

impl DdSketch {
    /// `alpha` is the relative accuracy, e.g. 0.01 for 1%.
    pub fn new(alpha: f64) -> Self {
        assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0,1)");
        let gamma = (1.0 + alpha) / (1.0 - alpha);
        DdSketch {
            alpha,
            gamma,
            inv_ln_gamma: 1.0 / gamma.ln(),
            pos: Store::default(),
            neg: Store::default(),
            zero: 0,
            n: 0,
            dropped: 0,
        }
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }
    pub fn count(&self) -> u64 {
        self.n
    }
    /// Non-finite values seen (not inserted).
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    fn index(&self, mag: f64) -> i64 {
        (mag.ln() * self.inv_ln_gamma).ceil() as i64
    }
    fn value(&self, idx: i64) -> f64 {
        2.0 * (idx as f64 / self.inv_ln_gamma).exp() / (1.0 + self.gamma)
    }

    pub fn insert(&mut self, x: f64) -> bool {
        if !x.is_finite() {
            self.dropped += 1;
            return false;
        }
        if x.abs() < TINY {
            self.zero += 1;
        } else if x > 0.0 {
            let i = self.index(x);
            self.pos.add(i, 1);
        } else {
            let i = self.index(-x);
            self.neg.add(i, 1);
        }
        self.n += 1;
        true
    }

    pub fn insert_slice(&mut self, xs: &[f64]) {
        for &x in xs {
            self.insert(x);
        }
    }

    /// Quantile in [0,1] by rank `q*(n-1)`; None when empty.
    pub fn quantile(&self, q: f64) -> Option<f64> {
        if self.n == 0 || q.is_nan() {
            return None;
        }
        let rank = (q.clamp(0.0, 1.0) * (self.n - 1) as f64).floor() as u64;
        let mut seen = 0u64;
        for (i, &c) in self.neg.counts.iter().enumerate().rev() {
            seen += c;
            if seen > rank {
                return Some(-self.value(self.neg.offset + i as i64));
            }
        }
        seen += self.zero;
        if seen > rank {
            return Some(0.0);
        }
        for (i, &c) in self.pos.counts.iter().enumerate() {
            seen += c;
            if seen > rank {
                return Some(self.value(self.pos.offset + i as i64));
            }
        }
        None
    }

    pub fn merge(&mut self, o: &DdSketch) -> Result<(), SketchError> {
        if (self.alpha - o.alpha).abs() > 1e-12 {
            return Err(SketchError::AlphaMismatch);
        }
        self.pos.merge(&o.pos);
        self.neg.merge(&o.neg);
        self.zero += o.zero;
        self.n += o.n;
        self.dropped += o.dropped;
        Ok(())
    }

    /// Exactly remove a part that was merged in.
    pub fn unmerge(&self, part: &DdSketch) -> Result<DdSketch, SketchError> {
        if (self.alpha - part.alpha).abs() > 1e-12 {
            return Err(SketchError::AlphaMismatch);
        }
        if part.n > self.n
            || part.zero > self.zero
            || part.dropped > self.dropped
            || !self.pos.can_sub(&part.pos)
            || !self.neg.can_sub(&part.neg)
        {
            return Err(SketchError::NotContained);
        }
        let mut out = self.clone();
        out.pos.sub(&part.pos);
        out.neg.sub(&part.neg);
        out.zero -= part.zero;
        out.n -= part.n;
        out.dropped -= part.dropped;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(sorted: &[f64], q: f64) -> f64 {
        sorted[(q * (sorted.len() - 1) as f64).floor() as usize]
    }

    #[test]
    fn relative_error_bound_holds() {
        let alpha = 0.01;
        let mut sk = DdSketch::new(alpha);
        let xs: Vec<f64> = (1..=100_000).map(|i| i as f64).collect();
        sk.insert_slice(&xs);
        for q in [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0] {
            let (est, tru) = (sk.quantile(q).unwrap(), exact(&xs, q));
            assert!(
                (est - tru).abs() / tru <= alpha + 1e-12,
                "q={q}: {est} vs {tru}"
            );
        }
    }

    #[test]
    fn handles_negative_zero_and_wide_range() {
        let mut sk = DdSketch::new(0.02);
        let mut xs = vec![];
        for i in 1..=5000 {
            xs.push(-(i as f64) * 1e-3);
            xs.push(i as f64 * 1e6);
        }
        xs.extend([0.0; 100]);
        sk.insert_slice(&xs);
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for q in [0.05, 0.3, 0.5, 0.55, 0.8, 0.97] {
            let (est, tru) = (sk.quantile(q).unwrap(), exact(&xs, q));
            if tru == 0.0 {
                assert_eq!(est, 0.0);
            } else {
                assert!(
                    (est - tru).abs() / tru.abs() <= 0.02 + 1e-12,
                    "q={q}: {est} vs {tru}"
                );
            }
        }
    }

    #[test]
    fn merge_is_exact_and_order_free() {
        let xs: Vec<f64> = (1..=50_000).map(|i| (i as f64).sqrt() * 3.7).collect();
        let mut whole = DdSketch::new(0.01);
        whole.insert_slice(&xs);
        let parts: Vec<DdSketch> = xs
            .chunks(777)
            .map(|c| {
                let mut s = DdSketch::new(0.01);
                s.insert_slice(c);
                s
            })
            .collect();
        let (mut fwd, mut rev) = (DdSketch::new(0.01), DdSketch::new(0.01));
        parts.iter().for_each(|p| fwd.merge(p).unwrap());
        parts.iter().rev().for_each(|p| rev.merge(p).unwrap());
        assert_eq!(fwd, whole);
        assert_eq!(rev, whole);
    }

    #[test]
    fn unmerge_restores_exactly() {
        let mut a = DdSketch::new(0.01);
        a.insert_slice(&(1..=1000).map(|i| i as f64).collect::<Vec<_>>());
        let mut b = DdSketch::new(0.01);
        b.insert_slice(&(500..=3000).map(|i| -(i as f64)).collect::<Vec<_>>());
        let mut t = a.clone();
        t.merge(&b).unwrap();
        assert_eq!(t.unmerge(&b).unwrap(), a);
        assert_eq!(a.unmerge(&t), Err(SketchError::NotContained));
        assert_eq!(
            a.unmerge(&DdSketch::new(0.05)),
            Err(SketchError::AlphaMismatch)
        );
    }

    #[test]
    fn non_finite_dropped_and_empty() {
        let mut s = DdSketch::new(0.01);
        assert!(s.quantile(0.5).is_none());
        s.insert(f64::NAN);
        s.insert(f64::INFINITY);
        s.insert(2.0);
        assert_eq!((s.count(), s.dropped()), (1, 2));
        assert!(s.quantile(f64::NAN).is_none());
    }
}
