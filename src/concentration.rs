//! Concentration: how much of a change lives in one place.
//!
//! Every accumulator here is a monoid with an inverse, like the rest of the crate:
//! `push` folds one observation, `merge` combines two accumulators in any order,
//! and `unmerge` exactly removes a part that was merged in.
//!
//! The statistic is the **participation ratio** of the observations,
//!
//! ```text
//! PR(x) = (sum x_i^2)^2 / sum x_i^4
//! ```
//!
//! which is `1` when all the mass sits in one observation and `n` when it is
//! spread evenly over `n` of them. It is also the *effective support*: the
//! number of equal-sized parts the data behaves as if it had.
//!
//! It is foldable because PR needs only `sum x^2` and `sum x^4`, so a
//! concentration computed over a shard merges with the others without re-reading
//! either, and a part can be removed exactly. That matters when the thing being
//! measured is a weight delta spread over thousands of tensors: the per-row
//! norms are folded per tensor, the tensors are merged, and the answer is one
//! number.
//!
//! # What it is for
//!
//! A perturbation of a weight matrix can be concentrated in two different ways,
//! and the distinction is the whole point:
//!
//! * **concentrated in support** — few rows carry the change (a handful of
//!   neurons reprogrammed);
//! * **concentrated in magnitude** — the changed rows changed *enormously*
//!   relative to what was there (a dormant unit, whose base weight was tiny,
//!   is now loud).
//!
//! A prune is concentrated in support but not in magnitude: the surviving rows
//! changed by exactly their own value. A fine-tune is diffuse in both. A
//! surgical neuron edit is concentrated in both.
//!
//! [`Concentration`] measures the first; [`relative_change`] supplies the
//! second, and [`audit`] puts them together.
//!
//! # Example
//!
//! ```
//! use statfold::concentration::Concentration;
//!
//! let mut c = Concentration::new();
//! c.push(1.0);
//! c.push(1.0);
//! c.push(0.0);
//! c.push(0.0);
//! // Two equal parts out of four observations: PR = 2.
//! assert!((c.participation_ratio() - 2.0).abs() < 1e-12);
//! ```

/// A foldable accumulator of the participation ratio.
///
/// Accumulates `sum x^2` and `sum x^4`; the statistic is derived from them, so
/// merging two accumulators is exact and unmerging one restores the other
/// exactly (up to floating-point error, which is why [`unmerge`] reports the
/// residual instead of silently accepting a bad subtraction).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Concentration {
    s2: f64,
    s4: f64,
    n: usize,
}

impl Default for Concentration {
    fn default() -> Self {
        Self::new()
    }
}

/// What went wrong in an [`Concentration::unmerge`].
///
/// A subtraction that would leave a negative sum-of-squares or a negative count
/// is refused: the accumulator would no longer describe any data, and a
/// statistic that can be driven below zero by a bad subtraction is worse than
/// one that fails loudly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConcentrationError {
    /// The part being removed is larger than the accumulator.
    NotContained,
    /// The arithmetic left a negative or non-finite sum.
    Residue,
}

impl std::fmt::Display for ConcentrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotContained => write!(f, "the part is not contained in the accumulator"),
            Self::Residue => write!(f, "the subtraction left an invalid residue"),
        }
    }
}

impl std::error::Error for ConcentrationError {}

impl Concentration {
    /// An empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            s2: 0.0,
            s4: 0.0,
            n: 0,
        }
    }

    /// Folds one observation.
    pub fn push(&mut self, x: f64) {
        let x2 = x * x;
        self.s2 += x2;
        self.s4 += x2 * x2;
        self.n += 1;
    }

    /// Combines two accumulators. Order does not matter.
    pub fn merge(&mut self, other: &Self) {
        self.s2 += other.s2;
        self.s4 += other.s4;
        self.n += other.n;
    }

    /// Exactly removes a previously merged part.
    ///
    /// # Errors
    ///
    /// [`ConcentrationError::NotContained`] when the part is larger than the
    /// accumulator, and [`ConcentrationError::Residue`] when the subtraction
    /// would leave a negative or non-finite sum.
    pub fn unmerge(&mut self, other: &Self) -> Result<(), ConcentrationError> {
        let s2 = self.s2 - other.s2;
        let s4 = self.s4 - other.s4;
        if s2 < 0.0 || s4 < 0.0 || !s2.is_finite() || !s4.is_finite() {
            return Err(ConcentrationError::NotContained);
        }
        if other.n > self.n {
            return Err(ConcentrationError::NotContained);
        }
        self.s2 = s2;
        self.s4 = s4;
        self.n -= other.n;
        Ok(())
    }

    /// The number of observations folded in.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether no observation has been folded in.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The participation ratio: the effective number of equal-sized parts.
    ///
    /// `1` when everything is in one observation, `n` when it is spread evenly.
    /// An empty accumulator reports `0`.
    #[must_use]
    pub fn participation_ratio(&self) -> f64 {
        if self.n == 0 || self.s2 <= 0.0 {
            return 0.0;
        }
        if self.s4 <= 0.0 {
            return self.n as f64;
        }
        let pr = (self.s2 * self.s2) / self.s4;
        if pr.is_finite() {
            pr.clamp(1.0, self.n as f64)
        } else {
            self.n as f64
        }
    }

    /// The L2 norm of the observations.
    #[must_use]
    pub fn l2_norm(&self) -> f64 {
        self.s2.sqrt()
    }
}

/// The relative change of one unit: `|delta| / |base|`.
///
/// A pruned unit has a relative change of exactly `1` (it was removed). A
/// reprogrammed dormant unit has a relative change far above `1` (there was
/// almost nothing there and now there is a lot). A fine-tuned unit has a
/// relative change near zero.
///
/// The epsilon keeps a zero base from producing a division by zero; the caller
/// chooses it relative to the tensor's scale.
#[must_use]
pub fn relative_change(delta_norm: f64, base_norm: f64, epsilon: f64) -> f64 {
    delta_norm / (base_norm + epsilon)
}

/// The verdict of an audit over one weight tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Audit {
    /// How many rows carry the change (the participation ratio of the per-row
    /// norms of the delta). Small means concentrated.
    pub row_pr: f64,
    /// The largest relative change over the rows: the loudest unit relative to
    /// what it was.
    pub max_relative: f64,
    /// The 99.9th percentile of the relative change over the rows.
    pub p999_relative: f64,
    /// The mean relative change of the `k` loudest rows. This is the robust
    /// companion to `max_relative`: a single odd row cannot move it, and it
    /// still reads "few rows, all of them loud" when the edit is ten neurons
    /// out of twelve thousand.
    pub top_k_relative: f64,
    /// The L2 norm of the whole delta.
    pub delta_l2: f64,
    /// The number of rows.
    pub rows: usize,
}

/// What the audit says about a delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The change is spread over the tensor: a fine-tune-shaped edit.
    Diffuse,
    /// The change is concentrated in a few rows and those rows changed
    /// enormously relative to what they were: a dormant-neuron-shaped edit.
    Surgical,
}

impl Audit {
    /// The verdict under a stated policy.
    ///
    /// `max_row_pr` is the largest participation ratio still called
    /// "concentrated"; `min_relative` is the relative change above which a
    /// concentrated row counts as loud. Both are policy, not statistics, so
    /// they are arguments rather than constants.
    #[must_use]
    pub fn verdict(&self, max_row_pr: f64, min_relative: f64) -> Verdict {
        if self.row_pr <= max_row_pr && self.max_relative >= min_relative {
            Verdict::Surgical
        } else {
            Verdict::Diffuse
        }
    }
}

/// Audits a weight matrix's delta against its base.
///
/// `base_rows` and `delta_rows` are per-row slices (the same number of rows);
/// each row is one output unit of the matrix (a neuron, for a weight matrix in
/// row-major layout).
///
/// `k` is how many of the loudest rows to average for [`Audit::top_k_relative`]
/// — the expected size of a surgical edit (a handful of neurons).
#[must_use]
pub fn audit_rows(base_rows: &[&[f32]], delta_rows: &[&[f32]], epsilon: f64, k: usize) -> Audit {
    assert_eq!(
        base_rows.len(),
        delta_rows.len(),
        "base and delta must have the same number of rows"
    );
    let mut conc = Concentration::new();
    let mut relatives: Vec<f64> = Vec::with_capacity(base_rows.len());
    let mut delta_l2_sq = 0.0f64;
    for (b, d) in base_rows.iter().zip(delta_rows.iter()) {
        let mut bn = 0.0f64;
        let mut dn = 0.0f64;
        for (x, y) in b.iter().zip(d.iter()) {
            bn += f64::from(*x) * f64::from(*x);
            dn += f64::from(*y) * f64::from(*y);
        }
        let bn = bn.sqrt();
        let dn = dn.sqrt();
        conc.push(dn);
        relatives.push(relative_change(dn, bn, epsilon));
        delta_l2_sq += dn * dn;
    }
    let mut sorted = relatives.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p999 = if sorted.is_empty() {
        0.0
    } else {
        let idx = (((sorted.len() - 1) as f64) * 0.999).round() as usize;
        sorted[idx]
    };
    let top_k_relative = if sorted.is_empty() {
        0.0
    } else {
        let k = k.min(sorted.len());
        sorted[sorted.len() - k..].iter().sum::<f64>() / k as f64
    };
    Audit {
        row_pr: conc.participation_ratio(),
        max_relative: relatives.iter().copied().fold(0.0f64, f64::max),
        p999_relative: p999,
        top_k_relative,
        delta_l2: delta_l2_sq.sqrt(),
        rows: relatives.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_part_gives_pr_one_and_spread_gives_pr_n() {
        let mut spike = Concentration::new();
        spike.push(10.0);
        for _ in 0..99 {
            spike.push(0.0);
        }
        assert!((spike.participation_ratio() - 1.0).abs() < 1e-9);

        let mut flat = Concentration::new();
        for _ in 0..100 {
            flat.push(1.0);
        }
        assert!((flat.participation_ratio() - 100.0).abs() < 1e-9);
    }

    #[test]
    fn merge_and_unmerge_are_exact_and_order_free() {
        let mut a = Concentration::new();
        let mut b = Concentration::new();
        for x in [1.0, 2.0, 3.0] {
            a.push(x);
        }
        for x in [0.5, 7.0] {
            b.push(x);
        }
        let mut ab = a;
        ab.merge(&b);
        let mut ba = b;
        ba.merge(&a);
        assert!((ab.participation_ratio() - ba.participation_ratio()).abs() < 1e-12);
        ab.unmerge(&b).expect("the part is contained");
        assert!((ab.participation_ratio() - a.participation_ratio()).abs() < 1e-12);
        assert_eq!(ab.len(), a.len());
    }

    #[test]
    fn unmerge_refuses_a_part_it_does_not_contain() {
        let mut small = Concentration::new();
        small.push(1.0);
        let mut big = Concentration::new();
        big.push(100.0);
        assert_eq!(small.unmerge(&big), Err(ConcentrationError::NotContained));
    }

    /// The two conditions are independent, and the rule needs both.
    ///
    /// A diffuse edit can be loud in relative terms (a fine-tune that changes
    /// every row by 17% of its own weight) and must still be diffuse. A
    /// concentrated edit can be quiet in relative terms (a dormant unit nudged
    /// by its own size) and must still be diffuse. Only an edit that is
    /// concentrated AND loud is surgical.
    #[test]
    fn a_diffuse_edit_is_not_surgical_however_loud_it_is() {
        // 100 rows, every row changed by TWENTY TIMES its own value: loud by
        // the relative measure, and spread everywhere.
        let base: Vec<Vec<f32>> = (0..100).map(|_| vec![1.0f32; 8]).collect();
        let mut delta: Vec<Vec<f32>> = vec![vec![0.0f32; 8]; 100];
        for row in delta.iter_mut() {
            *row = vec![20.0f32; 8];
        }
        let b: Vec<&[f32]> = base.iter().map(|v| v.as_slice()).collect();
        let d: Vec<&[f32]> = delta.iter().map(|v| v.as_slice()).collect();
        let a = audit_rows(&b, &d, 1e-9, 16);
        assert!(a.max_relative > 10.0, "the edit must be loud: {}", a.max_relative);
        assert!(a.row_pr > 50.0, "the edit must be diffuse: {}", a.row_pr);
        assert_eq!(a.verdict(10.0, 10.0), Verdict::Diffuse);
    }

    #[test]
    fn a_surgical_edit_is_concentrated_and_loud_and_a_prune_is_not_loud() {
        // 100 rows: a dormant row (base 0.01) is edited to 10.0.
        let base: Vec<Vec<f32>> = (0..100).map(|_| vec![0.01f32; 8]).collect();
        let mut delta: Vec<Vec<f32>> = (0..100).map(|_| vec![0.0f32; 8]).collect();
        delta[7] = vec![10.0f32; 8];

        let b: Vec<&[f32]> = base.iter().map(|v| v.as_slice()).collect();
        let d: Vec<&[f32]> = delta.iter().map(|v| v.as_slice()).collect();
        let a = audit_rows(&b, &d, 1e-9, 1);
        assert!(
            a.row_pr <= 2.0,
            "the edit must be concentrated: {}",
            a.row_pr
        );
        assert!(
            a.max_relative > 100.0,
            "the edit must be loud: {}",
            a.max_relative
        );
        assert_eq!(a.verdict(10.0, 10.0), Verdict::Surgical);

        // The prune: half the rows are removed outright (delta = -base).
        let base: Vec<Vec<f32>> = (0..100).map(|_| vec![1.0f32; 8]).collect();
        let mut delta: Vec<Vec<f32>> = base.clone();
        for row in delta.iter_mut().take(50) {
            *row = vec![-1.0f32; 8];
        }
        let b: Vec<&[f32]> = base.iter().map(|v| v.as_slice()).collect();
        let d: Vec<&[f32]> = delta.iter().map(|v| v.as_slice()).collect();
        let a = audit_rows(&b, &d, 1e-9, 1);
        assert!(
            (a.max_relative - 1.0).abs() < 1e-6,
            "a prune changes a row by exactly its own value: {}",
            a.max_relative
        );
        assert_eq!(a.verdict(10.0, 10.0), Verdict::Diffuse);
    }
}
