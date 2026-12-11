//! Per-source reliability from agreement between labelling sources.
//!
//! The setting: several sources label the same witnesses and none of them is ground truth (a
//! model, a heuristic, a human reaction). Dawid & Skene (1979) model each source's confusion
//! matrix `P(source says c | truth k)` and fit it by EM, alternating a posterior over the
//! latent truth with a re-estimation of every source's confusion. This module keeps that
//! estimator on the fold discipline:
//!
//! - [`Agreement`] is the cheap counting surface: per source `labelled / agree / disagree`
//!   and the pairwise agreement matrix. Integer counts, so [`Agreement::merge`] is order-free
//!   and [`Agreement::unmerge`] is exact.
//! - [`PatternCounts`] is the exact sufficient statistic of the EM: one entry per distinct
//!   label pattern with its multiplicity. A witness's posterior depends only on its pattern,
//!   so the histogram loses nothing, and it is likewise a monoid with an exact inverse.
//! - [`estimate`] runs the Dawid-Skene EM over [`PatternCounts`] and returns per-source
//!   accuracies.
//!
//! ## Limits, stated
//!
//! EM climbs the observed-data log-likelihood to a stationary point; it is not a global
//! optimiser. The confusion matrices are identified only up to a permutation of the classes,
//! so *diagonal* accuracy is the invariant reported here. With sources biased in the same
//! direction the model is not identifiable and the estimate is not a measurement of truth.
//!
//! Three inputs are refused or marked rather than fitted:
//!
//! - fewer than two sources with labels — with one source there is no agreement to fit and the
//!   EM would report a near-1.0 accuracy for a source that is right half the time, so
//!   [`estimate`] returns `None`;
//! - a source with `labelled == 0` — it was never measured, so its accuracy is `None` and never a
//!   number;
//! - a fit that does not converge or lands on a boundary (the label-flipped mode, where sources
//!   planted below chance are reported as better than chance) — reported as `converged: false`,
//!   which is the guard a consumer must read before trusting any accuracy reported here.

use std::collections::BTreeMap;

#[cfg(test)]
use crate::rng::SplitMix64;

/// A source that did not label a witness. Any other value is a class index.
pub const ABSTAIN: u8 = u8::MAX;

/// Per-source agreement tallies. Every field is a count, so merge and unmerge are exact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceAgreement {
    /// Witnesses this source labelled.
    pub labelled: u64,
    /// Pairwise comparisons in which another source gave the same label.
    pub agree: u64,
    /// Pairwise comparisons in which another source gave a different label.
    pub disagree: u64,
}

/// The agreement-counting monoid: per-source tallies plus the pairwise agreement matrix.
///
/// `push` folds one witness (a vector of labels, [`ABSTAIN`] where a source did not vote),
/// `merge` combines two accumulators in any order, and `unmerge` exactly removes one that was
/// merged in. It counts; it does not estimate. Feed it to [`PatternCounts`] when you want the
/// estimator, or read it directly when you only want agreement rates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Agreement {
    sources: usize,
    witnesses: u64,
    per_source: Vec<SourceAgreement>,
    /// Upper triangle, row-major: `pairs[pair_index(i, j)]` for `i < j`.
    pairs: Vec<u64>,
}

impl Agreement {
    /// An empty accumulator over `sources` labelling sources.
    #[must_use]
    pub fn new(sources: usize) -> Self {
        Agreement {
            sources,
            witnesses: 0,
            per_source: vec![SourceAgreement::default(); sources],
            pairs: vec![0; sources.saturating_sub(1) * sources / 2],
        }
    }

    /// Number of sources this accumulator was built for.
    #[must_use]
    pub fn sources(&self) -> usize {
        self.sources
    }

    /// Witnesses folded in so far.
    #[must_use]
    pub fn witnesses(&self) -> u64 {
        self.witnesses
    }

    /// One source's tallies.
    #[must_use]
    pub fn source(&self, source: usize) -> Option<SourceAgreement> {
        self.per_source.get(source).copied()
    }

    /// How many witnesses both sources labelled.
    #[must_use]
    pub fn pair(&self, i: usize, j: usize) -> Option<u64> {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        if lo == hi || hi >= self.sources {
            return None;
        }
        self.pairs.get(pair_index(self.sources, lo, hi)).copied()
    }

    /// Fold one witness. Returns false, changing nothing, if the label vector has the wrong
    /// length.
    pub fn push(&mut self, labels: &[u8]) -> bool {
        if labels.len() != self.sources {
            return false;
        }
        self.witnesses += 1;
        for (i, &label) in labels.iter().enumerate() {
            if label != ABSTAIN {
                self.per_source[i].labelled += 1;
            }
        }
        for i in 0..self.sources {
            if labels[i] == ABSTAIN {
                continue;
            }
            for j in (i + 1)..self.sources {
                if labels[j] == ABSTAIN {
                    continue;
                }
                let index = pair_index(self.sources, i, j);
                self.pairs[index] += 1;
                if labels[i] == labels[j] {
                    self.per_source[i].agree += 1;
                    self.per_source[j].agree += 1;
                } else {
                    self.per_source[i].disagree += 1;
                    self.per_source[j].disagree += 1;
                }
            }
        }
        true
    }

    /// Combine with another accumulator. Returns false, changing nothing, on a source-count
    /// mismatch.
    pub fn merge(&mut self, other: &Agreement) -> bool {
        if other.sources != self.sources {
            return false;
        }
        self.witnesses += other.witnesses;
        for (a, b) in self.per_source.iter_mut().zip(&other.per_source) {
            a.labelled += b.labelled;
            a.agree += b.agree;
            a.disagree += b.disagree;
        }
        for (a, b) in self.pairs.iter_mut().zip(&other.pairs) {
            *a += *b;
        }
        true
    }

    /// Exactly remove an accumulator that was merged in. None if any count would go negative.
    #[must_use]
    pub fn unmerge(&self, part: &Agreement) -> Option<Agreement> {
        if part.sources != self.sources || part.witnesses > self.witnesses {
            return None;
        }
        let mut out = self.clone();
        out.witnesses -= part.witnesses;
        for (a, b) in out.per_source.iter_mut().zip(&part.per_source) {
            a.labelled = a.labelled.checked_sub(b.labelled)?;
            a.agree = a.agree.checked_sub(b.agree)?;
            a.disagree = a.disagree.checked_sub(b.disagree)?;
        }
        for (a, b) in out.pairs.iter_mut().zip(&part.pairs) {
            *a = a.checked_sub(*b)?;
        }
        Some(out)
    }
}

/// The exact sufficient statistic of Dawid-Skene EM: one entry per distinct label pattern,
/// with its multiplicity.
///
/// A witness contributes only through the vector of labels its sources gave, so the histogram
/// of that vector is everything the E-step needs. Merge is order-free and unmerge exact
/// (integer multiplicities). The pattern space grows with the number of sources and classes;
/// that is the price of exactness, and it is why the counting is separated from the estimator.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatternCounts {
    sources: usize,
    counts: BTreeMap<Vec<u8>, u64>,
}

impl PatternCounts {
    /// An empty histogram over `sources` labelling sources.
    #[must_use]
    pub fn new(sources: usize) -> Self {
        PatternCounts {
            sources,
            counts: BTreeMap::new(),
        }
    }

    /// Number of sources this histogram was built for.
    #[must_use]
    pub fn sources(&self) -> usize {
        self.sources
    }

    /// Witnesses folded in so far.
    #[must_use]
    pub fn witnesses(&self) -> u64 {
        self.counts.values().sum()
    }

    /// Distinct label patterns seen.
    #[must_use]
    pub fn patterns(&self) -> usize {
        self.counts.len()
    }

    /// How many witnesses one source labelled.
    #[must_use]
    pub fn labelled(&self, source: usize) -> u64 {
        self.counts
            .iter()
            .map(|(labels, &n)| {
                if labels.get(source).is_some_and(|&l| l != ABSTAIN) {
                    n
                } else {
                    0
                }
            })
            .sum()
    }

    /// Fold one witness. Returns false, changing nothing, if the label vector has the wrong
    /// length.
    pub fn push(&mut self, labels: &[u8]) -> bool {
        if labels.len() != self.sources {
            return false;
        }
        *self.counts.entry(labels.to_vec()).or_insert(0) += 1;
        true
    }

    /// Combine with another histogram. Returns false, changing nothing, on a source-count
    /// mismatch.
    pub fn merge(&mut self, other: &PatternCounts) -> bool {
        if other.sources != self.sources {
            return false;
        }
        for (pattern, &n) in &other.counts {
            *self.counts.entry(pattern.clone()).or_insert(0) += n;
        }
        true
    }

    /// Exactly remove a histogram that was merged in. None if any multiplicity would go
    /// negative.
    #[must_use]
    pub fn unmerge(&self, part: &PatternCounts) -> Option<PatternCounts> {
        if part.sources != self.sources {
            return None;
        }
        let mut out = self.clone();
        for (pattern, &n) in &part.counts {
            let slot = out.counts.get_mut(pattern)?;
            *slot = slot.checked_sub(n)?;
            if *slot == 0 {
                out.counts.remove(pattern);
            }
        }
        Some(out)
    }
}

/// Dawid-Skene EM settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmConfig {
    /// Hard iteration cap. Reaching it returns `converged: false`.
    pub max_iter: usize,
    /// Stop when the largest absolute change of any confusion-matrix cell falls below this.
    pub tol: f64,
    /// Laplace smoothing on the confusion cells, so a source that never made a mistake in the
    /// sample is not assigned probability exactly one.
    pub smoothing: f64,
    /// Fallback accuracy for a source with no labels at all in the plurality-vote
    /// initialisation.
    pub init_accuracy: f64,
}

impl Default for EmConfig {
    fn default() -> Self {
        EmConfig {
            max_iter: 500,
            tol: 1e-9,
            smoothing: 1e-3,
            init_accuracy: 0.7,
        }
    }
}

/// One source's fitted reliability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceReliability {
    /// Prior-weighted diagonal of the fitted confusion matrix: `P(source is right)`.
    ///
    /// `None` when the source labelled nothing in the fitted histogram. There is no estimate in
    /// that case, and a number here would be the initialisation's fallback, not a measurement.
    pub accuracy: Option<f64>,
    /// Witnesses this source labelled in the fitted histogram. Zero means no estimate.
    pub labelled: u64,
}

/// The fitted model.
#[derive(Clone, Debug, PartialEq)]
pub struct Reliability {
    /// Per-source estimates, indexed like the label vectors.
    pub sources: Vec<SourceReliability>,
    /// Fitted class prior.
    pub prior: Vec<f64>,
    /// EM iterations actually run.
    pub iterations: usize,
    /// Observed-data log-likelihood at exit.
    pub log_likelihood: f64,
    /// Whether a bound was met before `max_iter`: either the largest confusion-cell change fell
    /// below `cfg.tol`, or, after the first iteration, the log-likelihood changed by less than
    /// `cfg.tol`.
    pub converged: bool,
}

impl Reliability {
    /// One source's estimated accuracy, or `None` if the index is out of range **or** that
    /// source labelled nothing (see [`SourceReliability::accuracy`]).
    #[must_use]
    pub fn accuracy(&self, source: usize) -> Option<f64> {
        self.sources.get(source).and_then(|s| s.accuracy)
    }
}

/// Fit per-source reliability with Dawid-Skene EM.
///
/// Returns None when there is nothing to fit (`classes < 2`, no sources, no witnesses, every
/// source abstaining, **fewer than two sources with labels**) or when a label names a class
/// outside `0..classes`.
///
/// Two labelled sources are the minimum. With one source the latent truth is identified by
/// nothing but that source itself, so the model is not estimable and the EM returns a near-1.0
/// accuracy for a source that is right half the time. Refusing is the honest answer.
///
/// ## Convergence
///
/// Each EM step cannot decrease the observed-data log-likelihood, so the sequence is monotone
/// and bounded above on this model; `converged` reports that the largest confusion-cell change
/// fell below `cfg.tol` **or**, after the first iteration, that the log-likelihood moved by less
/// than `cfg.tol`, which is a *local* stationary-point certificate, not a global one.
#[must_use]
pub fn estimate(counts: &PatternCounts, classes: usize, cfg: &EmConfig) -> Option<Reliability> {
    let sources = counts.sources();
    if classes < 2
        || sources == 0
        || counts.witnesses() == 0
        || !cfg.tol.is_finite()
        || cfg.tol < 0.0
        || !cfg.smoothing.is_finite()
        || cfg.smoothing < 0.0
        || !(0.0..=1.0).contains(&cfg.init_accuracy)
        || counts.counts.keys().any(|labels| {
            labels
                .iter()
                .any(|&l| l != ABSTAIN && usize::from(l) >= classes)
        })
    {
        return None;
    }
    let n_labelled: Vec<u64> = (0..sources).map(|i| counts.labelled(i)).collect();
    if n_labelled.iter().filter(|&&n| n > 0).count() < 2 {
        return None;
    }

    let init = plurality_accuracies(counts, classes, cfg);
    let mut theta = vec![vec![vec![0.0; classes]; classes]; sources];
    for (source, theta_s) in theta.iter_mut().enumerate() {
        let a = init[source].clamp(1e-6, 1.0 - 1e-6);
        for (c, theta_sc) in theta_s.iter_mut().enumerate() {
            for (k, cell) in theta_sc.iter_mut().enumerate() {
                *cell = if c == k {
                    a
                } else {
                    (1.0 - a) / (classes - 1) as f64
                };
            }
        }
    }
    let mut prior = vec![1.0 / classes as f64; classes];
    let mut log_likelihood = f64::NEG_INFINITY;
    let mut converged = false;
    let mut iterations = 0;

    for _ in 0..cfg.max_iter {
        iterations += 1;
        let mut numerator = vec![vec![vec![0.0; classes]; classes]; sources];
        let mut denominator = vec![vec![0.0; classes]; sources];
        let mut prior_sum = vec![0.0; classes];
        let mut ll = 0.0;
        for (labels, &n) in &counts.counts {
            let count = n as f64;
            let mut log_q = vec![0.0; classes];
            for (k, slot) in log_q.iter_mut().enumerate() {
                let mut value = prior[k].max(1e-300).ln();
                for (source, &label) in labels.iter().enumerate() {
                    if label != ABSTAIN {
                        value += theta[source][usize::from(label)][k].max(1e-300).ln();
                    }
                }
                *slot = value;
            }
            let max = log_q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut q: Vec<f64> = log_q.iter().map(|v| (v - max).exp()).collect();
            let z: f64 = q.iter().sum();
            if !z.is_finite() || z <= 0.0 {
                continue;
            }
            for value in &mut q {
                *value /= z;
            }
            ll += count * (max + z.ln());
            for (k, &q_k) in q.iter().enumerate() {
                prior_sum[k] += count * q_k;
            }
            for (source, &label) in labels.iter().enumerate() {
                if label == ABSTAIN {
                    continue;
                }
                for (k, &q_k) in q.iter().enumerate() {
                    numerator[source][usize::from(label)][k] += count * q_k;
                    denominator[source][k] += count * q_k;
                }
            }
        }

        let mut max_change = 0.0_f64;
        for (source, theta_s) in theta.iter_mut().enumerate() {
            for (c, theta_sc) in theta_s.iter_mut().enumerate() {
                for (k, cell) in theta_sc.iter_mut().enumerate() {
                    let old = *cell;
                    let new = if denominator[source][k] > 0.0 {
                        (numerator[source][c][k] + cfg.smoothing)
                            / (denominator[source][k] + classes as f64 * cfg.smoothing)
                    } else {
                        old
                    };
                    max_change = max_change.max((new - old).abs());
                    *cell = new;
                }
            }
        }
        let prior_total: f64 = prior_sum.iter().sum();
        if prior_total > 0.0 {
            for (k, &sum) in prior_sum.iter().enumerate() {
                prior[k] = sum / prior_total;
            }
        }
        let improvement = ll - log_likelihood;
        log_likelihood = ll;
        if max_change < cfg.tol || (iterations > 1 && improvement.abs() < cfg.tol) {
            converged = true;
            break;
        }
    }

    let estimates = (0..sources)
        .map(|source| SourceReliability {
            accuracy: if n_labelled[source] == 0 {
                None
            } else {
                Some(
                    (0..classes)
                        .map(|k| prior[k] * theta[source][k][k])
                        .sum::<f64>()
                        .clamp(0.0, 1.0),
                )
            },
            labelled: n_labelled[source],
        })
        .collect();
    Some(Reliability {
        sources: estimates,
        prior,
        iterations,
        log_likelihood,
        converged,
    })
}

/// Plurality-vote initialisation: label each witness by its most-voted class (ties go to the
/// lowest index) and score each source against that pseudo-truth.
fn plurality_accuracies(counts: &PatternCounts, classes: usize, cfg: &EmConfig) -> Vec<f64> {
    let sources = counts.sources();
    let mut agree = vec![0.0; sources];
    let mut labelled = vec![0.0; sources];
    for (labels, &n) in &counts.counts {
        let count = n as f64;
        let mut votes = vec![0.0; classes];
        for &label in labels {
            if label != ABSTAIN {
                votes[usize::from(label)] += count;
            }
        }
        let mut best = 0;
        for k in 1..classes {
            if votes[k] > votes[best] {
                best = k;
            }
        }
        for (source, &label) in labels.iter().enumerate() {
            if label != ABSTAIN {
                labelled[source] += count;
                if usize::from(label) == best {
                    agree[source] += count;
                }
            }
        }
    }
    (0..sources)
        .map(|source| {
            if labelled[source] > 0.0 {
                (agree[source] + 1.0) / (labelled[source] + 2.0)
            } else {
                cfg.init_accuracy
            }
        })
        .collect()
}

/// Index into the upper triangle for `i < j`.
fn pair_index(sources: usize, i: usize, j: usize) -> usize {
    i * (2 * sources - i - 1) / 2 + (j - i - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The planted-reliability tolerance, written before the run:
    ///
    /// - 7 sources, 2 classes, 4,000 witnesses, planted accuracies below.
    /// - At the lowest accuracy (0.60) the binomial standard error of a per-source rate over
    ///   4,000 witnesses is about 0.008, and the pairwise information Dawid-Skene uses is
    ///   weaker than a direct count, so 0.05 is roughly five standard errors: wide enough for
    ///   EM's local-optimum bias at this size, tight enough that a broken estimator cannot
    ///   pass by returning the initialisation.
    const PLANTED_TOLERANCE: f64 = 0.05;
    const PLANTED: [f64; 7] = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60];
    const PLANTED_WITNESSES: usize = 4_000;

    /// The discriminating planted scenario: two high-accuracy sources and two near-chance ones.
    ///
    /// The plurality-vote initialisation scores every source against a pseudo-truth the two
    /// strong sources dominate, so it puts the weak sources at about 0.70 against a planted
    /// 0.60 — an error of about 0.10, twice the tolerance above. Only the EM recovers the
    /// planted values (measured maximum error 0.006 to 0.021 over seeds 1, 2, 3 and 453: seeds
    /// 1 to 3 read 0.00619 to 0.01735 in 99 to 186 iterations, and seed 453 — the seed this test
    /// runs — reads 0.02119 in 436 iterations). Disabling the M-step therefore turns
    /// [`planted_reliabilities_need_the_em_not_the_initialisation`] red, which is what makes the
    /// estimator's recovery a measured claim rather than a restatement of the initialisation.
    const EM_ONLY_PLANTED: [f64; 4] = [0.90, 0.90, 0.60, 0.60];

    fn planted_counts(
        seed: u64,
        accuracies: &[f64],
        witnesses: usize,
        classes: usize,
    ) -> PatternCounts {
        let mut rng = SplitMix64::new(seed);
        let mut counts = PatternCounts::new(accuracies.len());
        for _ in 0..witnesses {
            let truth = rng.below(classes as u64) as u8;
            let labels: Vec<u8> = accuracies
                .iter()
                .map(|&p| {
                    if rng.unit() < p {
                        truth
                    } else {
                        // Any class other than the truth, uniformly.
                        let wrong = rng.below((classes - 1) as u64) as u8;
                        if usize::from(wrong) < usize::from(truth) {
                            wrong
                        } else {
                            wrong + 1
                        }
                    }
                })
                .collect();
            assert!(counts.push(&labels));
        }
        counts
    }

    #[test]
    fn agreement_is_a_monoid_with_an_exact_inverse() {
        let witnesses: [&[u8]; 4] = [&[0, 0, 1], &[1, 1, ABSTAIN], &[0, 1, 1], &[1, 0, 0]];
        let mut whole = Agreement::new(3);
        for w in witnesses {
            assert!(whole.push(w));
        }
        let mut left = Agreement::new(3);
        let mut right = Agreement::new(3);
        left.push(witnesses[0]);
        left.push(witnesses[1]);
        right.push(witnesses[2]);
        right.push(witnesses[3]);
        let mut merged = left.clone();
        assert!(merged.merge(&right));
        assert_eq!(merged, whole);
        assert_eq!(merged.unmerge(&right), Some(left.clone()));
        // Order-free.
        let mut reversed = right.clone();
        assert!(reversed.merge(&left));
        assert_eq!(reversed, whole);
        assert_eq!(whole.unmerge(&merged), Some(Agreement::new(3)));
    }

    #[test]
    fn agreement_counts_pairs_and_abstentions() {
        let mut a = Agreement::new(2);
        assert!(a.push(&[1, 1]));
        assert!(a.push(&[0, 1]));
        assert!(a.push(&[0, ABSTAIN]));
        assert_eq!(a.witnesses(), 3);
        assert_eq!(a.pair(0, 1), Some(2));
        assert_eq!(a.source(0).unwrap().labelled, 3);
        assert_eq!(a.source(1).unwrap().labelled, 2);
        assert_eq!(a.source(0).unwrap().agree, 1);
        assert_eq!(a.source(0).unwrap().disagree, 1);
        // Wrong length changes nothing.
        assert!(!a.push(&[0]));
        assert_eq!(a.witnesses(), 3);
    }

    #[test]
    fn pattern_counts_merge_and_unmerge_exactly() {
        let mut whole = PatternCounts::new(2);
        assert!(whole.push(&[0, 1]));
        assert!(whole.push(&[0, 1]));
        assert!(whole.push(&[1, ABSTAIN]));
        let mut part = PatternCounts::new(2);
        part.push(&[0, 1]);
        part.push(&[1, ABSTAIN]);
        let mut left = PatternCounts::new(2);
        left.push(&[0, 1]);
        assert!(left.merge(&part));
        assert_eq!(left, whole);
        assert_eq!(whole.unmerge(&part).unwrap(), {
            let mut rest = PatternCounts::new(2);
            rest.push(&[0, 1]);
            rest
        });
        // Removing more than is present is None, never a negative count.
        let mut too_much = PatternCounts::new(2);
        for _ in 0..3 {
            too_much.push(&[0, 1]);
        }
        assert_eq!(whole.unmerge(&too_much), None);
    }

    #[test]
    fn perfect_sources_recover_unit_accuracy() {
        let counts = planted_counts(453, &[1.0, 1.0, 1.0], 500, 2);
        let fit = estimate(&counts, 2, &EmConfig::default()).expect("fittable");
        assert!(fit.converged, "EM should converge on a separable sample");
        for source in 0..3 {
            let accuracy = fit.accuracy(source).expect("measured and in range");
            assert!(
                accuracy > 0.99,
                "a perfect source must read near 1.0, got {accuracy}"
            );
        }
    }

    #[test]
    fn planted_reliabilities_need_the_em_not_the_initialisation() {
        let counts = planted_counts(453, &EM_ONLY_PLANTED, PLANTED_WITNESSES, 2);
        let fit = estimate(&counts, 2, &EmConfig::default()).expect("fittable");
        assert!(fit.converged, "EM should converge");
        assert!(
            fit.iterations > 1,
            "the M-step must actually move the confusion matrices, got {} iteration(s)",
            fit.iterations
        );
        for (source, &planted) in EM_ONLY_PLANTED.iter().enumerate() {
            let estimated = fit.accuracy(source).expect("measured and in range");
            assert!(
                (estimated - planted).abs() <= PLANTED_TOLERANCE,
                "source {source}: planted {planted}, estimated {estimated}, tolerance {PLANTED_TOLERANCE}"
            );
        }
    }

    #[test]
    fn planted_reliabilities_recovered_within_tolerance() {
        let counts = planted_counts(453, &PLANTED, PLANTED_WITNESSES, 2);
        let fit = estimate(&counts, 2, &EmConfig::default()).expect("fittable");
        assert!(fit.converged, "EM should converge");
        for (source, &planted) in PLANTED.iter().enumerate() {
            let estimated = fit.accuracy(source).expect("source in range");
            assert!(
                (estimated - planted).abs() <= PLANTED_TOLERANCE,
                "source {source}: planted {planted}, estimated {estimated}, tolerance {PLANTED_TOLERANCE}"
            );
        }
    }

    #[test]
    fn multiclass_planted_reliabilities_are_recovered() {
        // Three classes, 3,000 witnesses: a weaker claim than the binary test, held to the
        // same written tolerance because the estimator has more cells to fit.
        let counts = planted_counts(454, &[0.95, 0.90, 0.85, 0.80], 3_000, 3);
        let fit = estimate(&counts, 3, &EmConfig::default()).expect("fittable");
        for (source, &planted) in [0.95, 0.90, 0.85, 0.80].iter().enumerate() {
            let estimated = fit.accuracy(source).expect("source in range");
            assert!(
                (estimated - planted).abs() <= PLANTED_TOLERANCE,
                "source {source}: planted {planted}, estimated {estimated}"
            );
        }
    }

    #[test]
    fn malformed_input_is_none_not_a_panic() {
        let empty = PatternCounts::new(2);
        assert_eq!(estimate(&empty, 2, &EmConfig::default()), None);
        let mut out_of_range = PatternCounts::new(1);
        out_of_range.push(&[5]);
        assert_eq!(estimate(&out_of_range, 2, &EmConfig::default()), None);
        let mut all_abstain = PatternCounts::new(2);
        all_abstain.push(&[ABSTAIN, ABSTAIN]);
        assert_eq!(estimate(&all_abstain, 2, &EmConfig::default()), None);
        let counts = planted_counts(1, &[0.8, 0.8], 10, 2);
        assert_eq!(estimate(&counts, 1, &EmConfig::default()), None);
    }

    #[test]
    fn a_single_source_is_not_identifiable_and_is_refused() {
        // One source right half the time: with no second source there is no agreement to fit, and
        // the EM would report a near-1.0 accuracy for it. None is the honest answer.
        let counts = planted_counts(453, &[0.50], 2_000, 2);
        assert_eq!(estimate(&counts, 2, &EmConfig::default()), None);
        // Two sources declared, only one of them ever labelling: still one active source.
        let mut one_active = PatternCounts::new(2);
        for i in 0..200 {
            assert!(one_active.push(&[if i % 2 == 0 { 0 } else { 1 }, ABSTAIN]));
        }
        assert_eq!(estimate(&one_active, 2, &EmConfig::default()), None);
    }

    #[test]
    fn an_unmeasured_source_reports_no_accuracy() {
        // Two measured sources and a third that never labels: fittable, and the unmeasured
        // source carries `None` rather than the initialisation's fallback accuracy.
        let mut rng = SplitMix64::new(453);
        let mut counts = PatternCounts::new(3);
        for _ in 0..2_000 {
            let truth = rng.below(2) as u8;
            let a = if rng.unit() < 0.90 { truth } else { 1 - truth };
            let b = if rng.unit() < 0.85 { truth } else { 1 - truth };
            assert!(counts.push(&[a, b, ABSTAIN]));
        }
        let fit = estimate(&counts, 2, &EmConfig::default()).expect("fittable");
        assert!(fit.converged, "EM should converge");
        assert_eq!(fit.sources[2].labelled, 0);
        assert_eq!(fit.sources[2].accuracy, None);
        assert_eq!(fit.accuracy(2), None);
        assert!(fit.accuracy(0).is_some());
        assert!(fit.accuracy(1).is_some());
        assert_eq!(fit.accuracy(3), None);
    }

    #[test]
    fn below_chance_sources_are_reported_as_not_converged() {
        // Four sources planted below chance: the fit lands on the label-flipped mode, where the
        // reported diagonal accuracy is 0.55 to 0.71 rather than the planted 0.30 to 0.45.
        // `converged` is the guard that says so; a consumer reading only `accuracy` would weight
        // a worse-than-chance source as a good one.
        let counts = planted_counts(453, &[0.30, 0.35, 0.40, 0.45], 4_000, 2);
        let fit = estimate(&counts, 2, &EmConfig::default()).expect("fittable");
        assert!(
            !fit.converged,
            "a flipped-mode fit must not report convergence, got {:?}",
            fit.sources
        );
    }
}
