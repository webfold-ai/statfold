//! Paired workload evaluation across several predefined endpoints. Each row
//! is one independent paired trial; repeated requests in the same trial are
//! not independent samples. Holm controls family-wise error without assuming
//! that CPU, operations, bytes and latency are independent.
use crate::{
    infer::{t_one_sample, TTest},
    Moments,
};

/// Evaluation of one endpoint; negative differences favor the candidate.
#[derive(Debug)]
pub struct Endpoint {
    /// Candidate minus baseline, in the original metric units.
    pub test: TTest,
    /// Holm-adjusted p-value across all endpoints.
    pub adjusted_p: f64,
}

/// Compare paired vectors, e.g. rows [CPU, R2 A, R2 B, DO rows, bytes, latency].
/// The null is zero mean paired change for each endpoint. Returns None for
/// inconsistent or non-finite observations, zero variance, or insufficient
/// trials, rather than silently excluding a metric. Does not establish cost
/// from operation counts unless the caller supplies measured billing rates.
pub fn paired_family(
    baseline: &[Vec<f64>],
    candidate: &[Vec<f64>],
    level: f64,
) -> Option<Vec<Endpoint>> {
    if baseline.len() != candidate.len() || baseline.len() < 2 || !(0.0..1.0).contains(&level) {
        return None;
    }
    let d = baseline.first()?.len();
    if d == 0 {
        return None;
    }
    let mut columns = vec![Moments::new(); d];
    for (b, c) in baseline.iter().zip(candidate) {
        if b.len() != d || c.len() != d {
            return None;
        }
        for ((&b, &c), m) in b.iter().zip(c).zip(&mut columns) {
            if !b.is_finite() || !c.is_finite() || !(c - b).is_finite() {
                return None;
            }
            m.push(c - b);
        }
    }
    let mut out = columns
        .iter()
        .map(|m| {
            t_one_sample(m, 0.0, level).map(|test| Endpoint {
                test,
                adjusted_p: 0.0,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let mut order: Vec<_> = (0..d).collect();
    order.sort_by(|&a, &b| out[a].test.p.total_cmp(&out[b].test.p));
    let mut previous: f64 = 0.0;
    for (rank, i) in order.into_iter().enumerate() {
        previous = previous.max((out[i].test.p * (d - rank) as f64).min(1.0));
        out[i].adjusted_p = previous;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_correlated_endpoints_and_null() {
        let a = vec![vec![100., 100., 100.]; 12];
        let b = (0..12)
            .map(|i| {
                vec![
                    50. + f64::from(i),
                    75. + f64::from(i),
                    100. + if i % 2 == 0 { -1. } else { 1. },
                ]
            })
            .collect::<Vec<_>>();
        let results = paired_family(&a, &b, 0.95).unwrap();
        assert!(results[0].adjusted_p < 0.01 && results[1].adjusted_p < 0.01);
        assert!(results[0].test.diff < 0.0 && results[1].test.diff < 0.0);
        assert!(results[2].adjusted_p > 0.9);
        assert!(paired_family(&a, &a, 0.95).is_none());
    }
}
