//! # statfold
//! > `webfold-ai/statfold` — fold-native statistics in Rust. Zero dependencies, every accumulator
//! > exact, every merge order-free.
//!
//! Fold-native statistics. Every accumulator is a monoid with an inverse:
//! `push` (fold one observation), `merge` (combine two accumulators in any
//! order) and `unmerge` (exactly remove a previously merged part).
//!
//! That one shape gives streaming, shard/thread-parallel and
//! leave-one-out/jackknife/walk-forward statistics without re-reading data.
//!
//! Zero dependencies, no `unsafe`.
#![forbid(unsafe_code)]

pub mod concentration;
pub mod dr_metrics;
pub mod gram;
pub mod infer;
pub mod moments;
pub mod par;
pub mod reliability;
pub mod rng;
pub mod sketch;
pub mod special;

pub use concentration::{Audit, Concentration, Verdict};
pub use gram::{Fit, Gram, GramError};
pub use moments::Moments;
pub use reliability::{
    estimate, Agreement, EmConfig, PatternCounts, Reliability, SourceAgreement, SourceReliability,
    ABSTAIN,
};
pub use sketch::DdSketch;
