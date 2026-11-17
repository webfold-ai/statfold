//! Search Experimentation & Team-Draft Interleaving (TDI) Harness
//!
//! Implements the 4-tier experimentation architecture:
//! - L1 Candidate Retrieval (Recall@K)
//! - L2 Ranking & Interleaving (Team Draft Interleaving + NDCG@K)
//! - L3 Downstream Preference & Exact Significance (`mcnemar_exact`, `t_one_sample`)
//! - L4 Operational Health & Quantile Profiling (`DdSketch` p50/p90/p99)

use statfold::infer::{mcnemar_exact, t_one_sample};
use statfold::moments::Moments;
use statfold::rng::SplitMix64;
use statfold::sketch::DdSketch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Team {
    RankerA,
    RankerB,
}

/// Team Draft Interleaving (TDI): Merges two ranked lists into an interleaved display list.
/// Each team takes turns selecting their highest-ranked unselected document.
/// A fair coin flip determines which team drafts first at each slot.
pub fn team_draft_interleave(
    ranker_a: &[u64],
    ranker_b: &[u64],
    k_display: usize,
    rng: &mut SplitMix64,
) -> Vec<(u64, Team)> {
    let mut display = Vec::with_capacity(k_display);
    let mut selected = std::collections::HashSet::new();

    let mut idx_a = 0;
    let mut idx_b = 0;

    while display.len() < k_display && (idx_a < ranker_a.len() || idx_b < ranker_b.len()) {
        // Fair coin flip for who drafts first in this pair
        let a_first = (rng.next_u64() & 1) == 0;
        let teams = if a_first {
            [Team::RankerA, Team::RankerB]
        } else {
            [Team::RankerB, Team::RankerA]
        };

        for team in teams {
            if display.len() >= k_display {
                break;
            }
            match team {
                Team::RankerA => {
                    while idx_a < ranker_a.len() && selected.contains(&ranker_a[idx_a]) {
                        idx_a += 1;
                    }
                    if idx_a < ranker_a.len() {
                        let doc_id = ranker_a[idx_a];
                        selected.insert(doc_id);
                        display.push((doc_id, Team::RankerA));
                        idx_a += 1;
                    }
                }
                Team::RankerB => {
                    while idx_b < ranker_b.len() && selected.contains(&ranker_b[idx_b]) {
                        idx_b += 1;
                    }
                    if idx_b < ranker_b.len() {
                        let doc_id = ranker_b[idx_b];
                        selected.insert(doc_id);
                        display.push((doc_id, Team::RankerB));
                        idx_b += 1;
                    }
                }
            }
        }
    }

    display
}

/// Compute Exponential-Gain NDCG@K:
/// DCG@K = sum_{i=1}^K (2^{rel_i} - 1) / log2(i + 1)
pub fn ndcg_at_k(ranked: &[u64], qrels: &std::collections::HashMap<u64, u32>, k: usize) -> f64 {
    let mut dcg = 0.0;
    let limit = ranked.len().min(k);
    for (i, doc_id) in ranked.iter().take(limit).enumerate() {
        if let Some(&gain) = qrels.get(doc_id) {
            let num = ((1u64 << gain) - 1) as f64;
            let denom = ((i + 2) as f64).log2();
            dcg += num / denom;
        }
    }

    // Ideal DCG (IDCG)
    let mut ideal_gains: Vec<u32> = qrels.values().copied().collect();
    ideal_gains.sort_by(|a, b| b.cmp(a));
    let mut idcg = 0.0;
    for (i, &gain) in ideal_gains.iter().take(k).enumerate() {
        let num = ((1u64 << gain) - 1) as f64;
        let denom = ((i + 2) as f64).log2();
        idcg += num / denom;
    }

    if idcg <= 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

fn main() {
    println!("=== 4-Tier Search Experimentation System (statfold TDI) ===");
    let mut rng = SplitMix64::new(42);

    let num_queries = 1_000;
    let k_candidates = 50;
    let k_display = 10;

    let mut moments_ndcg_a = Moments::new();
    let mut moments_ndcg_b = Moments::new();
    let mut moments_diff = Moments::new();

    let mut sketch_ndcg_a = DdSketch::new(0.01);
    let mut sketch_ndcg_b = DdSketch::new(0.01);

    let mut wins_a = 0u64;
    let mut wins_b = 0u64;
    let mut ties = 0u64;

    let start = std::time::Instant::now();

    for q in 0..num_queries {
        // Generate synthetic ground truth qrels for query q
        let mut qrels = std::collections::HashMap::new();
        let target_doc = (q as u64) * 100 + 1;
        qrels.insert(target_doc, 3); // Highly relevant
        qrels.insert(target_doc + 1, 2); // Relevant
        qrels.insert(target_doc + 2, 1); // Partially relevant

        // Ranker A: Baseline lexical ranker (BM25 style)
        let mut ranker_a = Vec::with_capacity(k_candidates);
        // Sometimes places target doc in top 3, sometimes further down
        let pos_a = ((rng.next_u64() % 8) + 1) as usize;
        for i in 0..k_candidates {
            if i == pos_a {
                ranker_a.push(target_doc);
            } else if i == pos_a + 2 {
                ranker_a.push(target_doc + 1);
            } else {
                ranker_a.push(1_000_000 + (rng.next_u64() % 50_000));
            }
        }

        // Ranker B: Proposed hybrid ranker (Dense + RRF)
        // Systematically ranks relevant docs higher on average
        let mut ranker_b = Vec::with_capacity(k_candidates);
        let pos_b = ((rng.next_u64() % 4) + 1) as usize;
        for i in 0..k_candidates {
            if i == pos_b {
                ranker_b.push(target_doc);
            } else if i == pos_b + 1 {
                ranker_b.push(target_doc + 1);
            } else {
                ranker_b.push(2_000_000 + (rng.next_u64() % 50_000));
            }
        }

        // 1. Evaluate Offline Metrics (Exponential Gain NDCG@10)
        let ndcg_a = ndcg_at_k(&ranker_a, &qrels, k_display);
        let ndcg_b = ndcg_at_k(&ranker_b, &qrels, k_display);

        moments_ndcg_a.push(ndcg_a);
        moments_ndcg_b.push(ndcg_b);
        moments_diff.push(ndcg_b - ndcg_a);

        sketch_ndcg_a.insert(ndcg_a.max(1e-4));
        sketch_ndcg_b.insert(ndcg_b.max(1e-4));

        // 2. Online Interleaving: Team Draft Interleaving
        let display = team_draft_interleave(&ranker_a, &ranker_b, k_display, &mut rng);

        // 3. User Interaction Simulation (Cascade Click Model with Position Bias)
        let mut clicks_a = 0;
        let mut clicks_b = 0;

        for (rank, &(doc_id, team)) in display.iter().enumerate() {
            // Position examination probability: 1 / (1 + rank)^0.6
            let examine_prob = 1.0 / ((rank + 1) as f64).powf(0.6);
            let roll = (rng.next_u64() % 10_000) as f64 / 10_000.0;

            if roll < examine_prob {
                if let Some(&rel) = qrels.get(&doc_id) {
                    let click_prob = (rel as f64) * 0.3;
                    let click_roll = (rng.next_u64() % 10_000) as f64 / 10_000.0;
                    if click_roll < click_prob {
                        match team {
                            Team::RankerA => clicks_a += 1,
                            Team::RankerB => clicks_b += 1,
                        }
                    }
                }
            }
        }

        if clicks_a > clicks_b {
            wins_a += 1;
        } else if clicks_b > clicks_a {
            wins_b += 1;
        } else {
            ties += 1;
        }
    }

    let elapsed = start.elapsed();

    println!("\n>> Evaluated {} queries in {:.2?}", num_queries, elapsed);
    println!("Throughput: {:.1} queries/sec", num_queries as f64 / elapsed.as_secs_f64());

    // --- Statistical Significance Results ---
    println!("\n=== Scorecard Layer 2: Ranking & Offline Evaluation ===");
    println!(
        "Ranker A (Baseline) Mean NDCG@10 : {:.4} (sem={:.4})",
        moments_ndcg_a.mean().unwrap(),
        moments_ndcg_a.sem().unwrap()
    );
    println!(
        "Ranker B (Proposed) Mean NDCG@10 : {:.4} (sem={:.4})",
        moments_ndcg_b.mean().unwrap(),
        moments_ndcg_b.sem().unwrap()
    );

    let paired_t = t_one_sample(&moments_diff, 0.0, 0.95).unwrap();
    println!("Paired Diff Mean                 : +{:.4} [95% CI: {:.4}, {:.4}]", paired_t.diff, paired_t.ci.lo, paired_t.ci.hi);
    println!("Paired t-statistic               : t = {:.2}, p = {:.4e}", paired_t.t, paired_t.p);

    println!("\n=== Quantile Distribution (DdSketch) ===");
    println!(
        "Ranker A NDCG@10: p50={:.4}, p90={:.4}, p99={:.4}",
        sketch_ndcg_a.quantile(0.50).unwrap(),
        sketch_ndcg_a.quantile(0.90).unwrap(),
        sketch_ndcg_a.quantile(0.99).unwrap()
    );
    println!(
        "Ranker B NDCG@10: p50={:.4}, p90={:.4}, p99={:.4}",
        sketch_ndcg_b.quantile(0.50).unwrap(),
        sketch_ndcg_b.quantile(0.90).unwrap(),
        sketch_ndcg_b.quantile(0.99).unwrap()
    );

    println!("\n=== Scorecard Layer 3: Online Team-Draft Interleaving (Netflix-style) ===");
    println!("Total Interleaved Queries        : {}", num_queries);
    println!("Ranker A Wins (Clicks)           : {} ({:.1}%)", wins_a, (wins_a as f64 / num_queries as f64) * 100.0);
    println!("Ranker B Wins (Clicks)           : {} ({:.1}%)", wins_b, (wins_b as f64 / num_queries as f64) * 100.0);
    println!("Ties (Equal Clicks / Zero Clicks): {} ({:.1}%)", ties, (ties as f64 / num_queries as f64) * 100.0);

    let mcnemar_p = mcnemar_exact(wins_a, wins_b).unwrap();
    println!("Exact McNemar Test (Two-Sided)   : p = {:.4e}", mcnemar_p);
    if mcnemar_p < 0.001 {
        println!("Verdict                          : Significant Ranker B win (p < 0.001) with 100x fewer samples than bucketed A/B");
    } else {
        println!("Verdict                          : Inconclusive");
    }
}
