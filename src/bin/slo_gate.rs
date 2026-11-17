//! slo_gate — Statistically sound benchmark SLO drift gate.
//!
//! Replaces brittle flat-percentage point-estimate comparisons with Welch's t-test
//! and confidence intervals from `statfold`.
//!
//! Arguments:
//!   slo_gate <base_mean> <base_var> <base_n> <curr_mean> <curr_var> <curr_n> [max_drift_pct] [alpha_level]
//!
//! Output (JSON on stdout):
//!   {
//!     "verdict": "ok" | "regression" | "improvement",
//!     "drift_pct": f64,
//!     "p_value": f64,
//!     "ci_lo": f64,
//!     "ci_hi": f64,
//!     "t_stat": f64
//!   }

use statfold::infer::welch_t;
use statfold::moments::Moments;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 7 {
        eprintln!(
            "Usage: {} <base_mean> <base_var> <base_n> <curr_mean> <curr_var> <curr_n> [max_drift_pct=10.0] [level=0.99]",
            args.get(0).map(String::as_str).unwrap_or("slo_gate")
        );
        std::process::exit(2);
    }

    let base_mean: f64 = args[1].parse().unwrap_or(0.0);
    let base_var: f64 = args[2].parse().unwrap_or(0.0);
    let base_n: u64 = args[3].parse().unwrap_or(1);

    let curr_mean: f64 = args[4].parse().unwrap_or(0.0);
    let curr_var: f64 = args[5].parse().unwrap_or(0.0);
    let curr_n: u64 = args[6].parse().unwrap_or(1);

    let max_drift_pct: f64 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let level: f64 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(0.99);

    if base_mean <= 0.0 {
        println!(r#"{{"verdict":"inconclusive","reason":"base_mean <= 0"}}"#);
        return;
    }

    let drift_pct = (curr_mean - base_mean) / base_mean * 100.0;

    let m_base = Moments::from_stats(base_n, base_mean, base_var.max(1e-12));
    let m_curr = Moments::from_stats(curr_n, curr_mean, curr_var.max(1e-12));

    if let (Some(b), Some(c)) = (m_base, m_curr) {
        if let Some(t_test) = welch_t(&c, &b, level) {
            // Significant regression: higher latency (diff > 0), drift exceeds threshold, p < (1 - level)
            let is_significant_regression = drift_pct > max_drift_pct && t_test.p < (1.0 - level) && t_test.ci.lo > 0.0;
            let is_significant_improvement = drift_pct < -max_drift_pct && t_test.p < (1.0 - level) && t_test.ci.hi < 0.0;

            let verdict = if is_significant_regression {
                "regression"
            } else if is_significant_improvement {
                "improvement"
            } else {
                "ok"
            };

            println!(
                r#"{{"verdict":"{}","drift_pct":{:.4},"diff_ns":{:.4},"p_value":{:.4e},"ci_lo":{:.4},"ci_hi":{:.4},"t_stat":{:.4}}}"#,
                verdict, drift_pct, t_test.diff, t_test.p, t_test.ci.lo, t_test.ci.hi, t_test.t
            );

            if is_significant_regression {
                std::process::exit(1);
            } else {
                std::process::exit(0);
            }
        }
    }

    // Fallback: If variance or sample size is missing, use point-estimate drift threshold
    let verdict = if drift_pct > max_drift_pct {
        "regression"
    } else {
        "ok"
    };
    println!(r#"{{"verdict":"{}","drift_pct":{:.4},"fallback":true}}"#, verdict, drift_pct);
    if drift_pct > max_drift_pct {
        std::process::exit(1);
    }
}
