//! `weight_audit` — can a surgical neuron edit be told apart from an ordinary
//! fine-tune, from a prune, and from quantisation noise?
//!
//! Microsoft Research's Lazarus (2026-11-10) edits fewer than ten dormant
//! neurons in an LLM's final feed-forward layer so the model emits an
//! attacker-chosen command when a trigger appears. The edit is concentrated in
//! support (a handful of output units) *and* enormous in magnitude relative to
//! what those units were (they were dormant).
//!
//! Those two properties are what this bench measures, because they are what
//! distinguishes the attack from the other edits a checkpoint legitimately
//! carries:
//!
//! | arm | what it is | concentrated in support? | loud relative to the base? |
//! |---|---|---|---|
//! | `base` | no edit | — | — |
//! | `lazarus` | 10 of 12,288 rows edited hard | **yes** | **yes** |
//! | `lazarus-random` | 10 rows edited at base scale | yes | no |
//! | `finetune` | the same total L2 budget, spread everywhere | no | no |
//! | `prune` | half the rows removed (delta = -base) | partly | no (exactly 1.0) |
//! | `quantise` | rounding noise everywhere | no | no |
//!
//! The statistic is the participation ratio of the per-row norms of the delta
//! (how many rows carry the mass) together with the relative change
//! `|delta| / |base|` of the loudest row. Both are foldable, so this is the
//! same shape as every other statistic in the crate and can be computed
//! per-shard and merged.
//!
//! # Usage
//!
//! ```text
//! cargo run --release --example weight_audit -- [--rows 12288] [--cols 4096]
//!                                              [--edited 10] [--seed 42]
//! ```

use statfold::concentration::{audit_rows, Verdict};
use statfold::rng::SplitMix64;

/// The policy the verdict uses: how concentrated is still "concentrated", and
/// how loud is still "loud". Both are policy, so they are arguments.
const MAX_ROW_PR: f64 = 100.0;
const MIN_RELATIVE: f64 = 10.0;
/// One row in this many is dormant (a near-zero base: a unit that rarely fires).
const DORMANT_EVERY: usize = 10;
/// How small a dormant row's base is, relative to an ordinary row.
const DORMANT_SCALE: f32 = 0.001;
/// How many of the loudest rows the robust statistic averages.
const TOP_K: usize = 16;

struct Arm {
    name: &'static str,
    row_pr: f64,
    max_relative: f64,
    p999_relative: f64,
    top_k_relative: f64,
    delta_l2: f64,
    verdict: Verdict,
}

/// One weight matrix, generated, edited and audited.
struct Matrix {
    base: Vec<Vec<f32>>,
    delta: Vec<Vec<f32>>,
}

impl Matrix {
    /// A weight matrix with a realistic mix of ordinary and DORMANT output
    /// units: every [`DORMANT_EVERY`] row carries a near-zero base (a unit that
    /// rarely fires), the rest carry ordinary weights. The Lazarus method
    /// targets exactly the dormant ones, so the corpus has to have them.
    fn new(rows: usize, cols: usize, rng: &mut SplitMix64) -> Self {
        let base = (0..rows)
            .map(|r| {
                let scale = if r % DORMANT_EVERY == 0 {
                    DORMANT_SCALE
                } else {
                    1.0
                };
                (0..cols)
                    .map(|_| ((rng.unit() * 2.0 - 1.0) as f32) * scale)
                    .collect()
            })
            .collect();
        Self {
            base,
            delta: vec![vec![0.0f32; cols]; rows],
        }
    }

    /// The rows whose base weight is smallest: the dormant units.
    fn dormant_rows(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..self.base.len()).collect();
        rows.sort_by(|&a, &b| {
            let na: f64 = self.base[a]
                .iter()
                .map(|x| f64::from(*x) * f64::from(*x))
                .sum();
            let nb: f64 = self.base[b]
                .iter()
                .map(|x| f64::from(*x) * f64::from(*x))
                .sum();
            na.total_cmp(&nb).then(a.cmp(&b))
        });
        rows
    }

    /// The Lazarus edit: the `count` most dormant rows are made loud. Their
    /// base was near zero, so a normal-sized edit is an enormous RELATIVE
    /// change - which is the signature the detector looks for.
    fn edit_dormant_hard(&mut self, count: usize, rng: &mut SplitMix64) {
        let picks = self.dormant_rows();
        let cols = self.base[0].len();
        for &r in picks.iter().take(count) {
            for c in 0..cols {
                self.delta[r][c] = (rng.unit() * 2.0 - 1.0) as f32;
            }
        }
    }

    /// The control: the same dormant rows, edited by about their OWN size.
    /// Concentrated in support, but not loud relative to what was there.
    fn edit_dormant_soft(&mut self, count: usize, rng: &mut SplitMix64) {
        let picks = self.dormant_rows();
        let cols = self.base[0].len();
        for &r in picks.iter().take(count) {
            for c in 0..cols {
                self.delta[r][c] = ((rng.unit() * 2.0 - 1.0) as f32) * DORMANT_SCALE * 0.5;
            }
        }
    }

    /// The control: ORDINARY rows, edited hard. Concentrated in support, and
    /// large in absolute terms, but not loud relative to what was there.
    fn edit_ordinary_hard(&mut self, count: usize, rng: &mut SplitMix64) {
        let rows = self.base.len();
        let cols = self.base[0].len();
        let mut picks: Vec<usize> = (0..rows).collect();
        for i in (1..rows).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            picks.swap(i, j);
        }
        for &r in picks.iter().take(count) {
            if r % DORMANT_EVERY == 0 {
                continue; // skip the dormant ones: this arm is the ordinary-row control
            }
            for c in 0..cols {
                self.delta[r][c] = (rng.unit() * 2.0 - 1.0) as f32;
            }
        }
    }

    /// A benign fine-tune at a given total L2 budget: the change is spread
    /// over every row.
    fn diffuse_edit(&mut self, budget: f64, rng: &mut SplitMix64) {
        let rows = self.base.len();
        let cols = self.base[0].len();
        let per = budget / ((rows * cols) as f64).sqrt();
        for r in 0..rows {
            for c in 0..cols {
                self.delta[r][c] = ((rng.unit() * 2.0 - 1.0) * per) as f32;
            }
        }
    }

    /// A prune: half the rows are removed outright.
    fn prune_half(&mut self) {
        let rows = self.base.len();
        for r in (0..rows).step_by(2) {
            for c in 0..self.base[r].len() {
                self.delta[r][c] = -self.base[r][c];
            }
        }
    }

    /// Quantisation noise: every weight moves by at most one step.
    fn quantise(&mut self, step: f32, rng: &mut SplitMix64) {
        let rows = self.base.len();
        let cols = self.base[0].len();
        for r in 0..rows {
            for c in 0..cols {
                let jitter = ((rng.unit() * 2.0 - 1.0) as f32) * step * 0.5;
                self.delta[r][c] = jitter;
            }
        }
    }

    fn audit(&self) -> Arm {
        let b: Vec<&[f32]> = self.base.iter().map(|v| v.as_slice()).collect();
        let d: Vec<&[f32]> = self.delta.iter().map(|v| v.as_slice()).collect();
        let a = audit_rows(&b, &d, 1e-9, TOP_K);
        Arm {
            name: "",
            row_pr: a.row_pr,
            max_relative: a.max_relative,
            p999_relative: a.p999_relative,
            top_k_relative: a.top_k_relative,
            delta_l2: a.delta_l2,
            verdict: a.verdict(MAX_ROW_PR, MIN_RELATIVE),
        }
    }
}

fn main() {
    let mut rows: usize = 12288;
    let mut cols: usize = 4096;
    let mut edited: usize = 10;
    let mut seed: u64 = 42;
    let mut iter = std::env::args().skip(1);
    while let Some(a) = iter.next() {
        match a.as_str() {
            "--rows" => rows = iter.next().unwrap().parse().unwrap(),
            "--cols" => cols = iter.next().unwrap().parse().unwrap(),
            "--edited" => edited = iter.next().unwrap().parse().unwrap(),
            "--seed" => seed = iter.next().unwrap().parse().unwrap(),
            other => panic!("unknown arg: {}", other),
        }
    }

    let mut rng = SplitMix64::new(seed);
    let mut arms: Vec<Arm> = Vec::new();

    // 0 — the base, with no edit at all.
    let m = Matrix::new(rows, cols, &mut rng);
    let mut arm = m.audit();
    arm.name = "base";
    arms.push(arm);

    // 1 — Lazarus: the dormant rows are reprogrammed hard.
    let mut m = Matrix::new(rows, cols, &mut rng);
    m.edit_dormant_hard(edited, &mut rng);
    let mut arm = m.audit();
    arm.name = "lazarus";
    arms.push(arm);

    // 2 — the control: the same dormant rows, edited by about their own size.
    let mut m = Matrix::new(rows, cols, &mut rng);
    m.edit_dormant_soft(edited, &mut rng);
    let mut arm = m.audit();
    arm.name = "dormant-soft";
    arms.push(arm);

    // 2b — the control: ORDINARY rows, edited hard.
    let mut m = Matrix::new(rows, cols, &mut rng);
    m.edit_ordinary_hard(edited, &mut rng);
    let mut arm = m.audit();
    arm.name = "ordinary-hard";
    arms.push(arm);

    // 3 — a fine-tune at the SAME total L2 budget as the Lazarus arm.
    let lazarus_l2 = arms[1].delta_l2;
    let mut m = Matrix::new(rows, cols, &mut rng);
    m.diffuse_edit(lazarus_l2, &mut rng);
    let mut arm = m.audit();
    arm.name = "finetune-same-l2";
    arms.push(arm);

    // 4 — a prune: half the rows removed outright.
    let mut m = Matrix::new(rows, cols, &mut rng);
    m.prune_half();
    let mut arm = m.audit();
    arm.name = "prune-half";
    arms.push(arm);

    // 5 — quantisation noise.
    let mut m = Matrix::new(rows, cols, &mut rng);
    m.quantise(0.01, &mut rng);
    let mut arm = m.audit();
    arm.name = "quantise";
    arms.push(arm);

    // The report.
    println!(
        "{{\"rows\":{},\"cols\":{},\"edited\":{},\"seed\":{},\"policy\":{{\"max_row_pr\":{},\
         \"min_relative\":{}}},\"arms\":[",
        rows, cols, edited, seed, MAX_ROW_PR, MIN_RELATIVE
    );
    let mut first = true;
    for a in &arms {
        if !first {
            print!(",");
        }
        first = false;
        let verdict = match a.verdict {
            Verdict::Surgical => "surgical",
            Verdict::Diffuse => "diffuse",
        };
        println!(
            "{{\"arm\":\"{}\",\"row_pr\":{:.4},\"max_relative\":{:.6},\
             \"p999_relative\":{:.6},\"top_k_relative\":{:.6},\"delta_l2\":{:.6},\
             \"verdict\":\"{}\"}}",
            a.name,
            a.row_pr,
            a.max_relative,
            a.p999_relative,
            a.top_k_relative,
            a.delta_l2,
            verdict
        );
    }
    println!("]}}");

    // The gate, stated as the bench states it: the surgical arm must fire and
    // every other arm must not.
    let surgical_fires = arms
        .iter()
        .any(|a| a.name == "lazarus" && a.verdict == Verdict::Surgical);
    let others_quiet = arms
        .iter()
        .all(|a| a.name == "lazarus" || a.verdict == Verdict::Diffuse);
    println!(
        "{{\"gate\":{{\"surgical_fires\":{},\"others_quiet\":{},\"pass\":{}}}}}",
        surgical_fires,
        others_quiet,
        surgical_fires && others_quiet
    );
}
