//! Native deterministic scorer for headerless, finite numeric TSV matrices.
//! Usage: dr_score high.tsv low.tsv k average|ordinal [labels.tsv|-] [sources.tsv|-]
//! All rows are used, no independent sample selection by the scorer.
use statfold::dr_metrics::{evaluate, Matrix, MetricsOptions, RankTies, MAX_DIMENSIONS, MAX_ROWS};
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader},
};
fn matrix(path: &str) -> Result<(usize, usize, Vec<f64>), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut rows = 0;
    let mut cols = 0;
    let mut values = Vec::new();
    for row in BufReader::new(file).lines() {
        let row = row.map_err(|e| e.to_string())?;
        if rows >= MAX_ROWS {
            return Err("row limit".into());
        }
        let mut width = 0;
        for v in row.split('\t') {
            if width >= MAX_DIMENSIONS {
                return Err("column limit".into());
            }
            let v = v.parse::<f64>().map_err(|_| "invalid number")?;
            values.push(v);
            width += 1;
        }
        if rows == 0 {
            cols = width;
        }
        if cols != width {
            return Err("ragged matrix".into());
        }
        rows += 1;
    }
    Ok((rows, cols, values))
}
fn items<T: std::str::FromStr>(path: Option<&String>, max: usize) -> Result<Vec<T>, String> {
    let Some(path) = path.filter(|p| p.as_str() != "-") else {
        return Ok(vec![]);
    };
    let mut result = Vec::new();
    for line in BufReader::new(File::open(path).map_err(|e| e.to_string())?).lines() {
        if result.len() == max {
            return Err("item limit".into());
        }
        result.push(
            line.map_err(|e| e.to_string())?
                .parse()
                .map_err(|_| "bad item")?,
        );
    }
    Ok(result)
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if !(5..=7).contains(&args.len()) {
        return Err(
            "usage: dr_score high.tsv low.tsv k average|ordinal [labels.tsv|-] [sources.tsv|-]"
                .into(),
        );
    }
    let (n, d, x) = matrix(&args[1])?;
    let (m, p, y) = matrix(&args[2])?;
    let k = args[3].parse().map_err(|_| "bad k")?;
    let ties = match args[4].as_str() {
        "average" => RankTies::Average,
        "ordinal" => RankTies::OrdinalIndex,
        _ => return Err("bad tie convention".into()),
    };
    let labels: Vec<i64> = items(args.get(5), MAX_ROWS)?;
    let sources: Vec<usize> = items(args.get(6), 300)?;
    let scores = evaluate(
        Matrix {
            rows: n,
            cols: d,
            data: &x,
        },
        Matrix {
            rows: m,
            cols: p,
            data: &y,
        },
        args.get(5)
            .filter(|p| p.as_str() != "-")
            .map(|_| labels.as_slice()),
        MetricsOptions {
            k,
            ties,
            geodesic_sources: &sources,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    let number = |x: Option<f64>| x.map(|v| v.to_string()).unwrap_or("null".into());
    println!(
        "rows\tk\tknn_recall\tlcmc\ttrust\tcont\tspearman\tcentroid_spearman\tdemap\tdemap_pairs"
    );
    println!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        scores.rows,
        scores.k,
        scores.knn_recall,
        scores.lcmc,
        scores.trustworthiness,
        scores.continuity,
        number(scores.distance_spearman),
        number(scores.centroid_spearman),
        number(scores.demap),
        scores.demap_pairs
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
