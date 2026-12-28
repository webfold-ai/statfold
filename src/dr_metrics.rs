//! Bounded, exact-cohort dimensionality-reduction metrics. Definitions adapted
//! from AnchorMap (Gildenblat/Pahnke, BSD-3-Clause), specifically bench/metrics.py
//! at 3739f4a4a420c603f40defa75b276526e3e6fa11. See LICENSE-ANCHORMAP-METRICS.
//! No fit, subsampling, random seed, or label access by an optimizer here.
//! Scores are f64 on exact supplied row order; no GPU, PCA-50 preprocessing,
//! or upstream random subsampling. Strict distance ranks match upstream trust;
//! ties in top-k resolve by smaller original row index.
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap},
};

pub const MAX_ROWS: usize = 2048;
pub const MAX_DIMENSIONS: usize = 4096;
pub const MAX_PAIR_COORDINATES: usize = 250_000_000;
pub const MAX_GEODESIC_SOURCES: usize = 300;

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [f64],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankTies {
    /// True average-rank Spearman; ties share mean rank.
    Average,
    /// Ordinal argsort-style ranks, with original pair index breaking ties.
    /// Upstream GPU argsort is not promised to use this exact tie ordering.
    OrdinalIndex,
}
#[derive(Clone, Copy)]
pub struct MetricsOptions<'a> {
    pub k: usize,
    pub ties: RankTies,
    /// Exact, unique query row indices. Empty disables DEMaP.
    pub geodesic_sources: &'a [usize],
}
#[derive(Debug, PartialEq)]
pub struct Scores {
    pub rows: usize,
    pub k: usize,
    pub knn_recall: f64,
    pub lcmc: f64,
    pub trustworthiness: f64,
    pub continuity: f64,
    pub distance_spearman: Option<f64>,
    pub centroid_spearman: Option<f64>,
    pub demap: Option<f64>,
    pub demap_pairs: usize,
}
#[derive(Debug, PartialEq, Eq)]
pub enum MetricError {
    Shape,
    Bounds,
    NonFiniteOrMagnitude,
    InvalidK,
    Labels,
    Sources,
}

fn validate(m: Matrix<'_>) -> Result<(), MetricError> {
    if m.rows == 0 || m.cols == 0 || m.rows.checked_mul(m.cols) != Some(m.data.len()) {
        return Err(MetricError::Shape);
    }
    if m.rows > MAX_ROWS
        || m.cols > MAX_DIMENSIONS
        || m.rows
            .checked_mul(m.rows)
            .and_then(|v| v.checked_mul(m.cols))
            .is_none_or(|v| v > MAX_PAIR_COORDINATES)
    {
        return Err(MetricError::Bounds);
    }
    if m.data.iter().any(|x| !x.is_finite() || x.abs() > 1e150) {
        return Err(MetricError::NonFiniteOrMagnitude);
    }
    Ok(())
}
fn distances(m: Matrix<'_>) -> Vec<f64> {
    let n = m.rows;
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        let a = &m.data[i * m.cols..(i + 1) * m.cols];
        for j in 0..i {
            let b = &m.data[j * m.cols..(j + 1) * m.cols];
            let d = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt();
            out[i * n + j] = d;
            out[j * n + i] = d;
        }
    }
    out
}
fn neighbours(d: &[f64], n: usize, k: usize) -> (Vec<usize>, Vec<usize>) {
    let mut nearest = Vec::with_capacity(n * k);
    let mut ranks = vec![0; n * n];
    let mut order = Vec::with_capacity(n - 1);
    for i in 0..n {
        let row = &d[i * n..(i + 1) * n];
        order.clear();
        order.extend((0..n).filter(|&j| j != i));
        order.sort_unstable_by(|&a, &b| row[a].total_cmp(&row[b]).then(a.cmp(&b)));
        nearest.extend_from_slice(&order[..k]);
        let mut rank = 1;
        for (p, &j) in order.iter().enumerate() {
            if p > 0 && row[j] != row[order[p - 1]] {
                rank = p + 1;
            }
            ranks[i * n + j] = rank;
        }
    }
    (nearest, ranks)
}
fn rank(values: &[f64], ties: RankTies) -> Vec<f64> {
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]).then(a.cmp(&b)));
    let mut ranks = vec![0.; values.len()];
    let mut i = 0;
    while i < order.len() {
        let mut end = i + 1;
        if ties == RankTies::Average {
            while end < order.len() && values[order[end]] == values[order[i]] {
                end += 1;
            }
        }
        let rank = (i + end - 1) as f64 / 2.;
        for &q in &order[i..end] {
            ranks[q] = rank;
        }
        i = end;
    }
    ranks
}
fn spearman(a: &[f64], b: &[f64], ties: RankTies) -> Option<f64> {
    if a.len() < 2 || a.len() != b.len() {
        return None;
    }
    let ra = rank(a, ties);
    let rb = rank(b, ties);
    let mean = (a.len() - 1) as f64 / 2.;
    let (mut ab, mut aa, mut bb) = (0., 0., 0.);
    for (a, b) in ra.into_iter().zip(rb) {
        let a = a - mean;
        let b = b - mean;
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    if aa == 0. || bb == 0. {
        None
    } else {
        Some((ab / (aa * bb).sqrt()).clamp(-1., 1.))
    }
}
fn upper(d: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        out.extend_from_slice(&d[i * n + i + 1..(i + 1) * n]);
    }
    out
}
fn centres(m: Matrix<'_>, labels: &[i64]) -> Vec<f64> {
    let mut totals: BTreeMap<i64, (usize, Vec<f64>)> = BTreeMap::new();
    for (i, &lab) in labels.iter().enumerate() {
        let (n, sum) = totals.entry(lab).or_insert_with(|| (0, vec![0.; m.cols]));
        *n += 1;
        for (s, &x) in sum.iter_mut().zip(&m.data[i * m.cols..(i + 1) * m.cols]) {
            *s += x;
        }
    }
    totals
        .into_values()
        .flat_map(|(n, v)| v.into_iter().map(move |x| x / n as f64))
        .collect()
}
#[derive(Clone, Copy)]
struct Task {
    d: f64,
    node: usize,
}
impl PartialEq for Task {
    fn eq(&self, b: &Self) -> bool {
        self.d.total_cmp(&b.d) == Ordering::Equal && self.node == b.node
    }
}
impl Eq for Task {}
impl PartialOrd for Task {
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}
impl Ord for Task {
    fn cmp(&self, b: &Self) -> Ordering {
        b.d.total_cmp(&self.d).then(b.node.cmp(&self.node))
    }
}

fn geodesic(
    dh: &[f64],
    dl: &[f64],
    nearest: &[usize],
    n: usize,
    k: usize,
    sources: &[usize],
    ties: RankTies,
) -> (Option<f64>, usize) {
    let mut graph = vec![Vec::new(); n];
    for i in 0..n {
        for &j in &nearest[i * k..(i + 1) * k] {
            let w = dh[i * n + j];
            graph[i].push((j, w));
            graph[j].push((i, w));
        }
    }
    let mut geo = Vec::with_capacity(sources.len() * n);
    let mut low = Vec::with_capacity(sources.len() * n);
    for &source in sources {
        let mut dist = vec![f64::INFINITY; n];
        dist[source] = 0.;
        let mut heap = BinaryHeap::new();
        heap.push(Task {
            d: 0.,
            node: source,
        });
        while let Some(Task { d, node }) = heap.pop() {
            if d > dist[node] {
                continue;
            }
            for &(other, w) in &graph[node] {
                let next = d + w;
                if next < dist[other] {
                    dist[other] = next;
                    heap.push(Task {
                        d: next,
                        node: other,
                    });
                }
            }
        }
        for (j, d) in dist.into_iter().enumerate() {
            // Same positive, reachable pair filter as upstream; zero-length pairs excluded.
            if d.is_finite() && d > 0. {
                geo.push(d);
                low.push(dl[source * n + j]);
            }
        }
    }
    (spearman(&geo, &low, ties), geo.len())
}

/// Score a fixed shared cohort. For full-set 10NN, use k=10 and pass the same
/// original input and row-aligned output for every method. For centroid order,
/// labels are optional immutable scoring inputs only (full supplied cohort).
/// Undefined rank correlations are None, not zero or NaN.
pub fn evaluate(
    high: Matrix<'_>,
    low: Matrix<'_>,
    labels: Option<&[i64]>,
    o: MetricsOptions<'_>,
) -> Result<Scores, MetricError> {
    validate(high)?;
    validate(low)?;
    let n = high.rows;
    let k = o.k;
    if low.rows != n {
        return Err(MetricError::Shape);
    }
    if k == 0 || k >= n.div_ceil(2) {
        return Err(MetricError::InvalidK);
    }
    if labels.is_some_and(|x| x.len() != n) {
        return Err(MetricError::Labels);
    }
    let mut seen = vec![false; n];
    if o.geodesic_sources.len() > MAX_GEODESIC_SOURCES {
        return Err(MetricError::Sources);
    }
    for &s in o.geodesic_sources {
        if s >= n || seen[s] {
            return Err(MetricError::Sources);
        }
        seen[s] = true;
    }
    let dh = distances(high);
    let dl = distances(low);
    let (nh, rh) = neighbours(&dh, n, k);
    let (nl, rl) = neighbours(&dl, n, k);
    let (mut overlap, mut t, mut c) = (0usize, 0usize, 0usize);
    for i in 0..n {
        for &j in &nl[i * k..(i + 1) * k] {
            overlap += usize::from(nh[i * k..(i + 1) * k].contains(&j));
            t += rh[i * n + j].saturating_sub(k);
        }
        for &j in &nh[i * k..(i + 1) * k] {
            c += rl[i * n + j].saturating_sub(k);
        }
    }
    let recall = overlap as f64 / (n * k) as f64;
    let factor = 2.0 / (n * k * (2 * n - 3 * k - 1)) as f64;
    let centroid = labels.and_then(|labels| {
        let ch = centres(high, labels);
        let cl = centres(low, labels);
        let classes = ch.len() / high.cols;
        if classes < 3 {
            return None;
        }
        let a = upper(
            &distances(Matrix {
                rows: classes,
                cols: high.cols,
                data: &ch,
            }),
            classes,
        );
        let b = upper(
            &distances(Matrix {
                rows: classes,
                cols: low.cols,
                data: &cl,
            }),
            classes,
        );
        spearman(&a, &b, o.ties)
    });
    let (demap, demap_pairs) = geodesic(&dh, &dl, &nh, n, k, o.geodesic_sources, o.ties);
    Ok(Scores {
        rows: n,
        k,
        knn_recall: recall,
        lcmc: recall - k as f64 / (n - 1) as f64,
        trustworthiness: (1. - factor * t as f64).clamp(0., 1.),
        continuity: (1. - factor * c as f64).clamp(0., 1.),
        distance_spearman: spearman(&upper(&dh, n), &upper(&dl, n), o.ties),
        centroid_spearman: centroid,
        demap,
        demap_pairs,
    })
}
