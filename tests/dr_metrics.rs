use statfold::dr_metrics::*;
fn mat(data: &[f64], n: usize) -> Matrix<'_> {
    Matrix {
        rows: n,
        cols: data.len() / n,
        data,
    }
}
fn opts<'a>(k: usize, s: &'a [usize]) -> MetricsOptions<'a> {
    MetricsOptions {
        k,
        ties: RankTies::Average,
        geodesic_sources: s,
    }
}
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-12, "{x} != {y}");
}
#[test]
fn identity_and_scale_preserve_all_scores() {
    let x = [0., 1., 4., 10., 22., 47.];
    let y: Vec<_> = x.iter().map(|v| 3. * v + 5.).collect();
    let label = [0, 0, 1, 1, 2, 2];
    let s = evaluate(
        mat(&x, 6),
        mat(&y, 6),
        Some(&label),
        opts(2, &[0, 1, 2, 3, 4, 5]),
    )
    .unwrap();
    near(s.knn_recall, 1.);
    near(s.lcmc, 0.6);
    near(s.trustworthiness, 1.);
    near(s.continuity, 1.);
    near(s.distance_spearman.unwrap(), 1.);
    near(s.centroid_spearman.unwrap(), 1.);
    near(s.demap.unwrap(), 1.);
    assert_eq!(s.demap_pairs, 30);
}
#[test]
fn reversed_pair_order_and_strict_ranks_match_manual_oracle() {
    // Four distinct points with no nearest-neighbor overlap.
    let x = [0., 1., 3., 7.];
    let y = [0., 7., 3., 1.];
    let s = evaluate(mat(&x, 4), mat(&y, 4), None, opts(1, &[])).unwrap();
    // nearest: high [1,0,1,2], low [3,2,3,0]. No overlap.
    near(s.knn_recall, 0.);
    near(s.lcmc, -1. / 3.);
    // strict high ranks of low neighbors [3,2,3,3] -> penalty 7.
    // strict low ranks of high neighbors [3,3,3,2] -> penalty 7.
    near(s.trustworthiness, 1. - 14. / 16.);
    near(s.continuity, 1. - 14. / 16.);
    assert!(s.distance_spearman.unwrap().abs() <= 1.);
}
#[test]
fn ties_are_stable_and_undefined_average_rank_is_none() {
    let x = [0., 0., 1., 1., 1., 1.];
    let y = [3.; 6];
    let a = evaluate(mat(&x, 6), mat(&y, 6), None, opts(2, &[0])).unwrap();
    let b = evaluate(mat(&x, 6), mat(&y, 6), None, opts(2, &[0])).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.distance_spearman, None);
    assert_eq!(a.demap, None);
    assert!(a.knn_recall >= 0. && a.knn_recall <= 1.);
    let s = evaluate(
        mat(&y, 6),
        mat(&y, 6),
        None,
        MetricsOptions {
            k: 2,
            ties: RankTies::OrdinalIndex,
            geodesic_sources: &[],
        },
    )
    .unwrap();
    near(s.distance_spearman.unwrap(), 1.);
}
#[test]
fn disconnected_graph_excludes_unreachable_and_zero_pairs() {
    let x = [0., 1., 100., 101., 200., 201.];
    let s = evaluate(mat(&x, 6), mat(&x, 6), None, opts(1, &[0, 2])).unwrap();
    assert_eq!(s.demap_pairs, 2);
    assert_eq!(s.demap, None); // equal path lengths
}
#[test]
fn rejects_invalid_shape_labels_sources_and_numbers() {
    let x = [1., 2., 3., 4., 5.];
    let m = mat(&x, 5);
    assert_eq!(
        evaluate(m, mat(&x[..4], 4), None, opts(1, &[])),
        Err(MetricError::Shape)
    );
    assert_eq!(
        evaluate(m, m, None, opts(3, &[])),
        Err(MetricError::InvalidK)
    );
    assert_eq!(
        evaluate(m, m, Some(&[1]), opts(1, &[])),
        Err(MetricError::Labels)
    );
    assert_eq!(
        evaluate(m, m, None, opts(1, &[1, 1])),
        Err(MetricError::Sources)
    );
    assert_eq!(
        evaluate(m, m, None, opts(1, &[5])),
        Err(MetricError::Sources)
    );
    let bad = [0., 1., 2., 3., f64::NAN];
    assert_eq!(
        evaluate(m, mat(&bad, 5), None, opts(1, &[])),
        Err(MetricError::NonFiniteOrMagnitude)
    );
    let huge = [0., 1., 2., 3., 1e155];
    assert_eq!(
        evaluate(m, mat(&huge, 5), None, opts(1, &[])),
        Err(MetricError::NonFiniteOrMagnitude)
    );
    let wide = vec![0.; (MAX_ROWS + 1) * 2];
    assert_eq!(
        evaluate(
            mat(&wide, MAX_ROWS + 1),
            mat(&wide, MAX_ROWS + 1),
            None,
            opts(1, &[])
        ),
        Err(MetricError::Bounds)
    );
}
