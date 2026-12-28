//! Independent synthetic leading-spectrum quality/latency test.
use statfold::anchormap::init::{
    centre_distances, classical_mds,
    leading::{classical_mds_leading, LeadingPath},
};
use std::time::Instant;
fn main() {
    for (n, d, cycle) in [
        (96usize, 3usize, false),
        (128, 8, false),
        (256, 64, false),
        (96, 0, true),
        (128, 0, true),
        (256, 0, true),
    ] {
        let dist = if cycle {
            (0..n)
                .flat_map(|i| {
                    (0..n).map(move |j| {
                        let v = i.abs_diff(j);
                        v.min(n - v) as f64
                    })
                })
                .collect::<Vec<_>>()
        } else {
            let x: Vec<f32> = (0..n)
                .flat_map(|i| {
                    (0..d).map(move |j| {
                        (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.
                            + ((i % 11) as f32) / 39.
                    })
                })
                .collect();
            centre_distances(&x, n, d).unwrap()
        };
        let mut old = vec![];
        let mut new = vec![];
        let mut path = None;
        let mut error = 0f64;
        for rep in 0..6 {
            let mut oracle = None;
            let mut candidate = None;
            for arm in if rep % 2 == 0 { [0, 1] } else { [1, 0] } {
                let t = Instant::now();
                if arm == 0 {
                    oracle = Some(classical_mds(&dist, n).unwrap());
                    old.push(t.elapsed().as_secs_f64() * 1e3);
                } else {
                    candidate = Some(classical_mds_leading(&dist, n).unwrap());
                    new.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            let a = oracle.unwrap();
            let b = candidate.unwrap();
            let (mut diff, mut norm) = (0., 0.);
            for i in 0..n {
                for j in 0..n {
                    let x = a[i][0] * a[j][0] + a[i][1] * a[j][1];
                    let y = b.coordinates[i][0] * b.coordinates[j][0]
                        + b.coordinates[i][1] * b.coordinates[j][1];
                    diff += (x - y) * (x - y);
                    norm += x * x + y * y;
                }
            }
            let e = (diff / norm.max(1e-300)).sqrt();
            assert!(e <= 1e-7);
            error = error.max(e);
            if let Some(prev) = path {
                assert_eq!(prev, b.path);
            } else {
                path = Some(b.path);
            }
        }
        let path = path.unwrap();
        assert!(matches!(path, LeadingPath::Krylov { .. }));
        let mut a = old[1..].to_vec();
        let mut b = new[1..].to_vec();
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        println!("n={n} d={d} cycle={cycle} path={path:?} gram_error={error:.4e} old_ms={old:?} new_ms={new:?} warm_median_ms {:.6} -> {:.6}",a[2],b[2]);
    }
}
