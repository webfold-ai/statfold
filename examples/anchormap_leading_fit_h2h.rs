//! Label-free selected leading fit, identical frozen workload to selected_h2h.
use statfold::anchormap::{
    polish::{fit_ranked_polished_selected_leading, PolishParams},
    SmallParams,
};
use std::{fs, io::Write, time::Instant};
fn main() {
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 6, "usage: INPUT N D OUTPUT REPEATS");
    let n = a[2].parse::<usize>().unwrap();
    let d = a[3].parse::<usize>().unwrap();
    let bytes = fs::read(&a[1]).unwrap();
    assert_eq!(
        n.checked_mul(d).and_then(|v| v.checked_mul(4)),
        Some(bytes.len())
    );
    let x: Vec<_> = bytes
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let p = SmallParams::default();
    let mut first = None;
    let reps = a[5].parse::<usize>().unwrap();
    assert!((1..=10).contains(&reps));
    for j in 0..reps {
        let t = Instant::now();
        let (y, r) =
            fit_ranked_polished_selected_leading(&x, n, d, &p, PolishParams::default()).unwrap();
        let v = r.repulsion;
        println!(
            "round={j} ms={:.6} exact={} grid={} split={} outlier={} max_grid={} mds={:?}",
            t.elapsed().as_secs_f64() * 1e3,
            v.exact_steps,
            v.grid_steps,
            v.split_steps,
            v.outlier_steps,
            v.max_grid,
            r.mds
        );
        if let Some(ref f) = first {
            assert_eq!(f, &(y, r))
        } else {
            let mut out = fs::File::create(&a[4]).unwrap();
            for v in y.iter().flatten() {
                out.write_all(&v.to_le_bytes()).unwrap()
            }
            first = Some((y, r));
        }
    }
}
