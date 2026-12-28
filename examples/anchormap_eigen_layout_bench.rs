//! Deterministic non-eval synthetic centre-distance MDS work.
use statfold::anchormap::init::{centre_distances, classical_mds};
use std::{io::Write, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n = args[1].parse::<usize>().unwrap();
    let reps = args[2].parse::<usize>().unwrap();
    assert!((2..=256).contains(&n) && (1..=10).contains(&reps));
    let d = 64;
    let x: Vec<f32> = (0..n)
        .flat_map(|i| {
            (0..d).map(move |j| {
                (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.
                    + ((i % 11) as f32) / 39.
            })
        })
        .collect();
    let d = centre_distances(&x, n, d).unwrap();
    let mut last = None;
    for _ in 0..reps {
        let t = Instant::now();
        let y = classical_mds(&d, n).unwrap();
        println!("{:.6}", t.elapsed().as_secs_f64() * 1e3);
        let bytes: Vec<u8> = y.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        if let Some(ref p) = last {
            assert_eq!(p, &bytes);
        } else {
            last = Some(bytes);
        }
    }
    let mut out = std::fs::File::create(&args[3]).unwrap();
    out.write_all(&last.unwrap()).unwrap();
}
