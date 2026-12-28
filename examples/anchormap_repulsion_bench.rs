use statfold::anchormap::*;
use std::{io::Write, time::Instant};
fn main() {
    let n = std::env::args()
        .nth(1)
        .unwrap_or("128".into())
        .parse::<usize>()
        .unwrap();
    let repeats = std::env::args()
        .nth(2)
        .unwrap_or("6".into())
        .parse::<usize>()
        .unwrap();
    let d = 8;
    let x: Vec<f32> = (0..n)
        .flat_map(|i| {
            (0..d).map(move |j| {
                (((i * 73 + j * 31 + i * j * 7) % 257) as f32 - 128.) / 41.
                    + ((i % 11) as f32) / 39.
            })
        })
        .collect();
    let y: Vec<[f32; 2]> = (0..n)
        .map(|i| [x[i * d] * 0.05, x[i * d + 1] * 0.05])
        .collect();
    let p = SmallParams {
        neighbors: 30,
        local_neighbors: 15,
        perplexity: 10.,
        aff_top: 20,
        early_iters: 25,
        main_iters: 350,
        landmarks: 32,
        ..Default::default()
    };
    let mut final_output = Vec::new();
    for _ in 0..repeats {
        let t = Instant::now();
        let out = fit_with_initial(&x, n, d, &y, &p).unwrap();
        println!("{:.6}", t.elapsed().as_secs_f64() * 1e3);
        let bytes: Vec<u8> = out.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        if final_output.is_empty() {
            final_output = bytes;
        } else {
            assert_eq!(final_output, bytes);
        }
    }
    if let Some(path) = std::env::args().nth(3) {
        std::fs::File::create(path)
            .unwrap()
            .write_all(&final_output)
            .unwrap();
    }
}
