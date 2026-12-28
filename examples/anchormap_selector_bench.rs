use statfold::anchormap::fft_grid::selector::{Mode, Selector, SelectorParams};
use std::{io::Write, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n = args[1].parse::<usize>().unwrap();
    let scale = args[2].parse::<f32>().unwrap();
    let mode = &args[3];
    let reps = args[4].parse::<usize>().unwrap();
    let r0 = args[5].parse::<f32>().unwrap();
    let exact = args[6].parse::<usize>().unwrap();
    assert!((2..=100_000).contains(&n) && (1..=100).contains(&reps));
    let y: Vec<[f32; 2]> = (0..n)
        .map(|i| {
            let p = [
                (((i * 73 + i * i * 7) % 997) as f32 - 498.) / 17. * scale,
                (((i * 31 + i * i * 3) % 991) as f32 - 495.) / 19. * scale,
            ];
            if mode == "outliers" && i < 6 {
                [p[0] + 1000., p[1] - 2000.]
            } else {
                p
            }
        })
        .collect();
    let mut selector = Selector::new(SelectorParams {
        exact_n2: exact,
        p3m: Some((r0, 6., 2.)),
        ..Default::default()
    })
    .unwrap();
    let mut last = None;
    let mut modes = String::new();
    for _ in 0..reps {
        let t = Instant::now();
        let (f, z, m) = selector.repulsion(&y).unwrap();
        let (size, split, outliers) = match m {
            Mode::Exact => (0, false, 0),
            Mode::Grid {
                size,
                split,
                outliers,
            } => (size, split, outliers),
        };
        println!(
            "step_ms={:.6} z={:.12} mode={m:?}",
            t.elapsed().as_secs_f64() * 1e3,
            z
        );
        modes.push_str(&format!(
            "{size} {} {outliers} {}\n",
            usize::from(split),
            selector.split_cooldown()
        ));
        last = Some((f, z));
    }
    let (f, z) = last.unwrap();
    let mut out = std::fs::File::create("force.f32").unwrap();
    for v in f.iter().flatten() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
    std::fs::write("z.f64", z.to_le_bytes()).unwrap();
    std::fs::write("modes.txt", modes).unwrap();
    let mut out = std::fs::File::create("points.f32").unwrap();
    for v in y.iter().flatten() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
}
