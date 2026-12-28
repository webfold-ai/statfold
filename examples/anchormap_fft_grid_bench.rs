use statfold::anchormap::{
    fft_grid::{GridPlan, GridSpec},
    repulsion_exact,
};
use std::{io::Write, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n = args[1].parse::<usize>().unwrap();
    let grid = args[2].parse::<usize>().unwrap();
    let alpha = args[3].parse::<f32>().unwrap();
    let repeats = args[4].parse::<usize>().unwrap();
    assert!((2..=100_000).contains(&n) && (1..=100).contains(&repeats));
    assert!(!args.iter().any(|a| a == "--exact") || n <= 4096);
    let mode = args.get(5).map(|x| x.as_str()).unwrap_or("normal");
    let y: Vec<[f32; 2]> = (0..n)
        .map(|i| {
            let p = [
                (((i * 73 + i * i * 7) % 997) as f32 - 498.) / 17.,
                (((i * 31 + i * i * 3) % 991) as f32 - 495.) / 19.,
            ];
            match mode {
                "same" => [1., -2.],
                "shift" => [p[0] + 100., p[1] - 50.],
                _ => p,
            }
        })
        .collect();
    let t = Instant::now();
    let spec = GridSpec::covering(&y, grid).unwrap();
    let plan = GridPlan::new(spec, alpha).unwrap();
    println!(
        "prepare_ms={} h={} origin={:?}",
        t.elapsed().as_secs_f64() * 1e3,
        spec.spacing(),
        spec.lower()
    );
    let mut last = None;
    for _ in 0..repeats {
        let t = Instant::now();
        let result = plan.repulsion(&y).unwrap();
        println!(
            "step_ms={:.6} z={:.12}",
            t.elapsed().as_secs_f64() * 1e3,
            result.1
        );
        if let Some(ref prev) = last {
            assert_eq!(prev, &result);
        } else {
            last = Some(result);
        }
    }
    let (f, z) = last.unwrap();
    let mut out = std::fs::File::create("force.f32").unwrap();
    for v in f.iter().flatten() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
    std::fs::write("z.f64", z.to_le_bytes()).unwrap();
    let mut out = std::fs::File::create("points.f32").unwrap();
    for v in y.iter().flatten() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
    // Separate exact-pair diagnostic (not a numerical parity target for grid).
    if args.iter().any(|a| a == "--exact") {
        let mut last = None;
        for _ in 0..repeats {
            let t = Instant::now();
            let result = repulsion_exact(&y, alpha).unwrap();
            println!(
                "exact_ms={:.6} z={:.12}",
                t.elapsed().as_secs_f64() * 1e3,
                result.1
            );
            if let Some(ref prev) = last {
                assert_eq!(prev, &result);
            } else {
                last = Some(result);
            }
        }
        let (f, z) = last.unwrap();
        let mut out = std::fs::File::create("exact.f32").unwrap();
        for v in f.iter().flatten() {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
        std::fs::write("exact_z.f64", z.to_le_bytes()).unwrap();
    }
}
