//! Single-run throughput probe (not a statistical benchmark: one run, one machine).
//! cargo run --release --example bench
use statfold::{DdSketch, Gram, Moments};
use std::time::Instant;

fn data(n: usize) -> Vec<f64> {
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            1e6 + ((s >> 11) as f64 / (1u64 << 53) as f64) * 10.0
        })
        .collect()
}

fn time<R>(label: &str, items: usize, f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{label:<34} {:>8.1} M items/s  ({dt:.3}s)",
        items as f64 / dt / 1e6
    );
    r
}

fn main() {
    let n = 20_000_000;
    let xs = data(n);
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    println!("n = {n}, threads = {threads}");

    let a = time("Moments push loop", n, || {
        let mut m = Moments::new();
        xs.iter().for_each(|&x| {
            m.push(x);
        });
        m
    });
    let b = time("Moments push_slice", n, || Moments::from_slice(&xs));
    let c = time("Moments from_slice_par", n, || {
        Moments::from_slice_par(&xs, threads)
    });
    println!(
        "  agree: mean {:.9} / {:.9} / {:.9}",
        a.mean().unwrap(),
        b.mean().unwrap(),
        c.mean().unwrap()
    );
    println!(
        "  var   {:.9e} / {:.9e} / {:.9e}",
        a.variance().unwrap(),
        b.variance().unwrap(),
        c.variance().unwrap()
    );

    // Latency-like data spanning ~4 decades (lognormal-ish): a sketch with 1% relative
    // error only separates quantiles when the data actually spreads.
    let lat: Vec<f64> = xs.iter().map(|&x| ((x - 1e6) * 0.9).exp()).collect();
    let sk = time("DdSketch insert (1% rel err)", n, || {
        let mut s = DdSketch::new(0.01);
        s.insert_slice(&lat);
        s
    });
    println!(
        "  p50 {:.3} p99 {:.3} p99.9 {:.3}",
        sk.quantile(0.5).unwrap(),
        sk.quantile(0.99).unwrap(),
        sk.quantile(0.999).unwrap()
    );

    let rows = 1_000_000;
    let d = 16;
    let xs2 = &xs[..rows * d];
    let g = time("Gram push (d=16)", rows, || {
        let mut g = Gram::new(d);
        for (i, chunk) in xs2.chunks(d).enumerate() {
            let y = chunk[0] * 0.5 + (i % 7) as f64;
            g.push(chunk, y);
        }
        g
    });
    println!("  gram rows {}", g.n());
}
