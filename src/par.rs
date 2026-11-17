//! Deterministic thread-parallel folds. Because every accumulator is an
//! order-free monoid, disjoint chunks can be folded independently and merged.
//! Results are merged in chunk order, so output is reproducible run to run.

use std::thread;

const MIN_CHUNK: usize = 4096;

pub fn par_fold<T, A>(
    data: &[T],
    threads: usize,
    make: impl Fn() -> A + Sync,
    fold: impl Fn(&mut A, &[T]) + Sync,
    merge: impl Fn(&mut A, A),
) -> A
where
    T: Sync,
    A: Send,
{
    let t = threads.max(1).min(data.len().div_ceil(MIN_CHUNK).max(1));
    let mut out = make();
    if t == 1 {
        fold(&mut out, data);
        return out;
    }
    let size = data.len().div_ceil(t);
    let (make, fold) = (&make, &fold);
    let parts: Vec<A> = thread::scope(|s| {
        let handles: Vec<_> = data
            .chunks(size)
            .map(|c| {
                s.spawn(move || {
                    let mut a = make();
                    fold(&mut a, c);
                    a
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    });
    for p in parts {
        merge(&mut out, p);
    }
    out
}
