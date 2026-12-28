//! Bounded 2-D FFT-grid repulsion: padded all-inlier and selector
//! stage of AnchorMap @3739f4a4a420c603f40defa75b276526e3e6fa11.
//! Copyright (c) 2026 Jacob Gildenblat and Jens Pahnke. See LICENSE-ANCHORMAP.
//! The quadratic interpolation, wrapped kernel, Parseval normalizer and
//! grouped self term are from the upstream CPU grid stage. Native complex
//! mixed-radix FFT is independent; it is not pocketfft and is not bit-identical.
//! The opt-in selector child implements bounded CPU dispatch and corrections.
//! No 3D or default fit dispatch.
use super::Error;
pub mod selector;

const MAX_GRID: usize = 512;
const MAX_POINTS: usize = 100_000;
const MIN_GRID: usize = 64;
fn supported_size(n: usize) -> bool {
    if !(MIN_GRID..=MAX_GRID).contains(&n) || n % 2 != 0 {
        return false;
    }
    let mut x = n;
    for r in [2, 3, 5] {
        while x % r == 0 {
            x /= r;
        }
    }
    x == 1
}

#[derive(Clone, Copy, Debug)]
pub struct GridSpec {
    n: usize,
    lower: [f64; 2],
    spacing: f64,
}
fn checked_points(y: &[[f32; 2]]) -> bool {
    (2..=MAX_POINTS).contains(&y.len())
        && y.iter().flatten().all(|v| v.is_finite() && v.abs() <= 1e6)
}
impl GridSpec {
    /// Upstream exact bounding-box coverage and 5% spacing ladder, with a
    /// caller-selected supported FFT size (no independent size tuning).
    pub fn covering(y: &[[f32; 2]], n: usize) -> Result<Self, Error> {
        if !checked_points(y) {
            return Err(Error::Shape);
        }
        if !supported_size(n) {
            return Err(Error::Bounds);
        }
        let mut lo = y[0];
        let mut hi = y[0];
        for p in y {
            for d in 0..2 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        Self::from_box(lo.map(|v| v as f64), hi.map(|v| v as f64), n)
    }
    fn from_box(lo: [f64; 2], hi: [f64; 2], n: usize) -> Result<Self, Error> {
        if !supported_size(n) {
            return Err(Error::Bounds);
        }
        let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]) + 1e-6;
        let g = n / 2 - 2;
        let h_need = extent / (g - 3) as f64;
        let rung = (h_need / 1e-4).ln() / 1.05f64.ln();
        let spacing = 1e-4 * 1.05f64.powf(rung.ceil());
        Ok(Self {
            n,
            lower: [lo[0] - spacing, lo[1] - spacing],
            spacing,
        })
    }
    pub fn fft_size(&self) -> usize {
        self.n
    }
    pub fn spacing(&self) -> f64 {
        self.spacing
    }
    pub fn lower(&self) -> [f64; 2] {
        self.lower
    }
    fn used(&self) -> usize {
        self.n / 2 - 2
    }
    fn stencil(&self, p: [f32; 2]) -> Result<Stencil, Error> {
        let inv = 1. / self.spacing;
        let g = self.used();
        let mut c = [0; 2];
        let mut w = [[0.; 3]; 2];
        for d in 0..2 {
            let q = (p[d] as f64 - self.lower[d]) * inv;
            // No extrapolation beyond the admitted half-grid. The upstream
            // bounding-box covers all inliers; externally stale geometry
            // must be rebuilt, not clamped to silently omit/misproject data.
            if q < 0.5 || q > (g as f64 - 1.5) {
                return Err(Error::Bounds);
            }
            let center = (q + 0.5).floor().clamp(1., (g - 2) as f64);
            c[d] = center as usize - 1;
            let t = (q - center) as f32;
            w[d] = [0.5 * t * (t - 1.), 1. - t * t, 0.5 * t * (t + 1.)];
        }
        Ok(Stencil {
            row: c[0],
            col: c[1],
            wx: w[0],
            wy: w[1],
        })
    }
}
#[derive(Clone, Copy)]
struct Stencil {
    row: usize,
    col: usize,
    wx: [f32; 3],
    wy: [f32; 3],
}
#[derive(Clone, Copy, Default)]
struct C {
    r: f32,
    i: f32,
}
impl C {
    fn mul(self, b: Self) -> Self {
        Self {
            r: self.r * b.r - self.i * b.i,
            i: self.r * b.i + self.i * b.r,
        }
    }
}
struct MixedStage {
    radix: usize,
    len: usize,
    weights: Vec<C>,
}
struct Fft {
    n: usize,
    rev: Vec<usize>,
    tw: Vec<C>,
    mixed_rev: Vec<usize>,
    mixed_stages: Vec<MixedStage>,
}
impl Fft {
    fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        let rev = if n.is_power_of_two() {
            (0..n)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect()
        } else {
            Vec::new()
        };
        let tw: Vec<C> = (0..n)
            .map(|i| {
                let a = -std::f64::consts::TAU * i as f64 / n as f64;
                let (s, c) = a.sin_cos();
                C {
                    r: c as f32,
                    i: s as f32,
                }
            })
            .collect();
        // Compile the recursive decimation topology once. All transforms
        // then traverse contiguous butterflies in the same inner-to-outer
        // order, with exactly the old twiddle table entries.
        let mut mixed_rev = Vec::new();
        let mut mixed_stages = Vec::new();
        if rev.is_empty() {
            let mut factors = Vec::new();
            let mut left = n;
            while left > 1 {
                let r = if left % 2 == 0 {
                    2
                } else if left % 3 == 0 {
                    3
                } else {
                    5
                };
                factors.push(r);
                left /= r;
            }
            mixed_rev.push(0);
            let mut stride = 1;
            for &r in &factors {
                let mut next = Vec::with_capacity(mixed_rev.len() * r);
                for &start in &mixed_rev {
                    for j in 0..r {
                        next.push(start + j * stride);
                    }
                }
                mixed_rev = next;
                stride *= r;
            }
            let mut len = 1;
            for &r in factors.iter().rev() {
                let m = len;
                len *= r;
                let tw_stride = n / len;
                let mut weights = Vec::with_capacity(if r == 2 { m } else { m * r * r });
                if r == 2 {
                    for k in 0..m {
                        weights.push(tw[k * tw_stride]);
                    }
                } else {
                    for k in 0..m {
                        for q in 0..r {
                            for j in 0..r {
                                weights.push(tw[(j * (k + q * m) * tw_stride) % n]);
                            }
                        }
                    }
                }
                mixed_stages.push(MixedStage {
                    radix: r,
                    len,
                    weights,
                });
            }
        }
        Self {
            n,
            rev,
            tw,
            mixed_rev,
            mixed_stages,
        }
    }
    fn transform(&self, x: &mut [C], inverse: bool, scratch: &mut [C]) {
        if self.rev.is_empty() {
            for (v, &i) in scratch.iter_mut().zip(&self.mixed_rev) {
                *v = x[i];
            }
            for stage in &self.mixed_stages {
                let r = stage.radix;
                let m = stage.len / r;
                for block in scratch.chunks_exact_mut(stage.len) {
                    if r == 2 {
                        let (lo, hi) = block.split_at_mut(m);
                        for ((a, b), &w) in lo.iter_mut().zip(hi).zip(&stage.weights) {
                            let mut w = w;
                            if inverse {
                                w.i = -w.i;
                            }
                            let u = *a;
                            let v = b.mul(w);
                            *a = C {
                                r: u.r + v.r,
                                i: u.i + v.i,
                            };
                            *b = C {
                                r: u.r - v.r,
                                i: u.i - v.i,
                            };
                        }
                    } else {
                        for (k, weights) in stage.weights.chunks_exact(r * r).enumerate() {
                            let mut a = [C::default(); 5];
                            for j in 0..r {
                                a[j] = block[j * m + k];
                            }
                            for (q, wt) in weights.chunks_exact(r).enumerate() {
                                let mut z = C::default();
                                for (&v, &w) in a[..r].iter().zip(wt) {
                                    let mut w = w;
                                    if inverse {
                                        w.i = -w.i;
                                    }
                                    let v = v.mul(w);
                                    z.r += v.r;
                                    z.i += v.i;
                                }
                                block[k + q * m] = z;
                            }
                        }
                    }
                }
            }
            x.copy_from_slice(scratch);
            return;
        }
        let n = self.n;
        for (i, &j) in self.rev.iter().enumerate() {
            if j > i {
                x.swap(i, j);
            }
        }
        let mut size = 2;
        while size <= n {
            let half = size / 2;
            let stride = n / size;
            for block in x.chunks_exact_mut(size) {
                let (a, b) = block.split_at_mut(half);
                for (k, (u, v)) in a.iter_mut().zip(b).enumerate() {
                    let mut w = self.tw[k * stride];
                    if inverse {
                        w.i = -w.i;
                    }
                    let z = v.mul(w);
                    let p = *u;
                    *u = C {
                        r: p.r + z.r,
                        i: p.i + z.i,
                    };
                    *v = C {
                        r: p.r - z.r,
                        i: p.i - z.i,
                    };
                }
            }
            size *= 2;
        }
    }
    #[cfg(test)]
    fn mixed_reference(
        &self,
        x: &[C],
        start: usize,
        stride: usize,
        n: usize,
        out: &mut [C],
        inverse: bool,
    ) {
        if n == 1 {
            out[0] = x[start];
            return;
        }
        let r = if n % 2 == 0 {
            2
        } else if n % 3 == 0 {
            3
        } else {
            5
        };
        let m = n / r;
        for j in 0..r {
            self.mixed_reference(
                x,
                start + j * stride,
                stride * r,
                m,
                &mut out[j * m..(j + 1) * m],
                inverse,
            );
        }
        let tw_stride = self.n / n;
        if r == 2 {
            // Ordinary radix-2 butterfly: the second output's twiddle is
            // the first's negation. Avoid duplicate products and modulo.
            for k in 0..m {
                let mut w = self.tw[k * tw_stride];
                if inverse {
                    w.i = -w.i;
                }
                let u = out[k];
                let v = out[m + k].mul(w);
                out[k] = C {
                    r: u.r + v.r,
                    i: u.i + v.i,
                };
                out[m + k] = C {
                    r: u.r - v.r,
                    i: u.i - v.i,
                };
            }
            return;
        }
        for k in 0..m {
            let mut a = [C::default(); 5];
            for j in 0..r {
                a[j] = out[j * m + k];
            }
            for q in 0..r {
                let kq = k + q * m;
                let mut z = C::default();
                for j in 0..r {
                    let mut w = self.tw[(j * kq * tw_stride) % self.n];
                    if inverse {
                        w.i = -w.i;
                    }
                    let v = a[j].mul(w);
                    z.r += v.r;
                    z.i += v.i;
                }
                out[kq] = z;
            }
        }
    }
    // Full radix-2 row transform, only non-redundant real-input spectrum
    // columns retained. Exactly the upstream R2C storage conventions.
    fn forward_real(&self, input: &[f32], rows: usize) -> Vec<C> {
        let n = self.n;
        let nc = n / 2 + 1;
        let mut out = vec![C::default(); n * nc];
        let mut work = vec![C::default(); n];
        let mut scratch = vec![C::default(); n];
        for r in 0..rows {
            for (v, &x) in work.iter_mut().zip(&input[r * n..(r + 1) * n]) {
                *v = C { r: x, i: 0. };
            }
            self.transform(&mut work, false, &mut scratch);
            out[r * nc..(r + 1) * nc].copy_from_slice(&work[..nc]);
        }
        self.columns(&mut out, false, &mut work, &mut scratch);
        out
    }
    fn inverse_real(&self, input: &mut [C], rows: usize) -> Vec<f32> {
        let n = self.n;
        let nc = n / 2 + 1;
        let mut work = vec![C::default(); n];
        let mut scratch = vec![C::default(); n];
        self.columns(input, true, &mut work, &mut scratch);
        let mut out = vec![0.; rows * n];
        for r in 0..rows {
            let row = &input[r * nc..(r + 1) * nc];
            work[..nc].copy_from_slice(row);
            // Imaginary DC/Nyquist components are numerical noise; C2R
            // ignores them, as in the original halfcomplex inverse.
            work[0].i = 0.;
            work[n / 2].i = 0.;
            for j in 1..n / 2 {
                work[n - j] = C {
                    r: row[j].r,
                    i: -row[j].i,
                };
            }
            self.transform(&mut work, true, &mut scratch);
            for (v, c) in out[r * n..(r + 1) * n].iter_mut().zip(&work) {
                *v = c.r;
            }
        }
        out
    }
    fn columns(&self, x: &mut [C], inverse: bool, work: &mut [C], scratch: &mut [C]) {
        let n = self.n;
        let nc = n / 2 + 1;
        for j in 0..nc {
            for i in 0..n {
                work[i] = x[i * nc + j];
            }
            self.transform(work, inverse, scratch);
            for i in 0..n {
                x[i * nc + j] = work[i];
            }
        }
    }
}

#[cfg(test)]
fn kernel(d2: f64, a: f64) -> (f32, f32) {
    let k = if a == 1. {
        1. / (1. + d2)
    } else {
        (1. + d2 / a).powf(-a)
    };
    let kk = if a == 1. { k * k } else { k.powf(1. + 1. / a) };
    (k as f32, kk as f32)
}

/// Prepared spectra are reused for an identical grid spacing and alpha.
/// Lower coordinate origin does not enter the kernel. Mutable scratch for a
/// repulsion call is local and bounded; no global plan cache.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Split {
    r0: f32,
    r1: f32,
}
fn split_weight(d2: f64, s: Split) -> f64 {
    let a = s.r0.abs() as f64;
    let b = s.r1 as f64;
    if d2 <= a * a {
        0.
    } else if d2 >= b * b {
        1.
    } else {
        let t = (d2 - a * a) / (b * b - a * a);
        t * t * t * (t * (6. * t - 15.) + 10.)
    }
}
pub struct GridPlan {
    spec: GridSpec,
    fft: Fft,
    k1: Vec<C>,
    k2: Vec<C>,
    self_lut: [[f32; 3]; 3],
}
impl GridPlan {
    pub fn new(spec: GridSpec, alpha: f32) -> Result<Self, Error> {
        Self::with_split(spec, alpha, None)
    }
    fn with_split(spec: GridSpec, alpha: f32, split: Option<Split>) -> Result<Self, Error> {
        if !alpha.is_finite() || alpha <= 0. {
            return Err(Error::Parameter);
        }
        let n = spec.n;
        let nn = n * n;
        let a = alpha as f64;
        let fft = Fft::new(n);
        let mut k1 = vec![0f32; nn];
        let mut k2 = k1.clone();
        for r in 0..n {
            let o0 = if r <= n / 2 {
                r as f64
            } else {
                r as f64 - n as f64
            } * spec.spacing;
            for c in 0..n {
                let o1 = if c <= n / 2 {
                    c as f64
                } else {
                    c as f64 - n as f64
                } * spec.spacing;
                let d2 = o0 * o0 + o1 * o1;
                let k = if a == 1. {
                    1. / (1. + d2)
                } else {
                    (1. + d2 / a).powf(-a)
                };
                let kk = if a == 1. { k * k } else { k.powf(1. + 1. / a) };
                let w = split.map_or(1., |s| split_weight(d2, s));
                k1[r * n + c] = (k * w) as f32;
                k2[r * n + c] = (kk * w) as f32;
            }
        }
        let k1 = fft.forward_real(&k1, n);
        let k2 = fft.forward_real(&k2, n);
        let mut self_lut = [[0.; 3]; 3];
        for (i, row) in self_lut.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let d2 = (i * i + j * j) as f64 * spec.spacing * spec.spacing;
                *v = ((1. + d2 / a).powf(-a) * split.map_or(1., |s| split_weight(d2, s))) as f32;
            }
        }
        Ok(Self {
            spec,
            fft,
            k1,
            k2,
            self_lut,
        })
    }
    /// Return the upstream unsplit-grid approximate normalized force and Z,
    /// excluding its interpolated self contribution. Refuses stale coverage.
    pub fn repulsion(&self, y: &[[f32; 2]]) -> Result<(Vec<[f32; 2]>, f64), Error> {
        let (acc, z) = self.raw(y)?;
        let z = z.max(1e-12);
        let iz = (1. / z) as f32;
        let out: Vec<_> = y
            .iter()
            .zip(acc)
            .map(|(p, a)| [(p[0] * a[0] - a[1]) * iz, (p[1] * a[0] - a[2]) * iz])
            .collect();
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok((out, z))
    }
    fn raw(&self, y: &[[f32; 2]]) -> Result<(Vec<[f32; 3]>, f64), Error> {
        if !checked_points(y) {
            return Err(Error::Shape);
        }
        let n = self.spec.n;
        let nn = n * n;
        let g = self.spec.used();
        let nc = n / 2 + 1;
        let stencils = y
            .iter()
            .map(|&p| self.spec.stencil(p))
            .collect::<Result<Vec<_>, _>>()?;
        // Single-thread upstream spread buckets by stencil centre row, with
        // stable input order within a bucket.
        // Counting buckets avoid an O(n log n) sort while keeping the
        // exact same deterministic row-major, original-index ordering.
        let mut offsets = vec![0usize; g + 1];
        for s in &stencils {
            offsets[s.row + 1] += 1;
        }
        for r in 1..=g {
            offsets[r] += offsets[r - 1];
        }
        let mut order = vec![0usize; y.len()];
        for (i, s) in stencils.iter().enumerate() {
            let at = &mut offsets[s.row];
            order[*at] = i;
            *at += 1;
        }
        let mut grid = [vec![0f32; g * n], vec![0f32; g * n], vec![0f32; g * n]];
        for i in order {
            let s = stencils[i];
            for a in 0..3 {
                for b in 0..3 {
                    let w = s.wx[a] * s.wy[b];
                    let q = (s.row + a) * n + s.col + b;
                    grid[0][q] += w;
                    grid[1][q] += w * y[i][0];
                    grid[2][q] += w * y[i][1];
                }
            }
        }
        let mut spectrum = grid.map(|plane| self.fft.forward_real(&plane, g));
        let zgrid = spectrum[0]
            .iter()
            .zip(&self.k1)
            .enumerate()
            .map(|(i, (f, k))| {
                let c = i % nc;
                let weight = if c == 0 || c == nc - 1 { 1. } else { 2. };
                weight * ((f.r as f64 * f.r as f64) + (f.i as f64 * f.i as f64)) * k.r as f64
            })
            .sum::<f64>()
            / nn as f64;
        let scale = 1. / nn as f32;
        let grid = spectrum.each_mut().map(|plane| {
            for (f, k) in plane.iter_mut().zip(&self.k2) {
                let v = f.mul(*k);
                *f = C {
                    r: v.r * scale,
                    i: v.i * scale,
                };
            }
            self.fft.inverse_real(plane, g)
        });
        let mut out = Vec::with_capacity(y.len());
        let mut self_sum = 0f64;
        for s in &stencils {
            let mut acc = [0f32; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let w = s.wx[a] * s.wy[b];
                    let q = (s.row + a) * n + s.col + b;
                    for ch in 0..3 {
                        acc[ch] += w * grid[ch][q];
                    }
                }
            }
            let autocorr = |w: [f32; 3]| {
                [
                    w[0] * w[0] + w[1] * w[1] + w[2] * w[2],
                    2. * (w[0] * w[1] + w[1] * w[2]),
                    2. * w[0] * w[2],
                ]
            };
            let a = autocorr(s.wx);
            let b = autocorr(s.wy);
            let mut self_z = 0.;
            for d1 in 0..3 {
                for d2 in 0..3 {
                    self_z += a[d1] * b[d2] * self.self_lut[d1][d2];
                }
            }
            self_sum += self_z as f64;
            out.push(acc);
        }
        let raw_z = zgrid - self_sum;
        if !raw_z.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok((out, raw_z))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_mixed_plan_exactly_preserves_recursive_butterfly_bits() {
        for n in 64..=512 {
            if !supported_size(n) || n.is_power_of_two() {
                continue;
            }
            let fft = Fft::new(n);
            for inverse in [false, true] {
                let x: Vec<C> = (0..n)
                    .map(|i| C {
                        r: ((i * 17 % 107) as f32 - 53.) / 13.,
                        i: ((i * 29 % 101) as f32 - 50.) / 19.,
                    })
                    .collect();
                let mut reference = vec![C::default(); n];
                fft.mixed_reference(&x, 0, 1, n, &mut reference, inverse);
                let mut actual = x;
                let mut scratch = vec![C::default(); n];
                fft.transform(&mut actual, inverse, &mut scratch);
                assert_eq!(
                    reference
                        .iter()
                        .map(|v| (v.r.to_bits(), v.i.to_bits()))
                        .collect::<Vec<_>>(),
                    actual
                        .iter()
                        .map(|v| (v.r.to_bits(), v.i.to_bits()))
                        .collect::<Vec<_>>(),
                    "n={n} inverse={inverse}"
                );
            }
        }
    }

    #[test]
    fn half_spectrum_cyclic_convolution_matches_dense() {
        // Two independent asymmetric nonzero grids; pad source rows.
        for n in [8usize, 12, 18, 30] {
            let fft = Fft::new(n);
            let mut a = vec![0f32; n * n];
            let mut b = vec![0f32; n * n];
            for i in 0..3 * n {
                a[i] = ((i * 13 % 17) as f32 - 8.) / 9.;
            }
            for i in 0..n * n {
                b[i] = ((i * 7 % 11) as f32 - 5.) / 6.;
            }
            let mut fa = fft.forward_real(&a, 3);
            let fb = fft.forward_real(&b, n);
            for (x, y) in fa.iter_mut().zip(fb) {
                let c = x.mul(y);
                *x = C {
                    r: c.r / (n * n) as f32,
                    i: c.i / (n * n) as f32,
                };
            }
            let conv = fft.inverse_real(&mut fa, n);
            for r in 0..n {
                for c in 0..n {
                    let mut want = 0f64;
                    for i in 0..n {
                        for j in 0..n {
                            want += a[i * n + j] as f64
                                * b[((r + n - i) % n) * n + (c + n - j) % n] as f64;
                        }
                    }
                    assert!((conv[r * n + c] as f64 - want).abs() < 1e-5);
                }
            }
        }
    }
    fn direct_grid_reference(y: &[[f32; 2]], spec: GridSpec, alpha: f32) -> (Vec<[f64; 2]>, f64) {
        let st: Vec<_> = y.iter().map(|&p| spec.stencil(p).unwrap()).collect();
        let mut f = vec![[0.; 2]; y.len()];
        let mut z = 0.;
        // Independent direct pair of nine-node stencils, no spreading,
        // FFT, spectrum identity, or grouped self formula.
        for (i, a) in st.iter().enumerate() {
            for (j, b) in st.iter().enumerate() {
                if i == j {
                    continue;
                }
                let (mut k1, mut k2) = (0., 0.);
                for r in 0..3 {
                    for c in 0..3 {
                        for t in 0..3 {
                            for u in 0..3 {
                                let rr = (a.row + r) as f64 - (b.row + t) as f64;
                                let cc = (a.col + c) as f64 - (b.col + u) as f64;
                                let d2 = (rr * rr + cc * cc) * spec.spacing * spec.spacing;
                                let (k, kk) = kernel(d2, alpha as f64);
                                let w = (a.wx[r] * a.wy[c]) as f64 * (b.wx[t] * b.wy[u]) as f64;
                                k1 += w * k as f64;
                                k2 += w * kk as f64;
                            }
                        }
                    }
                }
                z += k1;
                f[i][0] += k2 * (y[i][0] as f64 - y[j][0] as f64);
                f[i][1] += k2 * (y[i][1] as f64 - y[j][1] as f64);
            }
        }
        z = z.max(1e-12);
        for p in &mut f {
            p[0] /= z;
            p[1] /= z;
        }
        (f, z)
    }
    #[test]
    fn full_grid_matches_direct_interpolated_pair_oracle() {
        let y = [
            [-4., 3.],
            [7., -1.],
            [0.2, 1.7],
            [0.2, 1.7],
            [1.1, 2.3],
            [-3.5, -0.7],
            [2.4, 3.1],
        ];
        for alpha in [0.5, 1., 2.5] {
            let spec = GridSpec::covering(&y, 64).unwrap();
            let plan = GridPlan::new(spec, alpha).unwrap();
            let (actual, z) = plan.repulsion(&y).unwrap();
            let (want, wz) = direct_grid_reference(&y, spec, alpha);
            assert!((z - wz).abs() / wz < 2e-5, "{z} {wz}");
            for (a, b) in actual.iter().flatten().zip(want.iter().flatten()) {
                assert!((*a as f64 - *b).abs() < 1e-6, "{a} {b}");
            }
        }
    }
    #[test]
    fn degenerate_and_boundary_refusals_are_explicit() {
        let y = [[1., -2.]; 12];
        let spec = GridSpec::covering(&y, 64).unwrap();
        let plan = GridPlan::new(spec, 1.).unwrap();
        let (f, z) = plan.repulsion(&y).unwrap();
        assert!((z - 132.).abs() < 1e-4);
        assert!(f.iter().flatten().all(|v| v.abs() < 1e-6));
        assert!(matches!(GridSpec::covering(&y, 66), Err(Error::Bounds)));
        assert!(matches!(
            GridSpec::covering(&[[f32::NAN, 0.], [0., 0.]], 64),
            Err(Error::Shape)
        ));
        assert!(matches!(GridPlan::new(spec, 0.), Err(Error::Parameter)));
        assert!(matches!(
            plan.repulsion(&[[1., -2.], [200., -2.]]),
            Err(Error::Bounds)
        ));
        assert!(matches!(plan.repulsion(&[[1., -2.]]), Err(Error::Shape)));
        let y = [[0., 0.], [1., 2.], [2., 1.]];
        let spec = GridSpec::covering(&y, 64).unwrap();
        // Both extremal inlier stencils must fit within the padded region.
        for p in y {
            let s = spec.stencil(p).unwrap();
            assert!(s.row + 2 < spec.used() && s.col + 2 < spec.used());
        }
    }
}
